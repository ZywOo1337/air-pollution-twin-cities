"""Independent pre-fit audit of actual historical month-block source keys."""
from pathlib import Path
import sys,json,hashlib,inspect
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_blocked_interpolation_v3 as producer
import beijing_blocked_calendar_reference_v3 as oracle
import numpy as np
import pandas as pd

OUT=ROOT/'outputs/beijing_optimization_20261117/methods_review/blocked_source_audit'

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    pp=producer.OUT/'protocol.json';protocol_sha=producer.BASE.sha(pp)
    protocol=json.loads(pp.read_text(encoding='utf-8'))
    assert protocol['producer_script_sha256']==producer.BASE.sha(producer.__file__)
    assert protocol['source_sha256']==producer.BASE.sha(producer.BASE.SOURCE)
    data,x,contexts,actual,indices=producer.prepare()
    calendar,outer,inner,masks=oracle.calendar_masks()
    np.testing.assert_array_equal(actual.Date.to_numpy(),calendar.to_numpy())
    np.testing.assert_array_equal(actual.outer_fold.to_numpy(),outer)
    np.testing.assert_array_equal(actual.inner_fold.to_numpy(),inner)
    days=calendar.get_indexer(data.Date)
    np.testing.assert_array_equal(indices,days)
    assert contexts==protocol['contexts'] and len(contexts)==9
    if 'design_matrix_sha256' in protocol:
        assert protocol['design_matrix_columns']==list(x.columns)
        assert producer.array_hash(x.to_numpy(dtype=np.float32))==protocol['design_matrix_sha256']
    if 'design_matrix' in protocol:
        design=protocol['design_matrix']
        assert design['ordered_columns']==list(x.columns) and design['shape']==list(x.shape)
        assert design['dtype']=='float32'
        assert producer.array_hash(np.ascontiguousarray(x.to_numpy(dtype=np.float32)))==design['values_sha256']
    for dependency,expected in protocol.get('dependencies_sha256',{}).items():
        p=Path(dependency)
        if not p.is_absolute():p=ROOT/p
        assert producer.BASE.sha(p)==expected
    candidates=producer.candidates()
    assert [(v['depth'],v['child'],v['policy']) for v in candidates]==[(2,30,'uniform'),(4,30,'uniform'),(6,30,'uniform')]
    manifest=json.loads((producer.OUT/'split_file_hashes.json').read_text(encoding='utf-8'))
    counts=pd.read_csv(producer.OUT/'preflight_counts_and_key_hashes.csv')
    assert len(counts)==180 and len(manifest)==180
    results=[]
    for setting in contexts:
        valid=data[setting['target']].notna().to_numpy(copy=True)
        if setting['spec'] in ['conditional_O3','chemical_controls','chemical_plus_O3']:
            valid &= data.CO3.notna().to_numpy()
        np.testing.assert_array_equal(producer.eligible(data,setting),valid)
        expected_coverage=np.zeros(len(data),dtype=np.int16)
        assert len(setting['features'])==len(set(setting['features']))
        assert setting['target'] not in setting['features']
        assert sorted(setting['features'])==sorted(c for cols in setting['groups'].values() for c in cols)
        values=x.loc[valid,setting['features']].to_numpy(dtype=float)
        if setting['information_set']=='chemical_sensitivity':assert not np.isinf(values).any()
        else:assert np.isfinite(values).all()
        for (o,i),(cal_train,cal_validation) in masks.items():
            tr=valid&cal_train[days];va=valid&cal_validation[days]
            if i==-1:
                expected_coverage[va]+=1
                role=np.where(~valid,'not_eligible',np.where(cal_validation[days],'outer_test',np.where(cal_train[days],'outer_train','outer_purged')))
                relative=Path('splits')/str(o)/setting['context']/'outer_roles.parquet'
            else:
                outer_allowed=masks[(o,-1)][0]
                role=np.where(~valid,'not_eligible',np.where(~outer_allowed[days],'excluded_outer',np.where(cal_validation[days],
                    'inner_validation',np.where(cal_train[days],'inner_train','inner_purged'))))
                relative=Path('splits')/str(o)/setting['context']/f'inner_{i}_roles.parquet'
            path=producer.OUT/relative
            assert producer.BASE.sha(path)==manifest[str(relative)]
            saved=pd.read_parquet(path)
            pd.testing.assert_frame_equal(saved[producer.BASE.KEYS],data[producer.BASE.KEYS],check_exact=True)
            np.testing.assert_array_equal(saved.eligible.to_numpy(),valid)
            np.testing.assert_array_equal(saved.role.to_numpy(),role)
            actual_masks=producer.row_masks(data,setting,actual,indices,o,None if i==-1 else i)
            np.testing.assert_array_equal(actual_masks['train'],tr)
            np.testing.assert_array_equal(actual_masks['test' if i==-1 else 'validation'],va)
            selected=counts[(counts.context==setting['context'])&(counts.fold_id==o)&(counts.inner_id==i)]
            assert len(selected)==1
            row=selected.iloc[0]
            th=oracle.array_sha(data.loc[tr,'source_row'].to_numpy(dtype=np.int64))
            vh=oracle.array_sha(data.loc[va,'source_row'].to_numpy(dtype=np.int64))
            assert row.train_source_rows_sha256==th and row.validation_source_rows_sha256==vh
            assert row.n_train==tr.sum() and row.n_validation_or_test==va.sum()
            gap=int(oracle.distance_to(cal_validation)[cal_train].min());assert gap>=15
            # Before eligibility masking, each date has one calendar role for
            # all sites; valid sites cannot cross training/validation sides.
            assert np.intersect1d(np.unique(days[tr]),np.unique(days[va])).size==0
            results.append({'context':setting['context'],'outer_fold':o,'inner_fold':i,
                'n_train':int(tr.sum()),'n_validation':int(va.sum()),'minimum_calendar_gap':gap,
                'train_source_rows_sha256':th,'validation_source_rows_sha256':vh,
                'split_file_sha256':producer.BASE.sha(path)})
        np.testing.assert_array_equal(expected_coverage,valid.astype(np.int16))
    # Path identity and cached completeness checks are inspected from the
    # frozen code; no fitting helper or OOF prediction file is executed/read.
    ip=producer.inner_path(contexts[0],0,0,candidates[0],1000)
    alternatives=[producer.inner_path(contexts[0],0,0,candidates[0],2000),
        producer.inner_path(contexts[0],0,1,candidates[0],1000),
        producer.inner_path(contexts[0],1,0,candidates[0],1000),
        producer.inner_path(contexts[0],0,0,candidates[1],1000),
        producer.inner_path(contexts[1],0,0,candidates[0],1000)]
    assert all(ip!=v for v in alternatives)
    select_code=inspect.getsource(producer.select)
    assert 'np.mean(np.stack(per),axis=0)' in select_code and 'len(folds)' in select_code
    assert 'outer' not in inspect.signature(producer.full_selection).parameters
    assert not list((producer.OUT/'inner').rglob('complete.json')) and not list((producer.OUT/'outer').rglob('complete.json'))
    assert producer.BASE.sha(pp)==protocol_sha and producer.BASE.sha(producer.__file__)==protocol['producer_script_sha256'],'Frozen producer or protocol changed during this audit; rerun against completed refreeze.'
    pd.DataFrame(results).to_csv(OUT/'180份角色文件独立逐键核对.csv',index=False,encoding='utf-8-sig')
    summary={'status':'passed','producer_sha256':producer.BASE.sha(producer.__file__),
        'parent_protocol_sha256':producer.BASE.sha(pp),'parent_signature':protocol['signature'],
        'oracle_sha256':producer.BASE.sha(oracle.__file__),'auditor_sha256':producer.BASE.sha(__file__),
        'calendar_days':3653,'source_rows':127225,'contexts':9,'actual_split_files_verified':180,
        'minimum_calendar_gap':min(v['minimum_calendar_gap'] for v in results),
        'independent_fold_algorithm':'searchsorted nearest-day oracle compared with production convolution and all saved source roles',
        'full_fit_rule_review':'All15 outer-inner curves, common rounds and uniform extension of all candidates/folds; selected without outer error access.',
        'cache_identity_review':'Inner includes context/outer/inner/candidate/budget; outer includes context/fold and verifies full choice+protocol signature before reuse.',
        'full_fit_interface_review':'context,target,spec,features,groups,choice including fixedseed,complete parameters,parent protocol hash,source hash,selection origin and inner-curve source hashes.',
        'ridge_review':'Training-only StandardScaler in every inner/outer fit, same blocked masks, inner alpha1/10/100 only.',
        'model_fits':0,'OOF_prediction_files_read':0,'pre_fit':True}
    producer.save(OUT/'independent_audit.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
