"""Native exact RH/O3 interaction sensitivity to three gas covariates.

Only existing five-fold models are read; no fit, parameter selection or
clustering is performed. --wait-for-ready is one locked foreground queue.
"""
from pathlib import Path
import sys,os,json,hashlib,time,argparse,gc
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'analysis'))
import beijing_retrospective_explanations_v3 as S
import beijing_optimization_evaluation_v2 as E
from beijing_exact_pair_shap import exact_pair_shap,validate_device_against_cpu
from beijing_bootstrap_launch_when_ready_v3 import free_gib
import numpy as np
import pandas as pd
import xgboost as xgb
BLOCK=S.PARENT;SHAP=S.OUT;REFERENCE=SHAP/'interactions'
OUT=ROOT/'outputs/beijing_optimization_20261117/chemical_interaction_sensitivity'
CONTEXT='CPM__chemical_plus_O3';BASE_CONTEXT='CPM__conditional_O3__shared39'
KEYS=['source_row','Date','Site'];PAIR_FIELDS=['main_i','main_j','ordinary_i','ordinary_j','pair_2phi']
LABELS=S.LABELS

def sha(p):return E.sha(p)
def save(p,v):E.save(p,v)
def csv(f,p):f.to_csv(p,index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d')
def ah(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,default=E.native).encode()).hexdigest()

def register():
    OUT.mkdir(parents=True,exist_ok=True);protocol=E.read(BLOCK/'protocol.json')
    s=next(v for v in protocol['contexts'] if v['context']==CONTEXT)
    assert len(s['features'])==113 and {'CCO','CNO2','CSO2','CO3'}<=set(s['features'])
    assert protocol['producer_script_sha256']==sha(ROOT/'analysis/beijing_blocked_interpolation_v3.py')
    raw=pd.read_parquet(E.SOURCE,columns=['Date','Site','CPM','CO3']).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    raw.Date=pd.to_datetime(raw.Date).dt.as_unit('ns');raw.insert(0,'source_row',np.arange(len(raw),dtype=np.int64))
    labels=pd.read_parquet(LABELS,columns=['Date','Site','Regime_code']);labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    raw=raw.merge(labels,on=['Date','Site'],how='left',sort=False,validate='one_to_one')
    pair=raw.loc[raw.CPM.notna()&raw.CO3.notna()].reset_index(drop=True)
    assert len(raw)==127225 and len(pair)==115891 and pair.Regime_code.nunique()==8 and pair.Regime_code.notna().all()
    files=[Path(__file__),ROOT/'analysis/beijing_chemical_interaction_audit_v3.py',Path(S.__file__),
        ROOT/'analysis/beijing_exact_pair_shap.py',Path(E.__file__),ROOT/'analysis/beijing_explanations.py']
    body={'version':'chemical-interaction-information-set-sensitivity-v3-20261118',
        'registration_state':'Before calculating or reading the new gas-model RH/O3 interaction values; original conditional interaction may already have been inspected.',
        'producer_sha256':sha(__file__),'parent_protocol_sha256':sha(BLOCK/'protocol.json'),'parent_signature':protocol['signature'],
        'source_sha256':sha(E.SOURCE),'clustering_sha256':sha(LABELS),'context':CONTEXT,'reference_context':BASE_CONTEXT,
        'reference_rows':115891,'features':s['features'],'groups':s['groups'],
        'reference_source_rows_sha256':ah(pair.source_row.to_numpy(dtype=np.int64)),
        'regime_counts':pair.groupby('Regime_code').size().to_dict(),
        'models':'Existing five chemical_plus_O3 outer-fold models and their original selected parameters only; no retuning, fitting, target histories or reclustering.',
        'effects':'Exact official native interaction diagonals for RH/O3, ordinary row sums and symmetric2Phi; all115891 original paired OOF rows, no explanation subsampling. Effects are explicitly float64 before subtraction/aggregation; physical bin coordinates retain their original main-file dtypes.',
        'QA':'Every ordinary RH/O3 value compared with sealed feature SHAP; each fold96 deterministic spaced rows plus up to16 gas-missing rows and RH/O3 extrema checked exact CPU/CUDA; native additivity<.005, symmetry<.003.',
        'coordinates':'Verify both models have identical float32 RH/O3 inputs. Copy main pair Day_RH (model float32) and CO3 (original OOF observation precision) bit-for-bit as common bin coordinates; do not independently recast binning values.',
        'bins':'Right-closed RH0:10:100 and O30:25:300,+inf, include_lowest; overflow is strictly>300. Reuse fixed_bin_summary for reference, chemical and row-wise difference; identical650 cell counts/date/block support.',
        'support':{'minimum_records':30,'minimum_dates':10,'minimum_blocks_for_CI':5,'minimum_nonempty_resamples':1900},
        'difference':'chemical2Phi minus original conditional2Phi per identical source row;2000 paired14-day date-block resamples, researchyear-season strata, seed20261119; fixed OOF effects, no new models.',
        'summaries':'All, four seasons, original eight regimes and preregistered RH>=80/O3>=160 subset; supported-cell shape correlation/sign agreement are descriptive, without a pass/fail cutoff.',
        'interpretation':'Information-set route sensitivity. Feature sets and independently nested selected tree parameters may differ; not an isolated or causal gas adjustment. Main100 bootstrap/threshold model unchanged.',
        'execution':'Default freezes only; wait/run requires five model+ordinary seals, completed original pair and available physical RAM>=2.2GiB; unique process lock and existing shared GPU lock.',
        'additional_model_fits':0,'dependencies_sha256':{str(p):sha(p) for p in files}}
    body['signature']=digest(body);p=OUT/'registration.json'
    if p.exists():assert E.read(p)==body,'Frozen chemical interaction plan changed'
    else:save(p,body)
    csv(pair.groupby('Regime_code').size().rename('n').reset_index(),OUT/'fixed_regime_reference_counts.csv')
    rh=pd.cut(pd.Series([0.,10.,20.,100.]),np.arange(0,101,10),include_lowest=True,labels=False)
    ozone=pd.cut(pd.Series([0.,25.,50.,300.,300.0001]),np.r_[np.arange(0,301,25),np.inf],include_lowest=True,labels=False)
    np.testing.assert_array_equal(rh,[0,0,1,9]);np.testing.assert_array_equal(ozone,[0,0,1,11,12])
    save(OUT/'static_QA.json',{'status':'passed','registration_signature':body['signature'],'n_source':len(raw),'n_reference':len(pair),
        'regimes':8,'sum_regime_n':int(pair.groupby('Regime_code').size().sum()),'right_closed_boundary_checks_passed':True,
        'new_interactions_read':False,'new_model_fits':0})
    return body

def ready():
    paths=[REFERENCE/'complete.json',REFERENCE/'all_OOF_exact_pair.parquet',REFERENCE/'物理分箱交互与样本支持.csv']
    for fold in range(5):
        paths += [BLOCK/'outer'/str(fold)/CONTEXT/'complete.json',SHAP/'folds'/str(fold)/CONTEXT/'complete.json']
    return all(p.exists() for p in paths)

def one(fold,data,x,setting,registration):
    folder=BLOCK/'outer'/str(fold)/CONTEXT;ordinary=SHAP/'folds'/str(fold)/CONTEXT
    original=BLOCK/'outer'/str(fold)/BASE_CONTEXT
    seal=E.read(folder/'complete.json');oseal=E.read(ordinary/'complete.json');base=E.read(original/'complete.json')
    assert seal['signature']==base['signature']==registration['parent_signature'] and seal['setting']==setting
    for parent in [folder,ordinary,original]:
        record=E.read(parent/'complete.json')
        for name,expected in record['files'].items():assert sha(parent/name)==expected
    for name in ['n_train','n_test','train_rows_sha256','test_rows_sha256']:assert seal[name]==base[name]
    assert oseal['identity']['model_sha256']==sha(folder/'model.ubj')
    assert oseal['identity']['prediction_sha256']==sha(folder/'predictions.parquet')
    assert oseal['identity']['parent_protocol_sha256']==registration['parent_protocol_sha256']
    fingerprint={'registration_signature':registration['signature'],'model_sha256':sha(folder/'model.ubj'),
        'model_seal_sha256':sha(folder/'complete.json'),'selection_sha256':sha(folder/'selection.json'),
        'ordinary_seal_sha256':sha(ordinary/'complete.json'),'ordinary_file_sha256':sha(ordinary/'feature_shap.parquet')}
    dest=OUT/'folds'/str(fold);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        old=E.read(dest/'complete.json');assert old['fingerprint']==fingerprint
        assert sha(dest/'pair.parquet')==old['pair_sha256'];return pd.read_parquet(dest/'pair.parquet')
    oof=pd.read_parquet(folder/'predictions.parquet');oof.Date=pd.to_datetime(oof.Date).dt.as_unit('ns')
    ids=oof.source_row.to_numpy(dtype=np.int64);pd.testing.assert_frame_equal(oof[KEYS],data.loc[ids,KEYS].reset_index(drop=True),check_exact=True)
    raw=pd.read_parquet(ordinary/'feature_shap.parquet',columns=KEYS+['SHAP__Day_RH','SHAP__CO3'])
    pd.testing.assert_frame_equal(raw[KEYS],oof[KEYS],check_exact=True)
    xx=x.loc[ids,setting['features']];assert xx.shape==(len(oof),113) and not np.isinf(xx.to_numpy()).any()
    sample=set(np.linspace(0,len(xx)-1,96,dtype=int));missing=np.flatnonzero(xx[['CCO','CNO2','CSO2']].isna().any(axis=1))
    if len(missing):sample.update(missing[np.linspace(0,len(missing)-1,min(16,len(missing)),dtype=int)])
    for f in ['Day_RH','CO3']:sample.update([int(np.argmin(xx[f].to_numpy())),int(np.argmax(xx[f].to_numpy()))])
    sample=np.asarray(sorted(sample),dtype=int)
    b=xgb.Booster();b.load_model(folder/'model.ubj');b.set_param({'device':'cpu','nthread':2})
    assert b.feature_names==setting['features'] and b.num_boosted_rounds()==seal['choice']['rounds']
    with S.core.gpu_lock():
        check=validate_device_against_cpu(b,xx.iloc[sample],'Day_RH','CO3',device='cuda:0',n_jobs=2,tolerance=.001)
        assert check['passed'],check
        result=exact_pair_shap(b,xx,'Day_RH','CO3',backend='native',device='cuda:0',batch_rows=1024,n_jobs=2,
            ordinary=raw[['SHAP__Day_RH','SHAP__CO3']].to_numpy(dtype=float))
    qa=result['metadata'];assert qa['n_rows']==len(oof) and qa['n_features']==113 and qa['n_trees']==seal['choice']['rounds']
    assert qa['max_native_additivity_error']<.005 and qa['max_pair_symmetry_error']<.003 and qa['max_supplied_ordinary_error']<.005
    frame=oof[KEYS+['custom_year','get_season','CPM','CO3','prediction']].copy();frame['fold_id']=fold
    for name in PAIR_FIELDS:frame[name]=result[name];assert np.isfinite(frame[name]).all()
    frame['Day_RH']=xx.Day_RH.to_numpy();frame['Regime_code']=data.loc[ids,'Regime_code'].to_numpy()
    frame.to_parquet(dest/'pair.parquet',index=False);np.save(dest/'CPU_GPU_check_indices.npy',sample)
    save(dest/'complete.json',{'status':'complete','fingerprint':fingerprint,'context':CONTEXT,'fold_id':fold,'n':len(frame),
        'choice':seal['choice'],'parameters':seal['parameters'],'native_QA':qa,'CPU_GPU_QA':check,
        'n_gas_missing_reference_rows':len(missing),'CPU_check_n':len(sample),'pair_sha256':sha(dest/'pair.parquet'),
        'check_indices_sha256':sha(dest/'CPU_GPU_check_indices.npy'),'new_model_fits':0})
    del b,raw,xx,result;gc.collect();print('CHEMICAL_EXACT_INTERACTION',fold,len(frame),flush=True);return frame

def block_draws(frame):
    months=frame.get_season.map(dict(zip(E.SEASONS,[3,6,9,12])))
    starts=pd.to_datetime({'year':frame.custom_year,'month':months,'day':1})
    block=((frame.Date-starts).dt.days//14).astype(int)
    ids,unique=pd.factorize(pd.MultiIndex.from_arrays([frame.custom_year,frame.get_season,block]),sort=True)
    catalog=pd.DataFrame(list(unique),columns=['year','season','block']);rng=np.random.default_rng(20261119)
    weights=np.zeros((2000,len(catalog)),dtype=np.int16)
    for _,part in catalog.groupby(['year','season']):
        index=part.index.to_numpy();weights[:,index]=rng.multinomial(len(index),np.full(len(index),1/len(index)),size=2000)
    return ids,catalog,weights

def subset_summaries(comparison):
    ids,catalog,weights=block_draws(comparison);rows=[]
    subsets=[('all','all',np.ones(len(comparison),dtype=bool)),
        *[('season',str(v),comparison.get_season.eq(v).to_numpy()) for v in E.SEASONS],
        *[('regime',str(v),comparison.Regime_code.eq(v).to_numpy()) for v in sorted(comparison.Regime_code.unique())],
        ('preregistered_high_RH_O3','RH>=80_and_O3>=160',(comparison.Day_RH.ge(80)&comparison.CO3.ge(160)).to_numpy())]
    for scope,label,mask in subsets:
        part=comparison.loc[mask];bids=ids[mask];count=np.bincount(bids,minlength=len(catalog))
        totals=np.bincount(bids,weights=part.pair_2phi_difference,minlength=len(catalog));den=weights@count
        draw=np.divide(weights@totals,den,out=np.full(2000,np.nan),where=den>0);good=np.isfinite(draw)
        supported=len(part)>=30 and part.Date.nunique()>=10;ci=supported and (count>0).sum()>=5 and good.sum()>=1900
        lo,hi=np.quantile(draw[good],[.025,.975]) if ci else [np.nan,np.nan]
        rows.append({'scope':scope,'group':label,'n':len(part),'n_dates':part.Date.nunique(),'n_date_blocks':int((count>0).sum()),
            'reference_mean':part.reference_pair_2phi.mean(),'chemical_mean':part.chemical_pair_2phi.mean(),
            'difference_mean':part.pair_2phi_difference.mean(),'reference_mean_abs':part.reference_pair_2phi.abs().mean(),
            'chemical_mean_abs':part.chemical_pair_2phi.abs().mean(),'mean_abs_difference':part.pair_2phi_difference.abs().mean(),
            'difference_lo95':lo,'difference_hi95':hi,'supported':supported,'difference_CI_supported':ci,
            'difference_nonzero_CI':bool(ci and (lo>0 or hi<0)),'nonempty_resamples':int(good.sum()),'repeats':2000,'block_days':14})
    return pd.DataFrame(rows)

def run(registration):
    assert ready() and free_gib()>=2.2
    p=E.read(BLOCK/'protocol.json');assert sha(BLOCK/'protocol.json')==registration['parent_protocol_sha256']
    for file,expected in registration['dependencies_sha256'].items():assert sha(file)==expected
    data,x=E.load_data(p);setting=next(s for s in p['contexts'] if s['context']==CONTEXT)
    reference=pd.read_parquet(REFERENCE/'all_OOF_exact_pair.parquet').sort_values('source_row').reset_index(drop=True)
    assert len(reference)==115891 and reference.source_row.is_unique
    reference_seal=E.read(REFERENCE/'complete.json')
    assert reference_seal['status']=='complete' and reference_seal['context']==BASE_CONTEXT and reference_seal['n_all_OOF']==115891
    ids=reference.source_row.to_numpy(dtype=np.int64);pd.testing.assert_frame_equal(reference[KEYS],data.loc[ids,KEYS].reset_index(drop=True),check_exact=True)
    np.testing.assert_array_equal(x.loc[ids,'Day_RH'].to_numpy(dtype=np.float32),reference.Day_RH.to_numpy())
    np.testing.assert_array_equal(x.loc[ids,'CO3'].to_numpy(dtype=np.float32),reference.CO3.to_numpy(dtype=np.float32))
    np.testing.assert_allclose(reference.CO3,data.loc[ids,'CO3'],rtol=0,atol=0)
    labels=data.loc[ids,'Regime_code'].to_numpy();assert len(set(labels))==8
    inputs={'registration_signature':registration['signature'],'reference_pair_sha256':sha(REFERENCE/'all_OOF_exact_pair.parquet'),
        'reference_complete_sha256':sha(REFERENCE/'complete.json'),'reference_bins_sha256':sha(REFERENCE/'物理分箱交互与样本支持.csv'),
        'parent_protocol_sha256':sha(BLOCK/'protocol.json'),'same_float32_RH_O3_model_inputs':True,
        'common_RH_coordinate_values_sha256':ah(reference.Day_RH.to_numpy()),'common_CO3_coordinate_values_sha256':ah(reference.CO3.to_numpy())}
    inputs['signature']=digest(inputs);path=OUT/'resolved_inputs.json'
    if path.exists():assert E.read(path)==inputs
    else:save(path,inputs)
    pieces=[one(f,data,x,setting,registration) for f in range(5)]
    chemical=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    pd.testing.assert_frame_equal(chemical[KEYS+['custom_year','get_season','CPM','CO3','fold_id']],reference[KEYS+['custom_year','get_season','CPM','CO3','fold_id']],check_exact=True)
    np.testing.assert_array_equal(chemical.Day_RH.to_numpy(),reference.Day_RH.to_numpy())
    np.testing.assert_array_equal(chemical.Regime_code.to_numpy(),labels)
    if 'Regime_code' in reference:np.testing.assert_array_equal(reference.Regime_code.to_numpy(),labels)
    for name in PAIR_FIELDS:
        reference[name]=reference[name].to_numpy(dtype=np.float64)
        chemical[name]=chemical[name].to_numpy(dtype=np.float64)
    reference['Regime_code']=labels;chemical['Day_RH']=reference.Day_RH.to_numpy();chemical['CO3']=reference.CO3.to_numpy()
    chemical.to_parquet(OUT/'all_OOF_exact_pair.parquet',index=False)
    comparison=reference[KEYS+['custom_year','get_season','CPM','CO3','Day_RH','fold_id','Regime_code']].copy()
    for name in PAIR_FIELDS:
        comparison['reference_'+name]=reference[name].to_numpy();comparison['chemical_'+name]=chemical[name].to_numpy()
    comparison['pair_2phi_difference']=comparison.chemical_pair_2phi-comparison.reference_pair_2phi
    comparison.to_parquet(OUT/'paired_information_set_comparison.parquet',index=False)
    difference=reference.copy()
    for name in PAIR_FIELDS:difference[name]=chemical[name].to_numpy()-reference[name].to_numpy()
    frames={'reference_bins':reference,'chemical_bins':chemical,'difference_bins':difference};tables=[]
    for name,frame in frames.items():
        folder=OUT/name;folder.mkdir(exist_ok=True);S.fixed_bin_summary(frame,folder)
        table=pd.read_csv(folder/'物理分箱交互与样本支持.csv');tables.append(table)
    original=pd.read_csv(REFERENCE/'物理分箱交互与样本支持.csv')
    cellkeys=['season','rh_bin','o3_bin'];basecols=['rh_low','rh_high','o3_low','o3_high','display_o3_low','display_o3_high','ozone_overflow','n','n_dates','n_date_blocks','supported']
    original=original.sort_values(cellkeys).reset_index(drop=True)
    tables=[t.sort_values(cellkeys).reset_index(drop=True) for t in tables]
    for t in tables:pd.testing.assert_frame_equal(t[cellkeys+basecols],original[cellkeys+basecols],check_exact=True)
    unified=tables[0][cellkeys+basecols].copy()
    for prefix,t in zip(['reference','chemical','difference'],tables):
        for old,new in [('pair_2phi_mean','mean'),('pair_2phi_median','median'),('fixed_OOF_mean_lo95','lo95'),('fixed_OOF_mean_hi95','hi95'),
            ('CI_supported','CI_supported'),('CI_does_not_cross_zero','nonzero_CI'),('resamples_with_data','nonempty_resamples')]:unified[prefix+'_'+new]=t[old].to_numpy()
    np.testing.assert_allclose(unified.difference_mean,unified.chemical_mean-unified.reference_mean,rtol=2e-8,atol=2e-7,equal_nan=True)
    csv(unified,OUT/'unified_physical_bins.csv');csv(subset_summaries(comparison),OUT/'paired_difference_summary.csv')
    shape=[]
    for season,part in unified.groupby('season'):
        good=part.supported.astype(str).str.lower().eq('true')&part.reference_mean.notna()&part.chemical_mean.notna();z=part.loc[good]
        same=np.sign(z.reference_mean.to_numpy())==np.sign(z.chemical_mean.to_numpy());weight=z.n.to_numpy(dtype=float)
        shape.append({'season':season,'supported_cells':len(z),'supported_records':int(z.n.sum()),
            'cell_Pearson':z.reference_mean.corr(z.chemical_mean),'cell_Spearman':z.reference_mean.corr(z.chemical_mean,method='spearman'),
            'cell_sign_agreement':float(same.mean()) if len(z) else np.nan,
            'record_weighted_cell_sign_agreement':float(weight@same/weight.sum()) if weight.sum() else np.nan})
    csv(pd.DataFrame(shape),OUT/'supported_cell_shape_descriptors.csv')
    save(OUT/'complete.json',{'status':'complete','signature':inputs['signature'],'registration_signature':registration['signature'],
        'context':CONTEXT,'reference_context':BASE_CONTEXT,'n_OOF':115891,'n_folds':5,'features':113,
        'all_ordinary_values_compared':115891,'same_train_test_keys_between_routes':True,'same_common_bin_coordinates':True,
        'same650_cell_counts_dates_blocks':True,'new_model_fits':0,'reclustering_runs':0,
        'files':{name:sha(OUT/name) for name in ['all_OOF_exact_pair.parquet','paired_information_set_comparison.parquet',
            'unified_physical_bins.csv','paired_difference_summary.csv','supported_cell_shape_descriptors.csv']}})
    import beijing_chemical_interaction_audit_v3 as audit
    audit.run()
    print('CHEMICAL_INTERACTION_SENSITIVITY_COMPLETE_AND_AUDITED',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--wait-for-ready',action='store_true')
    args=parser.parse_args();registration=register()
    if not (args.run or args.wait_for_ready):print('CHEMICAL_INTERACTION_REGISTERED; no new effects or fits',flush=True);return
    import msvcrt
    lock=ROOT/'tmp/beijing_chemical_interaction_sensitivity.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a+b') as h:
        if h.seek(0,2)==0:h.write(b'0');h.flush()
        h.seek(0)
        try:msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('Chemical interaction queue already owns its unique lock')
        try:
            while args.wait_for_ready and (not ready() or free_gib()<2.2):time.sleep(20)
            run(registration)
        except BaseException as exc:save(OUT/'failure.json',{'status':'failed','exception':repr(exc),'producer_sha256':sha(__file__)});raise
        finally:h.seek(0);msvcrt.locking(h.fileno(),msvcrt.LK_UNLCK,1)

if __name__=='__main__':main()
