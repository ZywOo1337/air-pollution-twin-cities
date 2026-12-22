"""Once-only paired metrics/CIs after the independent 14-model CPU audit."""
from pathlib import Path
import sys,json,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_evaluation_v2 as E
import pandas as pd
import numpy as np
OUT=ROOT/'outputs/beijing_optimization_20261117/station_identity_sensitivity'

def groups(f):
    yield 'all','all',f
    for scope,col in [('research_year','custom_year'),('season','get_season')]:
        for label,z in f.groupby(col,sort=True):yield scope,str(label),z
    unseen=f.loc[~f.original70_seen_in_training]
    assert len(unseen)==1245
    yield 'original70_unseen_test','all',unseen
    for inherited,z in unseen.groupby('canonical53_seen_in_training',sort=True):
        yield 'original70_unseen_identity_status','inherited_606' if inherited else 'still_unseen_639',z
    for season,z in unseen.groupby('get_season',sort=True):yield 'original70_unseen_season',str(season),z

def write(frame,name):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.part')
    frame.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g');tmp.replace(path)

def main():
    protocol=E.read(OUT/'protocol.json');complete=E.read(OUT/'complete.json');audit=E.read(OUT/'independent_audit.json')
    assert complete['status']=='complete' and complete['n_true_new_models']==14
    assert audit['status']=='passed' and audit['protocol_signature']==protocol['signature']
    assert complete['protocol_signature']==protocol['signature']
    # The independent auditor binds its actual native models and source design;
    # this stage only evaluates those already checked prediction files.
    for seal in complete['model_seals']:assert E.sha(seal['path'])==seal['sha256']
    identity=E.read(OUT/'identity_protocol.json');assert E.sha(OUT/'identity_protocol.json')==protocol['identity_protocol_sha256']
    mapper=pd.read_csv(OUT/'station_identity_70_to53.csv').set_index('Site').canonical_Site.to_dict()
    provided=pd.read_parquet(OUT/'forward_unseen_original70_keys.parquet');provided.Date=pd.to_datetime(provided.Date).dt.as_unit('ns')
    metrics=[];intervals=[];bindings={};paired_paths=[]
    for target in ['CPM','CO3']:
        parts=[]
        tasks=[t for t in protocol['tasks'] if t['target']==target]
        assert len(tasks)==7 and sorted(t['year'] for t in tasks)==list(range(2018,2025))
        for task in tasks:
            folder=Path(task['output_folder']);reference=Path(task['reference_folder'])
            native=E.read(folder/'complete.json');assert native['signature']==protocol['signature']
            assert native['choice']==task['choice'] and native['parameters']==task['parameters'] and native['seed']==task['seed']
            assert E.sha(reference/'complete.json')==task['reference_model_seal_sha256']
            assert E.sha(reference/'predictions.parquet')==task['reference_prediction_sha256']
            assert E.sha(folder/'predictions.parquet')==native['files']['predictions.parquet']
            a=pd.read_parquet(reference/'predictions.parquet');b=pd.read_parquet(folder/'predictions.parquet')
            columns=E.KEYS+['custom_year','get_season','network_epoch','CPM','CO3','outer_year']
            pd.testing.assert_frame_equal(a[columns],b[columns],check_exact=True)
            f=a[columns].copy();f['reference']=a.prediction.to_numpy();f['new']=b.prediction.to_numpy()
            f['canonical_Site']=f.Site.map(mapper);assert f.canonical_Site.notna().all()
            split=pd.read_parquet(folder/'split_rows.parquet');train=split.loc[split.role.eq('train')]
            original_seen=set(train.Site);canonical_seen=set(train.Site.map(mapper))
            f['original70_seen_in_training']=f.Site.isin(original_seen)
            f['canonical53_seen_in_training']=f.canonical_Site.isin(canonical_seen)
            parts.append(f)
            for path in [reference/'predictions.parquet',folder/'predictions.parquet',folder/'split_rows.parquet']:
                bindings[str(path.relative_to(ROOT))]=E.sha(path)
        full=pd.concat(parts,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert len(full)==(84367 if target=='CPM' else 83893) and full.source_row.is_unique
        unseen=full.loc[~full.original70_seen_in_training].sort_values('source_row').reset_index(drop=True)
        locked=provided.loc[provided.target.eq(target)].sort_values('source_row').reset_index(drop=True)
        pd.testing.assert_frame_equal(unseen[E.KEYS+['outer_year']],locked[E.KEYS+['outer_year']],check_exact=True)
        np.testing.assert_array_equal(unseen.canonical53_seen_in_training,locked.canonical_identity_seen_in_training)
        assert len(unseen)==1245 and unseen.canonical53_seen_in_training.sum()==606 and (~unseen.canonical53_seen_in_training).sum()==639
        paired_path=OUT/('paired_OOF_'+target+'.parquet');full.to_parquet(paired_path,index=False)
        paired_paths.append({'target':target,'path':str(paired_path.relative_to(ROOT)),'sha256':E.sha(paired_path),'n':len(full)})
        for scope,group,f in groups(full):
            common={'target':target,'scope':scope,'group':group,'n_dates':f.Date.nunique(),
                'same_original39_values':True,'same_parameters_rounds_weights_train_test':True,'no_reselection':True}
            for encoding,col in [('original70','reference'),('canonical53','new')]:
                metrics.append({**common,'encoding':encoding,**E.metrics(f[target],f[col])})
            for days in [14,7,28]:intervals.append({**common,'reference_encoding':'original70','new_encoding':'canonical53',
                'interpretation':'fixed-configuration encoding-route sensitivity; changed feature count/order also changes colsample paths',
                **E.paired_ci(f,target,days)})
        print('STATION_ENCODING_EVALUATED',target,len(full),len(unseen),flush=True)
        del parts,full;gc.collect()
    assert len(metrics)==64 and len(intervals)==96
    write(pd.DataFrame(metrics),'metrics_all_groups.csv');write(pd.DataFrame(intervals),'paired_gain_CI.csv')
    E.save(OUT/'evaluation_complete.json',{'status':'passed','independent_native_model_audit_sha256':E.sha(OUT/'independent_audit.json'),
        'protocol_sha256':E.sha(OUT/'protocol.json'),'protocol_signature':protocol['signature'],
        'identity_protocol_sha256':E.sha(OUT/'identity_protocol.json'),'mapping_sha256':E.sha(OUT/'station_identity_70_to53.csv'),
        'n_new_native_models':14,'n_metric_rows':64,'n_interval_rows':96,'bootstrap_repeats':2000,'block_days':[14,7,28],
        'metrics_sha256':E.sha(OUT/'metrics_all_groups.csv'),'paired_gain_CI_sha256':E.sha(OUT/'paired_gain_CI.csv'),
        'prediction_and_split_bindings':bindings,'paired_prediction_outputs':paired_paths,
        'evaluation_source_sha256':E.sha(__file__),'interval_utility_sha256':E.sha(E.__file__),
        'no_model_replay_or_training_performed_in_this_evaluation':True,'all_zero_and_negative_gains_retained':True,
        'primary70_models_SHAP_and100_refits_unmodified':True})
    print('STATION_IDENTITY_EVALUATION_COMPLETE',64,96,flush=True)

if __name__=='__main__':main()
