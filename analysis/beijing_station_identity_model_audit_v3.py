"""Independent CPU replay of the finite fixed-configuration identity experiment.

Reads raw source and the registered map directly; imports no fitting producer.
No model training, route selection or existing-result modification.
"""
from pathlib import Path
import sys,json,hashlib,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import numpy as np
import pandas as pd
import xgboost as xgb
OUT=ROOT/'outputs/beijing_optimization_20261117/station_identity_sensitivity'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
KEYS=['source_row','Date','Site']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def arhash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def dependencies():
    files=[Path(__file__),OUT/'protocol.json',OUT/'identity_protocol.json',OUT/'identity_mapping_independent_audit.json',
        OUT/'station_identity_70_to53.csv',SOURCE,ROOT/'analysis/beijing_preprocessing_protocol.json',
        ROOT/'analysis/beijing_station_identity_sensitivity_v3.py',ROOT/'analysis/beijing_optimization_training_v2.py',
        ROOT/'analysis/beijing_model_training.py',ROOT/'outputs/beijing_optimization_20261117/modeling/protocol.json',
        ROOT/'outputs/beijing_optimization_20261117/evaluation/independent_evaluation_complete.json']
    return {str(p.relative_to(ROOT)):sha(p) for p in files}

def register():
    p=read(OUT/'protocol.json');source_audit=read(OUT/'identity_mapping_independent_audit.json')
    assert source_audit['status']=='passed' and p['n_true_new_models']==14
    assert source_audit['registration_sha256']==sha(OUT/'identity_protocol.json')
    primarygate=read(ROOT/'outputs/beijing_optimization_20261117/evaluation/independent_evaluation_complete.json')
    assert primarygate['status']=='passed' and primarygate['signature']==p['primary_protocol_signature']
    body=dict(experiment_signature=p['signature'],dependencies_sha256=dependencies(),
        independently_reconstructed_inputs='Original39 float32 columns from source plus exact registered53 dummy features; raw source keys unchanged.',
        n_expected_models=14,expected_all_outer_row_predictions=168260,
        native_CPU_absolute_prediction_tolerance=0.002,
        checks=['frozen source/identity/producer/primary protocol dependencies','all original39 values and complete92 matrix hash',
            '14 exact original uniform choices/rounds/seed/parameters and per-model file seals',
            'complete original train/test date/source_row/Site identities and unchanged all-one weights',
            'actual saved booster feature names/count, tree counts and full held-out native CPU predictions',
            'independent raw concentration metrics and source-verified-inheritance subsets'],
        seed_parameter_evidence='Bound frozen fit_outer source/task/seal lineage; do not infer unpersisted training seed from reloaded default config.',
        no_new_fits=True)
    registration={**body,'signature':digest(body)}
    path=OUT/'model_audit_registration.json'
    if path.exists():assert read(path)==registration
    else:save(path,registration)
    print('IDENTITY_MODEL_CPU_AUDIT_REGISTERED',registration['signature'],flush=True)
    return registration

def metric(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64);e=p-y
    return dict(n=len(y),RMSE=float(np.sqrt(np.mean(e*e))),MAE=float(np.mean(np.abs(e))),
        R2=float(1-np.sum(e*e)/np.sum((y-y.mean())**2)) if len(y)>1 and np.var(y)>0 else None,
        bias=float(np.mean(e)))

def check_dependencies(registration):
    for name,h in registration['dependencies_sha256'].items():assert sha(ROOT/name)==h,name

def audit():
    registration=register();check_dependencies(registration)
    protocol=read(OUT/'protocol.json');body={k:v for k,v in protocol.items() if k!='signature'}
    assert digest(body)==protocol['signature']
    complete=read(OUT/'complete.json')
    assert complete['status']=='complete' and complete['n_true_new_models']==14
    assert complete['protocol_signature']==protocol['signature']
    fields=read(ROOT/'analysis/beijing_preprocessing_protocol.json')['non_site_weather_predictors']
    cols=list(dict.fromkeys(['Date','Site','station_name','network_epoch','custom_year','get_season','CPM','CO3',*fields]))
    data=pd.read_parquet(SOURCE,columns=cols).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data.Date=pd.to_datetime(data.Date).dt.as_unit('ns');data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    mapping=pd.read_csv(OUT/'station_identity_70_to53.csv');mapper=dict(zip(mapping.Site,mapping.canonical_Site))
    identity=read(OUT/'identity_protocol.json');canonical=data.Site.map(mapper)
    assert canonical.notna().all() and canonical.nunique()==53
    dummy=pd.get_dummies(canonical,prefix='site',dtype=np.float32).reindex(columns=identity['canonical_feature_order'],fill_value=0)
    x=pd.concat([data[fields].astype(np.float32),dummy],axis=1)
    assert list(x)==protocol['feature_order'] and x.shape==(127225,92)
    assert arhash(x.to_numpy(dtype=np.float32))==protocol['matrix_float32_C_order_sha256']
    assert all(c.startswith('site_') for c in x.columns[39:])
    reports=[];all_predictions=[];metrics=[];max_error=0.;n_pred=0
    master_seals={(r['context'],r['year']):r for r in complete['model_seals']}
    assert len(master_seals)==14
    for task in protocol['tasks']:
        context,target,year=task['context'],task['target'],task['year']
        assert target in ['CPM','CO3'] and context==target+'__weather__shared39'
        new=Path(task['output_folder']);old=Path(task['reference_folder'])
        original=read(old/'complete.json');seal=read(new/'complete.json')
        selection_path=old.parent.parent/'selection.json'
        assert sha(selection_path)==task['reference_selection_sha256']
        assert read(selection_path)['choices']['uniform']==task['choice']
        assert sha(old/'complete.json')==task['reference_model_seal_sha256']
        assert sha(new/'complete.json')==master_seals[(context,year)]['sha256']
        assert seal['signature']==protocol['signature']
        for name,h in seal['files'].items():assert sha(new/name)==h
        for name,h in original['files'].items():assert sha(old/name)==h
        for key in ['choice','seed','parameters']:
            assert seal[key]==task[key]==original[key],(context,year,key)
        assert seal['setting']==task['setting'] and task['setting']['features']==list(x)
        assert task['choice']['policy']=='uniform' and task['seed']==20261116
        assert task['setting']['groups']['站点']==list(dummy)
        assert task['parameters']['colsample_bytree']==.9
        start=pd.Timestamp(year,3,1);stop=pd.Timestamp(year+1,3,1)
        valid=data[target].notna();tr=valid&data.Date.lt(start);te=valid&data.Date.ge(start)&data.Date.lt(stop)
        assert int(tr.sum())==task['n_train']==seal['n_train']==original['n_train']
        assert int(te.sum())==task['n_test']==seal['n_test']==original['n_test']
        assert arhash(data.loc[tr,'source_row'].to_numpy(np.int64))==task['train_source_rows_sha256']
        assert arhash(data.loc[te,'source_row'].to_numpy(np.int64))==task['test_source_rows_sha256']
        wanted=data.loc[tr|te,KEYS].copy();wanted['role']=np.where(tr.loc[tr|te],'train','outer_test')
        for folder in [new,old]:
            split=pd.read_parquet(folder/'split_rows.parquet');split.Date=pd.to_datetime(split.Date).dt.as_unit('ns')
            pd.testing.assert_frame_equal(split.reset_index(drop=True),wanted.reset_index(drop=True),check_exact=True)
        w=np.load(new/'train_weights.npy');ow=np.load(old/'train_weights.npy')
        assert w.dtype==np.float64 and np.array_equal(w,np.ones(tr.sum())) and np.array_equal(w,ow)
        assert arhash(w)==task['training_weights_sha256']
        pred=pd.read_parquet(new/'predictions.parquet');reference=pd.read_parquet(old/'predictions.parquet')
        for q in [pred,reference]:
            q.Date=pd.to_datetime(q.Date).dt.as_unit('ns')
            pd.testing.assert_frame_equal(q[KEYS],data.loc[te,KEYS].reset_index(drop=True),check_exact=True)
            np.testing.assert_array_equal(q[target],data.loc[te,target].to_numpy())
        assert sha(old/'predictions.parquet')==task['reference_prediction_sha256']
        booster=xgb.Booster();booster.load_model(new/'model.ubj');booster.set_param({'device':'cpu','nthread':2})
        assert booster.feature_names==list(x) and booster.num_features()==92
        assert booster.num_boosted_rounds()==task['choice']['rounds']
        cpu=booster.predict(xgb.DMatrix(x.loc[te],nthread=2))
        err=float(np.max(np.abs(cpu.astype(np.float64)-pred.prediction.to_numpy(np.float64))))
        assert err<=registration['native_CPU_absolute_prediction_tolerance'],(context,year,err)
        max_error=max(max_error,err);n_pred+=len(cpu)
        part=data.loc[te,[*KEYS,'custom_year','get_season',target]].copy().reset_index(drop=True)
        part['target']=target;part['context']=context;part['outer_year']=year
        part['observation']=part[target];part['reference']=reference.prediction.to_numpy();part['new']=pred.prediction.to_numpy()
        seen=set(data.loc[tr,'Site']);seen_c=set(canonical.loc[tr])
        part['original_unseen']=~part.Site.isin(seen)
        part['canonical_inherited']=part.original_unseen&part.Site.map(mapper).isin(seen_c)
        part['still_unseen']=part.original_unseen&~part.Site.map(mapper).isin(seen_c)
        all_predictions.append(part.drop(columns=[target]))
        reports.append(dict(context=context,year=year,n_test=len(cpu),n_train=int(tr.sum()),
            actual_trees=booster.num_boosted_rounds(),max_native_CPU_prediction_error=err,
            model_sha256=sha(new/'model.ubj'),seal_sha256=sha(new/'complete.json')))
        print('CPU_REPLAY',context,year,len(cpu),err,flush=True)
    assert len(reports)==14 and n_pred==registration['expected_all_outer_row_predictions']
    paired=pd.concat(all_predictions,ignore_index=True)
    for target,part in paired.groupby('target',sort=True):
        groups=[('all','all',part)]
        groups += [('research_year',str(y),g) for y,g in part.groupby('outer_year')]
        groups += [('season',season,g) for season,g in part.groupby('get_season')]
        for c in ['original_unseen','canonical_inherited','still_unseen']:
            groups.append((c,'all',part.loc[part[c]]))
        for scope,label,g in groups:
            assert len(g)>0
            a=metric(g.observation,g.reference);b=metric(g.observation,g.new)
            metrics.append(dict(target=target,scope=scope,group=label,n=len(g),
                **{'reference_'+k:v for k,v in a.items() if k!='n'},
                **{'new_'+k:v for k,v in b.items() if k!='n'},RMSE_gain_reference_minus_new=a['RMSE']-b['RMSE']))
    pd.DataFrame(metrics).to_csv(OUT/'independent_replayed_metrics.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    check_dependencies(registration)
    result=dict(status='passed',protocol_signature=protocol['signature'],audit_registration_sha256=sha(OUT/'model_audit_registration.json'),
        auditor_sha256=sha(Path(__file__)),identity_mapping_independent_audit_sha256=sha(OUT/'identity_mapping_independent_audit.json'),
        actual_models_replayed=14,actual_outer_predictions_replayed=n_pred,
        original_non_site_inputs=39,canonical_station_inputs=53,actual_total_model_inputs=92,
        max_native_CPU_prediction_error=max_error,CPU_tolerance=registration['native_CPU_absolute_prediction_tolerance'],
        fixed_original_uniform_choice_rounds_seed_weights_and_keys_verified=True,
        seed_lineage_only_not_inferred_from_reload_defaults=True,no_new_fits=True,
        independent_replayed_metrics_sha256=sha(OUT/'independent_replayed_metrics.csv'),models=reports)
    save(OUT/'independent_audit.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.run:audit()
    else:register()
