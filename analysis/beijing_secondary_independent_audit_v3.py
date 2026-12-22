"""CPU-only independent replay of frozen matched controls and seed checks.

Default registers only. --wait-for-complete waits in this foreground session,
then audits all actual unique fits and all154 paired partitions; no training.
"""
from pathlib import Path
import sys,os,json,hashlib,time,argparse,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from beijing_bootstrap_launch_when_ready_v3 import free_gib
OUT=ROOT/'outputs/beijing_optimization_20261117/secondary_controls'
MAIN=OUT.parent/'modeling'
REGISTRY={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def native(v):
    if hasattr(v,'item'):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v).__name__)
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.part')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=native),encoding='utf-8');t.replace(p)
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,default=native).encode()).hexdigest()
def ah(a):return hashlib.sha256(a.tobytes()).hexdigest()

def register():
    secondary=read(OUT/'protocol.json');primary=read(MAIN/'protocol.json')
    paths=[Path(__file__),ROOT/'analysis/beijing_secondary_controls_v2.py',
        ROOT/'analysis/beijing_optimization_evaluation_v2.py',ROOT/'analysis/beijing_optimization_training_v2.py',
        ROOT/'analysis/beijing_model_training.py',ROOT/'analysis/beijing_preprocessing_protocol.json']
    body={'version':'independent-secondary-CPU-replay-v3-20261117','producer_sha256':sha(__file__),
        'registration_state':'Before reading supplementary fitted-model outputs or scores; plan choices remain frozen by the original producer.',
        'secondary_protocol_sha256':sha(OUT/'protocol.json'),'secondary_signature':secondary['signature'],
        'primary_protocol_sha256':sha(MAIN/'protocol.json'),'primary_signature':primary['signature'],
        'source_sha256':primary['source_sha256'],'physics_features_sha256':primary['physics_features_sha256'],
        'requested_routes':112,'expected_paired_partitions':154,'expected_metric_rows':264,
        'checks':'Independently regenerate requested routes from original selections; reconstruct fitting IDs, all training/test keys and normalized weights; actual saved tree count/features; full heldout CPU prediction replay; recompute every paired partition and metric.',
        'seed_evidence':'Fixed plan, actual fit seal parameters and source-bound frozen fitting code. Training seed is not inferred from post-load default Booster configuration.',
        'no_training_or_CUDA':True,'dependencies_sha256':{str(p):sha(p) for p in paths}}
    body['signature']=digest(body);p=OUT/'audit_registration.json'
    if p.exists():assert read(p)==body,'Frozen CPU-audit registration changed'
    else:save(p,body)
    return body

def requested_routes(contexts):
    by={s['context']:s for s in contexts};requests=[]
    def add(family,s,reference,year,route,strategy,seed):
        requests.append({'family':family,'setting':s,'reference_setting':reference,'year':year,
            'route':route,'strategy':strategy,'seed':seed})
    for enhanced in [s for s in contexts if s['information_set']=='physics47']:
        reduced=by[enhanced['context'].replace('__physics47','__shared39')]
        assert len(set(enhanced['features'])-set(reduced['features']))==8
        for year in range(2018,2025):add('physics_minus8',reduced,enhanced,year,'matched_minus8','selected',20261116)
    for year in range(2018,2025):add('chemical_minus_O3',by['CPM__chemical_controls'],by['CPM__chemical_plus_O3'],year,'matched_without_O3','selected',20261116)
    for s in [s for s in contexts if s['information_set']=='shared39' and s['scope']=='global']:
        for year in range(2018,2025):
            for route in ['selected','uniform']:
                for seed in [20261117,20261118]:add('seed_replay',s,s,year,route,route,seed)
    assert len(requests)==112
    return requests

def expected_parameters(choice,seed):
    return {'objective':'reg:squarederror','tree_method':'hist','device':'cuda:0','nthread':4,
        'seed':seed,'eta':.05,'lambda':5.,'max_bin':256,'subsample':.85,'colsample_bytree':.9,
        'max_depth':choice['depth'],'min_child_weight':choice['child'],'disable_default_eval_metric':1}

def replay(folder,s,year,choice,seed,signature,data,x,role):
    key=str(folder)
    if key in REGISTRY:
        old=REGISTRY[key];assert old['choice']==choice and old['seed']==seed and old['setting']==s
        return old
    seal=read(folder/'complete.json');assert seal['signature']==signature and seal['choice']==choice and seal['seed']==seed
    assert seal['setting']==s and seal['outer_year']==year
    assert seal['parameters']==expected_parameters(choice,seed)
    for name,expected in seal['files'].items():assert sha(folder/name)==expected
    tr,te=E.mask(data,s,year,choice);weights=E.expected_weights(data,tr,year,choice)
    assert seal['n_train']==int(tr.sum()) and seal['n_test']==int(te.sum())
    assert data.loc[tr,'Date'].max()<data.loc[te,'Date'].min()
    split=pd.read_parquet(folder/'split_rows.parquet');split.Date=pd.to_datetime(split.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(split[E.KEYS].reset_index(drop=True),data.loc[tr|te,E.KEYS].reset_index(drop=True),check_exact=True)
    np.testing.assert_array_equal(split.role.to_numpy(),np.where(tr.loc[tr|te],'train','outer_test'))
    assert split.groupby('Date').role.nunique().le(1).all()
    saved_weights=np.load(folder/'train_weights.npy');np.testing.assert_array_equal(saved_weights,weights)
    np.testing.assert_allclose([seal['weight_min'],seal['weight_max'],seal['weight_mean'],seal['effective_weight_n']],
        [weights.min(),weights.max(),weights.mean(),weights.sum()**2/(weights@weights)],rtol=1e-12,atol=1e-12)
    prediction=pd.read_parquet(folder/'predictions.parquet');prediction.Date=pd.to_datetime(prediction.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(prediction[E.KEYS],data.loc[te,E.KEYS].reset_index(drop=True),check_exact=True)
    for name in ['CPM','CO3']:np.testing.assert_allclose(prediction[name],data.loc[te,name],rtol=0,atol=0,equal_nan=True)
    assert prediction.context.eq(s['context']).all() and prediction.outer_year.eq(year).all()
    booster=xgb.Booster();booster.load_model(folder/'model.ubj');booster.set_param({'device':'cpu','nthread':2})
    assert booster.num_boosted_rounds()==int(choice['rounds']) and booster.feature_names==s['features']
    native_prediction=booster.predict(xgb.DMatrix(x.loc[te,s['features']],nthread=2)).astype(float)
    error=float(np.max(np.abs(native_prediction-prediction.prediction.to_numpy())));assert error<.002,(folder,error)
    value={'folder':str(folder),'choice':choice,'seed':seed,'setting':s,
        'source_rows':prediction.source_row.to_numpy(dtype=np.int64),'predictions':prediction.prediction.to_numpy(dtype=float),
        'audit':{'role':role,'folder':str(folder),'context':s['context'],'target':s['target'],'spec':s['spec'],'outer_year':year,
            'n_train':int(tr.sum()),'n_test':int(te.sum()),'actual_boosting_rounds':booster.num_boosted_rounds(),
            'fixed_seed_from_plan_and_fit_seal':seed,'choice_policy':choice['policy'],'depth':choice['depth'],'child':choice['child'],
            'train_rows_sha256':ah(data.loc[tr,'source_row'].to_numpy(dtype=np.int64)),
            'test_rows_sha256':ah(prediction.source_row.to_numpy(dtype=np.int64)),'weights_sha256':ah(weights),
            'weight_min':float(weights.min()),'weight_max':float(weights.max()),'weight_mean':float(weights.mean()),
            'complete_sha256':sha(folder/'complete.json'),'model_sha256':sha(folder/'model.ubj'),
            'all_test_rows_CPU_replayed':len(prediction),'max_CPU_saved_prediction_error':error,'artifact_files_verified':len(seal['files'])}}
    REGISTRY[key]=value;del booster,split,prediction,native_prediction;gc.collect()
    return value

def task_key(task):return (task['family'],task['context'],task['reference_context'],task['year'],task['route'],task['seed'])
def partition_key(row):return (row['family'],row['context'],row['route'],int(row['seed']),int(row['outer_year']))

def run(registration):
    global np,pd,xgb,E
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
    sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    import beijing_optimization_evaluation_v2 as E
    for name,expected in registration['dependencies_sha256'].items():assert sha(name)==expected
    protocol=read(OUT/'protocol.json');primary=read(MAIN/'protocol.json');complete=read(OUT/'complete.json');plan=read(OUT/'frozen_plan.json')
    assert complete['status']=='complete' and complete['protocol_signature']==protocol['signature']==registration['secondary_signature']
    assert sha(OUT/'protocol.json')==registration['secondary_protocol_sha256'] and sha(MAIN/'protocol.json')==registration['primary_protocol_sha256']
    assert read(MAIN/'complete.json')['signature']==primary['signature']==registration['primary_signature']
    assert plan['main_complete_sha256']==sha(MAIN/'complete.json') and plan['protocol_signature']==protocol['signature']
    assert complete['frozen_plan_signature']==plan['signature']
    assert digest({k:v for k,v in plan.items() if k!='signature'})==plan['signature']
    assert sha(E.SOURCE)==registration['source_sha256'] and sha(E.PHYS)==registration['physics_features_sha256']
    data,x=E.load_data(primary);requests=requested_routes(primary['contexts']);tasks={task_key(t):t for t in plan['tasks']}
    assert len(tasks)==plan['requested_routes']==112 and len(plan['fits'])==plan['distinct_fit_configurations']
    expected_fits={};scientific_routes={};route_checks=[]
    for request in requests:
        s=request['setting'];rs=request['reference_setting'];year=request['year'];seed=request['seed']
        key=(request['family'],s['context'],rs['context'],year,request['route'],seed);task=tasks[key]
        selection_path=MAIN/'outer'/str(year)/rs['context']/'selection.json'
        choice=read(selection_path)['choices'][request['strategy']]
        original_folder=selection_path.parent/'models'/f'{choice["id"]}_r{choice["rounds"]}_s20261116'
        reference=task['reference'];assert reference['context']==rs['context'] and reference['year']==year
        assert reference['strategy']==request['strategy'] and reference['choice']==choice and reference['seed']==20261116
        assert Path(reference['model_folder'])==original_folder
        assert reference['selection_sha256']==sha(selection_path) and reference['complete_sha256']==sha(original_folder/'complete.json')
        assert reference['model_sha256']==sha(original_folder/'model.ubj') and reference['predictions_sha256']==sha(original_folder/'predictions.parquet')
        tr,te=E.mask(data,s,year,choice);w=E.expected_weights(data,tr,year,choice)
        identity={'target':s['target'],'spec':s['spec'],'features':s['features'],'outer_year':year,'scope':s['scope'],'season':s['season'],
            'n_train':int(tr.sum()),'n_test':int(te.sum()),'train_rows_sha256':ah(data.loc[tr,'source_row'].to_numpy(dtype=np.int64)),
            'test_rows_sha256':ah(data.loc[te,'source_row'].to_numpy(dtype=np.int64)),'weights_sha256':ah(w),
            'parameters':expected_parameters(choice,seed),'rounds':choice['rounds'],'seed':seed}
        fit_id=digest(identity);assert task['fit_id']==fit_id and task['requested_choice']==choice
        fit=plan['fits'][fit_id];assert fit['identity']==identity and fit['setting']==s and fit['choice']==choice and fit['seed']==seed and fit['year']==year
        assert Path(fit['folder'])==OUT/'models'/str(year)/fit_id
        expected_fits[fit_id]=identity
        original=replay(original_folder,rs,year,choice,20261116,primary['signature'],data,x,'primary_reference')
        control=replay(Path(fit['folder']),s,year,choice,seed,protocol['signature'],data,x,'secondary_unique_fit')
        np.testing.assert_array_equal(control['source_rows'],original['source_rows'])
        # The reduced and enhanced models must also use identical training rows
        # and weights, not only an intersection of their test rows.
        for field in ['train_rows_sha256','test_rows_sha256','weights_sha256']:
            assert original['audit'][field]==control['audit'][field]
        reference_model,new_model=(original,control) if request['family']=='seed_replay' else (control,original)
        pk=(request['family'],rs['context'],request['route'],seed,year)
        scientific_routes[pk]={'reference':reference_model,'new':new_model,'target':s['target'],'spec':s['spec']}
        if request['family']=='seed_replay':scientific_routes[('seed_fit',s['context'],request['route'],seed,year)]=control
        route_checks.append({'family':request['family'],'context':s['context'],'reference_context':rs['context'],'year':year,
            'route':request['route'],'seed':seed,'fit_id':fit_id,'same_train_test_keys_and_weights':True})
    assert set(expected_fits)==set(plan['fits']) and complete['distinct_fitted_models']==len(expected_fits)
    for s in [s for s in primary['contexts'] if s['information_set']=='shared39' and s['scope']=='global']:
        for year in range(2018,2025):
            for seed in [20261117,20261118]:
                scientific_routes[('seed_selected_vs_uniform',s['context'],'selected_vs_uniform',seed,year)]={
                    'reference':scientific_routes[('seed_fit',s['context'],'uniform',seed,year)],
                    'new':scientific_routes[('seed_fit',s['context'],'selected',seed,year)],'target':s['target'],'spec':s['spec']}
    expected_pairs={k:v for k,v in scientific_routes.items() if k[0]!='seed_fit'}
    index=pd.read_csv(OUT/'paired_OOF_index.csv');assert len(index)==complete['paired_OOF_partitions']==154
    assert sha(OUT/'paired_OOF_index.csv')==complete['paired_index_sha256']
    assert len(expected_pairs)==154 and len({partition_key(r) for r in index.to_dict('records')})==154
    grouped={};pair_checks=[]
    record_columns=[*E.KEYS,'custom_year','get_season','network_epoch','CPM','CO3']
    for row in index.to_dict('records'):
        key=partition_key(row);expected=expected_pairs[key];path=Path(row['path'])
        assert sha(path)==row['sha256'];f=pd.read_parquet(path);f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
        assert row['target']==expected['target'] and row['spec']==expected['spec'] and row['n']==len(f)
        ids=expected['reference']['source_rows'];np.testing.assert_array_equal(ids,expected['new']['source_rows'])
        pd.testing.assert_frame_equal(f[record_columns],data.loc[ids,record_columns].reset_index(drop=True),check_exact=True)
        np.testing.assert_array_equal(f.reference_prediction.to_numpy(),expected['reference']['predictions'])
        np.testing.assert_array_equal(f.new_prediction.to_numpy(),expected['new']['predictions'])
        group=tuple(row[k] for k in ['family','context','route','seed','target','spec'])
        grouped.setdefault(group,[]).append(path)
        pair_checks.append({'family':key[0],'context':key[1],'route':key[2],'seed':key[3],'outer_year':key[4],
            'n':len(f),'all_source_keys_and_both_predictions_reproduced':True,'sha256':row['sha256']})
    expected_metrics=[]
    for key,paths in grouped.items():
        family,context,route,seed,target,spec=key
        f=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True);assert f.source_row.is_unique
        subsets=[('all','all',f),*[('season',str(v),part) for v,part in f.groupby('get_season')],
            *[('year',str(v),part) for v,part in f.groupby('custom_year')]]
        for scope,label,part in subsets:
            reference=E.metrics(part[target],part.reference_prediction);new=E.metrics(part[target],part.new_prediction)
            expected_metrics.append({'family':family,'context':context,'route':route,'seed':seed,'target':target,'spec':spec,
                'scope':scope,'group':label,'n':len(part),**{'reference_'+k:v for k,v in reference.items() if k!='n'},
                **{'new_'+k:v for k,v in new.items() if k!='n'},'RMSE_gain_reference_minus_new':reference['RMSE']-new['RMSE'],
                'MAE_gain_reference_minus_new':reference['MAE']-new['MAE'],'absolute_bias_improvement':abs(reference['bias'])-abs(new['bias'])})
        del f;gc.collect()
    expected=pd.DataFrame(expected_metrics);actual=pd.read_csv(OUT/'matched_controls_metrics.csv')
    assert len(expected)==len(actual)==264 and sha(OUT/'matched_controls_metrics.csv')==complete['metrics_sha256']
    keys=['family','context','route','seed','target','spec','scope','group']
    expected=expected.sort_values(keys).reset_index(drop=True);actual=actual.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[keys],expected[keys],check_exact=True)
    for column in set(expected)-set(keys):np.testing.assert_allclose(actual[column],expected[column],rtol=2e-10,atol=1e-8,equal_nan=True)
    model_rows=[record['audit'] for record in REGISTRY.values()]
    for frame,name in [(pd.DataFrame(model_rows),'independent_native_model_replay.csv'),
        (pd.DataFrame(route_checks),'independent_requested_route_checks.csv'),
        (pd.DataFrame(pair_checks),'independent_paired_partition_checks.csv'),
        (expected,'independent_matched_metrics_recomputed.csv')]:
        frame.to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.12g')
    summary={'status':'passed','registration_signature':registration['signature'],'protocol_signature':protocol['signature'],
        'frozen_plan_signature':plan['signature'],'requested_model_routes':112,'unique_secondary_models_checked':len(expected_fits),
        'all_models_CPU_replayed_including_primary_references':len(model_rows),'paired_partitions_reconstructed':154,
        'matched_metric_rows_recomputed':264,'all_heldout_prediction_rows_CPU_replayed':sum(v['all_test_rows_CPU_replayed'] for v in model_rows),
        'maximum_CPU_saved_prediction_error':max(v['max_CPU_saved_prediction_error'] for v in model_rows),
        'source_sha256':registration['source_sha256'],'no_training_performed':True,'no_CUDA_started':True,
        'seed_check':'Source-bound actual fit seal plus fixed fitting plan; post-load default config is not misused as seed evidence.',
        'same_train_test_rows_and_weights_verified':True,'all_model_tree_counts_and_features_verified':True,
        'secondary_complete_sha256':sha(OUT/'complete.json'),'auditor_sha256':sha(__file__)}
    save(OUT/'independent_audit.json',summary);print(json.dumps(summary,ensure_ascii=True),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--wait-for-complete',action='store_true')
    args=parser.parse_args();registration=register()
    if not (args.run or args.wait_for_complete):print('SECONDARY_CPU_AUDIT_REGISTERED; no fits, scores or predictions read',flush=True);return
    import msvcrt
    lock=ROOT/'tmp/beijing_secondary_CPU_audit.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a+b') as handle:
        if handle.seek(0,2)==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('A secondary independent CPU audit already owns its unique lock')
        try:
            while args.wait_for_complete and not (OUT/'complete.json').exists():time.sleep(20)
            assert (OUT/'complete.json').exists()
            while free_gib()<1.:time.sleep(20)
            run(registration)
        except BaseException as exc:
            save(OUT/'independent_audit_failure.json',{'status':'failed','exception':repr(exc),'auditor_sha256':sha(__file__)})
            raise
        finally:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)

if __name__=='__main__':main()
