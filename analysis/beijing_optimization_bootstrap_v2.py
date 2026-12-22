"""New weighted CUDA-fit bootstrap; old Beijing results are never modified.

Default invocation freezes a supplementary registration only. Training requires
--run and both primary and matched-secondary completion markers.
"""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'1')
from pathlib import Path
import sys,json,hashlib,argparse,gc,time,types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_training_v2 as trainer
import beijing_bootstrap_thresholds as legacy
from beijing_exact_pair_shap import exact_pair_shap,validate_device_against_cpu
import numpy as np
import pandas as pd
import xgboost as xgb

OUT=ROOT/'outputs/beijing_optimization_20261117/bootstrap'
SECONDARY=OUT.parent/'secondary_controls'
CONTEXT='CPM__conditional_O3__shared39'
CUTOFF=pd.Timestamp(2025,3,1)
REPEATS=100
FIT_SEED=20261116
DRAW_SEED_BASE=20261117

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,default=trainer.base.native).encode()).hexdigest()
def array_sha(value):return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
def save(path,value):trainer.save(path,value)
def sha(path):return trainer.base.sha(path)

def register():
    primary=trainer.OUT/'protocol.json';parent=json.loads(primary.read_text(encoding='utf-8'))
    dependencies=[Path(__file__),ROOT/'analysis/beijing_optimization_bootstrap_audit_v2.py',
        ROOT/'analysis/beijing_bootstrap_thresholds.py',ROOT/'analysis/beijing_exact_pair_shap.py',
        ROOT/'analysis/shap_zero_crossing.py',Path(trainer.__file__)]
    body={'version':'beijing-optimization-weighted-CUDA-bootstrap-v2-20261117',
        'primary_protocol_sha256':sha(primary),'primary_protocol_signature':parent['signature'],
        'source_sha256':parent['source_sha256'],'context':CONTEXT,'outer_choice_year':2024,
        'choice_strategy':'selected','choice_not_yet_read_during_registration':True,
        'registration_state':'Written before inspecting new v2 OOF performance; selected parameters will be read from completed2024 context without reselection.',
        'reference_n':115891,'features_n':110,'reference':'all original PM and O3 observed station-days in source-row order',
        'age_cutoff':'2025-03-01','time_weighting':'Inherit selected uniform/half1/half2 policy; compute raw2^(-age/half) at fixed cutoff; each sampled date-block draw renormalizes its duplicated row weights to mean1.',
        'repeats':REPEATS,'fit_seed':FIT_SEED,'draw_seed_base':DRAW_SEED_BASE,
        'resampling':'14-calendar-day blocks anchored at each researchyear-season start; sample the same observed block count with replacement within each of40 strata; all stations and repeated blocks retained.',
        'model_fit_backend':'CUDA hist, same v2 parameters, fixed depth/child/rounds/policy and fitting seed;100 actual model refits, not old CPU fits explained on GPU.',
        'explanations':'Every model explains all115891 fixed reference rows using official native exact pred_interactions; retain RH/O3 diagonals, ordinary values and symmetric2Phi.',
        'validation':'Baseline96 and each replicate8 real reference rows checked for CPU/GPU exact effects; full native additivity/symmetry; independent audit replays12 CPU rows per model and dynamically checks rounds.',
        'thresholds':'Fixed20 quantile bins, median exact diagonal main effect;15/25-bin sensitivity; unique same-direction roots within baseline20-bin anchors;>=80/100 matches; failures remain in denominator100.',
        'interval':'Matched-root percentile2.5/97.5; pointwise bootstrap curve intervals, not simultaneous bands or chemical/regulatory thresholds.',
        'pure_functions_reused':'legacy.blocks and draw_indices; finish code executed in a fresh globals dictionary with only OUT redirected to the new folder; legacy.OUT remains unchanged.',
        'training_gate':'Explicit--run and complete primary plus secondary_controls markers required; default performs no training or explanation.',
        'dependencies_sha256':{p.name:sha(p) for p in dependencies}}
    assert parent['producer_sha256']==sha(trainer.__file__)
    assert OUT.resolve()!=legacy.OUT.resolve() and legacy.SEED==DRAW_SEED_BASE
    body['signature']=digest(body);OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'registered_protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==body,'Registered weighted bootstrap protocol changed'
    else:save(path,body)
    return body

def raw_time_weights(frame,policy):
    assert frame.Date.lt(CUTOFF).all()
    if policy=='uniform':return np.ones(len(frame),dtype=np.float64)
    assert policy in ['half1','half2']
    half=float(policy[4:]);age=(CUTOFF-frame.Date).dt.total_seconds().to_numpy()/86400/365.25
    raw=np.exp2(-age/half)
    assert np.isfinite(raw).all() and raw.min()>0
    return raw

def prepare_registered(registration):
    parent_complete=json.loads((trainer.OUT/'complete.json').read_text(encoding='utf-8'))
    secondary_complete=json.loads((SECONDARY/'complete.json').read_text(encoding='utf-8'))
    assert parent_complete['status']=='complete' and parent_complete['signature']==registration['primary_protocol_signature']
    assert secondary_complete['status']=='complete'
    secondary_protocol=json.loads((SECONDARY/'protocol.json').read_text(encoding='utf-8'))
    assert secondary_protocol['primary_protocol_signature']==registration['primary_protocol_signature']
    assert secondary_complete['protocol_signature']==secondary_protocol['signature']
    data,x,contexts=trainer.prepare();setting=next(s for s in contexts if s['context']==CONTEXT)
    mask=trainer.valid(data,setting)
    frame=data.loc[mask].copy().reset_index(drop=True)
    values=x.loc[mask,setting['features']].to_numpy(dtype=np.float32)
    target=frame.CPM.to_numpy(dtype=np.float32)
    assert len(frame)==115891 and values.shape==(115891,110) and np.isfinite(values).all()
    selection_path=trainer.OUT/'outer/2024'/CONTEXT/'selection.json'
    selection=json.loads(selection_path.read_text(encoding='utf-8'));choice=selection['choices']['selected']
    assert choice['policy'] in ['uniform','half1','half2'] and choice['rounds']>0
    parameters=trainer.params(choice,FIT_SEED)
    raw=raw_time_weights(frame,choice['policy']);weights=raw/raw.mean()
    strata,catalog=legacy.blocks(frame)
    body={'version':'beijing-new-weighted-full-reference-threshold-v2',
        'registered_protocol_signature':registration['signature'],
        'source_sha256':sha(trainer.base.SOURCE),'parent_model_protocol_sha256':sha(trainer.OUT/'protocol.json'),
        'parent_model_signature':registration['primary_protocol_signature'],
        'primary_completion_sha256':sha(trainer.OUT/'complete.json'),
        'secondary_completion_sha256':sha(SECONDARY/'complete.json'),
        'selection_sha256':sha(selection_path),'selection_path':str(selection_path),
        'choice':choice,'parameters':parameters,'rounds':choice['rounds'],'time_policy':choice['policy'],
        'fit_seed':FIT_SEED,'draw_seed_base':DRAW_SEED_BASE,'age_cutoff':str(CUTOFF.date()),
        'features':setting['features'],'threshold_features':['Day_RH','CO3'],
        'reference_rows':len(frame),'reference_source_rows_sha256':array_sha(frame.source_row.to_numpy(dtype=np.int64)),
        'feature_values_sha256':array_sha(values),'raw_time_weights_sha256':array_sha(raw),
        'baseline_weights_sha256':array_sha(weights),'repeats':100,'block_days':14,'strata':catalog,
        'model_fit_backend':'CUDA hist with sample weights; fixed original-concentration reg:squarederror',
        'binning':[20,15,25],'minimum_bin_records':30,'minimum_bin_dates':10,
        'root_matching':'Unique same-direction root in fixed original20-bin anchor window; all missing/multiple/reversed roots remain in denominator100.',
        'interval':'Matched-root2.5/97.5 percentiles; reportable>=80/100; full-reference fitted-model attribution uncertainty.',
        'dependencies_sha256':registration['dependencies_sha256'],
        'runtime':{'xgboost':xgb.__version__,'numpy':np.__version__,'pandas':pd.__version__}}
    assert body['source_sha256']==registration['source_sha256']
    body['signature']=digest(body);path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==body,'Resolved weighted bootstrap protocol changed'
    else:save(path,body)
    reference=frame[['source_row','Date','Site','custom_year','get_season','CPM','CO3','Day_RH']]
    if (OUT/'fixed_reference_rows.parquet').exists():pd.testing.assert_frame_equal(reference,pd.read_parquet(OUT/'fixed_reference_rows.parquet'),check_exact=True)
    else:reference.to_parquet(OUT/'fixed_reference_rows.parquet',index=False)
    for name,array in [('fixed_raw_time_weights.npy',raw),('baseline_training_weights.npy',weights)]:
        if (OUT/name).exists():np.testing.assert_array_equal(array,np.load(OUT/name))
        else:np.save(OUT/name,array)
    return frame,values,target,setting,choice,parameters,raw,strata,body

def explain(booster,values,columns,n_check):
    frame=pd.DataFrame(values,columns=columns,copy=False)
    ids=np.linspace(0,len(values)-1,n_check,dtype=int)
    with trainer.gpu_lock():
        check=validate_device_against_cpu(booster,frame.iloc[ids],'Day_RH','CO3',
            device='cuda:0',batch_rows=1024,n_jobs=2,tolerance=.001)
        assert check['passed'],check
        result=exact_pair_shap(booster,frame,'Day_RH','CO3',backend='native',
            device='cuda:0',batch_rows=1024,n_jobs=2)
    qa=result['metadata']
    assert qa['n_rows']==115891 and qa['n_features']==110
    assert qa['max_native_additivity_error']<.005 and qa['max_pair_symmetry_error']<.003
    arrays={'main':np.column_stack([result['main_i'],result['main_j']]).astype(np.float32),
        'ordinary':np.column_stack([result['ordinary_i'],result['ordinary_j']]).astype(np.float32),
        'pair_2phi':result['pair_2phi'].astype(np.float32)}
    assert all(np.isfinite(v).all() for v in arrays.values())
    return arrays,qa,check

def fit(values,target,weights,columns,parameters,rounds):
    with trainer.gpu_lock():
        matrix=xgb.DMatrix(values,label=target,weight=weights,feature_names=columns,nthread=4)
        booster=xgb.train(parameters,matrix,num_boost_round=rounds)
    del matrix
    assert booster.num_boosted_rounds()==rounds
    return booster

def baseline(frame,values,target,setting,choice,parameters,raw,protocol):
    dest=OUT/'baseline';dest.mkdir(exist_ok=True);seal=dest/'complete.json'
    if seal.exists():
        record=json.loads(seal.read_text(encoding='utf-8'));assert record['signature']==protocol['signature']
        for name,expected in record['sha256'].items():assert sha(dest/name)==expected
        return
    weights=raw/raw.mean();np.save(dest/'training_weights.npy',weights)
    started=time.perf_counter();booster=fit(values,target,weights,setting['features'],parameters,choice['rounds'])
    fit_seconds=time.perf_counter()-started;booster.save_model(dest/'full_model.ubj')
    arrays,qa,check=explain(booster,values,setting['features'],96)
    assert qa['n_trees']==choice['rounds']
    legacy.atomic_npz(dest/'effects.npz',**arrays);save(dest/'real_model_cpu_gpu_validation.json',check)
    save(seal,{'signature':protocol['signature'],'backend':'CUDA weighted fitting and exact native CUDA explanation',
        'fit_seconds':fit_seconds,'explain_seconds':qa['seconds'],'reference_rows':115891,
        'rounds':choice['rounds'],'policy':choice['policy'],'fit_seed':FIT_SEED,
        'weight_values_sha256':array_sha(weights),'weight_mean':float(weights.mean()),'QA':qa,
        'sha256':{name:sha(dest/name) for name in ['full_model.ubj','training_weights.npy','effects.npz','real_model_cpu_gpu_validation.json']}})
    del booster,arrays;gc.collect();print('NEW_WEIGHTED_BASELINE',choice['policy'],choice['rounds'],flush=True)

def replicate(rep,frame,values,target,setting,choice,parameters,raw,strata,protocol):
    dest=OUT/'replicates'/f'{rep:03d}';dest.mkdir(parents=True,exist_ok=True)
    fitted=dest/'fitted.json';complete=dest/'complete.json'
    if complete.exists():
        record=json.loads(complete.read_text(encoding='utf-8'));assert record['signature']==protocol['signature']
        for name,expected in record['sha256'].items():assert sha(dest/name)==expected
        assert sha(dest/'effects.npz')==record['effects_sha256'];return
    if fitted.exists():
        record=json.loads(fitted.read_text(encoding='utf-8'));assert record['signature']==protocol['signature']
        for name,expected in record['sha256'].items():assert sha(dest/name)==expected
        booster=xgb.Booster();booster.load_model(dest/'model.ubj');booster.set_param(parameters)
    else:
        indices,draws=legacy.draw_indices(strata,rep)
        weights=raw[indices]/raw[indices].mean()
        assert weights.min()>0 and abs(weights.mean()-1)<1e-12
        np.save(dest/'sample_reference_indices.npy',indices.astype(np.int64))
        np.save(dest/'training_weights.npy',weights)
        started=time.perf_counter()
        booster=fit(values[indices],target[indices],weights,setting['features'],parameters,choice['rounds'])
        fit_seconds=time.perf_counter()-started;booster.save_model(dest/'model.ubj')
        record={'signature':protocol['signature'],'replicate':rep,'draw_seed':DRAW_SEED_BASE+rep,'fit_seed':FIT_SEED,
            'backend':'CUDA hist weighted real refit','parameters':parameters,'rounds':choice['rounds'],'policy':choice['policy'],
            'sample_rows':len(indices),'unique_rows':len(np.unique(indices)),
            'sample_reference_indices_sha256':array_sha(indices.astype(np.int64)),
            'sample_source_rows_sha256':array_sha(frame.source_row.to_numpy(dtype=np.int64)[indices]),
            'weight_values_sha256':array_sha(weights),'weight_mean':float(weights.mean()),
            'weight_min':float(weights.min()),'weight_max':float(weights.max()),
            'effective_weight_n':float(weights.sum()**2/np.sum(weights**2)),
            'draws_by_stratum':draws,'fit_seconds':fit_seconds,'model_sha256':sha(dest/'model.ubj'),
            'sha256':{name:sha(dest/name) for name in ['model.ubj','sample_reference_indices.npy','training_weights.npy']}}
        save(fitted,record)
        del indices,weights
    arrays,qa,check=explain(booster,values,setting['features'],8)
    assert qa['n_trees']==choice['rounds'] and booster.num_boosted_rounds()==choice['rounds']
    legacy.atomic_npz(dest/'effects.npz',**arrays);save(dest/'real_model_cpu_gpu_validation.json',check)
    save(complete,{**record,'explanation':qa,'effects_sha256':sha(dest/'effects.npz'),
        'cpu_gpu_validation_sha256':sha(dest/'real_model_cpu_gpu_validation.json')})
    del booster,arrays;gc.collect()
    print('NEW_WEIGHTED_REPLICATE',rep,'rounds',choice['rounds'],'seconds',round(qa['seconds'],2),flush=True)

def finish(frame,signature):
    # A new globals dictionary redirects only this invocation. The old module
    # and every old output path remain unchanged, including in this process.
    previous=legacy.OUT
    copied_globals=dict(legacy.finish.__globals__);copied_globals['OUT']=OUT
    isolated=types.FunctionType(legacy.finish.__code__,copied_globals,'new_weighted_finish')
    isolated(frame,signature)
    assert legacy.OUT==previous

def main(run=False,stage='all'):
    registration=register()
    if not run:
        print('NEW_WEIGHTED_BOOTSTRAP_REGISTERED; no fitting, GPU or new OOF inspection',flush=True);return
    items=prepare_registered(registration)
    frame,values,target,setting,choice,parameters,raw,strata,protocol=items
    if stage in ['all','baseline']:baseline(frame,values,target,setting,choice,parameters,raw,protocol)
    if stage=='baseline':return
    if stage in ['all','replicates']:
        for rep in range(1,101):
            replicate(rep,frame,values,target,setting,choice,parameters,raw,strata,protocol)
            save(OUT/'progress.json',{'stage':'CUDA_weighted_refit_and_full_reference_exact_explanation','completed':rep,'total':100})
    if stage=='replicates':return
    if stage in ['all','finish']:finish(frame,protocol['signature'])
    if stage in ['all','audit']:
        import beijing_optimization_bootstrap_audit_v2 as audit
        audit.run()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--stage',choices=['all','baseline','replicates','finish','audit'],default='all')
    args=parser.parse_args();main(args.run,args.stage)
