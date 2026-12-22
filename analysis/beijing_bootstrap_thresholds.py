"""Fixed-parameter full-reference Beijing exact-SHAP threshold bootstrap.

All actual paired station-day rows are retained. Date blocks, not individual
station rows, are resampled within research year and season. The fitting
parameters and number of trees are frozen from the last outer fold's PRIOR
inner-year selection before the full-data interpretation model is fitted.
"""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'1')
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
sys.path.insert(0,str(ROOT/'.analysis_libs'))
sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
import numpy as np
import pandas as pd
import xgboost as xgb
import beijing_model_training as m
from beijing_exact_pair_shap import exact_pair_shap, validate_device_against_cpu
from shap_zero_crossing import zero_crossing_diagnostics

OUT=ROOT/'outputs/beijing_analysis_20261116/bootstrap'
REPEATS=100
SEED=20261117
BLOCK_DAYS=14
FEATURES=['Day_RH','CO3']
LOCK_FILE=ROOT/'tmp/beijing_gpu.lock'


@contextmanager
def gpu_lock():
    """One shared Windows byte lock; automatically released on process exit."""
    import msvcrt
    LOCK_FILE.parent.mkdir(parents=True,exist_ok=True)
    handle=LOCK_FILE.open('a+b')
    if handle.seek(0,2)==0:
        handle.write(b'0');handle.flush()
    try:
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                time.sleep(.5)
        yield
    finally:
        try:
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        except OSError:
            pass
        handle.close()


def save(path,obj):m.save_json(path,obj)
def sha(path):return m.sha(path)


def atomic_npz(path,**arrays):
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:np.savez_compressed(f,**arrays)
    temp.replace(path)


def blocks(frame):
    months=frame.get_season.map(dict(zip(m.SEASONS,[3,6,9,12])))
    starts=pd.to_datetime({'year':frame.custom_year,'month':months,'day':1})
    day=(frame.Date-starts).dt.days
    assert day.notna().all() and day.ge(0).all()
    strata=[];catalog=[]
    for (year,season),part in frame.assign(block=day//14).groupby(['custom_year','get_season'],sort=True):
        members=[];description={'custom_year':int(year),'get_season':season,'blocks':[]}
        for block,sub in part.groupby('block',sort=True):
            members.append(sub.index.to_numpy(dtype=np.intp))
            description['blocks'].append({'block':int(block),'rows':len(sub),
                'dates':sub.Date.nunique(),'first_date':str(sub.Date.min().date()),'last_date':str(sub.Date.max().date())})
        strata.append(members);catalog.append(description)
    assert len(strata)==40
    return strata,catalog


def draw_indices(strata,rep):
    rng=np.random.default_rng(SEED+rep)
    draws=[rng.integers(len(s),size=len(s)).tolist() for s in strata]
    rows=np.concatenate([s[k] for s,pick in zip(strata,draws) for k in pick])
    return rows,draws


def prepare(threads):
    OUT.mkdir(parents=True,exist_ok=True)
    data,x,settings=m.prepare();setting=settings[2]
    mask=m.valid_mask(data,setting)
    frame=data.loc[mask].copy().reset_index(drop=True)
    values=x.loc[mask,setting['features']].to_numpy(dtype=np.float32)
    target=frame.CPM.to_numpy(dtype=np.float32)
    assert len(frame)==115891 and values.shape==(115891,110) and np.isfinite(values).all()
    origin=m.OUT/'outer/2024/CPM__conditional_O3/selection.json'
    selection=json.loads(origin.read_text(encoding='utf-8'))
    choice=selection['choices']['xgb_global']
    assert choice['family']=='direct'
    parameters=m.params(choice,threads)
    strata,catalog=blocks(frame)
    protocol={'version':'beijing-fixed-conditional-full-bootstrap-v1','source_sha256':sha(m.SOURCE),
        'parent_model_protocol_sha256':sha(m.OUT/'protocol.json'),'selection_sha256':sha(origin),
        'chosen_before_full_fit':'outer2024 pure XGB choice selected on researchyears2022/2023 only',
        'choice':choice,'parameters':parameters,'rounds':choice['rounds'],
        'features':setting['features'],'threshold_features':FEATURES,
        'reference_rows':len(frame),'reference_source_rows_sha256':hashlib.sha256(frame.source_row.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
        'repeats':100,'seed_base':SEED,'block_days':14,'strata':catalog,
        'resampling':'Observed fourteen-calendar-day blocks anchored at season start, same observed block count sampled with replacement independently within each researchyear-season; all station rows and repeated blocks retained.',
        'explained_reference':'All115891 fixed original paired rows in source-row order for every fitted replicate; no explanation subsampling.',
        'main_effect':'Diagonal element of exact native path-dependent XGBoost SHAP interaction matrix.',
        'ordinary_effect':'Row sum of exact interaction matrix; retained separately from main effect.',
        'uncertainty_scope':'In-sample full-fit attribution uncertainty under date-block resampling; not an air-quality regulatory limit or causal intervention threshold.',
        'binning':[20,15,25],'minimum_bin_records':30,'minimum_bin_dates':10,
        'root_matching':'Unique same-direction root inside each original20-bin root anchor window; no/multiple/reversed roots retained as unmatched.',
        'interval':'2.5/97.5 percentile of matched root distribution; reportable requires>=80/100 matches.',
        'GPU':'Exact explanation execution only, same CPU-trained tree weights; real-model CPU sample verification required.',
        'batch_rows':1024,'runtime':{'xgboost':xgb.__version__,'numpy':np.__version__,'pandas':pd.__version__}}
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True,ensure_ascii=False,default=m.native).encode()).hexdigest()
    protocol['signature']=signature
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))['signature']==signature
    else:save(path,protocol)
    frame[['source_row','Date','Site','custom_year','get_season','CPM','CO3','Day_RH']].to_parquet(OUT/'fixed_reference_rows.parquet',index=False)
    return frame,values,target,setting,choice,parameters,strata,signature


def fit_model(values,target,columns,params,rounds):
    matrix=xgb.DMatrix(values,label=target,feature_names=columns,nthread=params['nthread'])
    booster=xgb.train(params,matrix,num_boost_round=rounds)
    del matrix
    return booster


def explain(booster,values,columns):
    frame=pd.DataFrame(values,columns=columns,copy=False)
    with gpu_lock():
        answer=exact_pair_shap(booster,frame,'Day_RH','CO3',backend='native',device='cuda:0',batch_rows=1024,n_jobs=2)
    qa=answer['metadata']
    assert qa['max_native_additivity_error']<.005,qa
    assert qa['max_pair_symmetry_error']<.003,qa
    arrays={'main':np.column_stack([answer['main_i'],answer['main_j']]).astype(np.float32),
            'ordinary':np.column_stack([answer['ordinary_i'],answer['ordinary_j']]).astype(np.float32),
            'pair_2phi':answer['pair_2phi'].astype(np.float32)}
    assert all(np.isfinite(a).all() for a in arrays.values())
    return arrays,qa


def baseline(frame,values,target,setting,choice,params,signature):
    dest=OUT/'baseline';dest.mkdir(exist_ok=True)
    modelpath=dest/'full_model.ubj';done=dest/'complete.json'
    if done.exists():
        metadata=json.loads(done.read_text(encoding='utf-8'));assert metadata['signature']==signature
        for name,h in metadata['sha256'].items():assert sha(dest/name)==h
        return
    started=time.perf_counter()
    b=fit_model(values,target,setting['features'],params,choice['rounds'])
    fit_seconds=time.perf_counter()-started
    b.save_model(modelpath)
    idx=np.linspace(0,len(values)-1,96,dtype=int)
    with gpu_lock():
        qa=validate_device_against_cpu(b,pd.DataFrame(values[idx],columns=setting['features']),
            'Day_RH','CO3',device='cuda:0',batch_rows=1024,n_jobs=2,tolerance=.001)
    assert qa['passed'],qa
    save(dest/'real_model_cpu_gpu_validation.json',qa)
    print('BASELINE_FIT',round(fit_seconds,3),'cpu_gpu_check',qa['errors'],flush=True)
    arrays,explained=explain(b,values,setting['features'])
    atomic_npz(dest/'effects.npz',**arrays)
    result={'signature':signature,'fit_seconds':fit_seconds,'explain_seconds':explained['seconds'],
            'reference_rows':len(values),'rounds':choice['rounds'],'QA':explained,
            'sha256':{name:sha(dest/name) for name in ['full_model.ubj','effects.npz','real_model_cpu_gpu_validation.json']}}
    save(done,result)
    print('BASELINE_READY',json.dumps(result,ensure_ascii=True),flush=True)
    del b


def fit_replicate(rep,values,target,setting,choice,params,strata,signature):
    dest=OUT/'replicates'/f'{rep:03d}';dest.mkdir(parents=True,exist_ok=True)
    path=dest/'fitted.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'));assert old['signature']==signature
        assert sha(dest/'model.ubj')==old['model_sha256']
        return rep
    idx,draws=draw_indices(strata,rep)
    started=time.perf_counter()
    b=fit_model(values[idx],target[idx],setting['features'],params,choice['rounds'])
    b.save_model(dest/'model.ubj')
    save(path,{'signature':signature,'replicate':rep,'seed':SEED+rep,'sample_rows':len(idx),
        'unique_rows':len(np.unique(idx)),'sample_source_rows_sha256':hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest(),
        'draws_by_stratum':draws,'fit_seconds':time.perf_counter()-started,'model_sha256':sha(dest/'model.ubj')})
    print('FIT',rep,len(idx),round(time.perf_counter()-started,2),flush=True)
    del b,idx
    return rep


def explain_replicate(rep,values,setting,signature):
    dest=OUT/'replicates'/f'{rep:03d}';seal=dest/'complete.json'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'));assert old['signature']==signature
        assert sha(dest/'effects.npz')==old['effects_sha256']
        return
    fitted=json.loads((dest/'fitted.json').read_text(encoding='utf-8'));assert fitted['signature']==signature
    assert fitted['model_sha256']==sha(dest/'model.ubj')
    b=xgb.Booster();b.load_model(dest/'model.ubj');b.set_param({'nthread':2,'device':'cpu'})
    arrays,qa=explain(b,values,setting['features'])
    atomic_npz(dest/'effects.npz',**arrays)
    save(seal,{**fitted,'explanation':qa,'effects_sha256':sha(dest/'effects.npz')})
    print('EXPLAIN',rep,round(qa['seconds'],2),flush=True)
    del b,arrays
    gc.collect()


def finish(frame,signature):
    with np.load(OUT/'baseline/effects.npz') as a:
        base_main=a['main'];base_total=a['ordinary']
    main=np.empty((100,len(frame),2),dtype=np.float32)
    ordinary=np.empty_like(main);diagnostics=[]
    for rep in range(1,101):
        dest=OUT/'replicates'/f'{rep:03d}'
        saved=json.loads((dest/'complete.json').read_text(encoding='utf-8'));assert saved['signature']==signature
        assert sha(dest/'effects.npz')==saved['effects_sha256']
        with np.load(dest/'effects.npz') as a:main[rep-1]=a['main'];ordinary[rep-1]=a['ordinary']
        diagnostics.append(saved)
    atomic_npz(OUT/'bootstrap_exact_shap.npz',source_rows=frame.source_row.to_numpy(dtype=np.int64),
               baseline_main=base_main,baseline_ordinary=base_total,bootstrap_main=main,bootstrap_ordinary=ordinary,
               feature_names=np.asarray(FEATURES))
    threshold_rows=[];curve_rows=[];match_rows=[];draw_rows=[]
    for i,feature in enumerate(FEATURES):
        values=frame[feature].to_numpy(dtype=float)
        anchors=None
        for bins in [20,15,25]:
            curves,roots,matches,draws=zero_crossing_diagnostics(values,frame,values,base_main[:,i],main[:,:,i],
                n_bins=bins,min_records=30,min_dates=10,min_match_fraction=.8,reference_windows=anchors)
            if bins==20:anchors=roots.copy()
            for table in [curves,roots,matches,draws]:table.insert(0,'feature',feature);table.insert(1,'n_bins_requested',bins)
            curve_rows.append(curves);threshold_rows.append(roots);match_rows.append(matches);draw_rows.append(draws)
    for rows,name in [(threshold_rows,'thresholds.csv'),(curve_rows,'main_effect_curves.csv'),
                      (match_rows,'root_matching_all_draws.csv'),(draw_rows,'root_draw_diagnostics.csv')]:
        pd.concat(rows,ignore_index=True).to_csv(OUT/name,index=False,encoding='utf-8-sig')
    save(OUT/'bootstrap_complete.json',{'signature':signature,'status':'complete','repeats':100,
        'full_reference_rows':len(frame),'full_training_rows':len(frame),'per_draw':diagnostics,
        'threshold_sha256':sha(OUT/'thresholds.csv'),'effects_sha256':sha(OUT/'bootstrap_exact_shap.npz')})
    print('BOOTSTRAP_COMPLETE',len(frame),100,flush=True)


def run(stage='all',threads=4,workers=2,wait_for_refits=False):
    frame,values,target,setting,choice,params,strata,signature=prepare(threads)
    if stage in ['all','baseline']:baseline(frame,values,target,setting,choice,params,signature)
    if stage=='baseline':return
    if stage in ['all','fit']:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(fit_replicate,rep,values,target,setting,choice,params,strata,signature) for rep in range(1,101)]
            for i,future in enumerate(as_completed(futures),1):
                future.result();save(OUT/'progress.json',{'stage':'CPU_refits','completed':i,'total':100})
    if stage=='fit':return
    if stage in ['all','explain']:
        for rep in range(1,101):
            # The independently running CPU stage can feed this serialized GPU
            # queue. Only an atomically sealed fitted.json permits explanation.
            if wait_for_refits:
                deadline=time.monotonic()+7200
                while not (OUT/'replicates'/f'{rep:03d}'/'fitted.json').exists():
                    if time.monotonic()>deadline:raise TimeoutError(f'Refit {rep} not sealed within two hours.')
                    time.sleep(.5)
            explain_replicate(rep,values,setting,signature)
            save(OUT/'progress.json',{'stage':'exact_full_reference_explanation','completed':rep,'total':100})
    finish(frame,signature)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','baseline','fit','explain','finish'],default='all')
    parser.add_argument('--threads',type=int,default=4);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--wait-for-refits',action='store_true')
    args=parser.parse_args();run(args.stage,args.threads,args.workers,args.wait_for_refits)
