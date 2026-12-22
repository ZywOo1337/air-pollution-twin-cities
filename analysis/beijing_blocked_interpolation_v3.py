"""Frozen buffered-month historical reconstruction; separate from forward tests.

Default invocation freezes and audits the design only. --run is explicit and
must be scheduled by the parent after independent protocol review.
"""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'1')
from pathlib import Path
import sys,json,hashlib,argparse,time,gc
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_training_v2 as source
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
from beijing_explanations import gpu_lock

BASE=source.base
OUT=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation'
TASK='buffered_month_interpolation'
START=pd.Timestamp('2015-03-01');STOP=pd.Timestamp('2025-03-01')
SEED=20261116;PURGE=14
OUTER=list(range(5));INNER=list(range(3));BUDGETS=[1000,2000,4000]
CONTROLS={'站点','长期时间趋势','年内季节周期','春节相位','周内周期'}
PHYSICS5=['phys_ws10_scalar_mean','phys_wind_vector_scalar_ratio','phys_blh_night_mean',
          'phys_blh_p25','phys_ventilation_hourly_mean']

def save(p,v):BASE.save_json(p,v)
def csv(f,p):source.csv(f,p)
def array_hash(v):return hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
def key_hash(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame[BASE.KEYS],index=False).to_numpy().tobytes()).hexdigest()

def make_calendar():
    dates=pd.date_range(START,STOP-pd.Timedelta(days=1),freq='D')
    cal=pd.DataFrame({'Date':dates})
    cal['month_index']=(cal.Date.dt.year-2015)*12+cal.Date.dt.month-3
    cal['research_year_index']=cal.Date.dt.year-cal.Date.dt.month.lt(3).astype(int)-2015
    cal['outer_fold']=cal.month_index%5
    cal['inner_fold']=(cal.month_index+cal.research_year_index)%3
    assert len(cal)==3653 and cal.month_index.nunique()==120
    return cal

def dilate(mask,width=PURGE):
    return np.convolve(np.asarray(mask,dtype=np.int16),np.ones(2*width+1,dtype=np.int16),mode='same')>0

def nearest_distance(mask):
    """Independent nearest-index implementation, used by preflight checks."""
    hit=np.flatnonzero(mask);assert len(hit)>0
    index=np.arange(len(mask));where=np.searchsorted(hit,index)
    left=np.where(where>0,hit[np.maximum(where-1,0)],-1000000)
    right=np.where(where<len(hit),hit[np.minimum(where,len(hit)-1)],1000000)
    return np.minimum(index-left,right-index)

def calendar_masks(cal,fold_id,inner_id=None):
    test=cal.outer_fold.to_numpy()==int(fold_id)
    allowed=~dilate(test)
    if inner_id is None:return {'train':allowed,'test':test,'purged':~(allowed|test)}
    validation=allowed & cal.inner_fold.eq(int(inner_id)).to_numpy()
    train=allowed & ~dilate(validation)
    return {'train':train,'validation':validation,'outer_allowed':allowed,
            'excluded_outer':~allowed,'purged_inner':allowed&~(train|validation)}

def prepare():
    data,x,old=source.prepare()
    main=[deepcopy(s) for s in old if s['information_set']=='shared39' and s['scope']=='global']
    assert len(main)==3
    chemistry=[deepcopy(s) for s in old if s['information_set']=='chemical_sensitivity']
    assert len(chemistry)==2
    full=deepcopy(next(s for s in old if s['context']=='CPM__weather__physics47'))
    short=deepcopy(full);remove=[f for f in full['features'] if f.startswith('phys_') and f not in PHYSICS5]
    short['features']=[f for f in short['features'] if f not in remove]
    short['groups']={g:[f for f in fs if f not in remove] for g,fs in short['groups'].items()}
    short['groups']={g:fs for g,fs in short['groups'].items() if fs}
    short['information_set']='physics44';short['context']='CPM__weather__physics44'
    assert len(short['features'])==114 and len(full['features'])==117
    baselines=[]
    for target in ['CPM','CO3']:
        s=deepcopy(next(s for s in main if s['target']==target and s['spec']=='weather'))
        s['groups']={g:fs for g,fs in s['groups'].items() if g in CONTROLS}
        s['features']=[f for f in s['features'] if any(f in fs for fs in s['groups'].values())]
        s.update(context=target+'__calendar_site_only',spec='calendar_site_only',information_set='calendar_site_only')
        assert len(s['features'])==81 and set(s['groups'])==CONTROLS
        baselines.append(s)
    contexts=main+chemistry+[short,full]+baselines
    assert len(contexts)==9 and len({s['context'] for s in contexts})==9
    for s in contexts:
        s['scope']='historical_month_block';s['season']=None;s['task']=TASK
        s['ridge_baseline']=s['context'] in {q['context'] for q in main}
        assert sorted(s['features'])==sorted(f for fs in s['groups'].values() for f in fs)
        assert s['target'] not in s['features']
    cal=make_calendar()
    indices=(data.Date-START).dt.days.to_numpy(dtype=np.int64)
    assert indices.min()==0 and indices.max()==3652
    assert np.array_equal(cal.Date.to_numpy()[indices],data.Date.to_numpy())
    return data,x,contexts,cal,indices

def eligible(data,s):
    mask=data[s['target']].notna().to_numpy(copy=True)
    if s['spec'] in ['conditional_O3','chemical_controls','chemical_plus_O3']:
        mask &= data.CO3.notna().to_numpy()
    return mask

def row_masks(data,s,cal,indices,fold_id,inner_id=None):
    masks=calendar_masks(cal,fold_id,inner_id)
    ok=eligible(data,s)
    return {role:ok & value[indices] for role,value in masks.items()}

def candidates():
    return [{'id':f'D{d}_C30','depth':d,'child':30,'policy':'uniform','order':i}
            for i,d in enumerate([2,4,6])]

def parameters(c):
    p=BASE.params(c,4);p.update(device='cuda:0',seed=SEED)
    return p

def protocol(data,x,contexts,calendar_files):
    p={'version':'beijing-buffered-month-interpolation-v3-20261117','task':TASK,
       'producer_script_sha256':BASE.sha(__file__),'source_path':str(BASE.SOURCE),
       'source_sha256':BASE.sha(BASE.SOURCE),'source_rows':len(data),
       'physics_features_path':str(source.PHYS),'physics_features_sha256':BASE.sha(source.PHYS),
       'design_matrix':{'shape':list(x.shape),'ordered_columns':list(x.columns),'dtype':'float32',
           'values_sha256':array_hash(np.ascontiguousarray(x.to_numpy(dtype=np.float32)))},
       'dependencies_sha256':{str(path):BASE.sha(path) for path in [Path(source.__file__),Path(BASE.__file__),
           ROOT/'analysis/beijing_preprocessing_protocol.json',source.PHYS_META,
           ROOT/'analysis/preprocess_beijing_study.py']},
       'seed':SEED,'contexts':contexts,'candidate_catalog':candidates(),
       'parameters_by_candidate':{c['id']:parameters(c) for c in candidates()},
       'outer_folds':OUTER,'inner_folds':INNER,'buffer_days':PURGE,
       'calendar_start':'2015-03-01','calendar_stop_exclusive':'2025-03-01',
       'outer_assignment':'month_index=((year-2015)*12+month-3), outer_fold=month_index%5',
       'inner_assignment':'research_year_index=year-(month<3)-2015; inner_fold=(month_index+research_year_index)%3; validation limited to outer-allowed calendar days',
       'purge_definition':'remove every training calendar day with absolute day distance<=14 from any test/validation calendar day; full3653-day calendar, missing observation dates do not collapse time',
       'train_sides':'both earlier and later historical days allowed; historical reconstruction/interpolation, not future-year forecasting',
       'selection':'same boosting round across3 inner folds, equal mean unweighted original-unit RMSE; candidate order then earliest round break ties; no outer error in choice',
       'budgets':BUDGETS,'budget_extension':'if inner winner round>=budget-50, refit all3 candidates/all3 inner folds at next budget, max4000',
       'full_fit_selection':'start1000; for every candidate average all15 outer-inner curves at exactly the same rounds; if aggregate winner round>=budget-50 extend all15 folds/all3 candidates to next budget; every scored round has15 contributors; never read outer losses',
       'ridge_baselines':'original3 shared39 contexts only; alphas1/10/100; scaler fitted within each training split; same outer/inner calendars; alpha selected by equal3-fold original-unit RMSE',
       'target_objective':'reg:squarederror; untransformed original concentration units',
       'weights':'uniform1 for every allowed labelled station-day; no station averaging; gas covariate NaN handled by native tree missing branches',
       'calendar_files_sha256':calendar_files,'runtime':{'python':sys.version.split()[0],'xgboost':xgb.__version__,
           'numpy':np.__version__,'pandas':pd.__version__,'sklearn':BASE.sklearn.__version__},
       'metrics_reporting':['complete eligible source cohort OOF','2018-2024 research-year common date cohort'],
       'forward_results_unchanged':True}
    p['signature']=hashlib.sha256(json.dumps(p,ensure_ascii=False,sort_keys=True,default=BASE.native).encode()).hexdigest()
    return p

def freeze(data,x,contexts,cal,indices,refreeze=False):
    OUT.mkdir(parents=True,exist_ok=True);calendar_dir=OUT/'calendar';calendar_dir.mkdir(exist_ok=True)
    assignment=calendar_dir/'assignments.parquet';cal.to_parquet(assignment,index=False)
    csv(cal,calendar_dir/'assignments.csv')
    # Independently reconstruct calendar IDs from NumPy month offsets.
    month_np=(cal.Date.to_numpy(dtype='datetime64[M]')-np.datetime64('2015-03','M')).astype(int)
    assert np.array_equal(month_np,cal.month_index)
    assert np.array_equal(month_np//12,cal.research_year_index)
    counts=[];role_files={};calendar_rows=[];minimum_distance=[]
    for outer in OUTER:
        masks=calendar_masks(cal,outer);distance=nearest_distance(masks['test'])
        assert np.array_equal(masks['train'],distance>PURGE)
        assert distance[masks['train']].min()>=15
        minimum_distance.append(int(distance[masks['train']].min()))
        role=np.where(masks['test'],'outer_test',np.where(masks['train'],'outer_train','outer_purged'))
        f=cal.copy();f['fold_id']=outer;f['inner_id']=-1;f['role']=role;calendar_rows.append(f)
        for inner in INNER:
            im=calendar_masks(cal,outer,inner);dist=nearest_distance(im['validation'])
            assert np.array_equal(im['train'],masks['train']&(dist>PURGE))
            assert dist[im['train']].min()>=15
            minimum_distance.append(int(dist[im['train']].min()))
            role=np.where(im['excluded_outer'],'excluded_outer',np.where(im['validation'],'inner_validation',
                np.where(im['train'],'inner_train','inner_purged')))
            f=cal.copy();f['fold_id']=outer;f['inner_id']=inner;f['role']=role;calendar_rows.append(f)
        for s in contexts:
            ok=eligible(data,s)
            expected=118344 if s['target']=='CPM' else 117657
            if s['spec'] in ['conditional_O3','chemical_controls','chemical_plus_O3']:expected=115891
            assert int(ok.sum())==expected
            roles=np.where(~ok,'not_eligible',np.where(masks['test'][indices],'outer_test',
                np.where(masks['train'][indices],'outer_train','outer_purged')))
            frame=data[BASE.KEYS].copy();frame['eligible']=ok;frame['role']=roles
            folder=OUT/'splits'/str(outer)/s['context'];folder.mkdir(parents=True,exist_ok=True)
            path=folder/'outer_roles.parquet';frame.to_parquet(path,index=False);role_files[str(path.relative_to(OUT))]=BASE.sha(path)
            rm=row_masks(data,s,cal,indices,outer)
            assert rm['train'].sum()>1000 and rm['test'].sum()>1000
            counts.append({'context':s['context'],'target':s['target'],'fold_id':outer,'inner_id':-1,
                'n_eligible':int(ok.sum()),'n_train':int(rm['train'].sum()),'n_validation_or_test':int(rm['test'].sum()),
                'train_source_rows_sha256':array_hash(data.loc[rm['train'],'source_row'].to_numpy(dtype=np.int64)),
                'validation_source_rows_sha256':array_hash(data.loc[rm['test'],'source_row'].to_numpy(dtype=np.int64)),
                'minimum_calendar_distance_days':int(distance[masks['train']].min())})
            for inner in INNER:
                im=calendar_masks(cal,outer,inner);rm=row_masks(data,s,cal,indices,outer,inner)
                roles=np.where(~ok,'not_eligible',np.where(im['excluded_outer'][indices],'excluded_outer',
                    np.where(im['validation'][indices],'inner_validation',np.where(im['train'][indices],'inner_train','inner_purged'))))
                frame=data[BASE.KEYS].copy();frame['eligible']=ok;frame['role']=roles
                path=folder/f'inner_{inner}_roles.parquet';frame.to_parquet(path,index=False)
                role_files[str(path.relative_to(OUT))]=BASE.sha(path)
                assert rm['train'].sum()>1000 and rm['validation'].sum()>1000
                counts.append({'context':s['context'],'target':s['target'],'fold_id':outer,'inner_id':inner,
                    'n_eligible':int(ok.sum()),'n_train':int(rm['train'].sum()),'n_validation_or_test':int(rm['validation'].sum()),
                    'train_source_rows_sha256':array_hash(data.loc[rm['train'],'source_row'].to_numpy(dtype=np.int64)),
                    'validation_source_rows_sha256':array_hash(data.loc[rm['validation'],'source_row'].to_numpy(dtype=np.int64)),
                    'minimum_calendar_distance_days':int(nearest_distance(im['validation'])[im['train']].min())})
    roles=pd.concat(calendar_rows,ignore_index=True);roles.to_parquet(calendar_dir/'all_calendar_roles.parquet',index=False)
    csv(roles,calendar_dir/'all_calendar_roles.csv')
    countframe=pd.DataFrame(counts);csv(countframe,OUT/'preflight_counts_and_key_hashes.csv')
    all_usage=[]
    for s in contexts:
        f=data[BASE.KEYS+['custom_year','get_season']].copy();f['context']=s['context'];f['target']=s['target']
        f['eligible']=eligible(data,s);f['outer_fold']=cal.outer_fold.to_numpy()[indices]
        f['task']=TASK;all_usage.append(f)
    pd.concat(all_usage,ignore_index=True).to_parquet(OUT/'all_source_usage.parquet',index=False)
    files={'calendar/assignments.parquet':BASE.sha(assignment),
           'calendar/all_calendar_roles.parquet':BASE.sha(calendar_dir/'all_calendar_roles.parquet'),
           'preflight_counts_and_key_hashes.csv':BASE.sha(OUT/'preflight_counts_and_key_hashes.csv'),
           'all_source_usage.parquet':BASE.sha(OUT/'all_source_usage.parquet')}
    p=protocol(data,x,contexts,files);pp=OUT/'protocol.json'
    if pp.exists():
        old=json.loads(pp.read_text(encoding='utf-8'))
        if old['signature']!=p['signature']:
            assert (refreeze and not list((OUT/'inner').rglob('complete.json'))
                and not list((OUT/'outer').rglob('complete.json'))), 'Refreezing requires explicit --refreeze before any fit.'
            save(OUT/('protocol_before_review_'+old['signature'][:12]+'.json'),old)
            save(pp,p)
    else:save(pp,p)
    save(OUT/'split_file_hashes.json',role_files)
    audit={'status':'passed','task':TASK,'signature':p['signature'],'training_executed_by_freeze':False,
        'n_contexts':len(contexts),'n_calendar_days':len(cal),'n_months':cal.month_index.nunique(),
        'n_source_rows':len(data),'n_split_files':len(role_files),'all_train_splits_nonempty':True,
        'minimum_train_to_test_or_validation_calendar_distance':min(minimum_distance),
        'independent_checks':'production convolution dilation vs nearest-index search distances; pandas month/year IDs vs NumPy month offsets',
        'split_counts_rows':len(countframe),'split_file_hash_manifest_sha256':BASE.sha(OUT/'split_file_hashes.json')}
    save(OUT/'preflight_independent_calendar_audit.json',audit)
    print('BLOCKED_PROTOCOL_FROZEN',p['signature'],len(contexts),'contexts; no training',flush=True)
    return p

def inner_path(s,outer,inner,c,budget):
    return OUT/'inner'/str(outer)/s['context']/str(inner)/(c['id']+f'_b{budget}')

def fit_inner(data,x,s,cal,indices,outer,inner,c,budget,signature):
    folder=inner_path(s,outer,inner,c,budget);folder.mkdir(parents=True,exist_ok=True)
    seal=folder/'complete.json';path=folder/'curve.npz'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'))
        assert old['signature']==signature and BASE.sha(path)==old['curve_sha256'];return old
    masks=row_masks(data,s,cal,indices,outer,inner);tr,va=masks['train'],masks['validation']
    y=data.loc[va,s['target']].to_numpy(dtype=np.float64);history={};started=time.perf_counter()
    def evaluate(pred,dm):return 'original_unit_RMSE',float(np.sqrt(np.mean((np.asarray(pred,dtype=float)-y)**2)))
    with gpu_lock():
        train=xgb.DMatrix(x.loc[tr,s['features']],label=data.loc[tr,s['target']],weight=np.ones(int(tr.sum())),nthread=4)
        validation=xgb.DMatrix(x.loc[va,s['features']],label=y,nthread=4)
        model=xgb.train(parameters(c),train,num_boost_round=budget,evals=[(validation,'validation')],
            custom_metric=evaluate,evals_result=history,verbose_eval=False)
    curve=np.asarray(history['validation']['original_unit_RMSE'],dtype=float)
    assert len(curve)==budget and np.isfinite(curve).all();np.savez_compressed(path,RMSE=curve)
    info={'signature':signature,'task':TASK,'context':s['context'],'fold_id':outer,'inner_id':inner,
        'candidate':c,'budget':budget,'n_train':int(tr.sum()),'n_validation':int(va.sum()),
        'train_rows_sha256':array_hash(data.loc[tr,'source_row'].to_numpy(dtype=np.int64)),
        'validation_rows_sha256':array_hash(data.loc[va,'source_row'].to_numpy(dtype=np.int64)),
        'curve_sha256':BASE.sha(path),'parameters':parameters(c),'seconds':time.perf_counter()-started}
    save(seal,info);del model,train,validation;gc.collect()
    print('BLOCK_INNER',s['context'],outer,inner,c['id'],budget,flush=True);return info

def select(data,x,s,cal,indices,folds,signature,full=False):
    budget=1000
    while True:
        rows=[];curves=[];sources=[]
        for c in candidates():
            per=[]
            for outer,inner in folds:
                fit_inner(data,x,s,cal,indices,outer,inner,c,budget,signature)
                folder=inner_path(s,outer,inner,c,budget)
                per.append(np.load(folder/'curve.npz')['RMSE'])
                sources.append({'candidate':c['id'],'fold_id':outer,'inner_id':inner,
                    'path':str(folder/'curve.npz'),'sha256':BASE.sha(folder/'curve.npz'),
                    'seal_sha256':BASE.sha(folder/'complete.json')})
            mean=np.mean(np.stack(per),axis=0);index=int(np.argmin(mean));curves.append(mean)
            rows.append({**c,'rounds':index+1,'score':float(mean[index]),'budget':budget,
                'contributors_per_round':len(folds),'per_fold_RMSE_at_selected_round':[float(v[index]) for v in per]})
        rows=sorted(rows,key=lambda q:(q['score'],q['order'],q['rounds']));winner=rows[0]
        if winner['rounds']<budget-50 or budget==4000:break
        budget*=2
    meta={'task':TASK,'signature':signature,'context':s['context'],'budget':budget,'choice':winner,
        'candidate_summaries':rows,'inner_folds':folds,'curves_sources':sources,
        'uses_outer_errors':False,'scored_round_contributors':len(folds)}
    if full:
        folder=OUT/'full_selection'/s['context'];folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'candidate_mean_curves.npz',RMSE=np.stack(curves),
            candidate_ids=[c['id'] for c in candidates()],contributors=np.full(budget,len(folds),dtype=np.int16))
        curve_rows=[]
        for c,curve in zip(candidates(),curves):
            curve_rows.extend({'candidate_id':c['id'],'round':i+1,'mean_RMSE':v,'n_contributors':len(folds)} for i,v in enumerate(curve))
        csv(pd.DataFrame(curve_rows),folder/'candidate_mean_curves.csv')
        save(folder/'selection_details.json',meta)
    return winner,meta

def fit_outer(data,x,s,cal,indices,outer,choice,meta,signature):
    folder=OUT/'outer'/str(outer)/s['context'];folder.mkdir(parents=True,exist_ok=True)
    seal=folder/'complete.json';selection=folder/'selection.json'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'));assert old['signature']==signature and old['choice']==choice
        for name,digest in old['files'].items():assert BASE.sha(folder/name)==digest
        assert json.loads(selection.read_text(encoding='utf-8'))==meta
        return old
    save(selection,meta)
    masks=row_masks(data,s,cal,indices,outer);tr,te=masks['train'],masks['test'];started=time.perf_counter()
    w=np.ones(int(tr.sum()),dtype=np.float64)
    with gpu_lock():
        train=xgb.DMatrix(x.loc[tr,s['features']],label=data.loc[tr,s['target']],weight=w,nthread=4)
        model=xgb.train(parameters(choice),train,num_boost_round=choice['rounds'])
        test=xgb.DMatrix(x.loc[te,s['features']],nthread=4);prediction=model.predict(test)
    model.save_model(folder/'model.ubj');np.save(folder/'train_weights.npy',w)
    output=data.loc[te,BASE.KEYS+['custom_year','get_season','network_epoch','CPM','CO3']].copy().reset_index(drop=True)
    output['prediction']=prediction;output['fold_id']=outer;output['outer_fold']=outer
    output['context']=s['context'];output['task']=TASK;output.to_parquet(folder/'predictions.parquet',index=False)
    info={'signature':signature,'task':TASK,'fold_id':outer,'context':s['context'],'setting':s,'choice':choice,
        'n_train':int(tr.sum()),'n_test':int(te.sum()),'parameters':parameters(choice),
        'train_min':str(data.loc[tr,'Date'].min()),'train_max':str(data.loc[tr,'Date'].max()),
        'test_min':str(output.Date.min()),'test_max':str(output.Date.max()),
        'calendar_split_path':str(OUT/'splits'/str(outer)/s['context']/'outer_roles.parquet'),
        'train_rows_sha256':array_hash(data.loc[tr,'source_row'].to_numpy(dtype=np.int64)),
        'test_rows_sha256':array_hash(output.source_row.to_numpy(dtype=np.int64)),
        'seconds':time.perf_counter()-started,
        'files':{p.name:BASE.sha(p) for p in [folder/'model.ubj',folder/'predictions.parquet',folder/'train_weights.npy',selection]}}
    save(seal,info);del model,train,test;gc.collect();print('BLOCK_OUTER',s['context'],outer,choice['id'],choice['rounds'],flush=True)
    return info

def ridge_outer(data,x,s,cal,indices,outer,signature):
    folder=OUT/'ridge'/str(outer)/s['context'];folder.mkdir(parents=True,exist_ok=True)
    seal=folder/'complete.json'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'));assert old['signature']==signature
        for name,digest in old['files'].items():assert BASE.sha(folder/name)==digest
        return old
    scores=[]
    for alpha in [1.,10.,100.]:
        losses=[]
        for inner in INNER:
            masks=row_masks(data,s,cal,indices,outer,inner);tr,va=masks['train'],masks['validation']
            fit=BASE.fit_linear(x.loc[tr],data.loc[tr,s['target']],s['features'],alpha)
            prediction=BASE.linear_predict(fit,x.loc[va]);losses.append(BASE.metrics(data.loc[va,s['target']],prediction)['RMSE'])
        scores.append({'alpha':alpha,'mean_RMSE':float(np.mean(losses)),'inner_RMSE':losses})
    scores.sort(key=lambda q:(q['mean_RMSE'],q['alpha']));choice=scores[0]
    masks=row_masks(data,s,cal,indices,outer);tr,te=masks['train'],masks['test']
    fit=BASE.fit_linear(x.loc[tr],data.loc[tr,s['target']],s['features'],choice['alpha'])
    prediction=BASE.linear_predict(fit,x.loc[te]);joblib.dump(fit,folder/'model.joblib')
    output=data.loc[te,BASE.KEYS+['custom_year','get_season','network_epoch','CPM','CO3']].copy().reset_index(drop=True)
    output['prediction']=prediction;output['fold_id']=outer;output['outer_fold']=outer
    output['context']=s['context'];output['task']=TASK;output['family']='Ridge'
    output.to_parquet(folder/'predictions.parquet',index=False)
    save(folder/'selection.json',{'signature':signature,'choice':choice,'candidates':scores,'uses_outer_errors':False,
        'scaler':'training-only StandardScaler in every inner and outer fit'})
    info={'signature':signature,'context':s['context'],'fold_id':outer,'task':TASK,'n_train':int(tr.sum()),'n_test':int(te.sum()),
        'choice':choice,'files':{p.name:BASE.sha(p) for p in [folder/'model.joblib',folder/'predictions.parquet',folder/'selection.json']}}
    save(seal,info);print('BLOCK_RIDGE',s['context'],outer,choice['alpha'],flush=True);return info

def full_selection(s,choice,meta,p):
    chosen={k:choice[k] for k in ['depth','child','rounds','policy']};chosen['seed']=SEED
    result={'task':TASK,'context':s['context'],'target':s['target'],'spec':s['spec'],
        'information_set':s['information_set'],'features':s['features'],'groups':s['groups'],
        'choice':chosen,'parameters':parameters(choice),'parent_protocol_path':str(OUT/'protocol.json'),
        'parent_protocol_sha256':BASE.sha(OUT/'protocol.json'),'source_sha256':p['source_sha256'],
        'reference_source_sha256':p['source_sha256'],'study_cutoff':'2025-03-01',
        'selection_origin':'equal average of all15 outer-inner RMSE curves at common boosting rounds; all15 contributors at every scored round; no outer errors used',
        'selection_details_path':str(OUT/'full_selection'/s['context']/'selection_details.json'),
        'selection_details_sha256':BASE.sha(OUT/'full_selection'/s['context']/'selection_details.json'),
        'parent_signature':p['signature'],'no_outer_error_selection':True}
    result['selection_signature']=hashlib.sha256(json.dumps(result,ensure_ascii=False,sort_keys=True,default=BASE.native).encode()).hexdigest()
    path=OUT/'full_selection'/s['context']/'full_fit_selection.json';save(path,result)
    if s['context']=='CPM__conditional_O3__shared39':save(OUT/'full_fit_selection.json',result)
    return result

def assemble(data,contexts,p):
    models=[];ridge_index=[];all_pred=[];metrics=[]
    for s in contexts:
        parts=[]
        for outer in OUTER:
            folder=OUT/'outer'/str(outer)/s['context'];assert (folder/'complete.json').exists()
            pred=pd.read_parquet(folder/'predictions.parquet');parts.append(pred)
            models.append({**{k:s[k] for k in ['context','target','spec','information_set','features','groups']},
                'task':TASK,'fold_id':outer,'model_path':str(folder/'model.ubj'),
                'prediction_path':str(folder/'predictions.parquet'),'selection_path':str(folder/'selection.json')})
        whole=pd.concat(parts,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert whole.source_row.is_unique and len(whole)==int(eligible(data,s).sum())
        assert np.array_equal(whole.source_row.to_numpy(),data.loc[eligible(data,s),'source_row'].to_numpy())
        whole['family']='XGBoost';whole['target']=s['target'];whole['spec']=s['spec'];all_pred.append(whole)
        per=[('all_eligible','all',whole),('forward2018_2024_common','all',whole.loc[whole.custom_year.between(2018,2024)]),
            *[('season',k,v) for k,v in whole.groupby('get_season')],*[('research_year',str(k),v) for k,v in whole.groupby('custom_year')]]
        for cohort,group,part in per:
            metrics.append({'task':TASK,'context':s['context'],'target':s['target'],'spec':s['spec'],'family':'XGBoost',
                'cohort':cohort,'group':group,**BASE.metrics(part[s['target']],part.prediction)})
        if s['ridge_baseline']:
            rp=[]
            for outer in OUTER:
                folder=OUT/'ridge'/str(outer)/s['context'];assert (folder/'complete.json').exists()
                rp.append(pd.read_parquet(folder/'predictions.parquet'))
                ridge_index.append({'context':s['context'],'target':s['target'],'fold_id':outer,'task':TASK,
                    'model_path':str(folder/'model.joblib'),'prediction_path':str(folder/'predictions.parquet'),
                    'selection_path':str(folder/'selection.json')})
            whole_r=pd.concat(rp,ignore_index=True).sort_values('source_row').reset_index(drop=True)
            whole_r['target']=s['target'];whole_r['spec']=s['spec'];all_pred.append(whole_r)
            assert np.array_equal(whole_r.source_row,whole.source_row)
            for cohort,part in [('all_eligible',whole_r),('forward2018_2024_common',whole_r.loc[whole_r.custom_year.between(2018,2024)])]:
                metrics.append({'task':TASK,'context':s['context'],'target':s['target'],'spec':s['spec'],'family':'Ridge',
                    'cohort':cohort,'group':'all',**BASE.metrics(part[s['target']],part.prediction)})
    save(OUT/'model_index.json',models);save(OUT/'ridge_model_index.json',ridge_index)
    pd.concat(all_pred,ignore_index=True).to_parquet(OUT/'OOF_all_models.parquet',index=False)
    csv(pd.DataFrame(metrics),OUT/'metrics_all_models.csv')
    save(OUT/'complete.json',{'status':'complete','task':TASK,'signature':p['signature'],'n_contexts':len(contexts),
        'outer_models':len(models),'ridge_outer_models':len(ridge_index),'source_rows':len(data),
        'all_eligible_source_rows_covered_once_per_context':True,'forward_forecasting_claim':False,
        'files':{name:BASE.sha(OUT/name) for name in ['model_index.json','ridge_model_index.json','OOF_all_models.parquet',
            'metrics_all_models.csv','full_fit_selection.json','all_source_usage.parquet']}})

def run(do_run=False,refreeze=False,context_filter=None):
    data,x,contexts,cal,indices=prepare()
    p=freeze(data,x,contexts,cal,indices,refreeze=refreeze)
    if not do_run:return
    selected=[s for s in contexts if context_filter is None or context_filter in s['context']]
    assert selected
    for s in selected:
        for outer in OUTER:
            choice,meta=select(data,x,s,cal,indices,[(outer,i) for i in INNER],p['signature'])
            fit_outer(data,x,s,cal,indices,outer,choice,meta,p['signature'])
            if s['ridge_baseline']:ridge_outer(data,x,s,cal,indices,outer,p['signature'])
            save(OUT/'progress.json',{'task':TASK,'context':s['context'],'completed_outer_fold':outer})
        choice,meta=select(data,x,s,cal,indices,[(o,i) for o in OUTER for i in INNER],p['signature'],full=True)
        full_selection(s,choice,meta,p)
    if len(selected)==len(contexts):assemble(data,contexts,p)
    print('BLOCKED_RECONSTRUCTION_COMPLETE',len(selected),'contexts',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--refreeze',action='store_true');parser.add_argument('--context-filter')
    args=parser.parse_args();run(args.run,args.refreeze,args.context_filter)
