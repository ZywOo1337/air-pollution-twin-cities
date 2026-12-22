"""Finite PM refinement: leaf-wise XGBoost and fold-local trend + residual trees.

The source observations, earlier experiments and validation calendars are immutable.
Default invocation registers a plan; --run performs actual GPU fits.
"""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'1')
from pathlib import Path
import sys,json,hashlib,time,gc,argparse,ctypes
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_model_training as base
import beijing_blocked_interpolation_v3 as blocked
from beijing_explanations import gpu_lock
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

OUT=ROOT/'outputs/beijing_refinement_20261118'
SEED=20261116
KNOTS=['2017-03-01','2020-03-01','2023-03-01']
FAMILIES=['leafwise_XGB','trend_residual_XGB']

def save(path,value):base.save_json(path,value)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=base.native).encode()).hexdigest()
def ahash(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def norm(value):return json.loads(json.dumps(value,ensure_ascii=False,default=base.native))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d')

def available_gib():
    if os.name!='nt':return 100.
    class MemoryStatus(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
            ('total_phys',ctypes.c_ulonglong),('avail_phys',ctypes.c_ulonglong),
            ('total_page',ctypes.c_ulonglong),('avail_page',ctypes.c_ulonglong),
            ('total_virtual',ctypes.c_ulonglong),('avail_virtual',ctypes.c_ulonglong),
            ('avail_extended',ctypes.c_ulonglong)]
    m=MemoryStatus();m.length=ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail_phys/(1024**3)

def prepare():
    data,x,settings=base.prepare()
    setting=deepcopy(next(s for s in settings if s['target']=='CPM' and s['spec']=='weather'))
    weather=setting['features'];trend=setting['trend_features']
    assert len(weather)==109 and len(trend)==80
    x=x[weather].copy()
    hinges=[]
    for knot in KNOTS:
        field='trend_hinge_'+knot.replace('-','');hinges.append(field)
        x[field]=np.maximum((data.Date-pd.Timestamp(knot)).dt.total_seconds().to_numpy()/86400/365.25,0).astype(np.float32)
    setting['trend_hinge_features']=trend+hinges
    setting['residual_full_features']=[f for f in weather if f!='elapsed_years']
    assert len(setting['residual_full_features'])==108 and len(setting['trend_hinge_features'])==83
    assert not any(f.startswith('trend_hinge_') for f in setting['residual_full_features'])
    setting['groups']['长期时间趋势']+=hinges
    assert len(x.columns)==112 and np.isfinite(x.to_numpy()).all()
    calendar=blocked.make_calendar();indices=(data.Date-blocked.START).dt.days.to_numpy(dtype=np.int64)
    assert np.array_equal(calendar.Date.to_numpy()[indices],data.Date.to_numpy())
    return data,x,setting,calendar,indices

def catalog():
    candidates=[]
    for leaves in [32,64]:
        for child in [30,100]:
            candidates.append({'id':f'L_L{leaves}_C{child}','family':'leafwise_XGB','depth':8,
                'child':child,'leaves':leaves,'basis':None,'alpha':None})
    for basis,alpha,depth in [('linear',10,4),('linear',100,4),('hinge',10,4),
                              ('hinge',100,4),('hinge',10,6),('hinge',100,6)]:
        candidates.append({'id':f'H_{basis}_A{alpha}_D{depth}_C30','family':'trend_residual_XGB',
            'depth':depth,'child':30,'leaves':None,'basis':basis,'alpha':alpha})
    for order,c in enumerate(candidates):c['order']=order
    assert len(candidates)==10 and len({c['id'] for c in candidates})==10
    return candidates

def parameters(candidate):
    p=base.params(candidate,4);p.update(device='cuda:0',seed=SEED)
    if candidate['family']=='leafwise_XGB':p.update(grow_policy='lossguide',max_leaves=candidate['leaves'])
    else:p.update(grow_policy='depthwise')
    return p

def tree_features(setting,candidate):
    return setting['features'] if candidate['family']=='leafwise_XGB' else setting['residual_full_features']

def split(data,calendar,indices,task,outer,inner=None):
    valid=data.CPM.notna().to_numpy()
    if task=='forward':
        year=int(outer if inner is None else inner);start,stop=base.period(year)
        tr=valid & data.Date.lt(start).to_numpy();te=valid & data.Date.ge(start).to_numpy() & data.Date.lt(stop).to_numpy()
        assert data.loc[tr,'Date'].max()<data.loc[te,'Date'].min()
    else:
        m=blocked.calendar_masks(calendar,int(outer),None if inner is None else int(inner))
        tr=valid & m['train'][indices];te=valid & m['test' if inner is None else 'validation'][indices]
        train_calendar=np.unique(indices[tr]);test_calendar=np.unique(indices[te])
        # This check is independent of row counts and preserves missing calendar days.
        all_test=np.zeros(len(calendar),bool);all_test[test_calendar]=True
        assert blocked.nearest_distance(all_test)[train_calendar].min()>=15
    a=np.flatnonzero(tr);b=np.flatnonzero(te)
    assert len(a)>1000 and len(b)>1000 and not np.intersect1d(a,b).size
    return a,b

def split_name(task,outer,inner=None):
    if task=='forward':return ('outer_'+str(outer)) if inner is None else ('inner_'+str(inner))
    return 'outer_'+str(outer)+('' if inner is None else '_inner_'+str(inner))

def freeze(data,x,setting,calendar,indices):
    OUT.mkdir(parents=True,exist_ok=True)
    splits={}
    for task in ['forward','historical']:
        pairs=([(y,None) for y in range(2018,2025)]+[(0,y) for y in range(2016,2024)]) if task=='forward' else [(o,i) for o in range(5) for i in [None,0,1,2]]
        for outer,inner in pairs:
            a,b=split(data,calendar,indices,task,outer,inner);name=split_name(task,outer,inner)
            folder=OUT/'splits'/task;folder.mkdir(parents=True,exist_ok=True)
            path=folder/(name+'.npz')
            if path.exists():
                old=np.load(path);np.testing.assert_array_equal(a,old['train']);np.testing.assert_array_equal(b,old['test'])
            else:np.savez_compressed(path,train=a,test=b)
            splits[task+'/'+name]={'path':str(path),'sha256':base.sha(path),'n_train':len(a),'n_test':len(b),
                'train_rows_sha256':ahash(a),'test_rows_sha256':ahash(b),
                'train_keys_sha256':ahash(pd.util.hash_pandas_object(data.loc[a,base.KEYS],index=False).to_numpy()),
                'test_keys_sha256':ahash(pd.util.hash_pandas_object(data.loc[b,base.KEYS],index=False).to_numpy())}
    p={'version':'beijing-bounded-refinement-v4-20261118','source_sha256':base.sha(base.SOURCE),
       'producer_sha256':base.sha(__file__),'dependencies_sha256':{str(Path(v.__file__)):base.sha(v.__file__) for v in [base,blocked]},
       'source_rows':len(data),'eligible_PM_rows':int(data.CPM.notna().sum()),'forward_OOF_rows':84367,
       'design_matrix':{'columns':list(x.columns),'shape':list(x.shape),'dtype':'float32','values_sha256':ahash(x.to_numpy(dtype=np.float32))},
       'setting':setting,'candidate_catalog':catalog(),'parameters_by_candidate':{c['id']:parameters(c) for c in catalog()},
       'baseline_parameters':{'algorithm':'StandardScaler(training only) + Ridge(cholesky, intercept=True)','alphas':[10,100]},
       'knots':KNOTS,'hinge_formula':'max((Date-knot)/365.25 days,0), fixed dates; no target-dependent knots',
       'families':FAMILIES,'tasks':['forward','historical'],'seed':SEED,'weights':'all allowed training station-days weight1',
       'splits':splits,'forward_inner_rule':'two earlier research years outer_year-2 and outer_year-1; shared inner-year fits are identical and cached',
       'historical_inner_rule':'same immutable five outer/three inner monthly calendars with full14-day purging as v3',
       'selection':'For each family use original-unit unweighted RMSE, equal average across the same2/3 inner curves at each round. Tie by candidate order then earliest round. No outer scores used.',
       'budgets':[1000,2000,4000],'extension_rule':'If family inner winner round >= budget-50, refit all family candidates and all corresponding inner splits at next budget, max4000.',
       'combined_route':'Choose between the two independently inner-selected family winners by inner score/order only; reuse actual outer prediction, no extra fit.',
       'baseline_fitting':'Each inner or outer training split fits its own baseline. No outer baseline reused in inner tuning. In-sample training residuals are the specified additive two-stage algorithm.',
       'scoring':'All untransformed concentrations and all original valid station-day keys. Raw negative predictions remain scored. No random-row split, station average, test clipping or event deletion.',
       'explanation':'FamilyA is pure TreeSHAP. FamilyB prediction is explicitly linear trend baseline + residual XGBoost. Component contributions must be labelled separately; residual is not asserted to be purely meteorological.',
       'prior_test_use':'This refinement is motivated by inspected archived validation diagnostics. Reused outer years are temporal cross-validation, not a newly untouched prospective test.',
       'old_results_unchanged':True,'runtime':{'python':sys.version.split()[0],'xgboost':xgb.__version__,'numpy':np.__version__,'pandas':pd.__version__}}
    p=norm(p);p['signature']=digest(p)
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==p,'Frozen refinement protocol changed.'
    else:save(path,p)
    ref=data[base.KEYS+['custom_year','get_season','network_epoch','CPM','CO3']].copy()
    if not (OUT/'reference_rows.parquet').exists():ref.to_parquet(OUT/'reference_rows.parquet',index=False)
    save(OUT/'registration_complete.json',{'status':'registered_before_new_fits','signature':p['signature'],
        'candidate_count':10,'eligible_PM':118344,'split_count':len(splits),'source_rows':len(data),'no_model_training_in_registration':True})
    return p

def linear_baseline(data,x,setting,a,task,name,candidate,p):
    if candidate['family']=='leafwise_XGB':return None,None
    folder=OUT/'baselines'/task/name;folder.mkdir(parents=True,exist_ok=True)
    stem=candidate['basis']+'_a'+str(candidate['alpha']);path=folder/(stem+'.joblib');meta=folder/(stem+'.json')
    columns=setting['trend_features'] if candidate['basis']=='linear' else setting['trend_hinge_features']
    identity={'signature':p['signature'],'train_rows_sha256':ahash(a),'features':columns,
              'basis':candidate['basis'],'alpha':candidate['alpha'],'target':'CPM'}
    if meta.exists():
        m=read(meta);assert m['identity']==identity and m['model_sha256']==base.sha(path)
        return joblib.load(path),path
    scaler=StandardScaler();z=scaler.fit_transform(x.loc[a,columns].to_numpy(dtype=np.float64))
    model=Ridge(alpha=float(candidate['alpha']),fit_intercept=True,solver='cholesky')
    model.fit(z,data.loc[a,'CPM'].to_numpy(dtype=np.float64))
    coef=model.coef_/scaler.scale_;intercept=float(model.intercept_-np.dot(coef,scaler.mean_))
    inactive=np.ptp(x.loc[a,columns].to_numpy(dtype=np.float64),axis=0)==0
    assert np.max(np.abs(coef[inactive]),initial=0)<1e-8
    result={'scaler':scaler,'ridge':model,'features':columns,'raw_coef':coef,'raw_intercept':intercept,
            'training_mean':scaler.mean_,'training_expected_value':float(data.loc[a,'CPM'].mean()),'identity':identity}
    joblib.dump(result,path)
    save(meta,{'identity':identity,'model_sha256':base.sha(path),'inactive_training_fields':[f for f,ok in zip(columns,inactive) if ok],
        'max_inactive_coefficient':float(np.max(np.abs(coef[inactive]),initial=0)),'training_rows':len(a)})
    return result,path

def baseline_predict(model,x,ids):
    if model is None:return np.zeros(len(ids),dtype=np.float64)
    return model['ridge'].predict(model['scaler'].transform(x.loc[ids,model['features']].to_numpy(dtype=np.float64)))

def fit_inner(data,x,setting,calendar,indices,task,outer,inner,candidate,budget,p):
    name=split_name(task,outer,inner);folder=OUT/'inner'/task/name/candidate['id']/('b'+str(budget))
    folder.mkdir(parents=True,exist_ok=True);seal=folder/'complete.json'
    if seal.exists():
        old=read(seal);assert old['signature']==p['signature'] and old['candidate']==candidate and old['budget']==budget
        for f,h in old['files'].items():assert base.sha(folder/f)==h
        return old
    a,b=split(data,calendar,indices,task,outer,inner)
    linear,linear_path=linear_baseline(data,x,setting,a,task,name,candidate,p)
    oa=baseline_predict(linear,x,a);ob=baseline_predict(linear,x,b)
    y=data.loc[b,'CPM'].to_numpy(dtype=np.float64);label=(data.loc[a,'CPM'].to_numpy(dtype=np.float64)-oa).astype(np.float32)
    features=tree_features(setting,candidate);history={}
    def evaluate(pred,dm):return [('original_rmse',float(np.sqrt(np.mean(np.square(np.asarray(pred,dtype=np.float64)+ob-y)))))]
    while available_gib()<2.5:time.sleep(20)
    started=time.perf_counter()
    with gpu_lock():
        train=xgb.DMatrix(x.loc[a,features],label=label,weight=np.ones(len(a)),feature_names=features,nthread=4)
        valid=xgb.DMatrix(x.loc[b,features],label=(y-ob).astype(np.float32),feature_names=features,nthread=4)
        booster=xgb.train(parameters(candidate),train,num_boost_round=budget,evals=[(valid,'validation')],
            custom_metric=evaluate,evals_result=history,verbose_eval=False)
    curve=np.array(history['validation']['original_rmse'],dtype=np.float64)
    assert curve.shape==(budget,) and np.isfinite(curve).all() and booster.num_boosted_rounds()==budget
    booster.save_model(folder/'model.ubj');np.savez_compressed(folder/'curves.npz',RMSE=curve)
    files={f:base.sha(folder/f) for f in ['model.ubj','curves.npz']}
    info={'signature':p['signature'],'task':task,'split_name':name,'candidate':candidate,'budget':budget,'features':features,
        'n_train':len(a),'n_validation':len(b),'train_rows_sha256':ahash(a),'validation_rows_sha256':ahash(b),
        'transformed_train_labels_sha256':ahash(label),'baseline_path':str(linear_path) if linear_path else None,
        'baseline_sha256':base.sha(linear_path) if linear_path else None,'parameters':parameters(candidate),
        'files':files,'seconds':time.perf_counter()-started,'training_min_date':str(data.loc[a,'Date'].min()),
        'training_max_date':str(data.loc[a,'Date'].max()),'validation_min_date':str(data.loc[b,'Date'].min()),
        'validation_max_date':str(data.loc[b,'Date'].max())}
    save(seal,info);save(OUT/'progress.json',{'stage':'inner','task':task,'split':name,'candidate':candidate['id'],
        'budget':budget,'seconds':info['seconds'],'updated_utc':pd.Timestamp.now(tz='UTC').isoformat()})
    print('REFINEMENT_INNER',task,name,candidate['id'],budget,round(info['seconds'],2),flush=True)
    del train,valid,booster,linear;gc.collect()
    return info

def choose(data,x,setting,calendar,indices,task,outer,family,p):
    pool=[c for c in catalog() if c['family']==family]
    inner_ids=[int(outer)-2,int(outer)-1] if task=='forward' else [0,1,2]
    budget=1000
    while True:
        rows=[]
        for c in pool:
            curves=[]
            for inner in inner_ids:
                m=fit_inner(data,x,setting,calendar,indices,task,outer,inner,c,budget,p)
                path=OUT/'inner'/task/m['split_name']/c['id']/('b'+str(budget))/'curves.npz'
                curves.append(np.load(path)['RMSE'])
            assert all(len(v)==budget for v in curves)
            mean=np.mean(curves,axis=0);j=int(np.argmin(mean))
            rows.append({'candidate':c,'rounds':j+1,'score':float(mean[j]),'budget':budget,
                         'inner_scores':[float(v[j]) for v in curves],'inner_splits':inner_ids})
        rows.sort(key=lambda z:(z['score'],z['candidate']['order'],z['rounds']))
        if rows[0]['rounds']<budget-50 or budget==4000:return rows[0],rows
        budget*=2

def fit_outer(data,x,setting,calendar,indices,task,outer,choice,p):
    c=choice['candidate'];folder=OUT/'outer'/task/str(outer)/c['family'];folder.mkdir(parents=True,exist_ok=True)
    seal=folder/'complete.json'
    if seal.exists():
        old=read(seal);assert old['signature']==p['signature'] and old['choice']==choice
        for f,h in old['files'].items():assert base.sha(folder/f)==h
        return old
    a,b=split(data,calendar,indices,task,outer,None);name=split_name(task,outer,None)
    linear,lp=linear_baseline(data,x,setting,a,task,name,c,p)
    oa=baseline_predict(linear,x,a);ob=baseline_predict(linear,x,b)
    target=(data.loc[a,'CPM'].to_numpy(dtype=np.float64)-oa).astype(np.float32);features=tree_features(setting,c)
    while available_gib()<2.5:time.sleep(20)
    started=time.perf_counter()
    with gpu_lock():
        train=xgb.DMatrix(x.loc[a,features],label=target,weight=np.ones(len(a)),feature_names=features,nthread=4)
        booster=xgb.train(parameters(c),train,num_boost_round=choice['rounds'])
        test=xgb.DMatrix(x.loc[b,features],feature_names=features,nthread=4);tree=booster.predict(test)
    booster.save_model(folder/'model.ubj')
    f=data.loc[b,base.KEYS+['custom_year','get_season','network_epoch','CPM','CO3']].copy().reset_index(drop=True)
    f['prediction']=tree.astype(np.float64)+ob;f['trend_prediction']=ob;f['tree_prediction']=tree
    f['task']=task;f['outer_fold']=outer;f['family']=c['family'];f.to_parquet(folder/'predictions.parquet',index=False)
    info={'status':'complete','signature':p['signature'],'task':task,'outer':int(outer),'choice':choice,
        'features':features,'n_train':len(a),'n_test':len(b),'train_rows_sha256':ahash(a),'test_rows_sha256':ahash(b),
        'transformed_train_labels_sha256':ahash(target),'parameters':parameters(c),'baseline_path':str(lp) if lp else None,
        'baseline_sha256':base.sha(lp) if lp else None,'seconds':time.perf_counter()-started,
        'files':{f:base.sha(folder/f) for f in ['model.ubj','predictions.parquet']}}
    save(seal,info)
    print('REFINEMENT_OUTER',task,outer,c['family'],c['id'],choice['rounds'],flush=True)
    del train,test,booster,linear;gc.collect()
    return info

def run(data,x,setting,calendar,indices,p,tasks):
    for task in tasks:
        outer_ids=list(range(2018,2025)) if task=='forward' else list(range(5))
        for outer in outer_ids:
            options=[];summaries={}
            for family in FAMILIES:
                choice,rows=choose(data,x,setting,calendar,indices,task,outer,family,p)
                choice=norm(choice);options.append(choice);summaries[family]=rows
                fit_outer(data,x,setting,calendar,indices,task,outer,choice,p)
            selected=min(options,key=lambda z:(z['score'],z['candidate']['order'],z['rounds']))
            save(OUT/'outer'/task/str(outer)/'selection.json',{'signature':p['signature'],'task':task,'outer':outer,
                'family_winners':options,'inner_selected':selected,'candidate_summaries':summaries,
                'selection_uses_outer_scores':False})
        frames={}
        for family in FAMILIES:
            f=pd.concat([pd.read_parquet(OUT/'outer'/task/str(o)/family/'predictions.parquet') for o in outer_ids],ignore_index=True)
            assert not f.duplicated(base.KEYS).any()
            expected=84367 if task=='forward' else 118344;assert len(f)==expected
            f.to_parquet(OUT/(task+'_'+family+'_OOF.parquet'),index=False);frames[family]=f
        selected=[]
        for outer in outer_ids:
            c=read(OUT/'outer'/task/str(outer)/'selection.json')['inner_selected']['candidate']
            f=frames[c['family']].loc[frames[c['family']].outer_fold.eq(outer)].copy();f['strategy']='inner_selected';selected.append(f)
        selected=pd.concat(selected,ignore_index=True);assert len(selected)==len(frames[FAMILIES[0]])
        selected.to_parquet(OUT/(task+'_inner_selected_OOF.parquet'),index=False)
        save(OUT/(task+'_training_complete.json'),{'status':'complete','signature':p['signature'],
            'task':task,'outer_fits':len(outer_ids)*2,'strategies':FAMILIES+['inner_selected'],
            'rows_per_strategy':len(selected),'selection_uses_outer_scores':False,
            'OOF_sha256':{name:base.sha(OUT/(task+'_'+name+'_OOF.parquet')) for name in FAMILIES+['inner_selected']}})
        print('REFINEMENT_TASK_COMPLETE',task,len(selected),flush=True)
    if all((OUT/(t+'_training_complete.json')).exists() for t in ['forward','historical']):
        save(OUT/'training_complete.json',{'status':'complete','signature':p['signature'],'actual_outer_fits':24,
            'actual_inner_fits':len(list((OUT/'inner').rglob('complete.json'))),'no_old_output_overwritten':True})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--tasks',nargs='+',choices=['forward','historical'],default=['forward','historical'])
    args=parser.parse_args();data,x,setting,calendar,indices=prepare();p=freeze(data,x,setting,calendar,indices)
    print('REFINEMENT_REGISTERED',p['signature'],len(catalog()),flush=True)
    if args.run:run(data,x,setting,calendar,indices,p,args.tasks)
