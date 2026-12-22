"""Nested, weather-first Beijing XGBoost study with cached earlier-year fits.

The 39 non-site predictors follow the Changsha weather/physics/calendar route.
All records are station-days; physical clusters are used only after modelling.
"""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(_name,'1')
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import gc
import hashlib
import itertools
import json
from pathlib import Path
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_libs'))
sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
OUT=ROOT/'outputs/beijing_analysis_20261116/modeling'
SEED=20261116
YEARS=list(range(2018,2025))
INNER_YEARS=list(range(2016,2024))
SEASONS=['春季','夏季','秋季','冬季']
SELECTORS=['pooled',*SEASONS]
GRID=list(itertools.product([2,4,6],[12,30]))
KEYS=['source_row','Date','Site']
LOCK=threading.Lock()
CACHE_LOCKS={}
TREND_CACHE={}
FULL_RIDGE_CACHE={}
BASE_GROUPS={
 '近地面风速':['ws10'],'近地面风向':['wd10_sin','wd10_cos'],
 '高空风速':['ws500'],'高空风向':['wd500_sin','wd500_cos'],
 '气温':['Day_T2m'],'边界层高度':['Day_BLH'],'相对湿度':['Day_RH'],
 '海平面气压':['Day_SLP'],'太阳辐射':['Day_SSR'],'总云量':['Day_TCC'],'降水':['Day_TP'],
 '年内季节周期':['doy_sin','doy_cos','doy2_sin','doy2_cos'],'长期时间趋势':['elapsed_years'],
 '前期相对湿度':['hist_Day_RH_lag1','hist_Day_RH_mean_prev3'],
 '前期边界层高度':['hist_Day_BLH_lag1','hist_Day_BLH_mean_prev3'],
 '前期气温':['hist_Day_T2m_lag1','hist_Day_T2m_mean_prev3'],
 '前期太阳辐射':['hist_Day_SSR_lag1','hist_Day_SSR_mean_prev3'],
 '前期降水':['hist_Day_TP_sum_prev3'],'通风耦合代理':['VC_proxy','hist_VC_proxy_mean_prev3'],
 '温湿耦合代理':['VPD_proxy'],'前期近地面风速':['hist_ws10_mean_prev3'],
 '前期七日降水':['hist_Day_TP_sum_prev7'],'前期七日太阳辐射':['hist_Day_SSR_mean_prev7'],
 '春节相位':['cny_relative_day','cny_eve','cny_day0','cny_week0_6'],
 '周内周期':['weekday_sin','weekday_cos']}


def native(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,(Path,pd.Timestamp)):return str(v)
    raise TypeError(type(v).__name__)


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=native),encoding='utf-8')
    tmp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(truth,prediction):
    y,p=np.asarray(truth,dtype=float),np.asarray(prediction,dtype=float)
    e=p-y
    return {'n':len(y),'RMSE':float(np.sqrt(np.mean(e*e))),'MAE':float(np.mean(np.abs(e))),
       'R2':float(1-np.sum(e*e)/np.sum((y-y.mean())**2)) if len(y)>1 and np.var(y)>0 else None,
       'bias':float(e.mean()),'nonpositive_predictions':int((p<=0).sum())}


def period(year):return pd.Timestamp(year,3,1),pd.Timestamp(year+1,3,1)


def config_key(setting):return setting['target']+'__'+setting['spec']


def prepare():
    fields=json.loads((ROOT/'analysis/beijing_preprocessing_protocol.json').read_text(encoding='utf-8'))['non_site_weather_predictors']
    keep=list(dict.fromkeys(['Date','Site','station_name','network_epoch','custom_year','get_season','CPM','CO3',
        'source_ozone_extreme_review','Wind_speed','Wind_from_deg','Day_BLH','Day_RH',*fields]))
    data=pd.read_parquet(SOURCE,columns=keep).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data['Date']=pd.to_datetime(data.Date).dt.as_unit('ns')
    data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    if len(data)!=127225 or data.duplicated(['Date','Site']).any():raise ValueError('Verified Beijing source keys changed.')
    if not np.isfinite(data[fields].to_numpy(dtype=float)).all():raise ValueError('Weather/time inputs must match the complete39 preprocessed matrix.')
    indicators=pd.get_dummies(data.Site,prefix='site',dtype=np.float32)
    x=pd.concat([data[fields].astype(np.float32),indicators],axis=1)
    # Same-day other pollutant is available only to the explicit PM conditional specification.
    x['CO3']=data.CO3.astype(np.float32)
    groups=deepcopy(BASE_GROUPS);groups['站点']=list(indicators)
    weather=[*fields,*indicators]
    assert len(fields)==39 and len(indicators.columns)==70 and len(weather)==109 and len(groups)==26
    assert sorted(c for g in groups.values() for c in g)==sorted(weather)
    trend=['elapsed_years','doy_sin','doy_cos','doy2_sin','doy2_cos',*indicators,
        'cny_eve','cny_day0','cny_week0_6','weekday_sin','weekday_cos']
    original_trend=set(trend)-{'cny_eve','cny_day0','cny_week0_6','weekday_sin','weekday_cos'}
    residual=[c for c in weather if c not in original_trend]
    assert len(trend)==80 and len(residual)==34
    settings=[]
    for target in ['CPM','CO3']:
        settings.append({'target':target,'spec':'weather','features':weather,'groups':groups,
                         'trend_features':trend,'residual_features':residual})
    cg=deepcopy(groups);cg['同日O₃']=['CO3']
    settings.append({'target':'CPM','spec':'conditional_O3','features':[*weather,'CO3'],'groups':cg,
                     'trend_features':[],'residual_features':[]})
    for s in settings:
        assert s['target'] not in s['features']
        assert not any(c in s['features'] for c in ['CCO','CNO2','CSO2','Kmeans_cluster','Regime_code'])
    return data,x,settings


def catalog(setting):
    result=[]
    for i,(depth,child) in enumerate(GRID,1):
        result.append({'candidate_id':f'D{i:02d}','family':'direct','depth':depth,'child':child,'alpha':None})
    if setting['spec']=='weather':
        for i,(depth,child) in enumerate(GRID,1):
            result.append({'candidate_id':f'H{i:02d}','family':'hybrid','depth':depth,'child':child,'alpha':10.})
    for i,alpha in enumerate([1.,10.,100.],1):
        result.append({'candidate_id':f'R{i:02d}','family':'ridge','depth':None,'child':None,'alpha':alpha})
    for i,c in enumerate(result):c['order']=i
    return result


def params(candidate,threads):
    return {'objective':'reg:squarederror','tree_method':'hist','device':'cpu','nthread':threads,
        'seed':SEED,'eta':.05,'lambda':5.,'max_bin':256,'subsample':.85,'colsample_bytree':.9,
        'max_depth':candidate['depth'],'min_child_weight':candidate['child'],'disable_default_eval_metric':1}


def valid_mask(data,setting):
    keep=data[setting['target']].notna()
    if setting['spec']=='conditional_O3':keep &= data.CO3.notna()
    return keep


def split_masks(data,setting,year):
    start,stop=period(year);valid=valid_mask(data,setting)
    return valid & data.Date.lt(start),valid & data.Date.ge(start) & data.Date.lt(stop)


def fit_linear(x,y,columns,alpha):
    scaler=StandardScaler()
    z=scaler.fit_transform(x[columns].to_numpy(dtype=np.float64))
    ridge=Ridge(alpha=float(alpha),fit_intercept=True,solver='svd')
    ridge.fit(z,np.asarray(y,dtype=float))
    coef=ridge.coef_/scaler.scale_
    intercept=float(ridge.intercept_-np.dot(coef,scaler.mean_))
    raw={'features':list(columns),'coef':coef.tolist(),'intercept':intercept,
        'background_mean':scaler.mean_.tolist(),
        'expected_value':float(intercept+np.dot(coef,scaler.mean_)),
        'alpha':alpha,'definition':'exact additive linear contribution coef*(x-training_mean); fitted training-only'}
    return {'scaler':scaler,'ridge':ridge,'feature_names':list(columns),'raw':raw}


def linear_predict(model,frame):
    return model['ridge'].predict(model['scaler'].transform(frame[model['feature_names']].to_numpy(dtype=np.float64)))


def linear_attribution(model,frame):
    raw=model['raw'];v=frame[raw['features']].to_numpy(dtype=float)
    contrib=(v-np.asarray(raw['background_mean']))*np.asarray(raw['coef'])
    return contrib,float(raw['expected_value'])


def inner_linear(data,x,setting,year,alpha,trend=False):
    cache=TREND_CACHE if trend else FULL_RIDGE_CACHE
    key=(config_key(setting),year,float(alpha))
    with LOCK:
        if key not in cache:
            train,_=split_masks(data,setting,year)
            columns=setting['trend_features'] if trend else setting['features']
            cache[key]=fit_linear(x.loc[train],data.loc[train,setting['target']],columns,alpha)
        return cache[key]


def selector_values(truth,prediction,seasons):
    errors=np.square(np.asarray(prediction,dtype=float)-np.asarray(truth,dtype=float))
    masks=[np.ones(len(errors),dtype=bool)]+[np.asarray(seasons)==s for s in SEASONS]
    assert all(mask.any() for mask in masks)
    return np.asarray([np.sqrt(errors[m].mean()) for m in masks],dtype=float)


def inner_path(setting,year,candidate,rounds):
    return OUT/'inner_cache'/config_key(setting)/str(year)/(candidate['candidate_id']+f'_b{rounds}')


def _fit_inner_unlocked(data,x,setting,year,candidate,rounds,threads,signature):
    folder=inner_path(setting,year,candidate,rounds);folder.mkdir(parents=True,exist_ok=True)
    seal=folder/'complete.json';curvesfile=folder/'curves.npz'
    if seal.exists():
        saved=json.loads(seal.read_text(encoding='utf-8'))
        assert saved['signature']==signature and saved['curves_sha256']==sha(curvesfile)
        return saved|{'reused':True}
    started=time.perf_counter();train,valid=split_masks(data,setting,year)
    assert data.loc[train,'Date'].max()<data.loc[valid,'Date'].min()
    y=data.loc[valid,setting['target']].to_numpy(dtype=float)
    season=data.loc[valid,'get_season'].to_numpy()
    if candidate['family']=='ridge':
        linear=inner_linear(data,x,setting,year,candidate['alpha'])
        predicted=linear_predict(linear,x.loc[valid])
        curves=selector_values(y,predicted,season)[:,None]
    else:
        columns=setting['features'];train_y=data.loc[train,setting['target']].to_numpy(dtype=float)
        offset=np.zeros(len(y),dtype=float)
        if candidate['family']=='hybrid':
            linear=inner_linear(data,x,setting,year,candidate['alpha'],trend=True)
            train_y=train_y-linear_predict(linear,x.loc[train])
            offset=linear_predict(linear,x.loc[valid]);columns=setting['residual_features']
        dtrain=xgb.DMatrix(x.loc[train,columns],label=train_y,nthread=threads)
        dvalid=xgb.DMatrix(x.loc[valid,columns],label=y-offset,nthread=threads)
        masks=[np.ones(len(y),dtype=bool)]+[season==s for s in SEASONS]
        def evaluate(pred,dm):
            error=np.square(np.asarray(pred,dtype=float)+offset-y)
            return [(f'v{i}',float(np.sqrt(error[m].mean()))) for i,m in enumerate(masks)]
        history={}
        model=xgb.train(params(candidate,threads),dtrain,num_boost_round=rounds,evals=[(dvalid,'valid')],
                        custom_metric=evaluate,evals_result=history,verbose_eval=False)
        curves=np.asarray([history['valid'][f'v{i}'] for i in range(5)],dtype=float)
        assert curves.shape==(5,rounds) and np.isfinite(curves).all()
        del model,dtrain,dvalid
    np.savez_compressed(curvesfile,curves=curves)
    record={'signature':signature,'target':setting['target'],'spec':setting['spec'],'inner_year':year,
        'candidate':candidate,'budget':rounds,'n_train':int(train.sum()),'n_valid':int(valid.sum()),
        'train_min':str(data.loc[train,'Date'].min()),'train_max':str(data.loc[train,'Date'].max()),
        'validation_min':str(data.loc[valid,'Date'].min()),'validation_max':str(data.loc[valid,'Date'].max()),
        'curves_sha256':sha(curvesfile),'seconds':time.perf_counter()-started}
    save_json(seal,record)
    gc.collect()
    return record


def fit_inner(data,x,setting,year,candidate,rounds,threads,signature):
    # Adjacent outer years can request the same 2000-round extension at once.
    key=(config_key(setting),year,candidate['candidate_id'],rounds)
    with LOCK:
        guard=CACHE_LOCKS.setdefault(key,threading.Lock())
    with guard:
        return _fit_inner_unlocked(data,x,setting,year,candidate,rounds,threads,signature)


def load_curves(setting,year,candidate,rounds):
    use=1000 if candidate['family']=='ridge' else rounds
    return np.load(inner_path(setting,year,candidate,use)/'curves.npz')['curves']


def choose(data,x,setting,year,budget,threads,signature,allow_fit=True):
    candidates=catalog(setting);rows=[]
    for c in candidates:
        curves=[]
        for inner in [year-2,year-1]:
            use=1000 if c['family']=='ridge' else budget
            if allow_fit:fit_inner(data,x,setting,inner,c,use,threads,signature)
            curves.append(load_curves(setting,inner,c,budget))
        mean=(curves[0]+curves[1])/2
        for index,s in enumerate(SELECTORS):
            best=int(np.argmin(mean[index]));r=0 if c['family']=='ridge' else best+1
            rows.append({**c,'selector':s,'rounds':r,'mean_inner_RMSE':float(mean[index,best]),
                'inner_first_RMSE':float(curves[0][index,best]),'inner_second_RMSE':float(curves[1][index,best]),'budget':budget})
    choices={}
    subsets={'global':None,'xgb_global':'direct','hybrid_global':'hybrid','ridge':'ridge'}
    for name,family in subsets.items():
        eligible=[r for r in rows if r['selector']=='pooled' and (family is None or r['family']==family)]
        if eligible:choices[name]=min(eligible,key=lambda r:(r['mean_inner_RMSE'],r['order'],r['rounds']))
    for name,family in [('season_gate',None),('xgb_season_gate','direct'),('hybrid_season_gate','hybrid')]:
        per={}
        for s in SEASONS:
            eligible=[r for r in rows if r['selector']==s and (family is None or r['family']==family)]
            if eligible:per[s]=min(eligible,key=lambda r:(r['mean_inner_RMSE'],r['order'],r['rounds']))
        if per:choices[name]=per
    return choices,rows


def flatten_choices(choices):
    result=[]
    for strategy,choice in choices.items():
        if 'family' in choice:result.append((strategy,'pooled',choice))
        else:result.extend((strategy,season,option) for season,option in choice.items())
    return result


def model_key(choice):return choice['candidate_id']+f"_r{choice['rounds']:04d}"


def fit_outer_route(data,x,setting,train,choice,folder,threads):
    key=model_key(choice);dest=folder/'models';dest.mkdir(exist_ok=True)
    descriptor={'key':key,'choice':choice,'family':choice['family'],'features':setting['features'],
        'tree_features':[],'linear_features':[],'tree_path':None,'linear_path':None,'linear_raw_path':None}
    target=data.loc[train,setting['target']].to_numpy(dtype=float)
    treecols=setting['features'];linear=None;booster=None
    if choice['family']=='ridge':linear=fit_linear(x.loc[train],target,setting['features'],choice['alpha'])
    elif choice['family']=='hybrid':
        linear=fit_linear(x.loc[train],target,setting['trend_features'],choice['alpha'])
        target=target-linear_predict(linear,x.loc[train]);treecols=setting['residual_features']
    if choice['family']!='ridge':
        dm=xgb.DMatrix(x.loc[train,treecols],label=target,nthread=threads)
        booster=xgb.train(params(choice,threads),dm,num_boost_round=choice['rounds'])
        path=dest/(key+'.ubj');booster.save_model(path)
        descriptor.update(tree_features=treecols,tree_path=str(path.relative_to(folder)))
        del dm
    if linear:
        path=dest/(key+'_linear.joblib');joblib.dump(linear,path)
        rawpath=dest/(key+'_linear_raw.json');save_json(rawpath,linear['raw'])
        descriptor.update(linear_features=linear['feature_names'],linear_path=str(path.relative_to(folder)),linear_raw_path=str(rawpath.relative_to(folder)))
    return descriptor,booster,linear


def route_predict(booster,linear,frame,descriptor,threads=1):
    prediction=np.zeros(len(frame),dtype=float)
    if linear is not None:prediction+=linear_predict(linear,frame)
    if booster is not None:
        prediction+=booster.predict(xgb.DMatrix(frame[descriptor['tree_features']],nthread=threads)).astype(float)
    return prediction


def load_outer_model(folder,key):
    """Public helper for root explanations: return descriptor, native Booster, linear dict."""
    folder=Path(folder)
    meta=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    d=meta['models'][key];booster=None;linear=None
    if d['tree_path']:
        booster=xgb.Booster();booster.load_model(folder/d['tree_path']);booster.set_param({'nthread':1})
    if d['linear_path']:linear=joblib.load(folder/d['linear_path'])
    return d,booster,linear


def outer_fold(data,x,setting,year,threads,signature):
    folder=OUT/'outer'/str(year)/config_key(setting);folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'complete.json'
    if complete.exists():
        seal=json.loads(complete.read_text(encoding='utf-8'));assert seal['signature']==signature
        for name,digest in seal['artifact_sha256'].items():assert sha(folder/name)==digest
        return seal
    started=time.perf_counter()
    choices,summary=choose(data,x,setting,year,1000,threads,signature,allow_fit=False)
    relevant=flatten_choices(choices)
    extended=any(c['family']!='ridge' and c['rounds']>=950 for _,_,c in relevant)
    if extended:
        choices,summary=choose(data,x,setting,year,2000,threads,signature,allow_fit=True)
    budget=2000 if extended else 1000
    train,test=split_masks(data,setting,year)
    assert data.loc[train,'Date'].max()<data.loc[test,'Date'].min()
    recordcols=[*KEYS,'station_name','network_epoch','custom_year','get_season','CPM','CO3','Day_RH','Wind_speed','Day_BLH','source_ozone_extreme_review']
    output=data.loc[test,recordcols].copy().reset_index(drop=True)
    output['outer_year']=year;output['target']=setting['target'];output['spec']=setting['spec']
    descriptors={};model_predictions={}
    unique={model_key(c):c for _,_,c in flatten_choices(choices)}
    for key,choice in unique.items():
        descriptor,booster,linear=fit_outer_route(data,x,setting,train,choice,folder,threads)
        model_predictions[key]=route_predict(booster,linear,x.loc[test],descriptor,threads)
        descriptors[key]=descriptor
        del booster,linear
        gc.collect()
    for strategy,selection in choices.items():
        if 'family' in selection:
            key=model_key(selection);output['pred_'+strategy]=model_predictions[key]
            output['model_'+strategy]=key
        else:
            pred=np.full(len(output),np.nan);keys=np.full(len(output),'',dtype=object)
            for season,choice in selection.items():
                mask=output.get_season.eq(season).to_numpy();key=model_key(choice)
                pred[mask]=model_predictions[key][mask];keys[mask]=key
            assert np.isfinite(pred).all()
            output['pred_'+strategy]=pred;output['model_'+strategy]=keys
    # Simple training-only median controls retain genuine new-station fallback.
    y=setting['target'];past=data.loc[train]
    by_season=past.groupby('get_season')[y].median().to_dict()
    by_site=past.groupby(['Site','get_season'])[y].median().to_dict()
    output['pred_season_median']=[by_season[s] for s in output.get_season]
    output['pred_site_season_median']=[by_site.get((r.Site,r.get_season),by_season[r.get_season]) for r in output.itertuples()]
    output.to_parquet(folder/'OOF_predictions.parquet',index=False)
    output.to_csv(folder/'OOF_predictions.csv',index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d')
    pd.DataFrame(summary).to_csv(folder/'inner_candidate_summary.csv',index=False,encoding='utf-8-sig')
    splits=data.loc[train|test,KEYS].copy();splits['role']=np.where(train.loc[train|test],'train','outer_test')
    splits.to_parquet(folder/'split_rows.parquet',index=False)
    meta={'signature':signature,'target':setting['target'],'spec':setting['spec'],'outer_year':year,
        'setting':setting,'choices':choices,'models':descriptors,'final_budget':budget,'extended':extended,
        'n_train':int(train.sum()),'n_test':int(test.sum()),'train_date_max':str(past.Date.max()),
        'test_date_min':str(output.Date.min()),'test_date_max':str(output.Date.max()),
        'round_budget_edge_choices':[(s,k) for s,k,c in flatten_choices(choices) if c['family']!='ridge' and c['rounds']>=budget-50],
        'route_definition':'All candidate training uses complete earlier-year history, including season-gate models; only calendar-season prediction routing changes.'}
    save_json(folder/'selection.json',meta)
    result=[]
    for col in output:
        if col.startswith('pred_'):
            result.append({'target':y,'spec':setting['spec'],'outer_year':year,'scope':'all','group':'all','strategy':col[5:],**metrics(output[y],output[col])})
            for season,part in output.groupby('get_season'):
                result.append({'target':y,'spec':setting['spec'],'outer_year':year,'scope':'season','group':season,'strategy':col[5:],**metrics(part[y],part[col])})
    pd.DataFrame(result).to_csv(folder/'metrics.csv',index=False,encoding='utf-8-sig')
    files=[p for p in folder.rglob('*') if p.is_file() and p.name!='complete.json']
    seal={'signature':signature,'outer_year':year,'target':y,'spec':setting['spec'],
        'n_train':int(train.sum()),'n_test':int(test.sum()),'seconds':time.perf_counter()-started,
        'artifact_sha256':{str(p.relative_to(folder)):sha(p) for p in files}}
    save_json(complete,seal)
    print('OUTER_DONE',year,config_key(setting),'test',int(test.sum()),'models',len(descriptors),'seconds',round(seal['seconds'],1),flush=True)
    return seal


def make_protocol(data,x,settings,threads,workers):
    body={'version':'beijing-weather-first-nested-v1-20261116','producer_script_sha256':sha(__file__),
       'source':str(SOURCE),'source_sha256':sha(SOURCE),
       'source_rows':len(data),'seed':SEED,'runtime':{'python':sys.version.split()[0],'xgboost':xgb.__version__,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
       'settings':settings,'candidates':{config_key(s):catalog(s) for s in settings},
       'outer_research_years':YEARS,'year_definition':'March1 inclusive through nextMarch1 exclusive',
       'inner_years':'outer_year-2 and outer_year-1; each model uses training dates strictly before its validation year',
       'inner_cache':'Same target/spec/candidate/inner_year fit reused across adjacent outer years; equivalent earlier-data information sets, not resampling.',
       'initial_rounds':1000,'extended_rounds':2000,
       'extension':'If any selected pure/direct/hybrid pooled or season route uses>=950 of1000 rounds, rerun all relevant tree candidates for both inner years from scratch to2000 once, reselect at common round. No continuation RNG ambiguity.',
       'selection':'Unweighted raw-target RMSE, equally averaged over the two prior validation years, common round per candidate; candidate order then earliest round tie-break.',
       'season_gate':'Train on complete earlier years; choose model+round by each validation season; route using known calendar season only.',
       'hybrid':'Training-only standardized Ridge(alpha10 fixed) on80 trend/time/site columns plus XGB on34 weather/history/derived/calendar residual columns; no pollution in main models.',
       'ridge_reference':'Same complete features as XGB, training-only StandardScaler + Ridge alpha1/10/100; inner-selected; no outcome-informed source filtering.',
       'primary_strategies':['xgb_global','xgb_season_gate','global','season_gate'],
       'conditional_spec':'PM target uses same39 weather/time + station controls + same-day O3 only; retrospective conditional response, not weather causal total effect.',
       'no_target_imputation':True,'no_station_averaging':True,'no_random_row_split':True,
       'extremes':'All coverage-valid original values retained; source_ozone_extreme_review is an inspection flag, never predictor or selection filter.',
       'site_encoding':'Fixed exogenous station-version catalogue; one-hot zero columns for unseen sites remain zero in fitting, no target encodings.',
       'feature_matrix_sha256':hashlib.sha256(x.to_numpy(dtype=np.float32).tobytes(order='C')).hexdigest(),
       'nthread_per_fit':threads,'max_parallel_jobs':workers,
       'native_tree_SHAP_ready':True,'saved_linear_raw':'coef,intercept,training_background_mean,expected_value allow exact additive replay',
       'validation_sharing':'Every date has all available station rows strictly on one temporal side; each target retains its own valid response rows.'}
    signature=hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False,default=native).encode()).hexdigest()
    body['signature']=signature
    return body


def assemble(data,settings,signature):
    predictions=[];year_metrics=[];states=[]
    for s in settings:
        valid=valid_mask(data,s)
        state=data[[*KEYS,'custom_year','get_season','CPM','CO3']].copy()
        state['target']=s['target'];state['spec']=s['spec']
        state['status']=np.where(~valid,'invalid_response_or_conditional_covariate',
            np.where(data.custom_year.between(2018,2024),'oof_evaluated','initial_training_period'))
        states.append(state)
        for year in YEARS:
            folder=OUT/'outer'/str(year)/config_key(s)
            seal=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
            assert seal['signature']==signature
            predictions.append(pd.read_parquet(folder/'OOF_predictions.parquet'))
            year_metrics.append(pd.read_csv(folder/'metrics.csv'))
    oof=pd.concat(predictions,ignore_index=True)
    oof.to_parquet(OUT/'OOF_all_predictions.parquet',index=False)
    oof.to_csv(OUT/'OOF_all_predictions.csv.gz',index=False,encoding='utf-8-sig',compression='gzip',float_format='%.12g')
    pd.concat(states,ignore_index=True).to_parquet(OUT/'all_original_rows_OOF_status.parquet',index=False)
    pd.concat(year_metrics,ignore_index=True).to_csv(OUT/'metrics_outer_year_and_season.csv',index=False,encoding='utf-8-sig')
    result=[]
    for (target,spec),part in oof.groupby(['target','spec']):
        cols=[c for c in part if c.startswith('pred_') and part[c].notna().all()]
        for col in cols:
            result.append({'target':target,'spec':spec,'scope':'all','group':'all','strategy':col[5:],**metrics(part[target],part[col])})
            for season,one in part.groupby('get_season'):
                result.append({'target':target,'spec':spec,'scope':'season','group':season,'strategy':col[5:],**metrics(one[target],one[col])})
    pd.DataFrame(result).to_csv(OUT/'metrics_pooled_and_season.csv',index=False,encoding='utf-8-sig')
    record={'signature':signature,'status':'complete','source_rows':len(data),'outer_folds':len(settings)*len(YEARS),
        'OOF_rows':len(oof),'OOF_counts':oof.groupby(['target','spec']).size().to_dict(),
        'pooled_metrics':result,'models_fitted_on_all_source_years':False}
    record['OOF_counts']={str(k):v for k,v in record['OOF_counts'].items()}
    save_json(OUT/'modeling_complete.json',record)
    return result


def run(workers=2,threads=4,protocol_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    data,x,settings=prepare()
    protocol=make_protocol(data,x,settings,threads,workers);signature=protocol['signature']
    file=OUT/'protocol.json'
    if file.exists():assert json.loads(file.read_text(encoding='utf-8'))['signature']==signature
    else:save_json(file,protocol)
    save_json(OUT/'feature_group_schema.json',{config_key(s):s for s in settings})
    if protocol_only:return
    save_json(OUT/'execution_info.json',{'signature':signature,'producer_script_sha256':sha(__file__),
        'workers':workers,'threads':threads,'started_utc':pd.Timestamp.now(tz='UTC').isoformat(),
        'feature_shape':list(x.shape),'source_shape':list(data.shape)})
    # Save time-cutoff row keys once per setting/context, not once per parameter candidate.
    for s in settings:
        for year in INNER_YEARS:
            train,valid=split_masks(data,s,year)
            dest=OUT/'inner_cache'/config_key(s)/str(year);dest.mkdir(parents=True,exist_ok=True)
            keys=data.loc[train|valid,KEYS].copy()
            keys['role']=np.where(train.loc[train|valid],'train','inner_validation')
            keys.to_parquet(dest/'split_rows.parquet',index=False)
    tasks=[(s,year,c) for s in settings for year in INNER_YEARS for c in catalog(s)]
    started=time.perf_counter();completed=0
    print('INNER_START',len(tasks),'workers',workers,'threads',threads,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(fit_inner,data,x,s,y,c,1000,threads,signature):(s,y,c) for s,y,c in tasks}
        for future in as_completed(pending):
            record=future.result();completed+=1
            save_json(OUT/'progress.json',{'stage':'inner','completed':completed,'total':len(tasks),
                'elapsed_seconds':time.perf_counter()-started,'last':record})
            if completed%6==0 or completed==len(tasks):print('INNER_PROGRESS',completed,'/',len(tasks),'seconds',round(time.perf_counter()-started,1),flush=True)
    jobs=[(s,year) for s in settings for year in YEARS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(outer_fold,data,x,s,y,threads,signature):(s,y) for s,y in jobs}
        for i,future in enumerate(as_completed(pending),1):
            record=future.result()
            save_json(OUT/'progress.json',{'stage':'outer','completed':i,'total':len(jobs),
                'elapsed_seconds':time.perf_counter()-started,'last':record})
    result=assemble(data,settings,signature)
    print('MODELING_COMPLETE',len(result),'metric rows','seconds',round(time.perf_counter()-started,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=4);p.add_argument('--protocol-only',action='store_true')
    a=p.parse_args();run(a.workers,a.threads,a.protocol_only)
