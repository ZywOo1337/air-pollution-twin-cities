"""Finite, frozen Beijing XGBoost improvements with nested forward evaluation.

No old outputs are overwritten. All historical labelled rows have positive
weights in adoptable routes. The recent3 route is an explicitly separate ablation.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
from pathlib import Path
import sys,json,hashlib,itertools,time,gc,argparse
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_model_training as base
import numpy as np
import pandas as pd
import xgboost as xgb
from beijing_explanations import gpu_lock

OUT=ROOT/'outputs/beijing_optimization_20261117/modeling'
PHYS=ROOT/'outputs/beijing_optimization_20261117/physics_features/北京物理增强特征_全站完整键.parquet'
PHYS_META=PHYS.parent/'protocol_and_independent_QA.json'
SEED=20261116
YEARS=list(range(2018,2025));INNER=list(range(2016,2024));SEASONS=base.SEASONS
GRID=list(itertools.product([2,4,6],[12,30]))

def save(path,value):base.save_json(path,value)
def csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.11g',date_format='%Y-%m-%d')

def prepare():
    data,x,original=base.prepare()
    phys=pd.read_parquet(PHYS)
    for f in [phys]:
        f['Date']=pd.to_datetime(f.Date).dt.as_unit('ns')
        pd.testing.assert_frame_equal(data[base.KEYS],f[base.KEYS],check_exact=True)
    metadata=json.loads(PHYS_META.read_text(encoding='utf-8'))
    fields=metadata['predictor_fields']
    assert len(fields)==8 and np.isfinite(phys[fields].to_numpy()).all()
    for f in fields:x[f]=phys[f].astype(np.float32)
    gases=pd.read_parquet(base.SOURCE,columns=['Date','Site','CCO','CNO2','CSO2']).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    gases['Date']=pd.to_datetime(gases.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data[['Date','Site']],gases[['Date','Site']],check_exact=True)
    for f in ['CCO','CNO2','CSO2']:x[f]=gases[f].astype(np.float32)
    contexts=[]
    for setting in original:
        for block in ['shared39','physics47']:
            s=deepcopy(setting);s['information_set']=block;s['scope']='global';s['season']=None
            s['context']=base.config_key(setting)+'__'+block
            if block=='physics47':
                s['features']+=fields
                for f in fields:s['groups'].setdefault(metadata['features'][f]['proposed_group'],[]).append(f)
            contexts.append(s)
    for season in SEASONS:
        s=deepcopy(original[0]);s.update(information_set='shared39',scope='same_season',season=season,
            context='CPM__weather__same_season__'+str(SEASONS.index(season)+1))
        contexts.append(s)
    for include_ozone in [False,True]:
        s=deepcopy(original[0]);s.update(spec='chemical_plus_O3' if include_ozone else 'chemical_controls',
            information_set='chemical_sensitivity',scope='global',season=None,
            context='CPM__chemical_plus_O3' if include_ozone else 'CPM__chemical_controls')
        for label,f in [('CO协变量','CCO'),('NO2协变量','CNO2'),('SO2协变量','CSO2')]:
            s['features'].append(f);s['groups'][label]=[f]
        if include_ozone:s['features'].append('CO3');s['groups']['同日O₃']=['CO3']
        contexts.append(s)
    s=deepcopy(original[0]);s.update(information_set='shared39_recent3_ablation',scope='global',season=None,
        context='CPM__weather__recent3_ablation');contexts.append(s)
    for s in contexts:
        assert s['target'] not in s['features']
        assert sorted(s['features'])==sorted(c for cols in s['groups'].values() for c in cols)
    return data,x,contexts

def candidates(s):
    if s['information_set']=='shared39' and s['scope']=='global':
        return [dict(id=f'{policy}_D{i:02d}',policy=policy,depth=d,child=c,order=j*6+i-1)
            for j,policy in enumerate(['uniform','half1','half2']) for i,(d,c) in enumerate(GRID,1)]
    if s['information_set']=='shared39_recent3_ablation':
        return [dict(id='recent3_D06',policy='recent3',depth=6,child=30,order=0)]
    depths=[4,6] if s['information_set']=='chemical_sensitivity' else [2,4,6]
    return [dict(id=f'half2_D{depth}_C30',policy='half2',depth=depth,child=30,order=i) for i,depth in enumerate(depths)]

def valid(data,s):
    mask=data[s['target']].notna()
    if s['spec'] in ['conditional_O3','chemical_controls','chemical_plus_O3']:mask &= data.CO3.notna()
    return mask

def masks(data,s,year,candidate):
    start,stop=base.period(year);keep=valid(data,s)
    train=keep&data.Date.lt(start);test=keep&data.Date.ge(start)&data.Date.lt(stop)
    if s['scope']=='same_season':
        train &= data.get_season.eq(s['season']);test &= data.get_season.eq(s['season'])
    if candidate['policy']=='recent3':train &= data.Date.ge(pd.Timestamp(year-3,3,1))
    assert train.any() and test.any()
    assert data.loc[train,'Date'].max()<data.loc[test,'Date'].min()
    return train,test

def weights(data,train,year,candidate):
    if candidate['policy'].startswith('half'):
        half=float(candidate['policy'][4:]);age=(base.period(year)[0]-data.loc[train,'Date']).dt.total_seconds().to_numpy()/86400/365.25
        w=np.exp2(-age/half);w/=w.mean()
    else:w=np.ones(int(train.sum()),dtype=np.float64)
    assert np.isfinite(w).all() and np.min(w)>0 and abs(w.mean()-1)<1e-10
    return w

def params(c,seed=SEED):
    p=base.params(c,4);p.update(device='cuda:0',seed=int(seed))
    return p

def model_key(choice,seed=SEED):return f"{choice['id']}_r{choice['rounds']}_s{seed}"

def inner_path(s,year,c,budget):return OUT/'inner'/s['context']/str(year)/(c['id']+f'_b{budget}')

def fit_inner(data,x,s,year,c,budget,signature):
    folder=inner_path(s,year,c,budget);folder.mkdir(parents=True,exist_ok=True)
    seal=folder/'complete.json';path=folder/'curves.npz'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'))
        assert old['signature']==signature and base.sha(path)==old['curves_sha256']
        return old
    started=time.perf_counter();tr,va=masks(data,s,year,c);w=weights(data,tr,year,c)
    y=data.loc[va,s['target']].to_numpy(dtype=np.float64);seasons=data.loc[va,'get_season'].to_numpy()
    selectors=[np.ones(len(y),dtype=bool)]+[seasons==v for v in SEASONS]
    def evaluate(pred,dm):
        squared=np.square(np.asarray(pred,dtype=np.float64)-y)
        return [(f's{i}',float(np.sqrt(squared[m].mean()))) for i,m in enumerate(selectors) if m.any()]
    history={}
    with gpu_lock():
        train=xgb.DMatrix(x.loc[tr,s['features']],label=data.loc[tr,s['target']],weight=w,nthread=4)
        test=xgb.DMatrix(x.loc[va,s['features']],label=y,nthread=4)
        booster=xgb.train(params(c),train,num_boost_round=budget,evals=[(test,'valid')],
            custom_metric=evaluate,evals_result=history,verbose_eval=False)
    curves=np.full((5,budget),np.nan)
    for i in range(5):
        if f's{i}' in history['valid']:curves[i]=history['valid'][f's{i}']
    assert np.isfinite(curves[0]).all()
    np.savez_compressed(path,curves=curves,n_per_selector=[int(m.sum()) for m in selectors])
    info={'signature':signature,'context':s['context'],'inner_year':year,'candidate':c,'budget':budget,
        'n_train':int(tr.sum()),'n_validation':int(va.sum()),'train_date_max':str(data.loc[tr,'Date'].max()),
        'validation_date_min':str(data.loc[va,'Date'].min()),'weight_min':float(w.min()),'weight_max':float(w.max()),
        'weight_mean':float(w.mean()),'effective_weight_n':float(w.sum()**2/np.sum(w*w)),
        'train_rows_sha256':hashlib.sha256(data.loc[tr,'source_row'].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
        'validation_rows_sha256':hashlib.sha256(data.loc[va,'source_row'].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
        'weights_sha256':hashlib.sha256(w.tobytes()).hexdigest(),'curves_sha256':base.sha(path),
        'parameters':params(c),'seconds':time.perf_counter()-started,'backend':'new CUDA hist training, not CPU-weight-equivalence claim'}
    save(seal,info)
    del booster,train,test;gc.collect()
    return info

def candidate_summary(data,x,s,year,pool,budget,signature):
    rows=[]
    for c in pool:
        per=[];curves=[]
        for valyear in [year-2,year-1]:
            fit_inner(data,x,s,valyear,c,budget,signature)
            per.append(np.load(inner_path(s,valyear,c,budget)/'curves.npz')['curves'][0])
        mean=np.mean(per,axis=0);index=int(np.argmin(mean))
        rows.append({**c,'rounds':index+1,'score':float(mean[index]),
            'inner1_rmse':float(per[0][index]),'inner2_rmse':float(per[1][index]),'budget':budget})
    return sorted(rows,key=lambda z:(z['score'],z['order'],z['rounds']))

def select(data,x,s,year,pool,signature):
    budget=1000;rows=candidate_summary(data,x,s,year,pool,budget,signature)
    # Same limited adaptive budget rule for every new route; no outer errors used.
    while rows[0]['rounds']>=budget-50 and budget<4000:
        budget*=2;rows=candidate_summary(data,x,s,year,pool,budget,signature)
    return rows[0],rows

def fit_outer(data,x,s,year,choice,folder,signature,seed=SEED):
    folder.mkdir(parents=True,exist_ok=True);seal=folder/'complete.json'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'));assert old['signature']==signature
        assert old['choice']==choice and old['seed']==seed and old['setting']==s
        for name,digest in old['files'].items():assert base.sha(folder/name)==digest
        return old
    started=time.perf_counter();tr,te=masks(data,s,year,choice);w=weights(data,tr,year,choice)
    with gpu_lock():
        train=xgb.DMatrix(x.loc[tr,s['features']],label=data.loc[tr,s['target']],weight=w,nthread=4)
        booster=xgb.train(params(choice,seed),train,num_boost_round=choice['rounds'])
        dm=xgb.DMatrix(x.loc[te,s['features']],nthread=4)
        prediction=booster.predict(dm)
    modelpath=folder/'model.ubj';booster.save_model(modelpath)
    output=data.loc[te,[*base.KEYS,'custom_year','get_season','network_epoch','CPM','CO3']].copy().reset_index(drop=True)
    output['prediction']=prediction;output['outer_year']=year;output['context']=s['context']
    output.to_parquet(folder/'predictions.parquet',index=False)
    keyrows=data.loc[tr|te,base.KEYS].copy();keyrows['role']=np.where(tr.loc[tr|te],'train','outer_test')
    keyrows.to_parquet(folder/'split_rows.parquet',index=False)
    np.save(folder/'train_weights.npy',w)
    info={'signature':signature,'context':s['context'],'target':s['target'],'spec':s['spec'],'setting':s,
        'outer_year':year,'choice':choice,'seed':seed,'n_train':int(tr.sum()),'n_test':int(te.sum()),
        'train_max':str(data.loc[tr,'Date'].max()),'test_min':str(output.Date.min()),'test_max':str(output.Date.max()),
        'weight_min':float(w.min()),'weight_max':float(w.max()),'weight_mean':float(w.mean()),
        'effective_weight_n':float(w.sum()**2/np.sum(w*w)),
        'budget_edge_remaining':choice['rounds']>=choice['budget']-50,
        'parameters':params(choice,seed),'seconds':time.perf_counter()-started,
        'files':{p.name:base.sha(p) for p in [modelpath,folder/'predictions.parquet',folder/'split_rows.parquet',folder/'train_weights.npy']}}
    save(seal,info)
    del booster,dm,train;gc.collect()
    print('OUTER',year,s['context'],choice['id'],choice['rounds'],flush=True)
    return info

def context_run(data,x,s,years,signature):
    pool=candidates(s)
    for year in INNER:
        for c in pool:fit_inner(data,x,s,year,c,1000,signature)
        save(OUT/'progress.json',{'stage':'inner','context':s['context'],'completed_validation_year':year,
            'last_updated':pd.Timestamp.now(tz='UTC').isoformat()})
        print('INNER_YEAR',s['context'],year,'candidates',len(pool),flush=True)
    for year in years:
        folder=OUT/'outer'/str(year)/s['context'];folder.mkdir(parents=True,exist_ok=True)
        chosen={};scores={}
        pools={'selected':pool}
        if s['information_set']=='shared39' and s['scope']=='global':
            for policy in ['uniform','half1','half2']:pools[policy]=[c for c in pool if c['policy']==policy]
            pools['time_weighted']=[c for c in pool if c['policy']!='uniform']
        budget=1000
        while True:
            all_summaries=candidate_summary(data,x,s,year,pool,budget,signature)
            for strategy,subpool in pools.items():
                identifiers={c['id'] for c in subpool}
                summary=[row for row in all_summaries if row['id'] in identifiers]
                chosen[strategy]=summary[0];scores[strategy]=summary
            if budget>=4000 or all(choice['rounds']<budget-50 for choice in chosen.values()):break
            budget*=2
        for strategy,choice in chosen.items():
            fit_outer(data,x,s,year,choice,folder/'models'/model_key(choice),signature)
        save(folder/'selection.json',{'signature':signature,'context':s['context'],'outer_year':year,
            'choices':chosen,'candidate_summaries':scores,'all_choices_based_only_on_earlier_inner_years':True})

def read_route(s,year,strategy='selected'):
    folder=OUT/'outer'/str(year)/s['context'];selection=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    choice=selection['choices'][strategy]
    f=pd.read_parquet(folder/'models'/model_key(choice)/'predictions.parquet')
    return f,choice,folder/'models'/model_key(choice)

def assemble(data,contexts,signature):
    results=[];predictions=[]
    for s in contexts:
        strategies=['selected','uniform','half1','half2','time_weighted'] if s['information_set']=='shared39' and s['scope']=='global' else ['selected']
        for strategy in strategies:
            f=pd.concat([read_route(s,year,strategy)[0] for year in YEARS],ignore_index=True)
            assert f.source_row.is_unique
            f['strategy']=strategy;f['target']=s['target'];f['spec']=s['spec']
            predictions.append(f)
            for scope,group,part in [('all','all',f),*[('season',v,q) for v,q in f.groupby('get_season')],
                *[('year',str(v),q) for v,q in f.groupby('outer_year')]]:
                results.append({'context':s['context'],'target':s['target'],'spec':s['spec'],
                    'strategy':strategy,'scope':scope,'group':group,**base.metrics(part[s['target']],part.prediction)})
    # The complete four-season model is a separately evaluated route.
    seasonal=[s for s in contexts if s['scope']=='same_season']
    f=pd.concat([read_route(s,year)[0] for s in seasonal for year in YEARS],ignore_index=True).sort_values('source_row')
    assert f.source_row.is_unique and len(f)==84367
    f['context']='CPM__weather__four_season_models';f['strategy']='selected';f['target']='CPM';f['spec']='weather'
    predictions.append(f)
    for scope,group,part in [('all','all',f),*[('season',v,q) for v,q in f.groupby('get_season')],
        *[('year',str(v),q) for v,q in f.groupby('outer_year')]]:
        results.append({'context':f.context.iloc[0],'target':'CPM','spec':'weather','strategy':'selected',
            'scope':scope,'group':group,**base.metrics(part.CPM,part.prediction)})
    frame=pd.concat(predictions,ignore_index=True)
    frame.to_parquet(OUT/'OOF_all_routes.parquet',index=False)
    csv(pd.DataFrame(results),OUT/'metrics_all_routes.csv')
    save(OUT/'complete.json',{'status':'complete','signature':signature,'n_source_rows':len(data),
        'n_contexts':len(contexts),'n_outer_years':7,'n_saved_inner_fits':len(list((OUT/'inner').rglob('complete.json'))),
        'n_saved_outer_models':len(list((OUT/'outer').rglob('complete.json'))),
        'all_route_metrics_sha256':base.sha(OUT/'metrics_all_routes.csv'),
        'all_route_predictions_sha256':base.sha(OUT/'OOF_all_routes.parquet')})

def protocol(data,x,contexts):
    body={'version':'beijing-optimization-finite-v2-20261117','producer_sha256':base.sha(__file__),
        'source_sha256':base.sha(base.SOURCE),'physics_features_sha256':base.sha(PHYS),
        'physics_QA_sha256':base.sha(PHYS_META),'source_rows':len(data),'seed':SEED,
        'runtime':{'python':sys.version.split()[0],'xgboost':xgb.__version__,'device':'cuda:0','threads':4},
        'contexts':contexts,'candidate_catalog':{s['context']:candidates(s) for s in contexts},
        'outer_years':YEARS,'inner_years':'the two previous research years, each trained strictly on earlier dates',
        'research_year':'March1 inclusive through nextMarch1 exclusive',
        'budgets':[1000,2000,4000],'extension':'all strategy subpools in a context use a common budget; if any selected candidate round>=budget-50, refit full context candidate pool for both prior years at next budget; do not use outer errors',
        'selection':'equal mean of unweighted original-concentration RMSE across prior two validation years, common round; candidate catalog order and earliest round break ties',
        'time_weights':'half1 and half2 = 2^(-age_in_years/half_life), age anchored at fold training cutoff; mean normalized1; all historical training rows strictly positive',
        'recent3_ablation':'PM only depth6 child30, train previous3 research years; excluded from adoptable all-history routes',
        'same_season':'PM only; four genuinely season-specific trees, every historical row used by its own season model, fixed half2 and depth2/4/6 child30 selected historically',
        'physics_information':'original39 +8 independent hourly physical variables; Beijing information increment, not identical-information Changsha comparison',
        'chemical_sensitivity':'PM with same-day CO NO2 SO2, with/without same-day O3; both use observed PM+O3 cohort; remaining covariate missingness handled natively; no target imputation',
        'no_pollution_history':True,'no_clustering_as_predictor':True,'no_station_average':True,
        'target_objective':'reg:squarederror, untransformed concentration; native SHAP remains ug/m3',
        'new_training_backend':'CUDA hist; uniform is retrained with same backend for fair ablation; original CPU baseline retained separately',
        'retrospective_design':'new candidates motivated by already-viewed old2018-2024 OOF weaknesses; every new outer fit remains temporally separated;2024 new candidates evaluated after2018-2023;2024 is not claimed never-seen history',
        'later_seed_check':'fixed latest candidate selections on seeds20261117 and20261118 for primary shared39 selected and uniform, no retuning',
        'gain_interval':'2000 paired full-date block resamples, primary14days, sensitivity7/28; report pooled, season, outer year, training-defined high concentration and station network',
        'SHAP_and_bootstrap':'recompute on adopted model; no old threshold intervals transplanted',
        'benchmark_before_freeze':'one CUDA speed benchmark depth6 child30 half2 inner2023, no outer predictions used; candidate catalog not changed using benchmark score'}
    signature=hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True,default=base.native).encode()).hexdigest()
    body['signature']=signature;return body

def run(protocol_only=False,context_filter=None):
    OUT.mkdir(parents=True,exist_ok=True);data,x,contexts=prepare()
    p=protocol(data,x,contexts);path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))['signature']==p['signature']
    else:save(path,p)
    if protocol_only:return
    selected=[s for s in contexts if context_filter is None or context_filter in s['context']]
    # Every context's 2018-2023 development predictions precede all2024 predictions.
    for s in selected:context_run(data,x,s,YEARS[:-1],p['signature'])
    save(OUT/'development_phase_complete.json',{'signature':p['signature'],'contexts':[s['context'] for s in selected],
        'new2024_predictions_created_by_this_run':False})
    for s in selected:context_run(data,x,s,[2024],p['signature'])
    if len(selected)==len(contexts):assemble(data,contexts,p['signature'])
    print('OPTIMIZATION_TRAINING_COMPLETE',len(selected),'contexts',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol-only',action='store_true');p.add_argument('--context-filter')
    a=p.parse_args();run(a.protocol_only,a.context_filter)
