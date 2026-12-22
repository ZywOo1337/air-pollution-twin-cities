"""Independent audit and paired evaluation of the frozen Beijing v2 experiment.

This file never fits a model, edits a training output, selects a route using its
outer score, or starts CUDA. Native CPU replay checks every saved outer row.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
from pathlib import Path
import sys,json,hashlib,time,gc,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import numpy as np
import pandas as pd
import xgboost as xgb

NEW=ROOT/'outputs/beijing_optimization_20261117/modeling'
OUT=ROOT/'outputs/beijing_optimization_20261117/evaluation'
OLD=ROOT/'outputs/beijing_analysis_20261116/modeling'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
PHYS=ROOT/'outputs/beijing_optimization_20261117/physics_features/北京物理增强特征_全站完整键.parquet'
PHYS_META=PHYS.parent/'protocol_and_independent_QA.json'
FIELDS=ROOT/'analysis/beijing_preprocessing_protocol.json'
SEASONS=['春季','夏季','秋季','冬季'];KEYS=['source_row','Date','Site']
YEARS=list(range(2018,2025));SEED=20261117;REPEATS=2000
WEIGHT_CACHE={};CURVE_CACHE={};THRESHOLDS={}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def native(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,(Path,pd.Timestamp)):return str(v)
    raise TypeError(type(v).__name__)
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=native),encoding='utf-8')
    temporary.replace(path)
def csv(frame,name):
    path=OUT/name;temporary=path.with_suffix(path.suffix+'.part')
    frame.to_csv(temporary,index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d')
    temporary.replace(path)
def metrics(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    assert len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all()
    e=p-y;v=np.sum((y-y.mean())**2)
    return {'n':len(y),'RMSE':float(np.sqrt(np.mean(e*e))),'MAE':float(np.mean(np.abs(e))),
        'R2':float(1-np.sum(e*e)/v) if v>0 else np.nan,'bias':float(e.mean()),
        'nonpositive_predictions':int(np.sum(p<=0))}
def period(year):return pd.Timestamp(year,3,1),pd.Timestamp(year+1,3,1)
def rid(origin,context,strategy):return '::'.join([origin,context,strategy])
def model_key(c,seed):return f"{c['id']}_r{c['rounds']}_s{seed}"

def load_data(protocol):
    fields=read(FIELDS)['non_site_weather_predictors'];assert len(fields)==39
    keep=list(dict.fromkeys(['Date','Site','station_name','network_epoch','custom_year','get_season',
        'CPM','CO3','CCO','CNO2','CSO2','source_ozone_extreme_review',*fields]))
    data=pd.read_parquet(SOURCE,columns=keep).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data.Date=pd.to_datetime(data.Date).dt.as_unit('ns')
    data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    assert len(data)==127225 and not data.duplicated(['Date','Site']).any()
    dummies=pd.get_dummies(data.Site,prefix='site',dtype=np.float32);assert len(dummies.columns)==70
    x=pd.concat([data[fields].astype(np.float32),dummies],axis=1)
    x['CO3']=data.CO3.astype(np.float32)
    phys=pd.read_parquet(PHYS);phys.Date=pd.to_datetime(phys.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data[KEYS],phys[KEYS],check_exact=True)
    physical_fields=[c for c in phys if c.startswith('phys_')];assert len(physical_fields)==8
    for col in physical_fields:x[col]=phys[col].astype(np.float32)
    for col in ['CCO','CNO2','CSO2']:x[col]=data[col].astype(np.float32)
    data['gas_complete']=data[['CCO','CNO2','CSO2']].notna().all(axis=1)
    labels=pd.read_parquet(ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet',
        columns=['Date','Site','Regime_code'])
    labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    data=data.merge(labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert data.source_row.to_numpy().tolist()==list(range(127225)) and data.Regime_code.notna().all()
    for s in protocol['contexts']:
        assert s['target'] not in s['features']
        flat=[c for values in s['groups'].values() for c in values]
        assert len(flat)==len(set(flat)) and sorted(flat)==sorted(s['features'])
        assert set(s['features'])<=set(x)
        assert not {'Regime_code','Kmeans_cluster','source_ozone_extreme_review'}.intersection(s['features'])
    return data,x

def mask(data,s,year,c):
    valid=data[s['target']].notna()
    if s['spec'] in ['conditional_O3','chemical_controls','chemical_plus_O3']:valid &= data.CO3.notna()
    start,stop=period(year)
    tr=valid&data.Date.lt(start);te=valid&data.Date.ge(start)&data.Date.lt(stop)
    if s.get('scope')=='same_season':
        tr &= data.get_season.eq(s['season']);te &= data.get_season.eq(s['season'])
    if c['policy']=='recent3':tr &= data.Date.ge(pd.Timestamp(year-3,3,1))
    assert tr.any() and te.any() and data.loc[tr,'Date'].max()<data.loc[te,'Date'].min()
    return tr,te

def expected_weights(data,tr,year,c):
    if c['policy'].startswith('half'):
        half=float(c['policy'][4:])
        age=(period(year)[0]-data.loc[tr,'Date']).dt.days.to_numpy(dtype=float)/365.25
        w=np.exp2(-age/half);w=w/w.mean()
    else:w=np.ones(int(tr.sum()),dtype=np.float64)
    assert np.isfinite(w).all() and w.min()>0 and abs(w.mean()-1)<1e-10
    return w

def weather_reference_labels(data,target,year):
    key=(target,year)
    if key not in THRESHOLDS:
        tr=data[target].notna()&data.Date.lt(period(year)[0]);past=data.loc[tr]
        by_site=past.groupby(['Site','get_season'])[target].quantile(.75)
        by_season=past.groupby('get_season')[target].quantile(.75)
        THRESHOLDS[key]=(by_site,by_season)
    return THRESHOLDS[key]

def attach_labels(frame,data,target,seen=None):
    f=frame.copy();pos=f.source_row.to_numpy(dtype=int)
    pd.testing.assert_frame_equal(f[KEYS].reset_index(drop=True),data.loc[pos,KEYS].reset_index(drop=True),check_exact=True)
    for col in ['custom_year','get_season','network_epoch','Regime_code','gas_complete','source_ozone_extreme_review']:
        f[col]=data.loc[pos,col].to_numpy()
    for col in ['CPM','CO3']:
        if col in f:assert np.allclose(f[col],data.loc[pos,col],equal_nan=True,atol=0,rtol=0)
        f[col]=data.loc[pos,col].to_numpy()
    cut=[]
    for year,g in f.groupby('outer_year',sort=True):
        site,season=weather_reference_labels(data,target,int(year))
        for i in g.index:
            cut.append((i,site.get((f.at[i,'Site'],f.at[i,'get_season']),season[f.at[i,'get_season']])))
    cuts=pd.Series(dict(cut)).reindex(f.index)
    assert cuts.notna().all();f['train_weather_site_season_P75']=cuts.to_numpy()
    f['high_training_P75']=f[target].to_numpy()>f.train_weather_site_season_P75.to_numpy()
    if seen is not None:f['station_seen_in_model_training']=seen
    return f

def verify_inner(data,s,year,c,budget,signature,registry):
    key=(s['context'],year,c['id'],budget)
    if key in CURVE_CACHE:return CURVE_CACHE[key]
    folder=NEW/'inner'/s['context']/str(year)/(c['id']+f'_b{budget}')
    seal=read(folder/'complete.json');path=folder/'curves.npz'
    assert seal['signature']==signature and seal['context']==s['context'] and seal['candidate']==c
    assert seal['inner_year']==year and seal['budget']==budget and sha(path)==seal['curves_sha256']
    tr,va=mask(data,s,year,c);w=expected_weights(data,tr,year,c)
    assert seal['n_train']==int(tr.sum()) and seal['n_validation']==int(va.sum())
    assert seal['train_rows_sha256']==hashlib.sha256(data.loc[tr,'source_row'].to_numpy(dtype=np.int64).tobytes()).hexdigest()
    assert seal['validation_rows_sha256']==hashlib.sha256(data.loc[va,'source_row'].to_numpy(dtype=np.int64).tobytes()).hexdigest()
    assert seal['weights_sha256']==hashlib.sha256(w.tobytes()).hexdigest()
    assert pd.Timestamp(seal['train_date_max'])==data.loc[tr,'Date'].max()<pd.Timestamp(seal['validation_date_min'])
    np.testing.assert_allclose([seal['weight_min'],seal['weight_max'],seal['weight_mean'],seal['effective_weight_n']],
        [w.min(),w.max(),w.mean(),w.sum()**2/np.sum(w*w)],rtol=1e-12,atol=1e-12)
    z=np.load(path);curves=z['curves'];assert curves.shape==(5,budget)
    expected_n=np.asarray([va.sum(),*[np.sum(va&data.get_season.eq(season)) for season in SEASONS]],dtype=int)
    np.testing.assert_array_equal(z['n_per_selector'],expected_n)
    for i,n in enumerate(expected_n):assert np.isfinite(curves[i]).all() if n else np.isnan(curves[i]).all()
    CURVE_CACHE[key]=curves[0]
    registry.append({'context':s['context'],'inner_year':year,'candidate':c['id'],'budget':budget,
        'n_train':int(tr.sum()),'n_validation':int(va.sum()),'weight_min':w.min(),'weight_max':w.max(),
        'effective_weight_n':w.sum()**2/np.sum(w*w),'curves_sha256':sha(path),'status':'passed'})
    return CURVE_CACHE[key]

def subpools(s,pool):
    pools={'selected':pool}
    if s['information_set']=='shared39' and s['scope']=='global':
        for policy in ['uniform','half1','half2']:pools[policy]=[c for c in pool if c['policy']==policy]
        pools['time_weighted']=[c for c in pool if c['policy']!='uniform']
    return pools

def verify_selection(data,s,year,protocol,registry):
    selection=read(NEW/'outer'/str(year)/s['context']/'selection.json')
    assert selection['signature']==protocol['signature'] and selection['context']==s['context'] and selection['outer_year']==year
    pool=protocol['candidate_catalog'][s['context']];pools=subpools(s,pool)
    assert set(selection['choices'])==set(pools)
    budgets={c['budget'] for c in selection['choices'].values()};assert len(budgets)==1
    final=next(iter(budgets));assert final in [1000,2000,4000]
    selected=None
    for budget in [b for b in [1000,2000,4000] if b<=final]:
        rows=[]
        for c in pool:
            a,b=[verify_inner(data,s,v,c,budget,protocol['signature'],registry) for v in [year-2,year-1]]
            mean=(a+b)/2;best=int(np.argmin(mean))
            rows.append({**c,'rounds':best+1,'score':float(mean[best]),'inner1_rmse':float(a[best]),'inner2_rmse':float(b[best]),'budget':budget})
        rows=sorted(rows,key=lambda r:(r['score'],r['order'],r['rounds']))
        wins={name:next(r for r in rows if r['id'] in {v['id'] for v in sub}) for name,sub in pools.items()}
        if budget<final:assert any(w['rounds']>=budget-50 for w in wins.values())
        else:
            assert budget==4000 or all(w['rounds']<budget-50 for w in wins.values())
            selected=wins
            for name,sub in pools.items():
                stored=selection['choices'][name];expected=wins[name]
                assert stored.keys()==expected.keys()
                for k,v in expected.items():
                    if isinstance(v,float):assert abs(stored[k]-v)<1e-10
                    else:assert stored[k]==v
                eligible=[r for r in rows if r['id'] in {v['id'] for v in sub}]
                saved=selection['candidate_summaries'][name];assert len(saved)==len(eligible)
                for old,new in zip(saved,eligible):
                    for k,v in new.items():
                        if isinstance(v,float):assert abs(old[k]-v)<1e-10
                        else:assert old[k]==v
    return selection,selected

def audit_new_model(data,x,s,year,c,protocol,seen_models,model_rows):
    seed=protocol['seed'];folder=NEW/'outer'/str(year)/s['context']/'models'/model_key(c,seed)
    if folder in seen_models:return seen_models[folder]
    seal=read(folder/'complete.json')
    assert seal['signature']==protocol['signature'] and seal['choice']==c and seal['seed']==seed and seal['setting']==s
    assert seal['target']==s['target'] and seal['spec']==s['spec'] and seal['outer_year']==year
    for name,digest in seal['files'].items():assert sha(folder/name)==digest
    tr,te=mask(data,s,year,c);w=expected_weights(data,tr,year,c)
    savedw=np.load(folder/'train_weights.npy');np.testing.assert_allclose(savedw,w,rtol=1e-14,atol=1e-14)
    assert int(tr.sum())==seal['n_train'] and int(te.sum())==seal['n_test']
    expected=data.loc[te,KEYS].reset_index(drop=True)
    f=pd.read_parquet(folder/'predictions.parquet');f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(f[KEYS],expected,check_exact=True)
    assert f.source_row.is_unique and not f.duplicated(['Date','Site']).any()
    assert f.outer_year.eq(year).all() and f.context.eq(s['context']).all()
    assert pd.Timestamp(seal['train_max'])==data.loc[tr,'Date'].max()<f.Date.min()==pd.Timestamp(seal['test_min'])
    assert f.Date.max()==pd.Timestamp(seal['test_max'])
    splits=pd.read_parquet(folder/'split_rows.parquet');splits.Date=pd.to_datetime(splits.Date).dt.as_unit('ns')
    expected_splits=data.loc[tr|te,KEYS].copy();expected_splits['role']=np.where(tr.loc[tr|te],'train','outer_test')
    pd.testing.assert_frame_equal(splits.reset_index(drop=True),expected_splits.reset_index(drop=True),check_exact=True)
    assert splits.groupby('Date').role.nunique().le(1).all()
    np.testing.assert_allclose([seal['weight_min'],seal['weight_max'],seal['weight_mean'],seal['effective_weight_n']],
        [w.min(),w.max(),w.mean(),w.sum()**2/np.sum(w*w)],rtol=1e-12,atol=1e-12)
    p=seal['parameters'];assert p['device']=='cuda:0' and p['seed']==seed and p['objective']=='reg:squarederror'
    assert p['max_depth']==c['depth'] and p['min_child_weight']==c['child']
    b=xgb.Booster();b.load_model(folder/'model.ubj');b.set_param({'device':'cpu','nthread':2})
    assert b.feature_names==s['features'] and b.num_boosted_rounds()==c['rounds']
    recovered=b.predict(xgb.DMatrix(x.loc[f.source_row,s['features']],nthread=2)).astype(float)
    error=float(np.max(np.abs(recovered-f.prediction.to_numpy(dtype=float))));assert error<.002,(folder,error)
    seen_sites=set(data.loc[tr,'Site']);seen=f.Site.isin(seen_sites).to_numpy()
    f=attach_labels(f,data,s['target'],seen=seen)
    model_rows.append({'context':s['context'],'outer_year':year,'model_key':folder.name,'seed':seed,
        'candidate_id':c['id'],'policy':c['policy'],'rounds':c['rounds'],'budget':c['budget'],
        'n_train':int(tr.sum()),'n_test':len(f),'n_test_dates':f.Date.nunique(),
        'train_date_max':data.loc[tr,'Date'].max(),'test_date_min':f.Date.min(),
        'min_weight':w.min(),'max_weight':w.max(),'mean_weight':w.mean(),'effective_weight_n':w.sum()**2/np.sum(w*w),
        'all_training_weights_positive':True,'all_prediction_rows_CPU_replayed':len(f),
        'max_CPU_GPU_saved_prediction_error':error,'verified_files':len(seal['files']),'status':'passed'})
    del b;seen_models[folder]=f
    return f

def load_old_routes(data,x,model_rows):
    protocol=read(OLD/'protocol.json');assert sha(SOURCE)==protocol['source_sha256']
    routes={};descriptions={}
    for s in protocol['settings']:
        context=s['target']+'__'+s['spec'];pieces=[]
        for year in YEARS:
            folder=OLD/'outer'/str(year)/context;sel=read(folder/'selection.json');seal=read(folder/'complete.json')
            assert seal['signature']==sel['signature']==protocol['signature']
            for name,digest in seal['artifact_sha256'].items():assert sha(folder/name)==digest
            f=pd.read_parquet(folder/'OOF_predictions.parquet');f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
            original=s|{'scope':'global'};c={'policy':'uniform'};tr,te=mask(data,original,year,c)
            pd.testing.assert_frame_equal(f[KEYS],data.loc[te,KEYS].reset_index(drop=True),check_exact=True)
            choice=sel['choices']['xgb_global'];key=choice['candidate_id']+f"_r{choice['rounds']:04d}"
            desc=sel['models'][key];assert desc['family']=='direct'
            b=xgb.Booster();b.load_model(folder/desc['tree_path']);b.set_param({'device':'cpu','nthread':2})
            assert b.feature_names==s['features'] and b.num_boosted_rounds()==choice['rounds']
            p=b.predict(xgb.DMatrix(x.loc[f.source_row,s['features']],nthread=2)).astype(float)
            error=float(np.max(np.abs(p-f.pred_xgb_global.to_numpy())));assert error<.0001
            model_rows.append({'context':context,'outer_year':year,'model_key':key,'seed':protocol['seed'],
                'origin':'old_CPU','n_train':int(tr.sum()),'n_test':len(f),
                'all_prediction_rows_CPU_replayed':len(f),'max_CPU_GPU_saved_prediction_error':error,
                'verified_files':len(seal['artifact_sha256']),'status':'passed'})
            z=f[KEYS+['outer_year','CPM','CO3']].copy();z['prediction']=f.pred_xgb_global.to_numpy()
            z=attach_labels(z,data,s['target'],seen=z.Site.isin(set(data.loc[tr,'Site'])).to_numpy());pieces.append(z)
            del b
        z=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        key=rid('old_CPU',context,'xgb_global');routes[key]=z
        descriptions[key]={'route_id':key,'origin':'old_CPU','context':context,'strategy':'xgb_global',
            'target':s['target'],'spec':s['spec'],'information_set':'shared39_original_CPU'}
    return routes,descriptions

def compare_saved_assembly(routes,descriptions,protocol):
    stored=pd.read_parquet(NEW/'OOF_all_routes.parquet')
    for key,f in routes.items():
        d=descriptions[key]
        if d['origin']!='new_CUDA':continue
        z=stored.loc[stored.context.eq(d['context'])&stored.strategy.eq(d['strategy'])].sort_values('source_row').reset_index(drop=True)
        pd.testing.assert_frame_equal(f[KEYS].reset_index(drop=True),z[KEYS],check_exact=True)
        np.testing.assert_array_equal(f.prediction,z.prediction)
    score=pd.read_csv(NEW/'metrics_all_routes.csv');assert len(score)>0
    checked=0
    for row in score.itertuples(index=False):
        key=rid('new_CUDA',row.context,row.strategy);f=routes[key];d=descriptions[key]
        if row.scope=='season':f=f.loc[f.get_season.eq(row.group)]
        elif row.scope=='year':f=f.loc[f.outer_year.eq(int(row.group))]
        else:assert row.scope=='all'
        found=metrics(f[d['target']],f.prediction)
        for col in ['RMSE','MAE','R2','bias']:assert abs(found[col]-getattr(row,col))<1e-8
        assert found['n']==row.n;checked+=1
    return checked

def performance_groups(f):
    yield 'all','all',f
    for scope,col in [('season','get_season'),('year','outer_year'),('high_state','high_training_P75'),
        ('network','network_epoch'),('station_seen','station_seen_in_model_training'),('regime','Regime_code')]:
        for value,z in f.groupby(col,sort=True):yield scope,str(value),z

def cohort_frames(f,target):
    yield 'all_route_valid_OOF',f
    paired=f.loc[f.CPM.notna()&f.CO3.notna()]
    if len(paired):
        full=len(paired)==82991
        yield 'paired_PM_O3_82991' if full else 'route_valid_paired_PM_O3_subset',paired
        yield 'paired_PM_O3_gases_complete_81738' if full else 'route_valid_paired_PM_O3_gases_complete_subset',paired.loc[paired.gas_complete]
        yield 'paired_PM_O3_gases_missing_1253' if full else 'route_valid_paired_PM_O3_gases_missing_subset',paired.loc[~paired.gas_complete]

def performance_tables(routes,desc):
    rows=[];long=[];annual=[];density=[]
    for key,f in routes.items():
        d=desc[key]
        for cohort,z in cohort_frames(f,d['target']):
            groups=performance_groups(z) if cohort=='all_route_valid_OOF' else [('all','all',z)]
            for scope,group,part in groups:
                if len(part):rows.append({**d,'cohort':cohort,'scope':scope,'group':group,**metrics(part[d['target']],part.prediction)})
        z=f.copy()
        for col,value in d.items():z[col]=value
        long.append(z)
        for year,part in f.groupby('outer_year'):
            annual.append({**d,'outer_year':year,'n':len(part),'observed_mean':part[d['target']].mean(),
                'predicted_mean':part.prediction.mean(),'bias':(part.prediction-part[d['target']]).mean()})
    table=pd.DataFrame(rows);csv(table,'metrics_all_groups.csv');csv(pd.DataFrame(annual),'yearly_means.csv')
    pd.concat(long,ignore_index=True).to_parquet(OUT/'OOF_evaluation_long.parquet',index=False)
    # Consistent, complete concentration ranges for all routes of each target.
    for target in ['CPM','CO3']:
        keys=[k for k in routes if desc[k]['target']==target]
        lo=10*np.floor(min([0,*[min(routes[k][target].min(),routes[k].prediction.min()) for k in keys]])/10)
        hi=10*np.ceil(max(max(routes[k][target].max(),routes[k].prediction.max()) for k in keys)/10)
        edges=np.linspace(lo,hi,101)
        for key in keys:
            f=routes[key];h,xe,ye=np.histogram2d(f[target],f.prediction,bins=[edges,edges]);assert int(h.sum())==len(f)
            for i,j in zip(*np.where(h>0)):
                density.append({**desc[key],'cohort':'all_route_valid_OOF','observed_left':xe[i],'observed_right':xe[i+1],
                    'predicted_left':ye[j],'predicted_right':ye[j+1],'n':int(h[i,j]),'axis_min':lo,'axis_max':hi})
    csv(pd.DataFrame(density),'density_all_routes.csv')
    return table

def contrasts():
    out=[]
    def add(label,ref,new):out.append({'contrast':label,'reference_route':ref,'new_route':new})
    for context in ['CPM__weather','CO3__weather','CPM__conditional_O3']:
        old=rid('old_CPU',context,'xgb_global');prefix=context+'__shared39'
        uniform=rid('new_CUDA',prefix,'uniform');selected=rid('new_CUDA',prefix,'selected')
        add('new_uniform_pipeline_vs_original_CPU',old,uniform)
        add('selected_vs_new_uniform',uniform,selected)
        add('selected_vs_original_CPU',old,selected)
        for strategy in ['half1','half2','time_weighted']:
            add(strategy+'_vs_new_uniform',uniform,rid('new_CUDA',prefix,strategy))
        phy=rid('new_CUDA',context+'__physics47','selected')
        add('physics_increment_at_half2',rid('new_CUDA',prefix,'half2'),phy)
        add('physics47_vs_shared39_selected',selected,phy)
    four=rid('new_CUDA','CPM__weather__four_season_models','selected')
    add('genuine_season_models_vs_half2',rid('new_CUDA','CPM__weather__shared39','half2'),four)
    add('genuine_season_models_vs_shared_selected',rid('new_CUDA','CPM__weather__shared39','selected'),four)
    add('recent3_separate_ablation',rid('new_CUDA','CPM__weather__shared39','uniform'),rid('new_CUDA','CPM__weather__recent3_ablation','selected'))
    for block in ['shared39','physics47']:
        add('same_day_O3_increment_'+block,rid('new_CUDA','CPM__weather__'+block,'selected'),
            rid('new_CUDA','CPM__conditional_O3__'+block,'selected'))
    weather=rid('new_CUDA','CPM__weather__shared39','half2')
    no3=rid('new_CUDA','CPM__chemical_controls','selected');yes3=rid('new_CUDA','CPM__chemical_plus_O3','selected')
    add('chemical_controls_vs_same_weight_weather',weather,no3)
    add('chemical_plus_O3_vs_same_weight_weather',weather,yes3)
    add('O3_increment_after_chemical_controls',no3,yes3)
    add('chemical_increment_after_O3',rid('new_CUDA','CPM__conditional_O3__shared39','half2'),yes3)
    return out

def block_matrix(f,days):
    date=pd.to_datetime(f.Date).dt.normalize();months=date.dt.month.to_numpy()
    year=date.dt.year.to_numpy()-(months<=2).astype(int);season=((months-3)%12)//3
    starts=pd.to_datetime({'year':year,'month':np.asarray([3,6,9,12])[season],'day':1})
    block=(date.reset_index(drop=True)-starts).dt.days.to_numpy()//days;assert (block>=0).all()
    labels=pd.DataFrame({'year':year,'season':season,'block':block})
    catalog=labels.drop_duplicates().sort_values(['year','season','block']).reset_index(drop=True)
    index=pd.MultiIndex.from_frame(catalog).get_indexer(pd.MultiIndex.from_frame(labels));assert (index>=0).all()
    key=(days,tuple(map(tuple,catalog.to_numpy().tolist())))
    if key not in WEIGHT_CACHE:
        rng=np.random.default_rng(SEED);w=np.zeros((REPEATS,len(catalog)),dtype=np.int16)
        for _,z in catalog.groupby(['year','season'],sort=True):
            col=z.index.to_numpy();w[:,col]=rng.multinomial(len(col),np.ones(len(col))/len(col),size=REPEATS)
        assert np.all(w.sum(axis=1)==len(catalog));WEIGHT_CACHE[key]=w
    return index,catalog,WEIGHT_CACHE[key]

def paired_ci(f,target,days):
    index,catalog,w=block_matrix(f,days)
    y=f[target].to_numpy(dtype=float);a=f.reference.to_numpy(dtype=float);b=f.new.to_numpy(dtype=float)
    quantities=np.c_[np.ones(len(f)),(a-y)**2,(b-y)**2,np.abs(a-y),np.abs(b-y)]
    sums=np.zeros((len(catalog),5));np.add.at(sums,index,quantities)
    draw=w@sums;assert (draw[:,0]>0).all()
    gain=np.sqrt(draw[:,1]/draw[:,0])-np.sqrt(draw[:,2]/draw[:,0]);mae=(draw[:,3]-draw[:,4])/draw[:,0]
    rmse_a=np.sqrt(np.mean((a-y)**2));rmse_b=np.sqrt(np.mean((b-y)**2))
    lo,hi=np.quantile(gain,[.025,.975]);ml,mh=np.quantile(mae,[.025,.975])
    return {'block_days':days,'repeats':REPEATS,'n':len(f),'n_dates':f.Date.nunique(),'n_blocks':len(catalog),
        'RMSE_reference':rmse_a,'RMSE_new':rmse_b,'RMSE_gain':rmse_a-rmse_b,
        'RMSE_gain_lo95':lo,'RMSE_gain_hi95':hi,'MAE_gain':np.mean(np.abs(a-y))-np.mean(np.abs(b-y)),
        'MAE_gain_lo95':ml,'MAE_gain_hi95':mh,'bias_reference':np.mean(a-y),'bias_new':np.mean(b-y),
        'sampling_definition':'fixed OOF predictions, whole nonoverlapping calendar date blocks stratified by research year and season; all available cohort stations on each date remain together'}

def evaluate_gains(routes,desc):
    rows=[];keys=[]
    for item in contrasts():
        ref,new=item['reference_route'],item['new_route'];assert ref in routes and new in routes
        assert desc[ref]['target']==desc[new]['target'];target=desc[new]['target']
        a=routes[ref];b=routes[new]
        f=a.drop(columns=['prediction']).merge(b[KEYS+['prediction']],on=KEYS,validate='one_to_one').rename(columns={'prediction':'new'})
        f=f.merge(a[KEYS+['prediction']].rename(columns={'prediction':'reference'}),on=KEYS,validate='one_to_one')
        expected=82991 if len(f)==82991 else 84367 if target=='CPM' else 83893
        assert len(f)==expected
        cohort='paired_PM_O3_82991' if len(f)==82991 else 'all_route_valid_OOF'
        cohorts=[(cohort,f)]
        if 'chemical' in ref or 'chemical' in new:
            assert len(f)==82991
            cohorts += [('paired_PM_O3_gases_complete_81738',f.loc[f.gas_complete]),
                        ('paired_PM_O3_gases_missing_1253',f.loc[~f.gas_complete])]
            assert len(cohorts[1][1])==81738 and len(cohorts[2][1])==1253
        keys.append({**item,'target':target,'n_exact_paired_keys':len(f)})
        for cohort,z in cohorts:
            groups=list(performance_groups(z)) if cohort in ['all_route_valid_OOF','paired_PM_O3_82991'] else [('all','all',z)]
            # Station-seen status can differ by route; network is the common primary grouping.
            groups=[g for g in groups if g[0]!='station_seen']
            for scope,group,g in groups:
                for days in [14,7,28]:
                    rows.append({**item,'target':target,'cohort':cohort,'scope':scope,'group':group,**paired_ci(g,target,days)})
        print('PAIRED_CI',item['contrast'],target,len(f),flush=True)
    csv(pd.DataFrame(rows),'paired_gain_CI.csv');csv(pd.DataFrame(keys),'paired_route_key_checks.csv')
    return rows

def main(partial=False,audit_only=False):
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    protocol=read(NEW/'protocol.json');body={k:v for k,v in protocol.items() if k!='signature'}
    assert hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True).encode()).hexdigest()==protocol['signature']
    assert sha(ROOT/'analysis/beijing_optimization_training_v2.py')==protocol['producer_sha256']
    assert sha(SOURCE)==protocol['source_sha256'] and sha(PHYS)==protocol['physics_features_sha256']
    assert sha(PHYS_META)==protocol['physics_QA_sha256']
    if not partial:
        seal=read(NEW/'complete.json');assert seal['status']=='complete' and seal['signature']==protocol['signature']
        assert sha(NEW/'metrics_all_routes.csv')==seal['all_route_metrics_sha256']
        assert sha(NEW/'OOF_all_routes.parquet')==seal['all_route_predictions_sha256']
    data,x=load_data(protocol);routes={};desc={};inner_rows=[];model_rows=[];selection_rows=[];seen_models={}
    for s in protocol['contexts']:
        pieces={}
        for year in YEARS:
            path=NEW/'outer'/str(year)/s['context']/'selection.json'
            if partial and not path.exists():continue
            selection,chosen=verify_selection(data,s,year,protocol,inner_rows)
            for strategy,c in chosen.items():
                f=audit_new_model(data,x,s,year,c,protocol,seen_models,model_rows)
                pieces.setdefault(strategy,[]).append(f)
                selection_rows.append({'context':s['context'],'outer_year':year,'strategy':strategy,**c})
            print('AUDITED_OUTER',s['context'],year,flush=True)
        for strategy,parts in pieces.items():
            f=pd.concat(parts,ignore_index=True).sort_values('source_row').reset_index(drop=True)
            assert f.source_row.is_unique;key=rid('new_CUDA',s['context'],strategy)
            routes[key]=f
            desc[key]={'route_id':key,'origin':'new_CUDA','context':s['context'],'strategy':strategy,
                'target':s['target'],'spec':s['spec'],'information_set':s['information_set']}
    csv(pd.DataFrame(inner_rows),'inner_cache_independent_audit.csv')
    csv(pd.DataFrame(model_rows),'outer_model_independent_audit.csv')
    csv(pd.DataFrame(selection_rows),'selection_independent_reproduction.csv')
    if partial:
        scores=[]
        for key,f in routes.items():
            d=desc[key]
            for scope,group,z in performance_groups(f):
                scores.append({**d,'cohort':'completed_outer_years_only','scope':scope,'group':group,
                    **metrics(z[d['target']],z.prediction)})
        csv(pd.DataFrame(scores),'partial_metrics_readonly.csv')
        if scores:print(pd.DataFrame(scores).query("scope=='all'")[['context','strategy','n','RMSE','MAE','R2','bias']].to_string(index=False),flush=True)
        save(OUT/'partial_read_only_audit.json',{'status':'passed','scope':'completed outer selections only',
            'n_selections':len(selection_rows),'n_models':len(model_rows),'n_inner_caches':len(inner_rows),
            'no_model_fit_or_GPU_started':True,'signature':protocol['signature'],
            'all_saved_outer_predictions_CPU_replayed':int(sum(z['all_prediction_rows_CPU_replayed'] for z in model_rows)),
            'max_CPU_saved_prediction_error':max((z['max_CPU_GPU_saved_prediction_error'] for z in model_rows),default=0.)});return
    # Verify every other frozen inner fit too, even if no final route selected it.
    contexts={s['context']:s for s in protocol['contexts']}
    for file in (NEW/'inner').rglob('complete.json'):
        seal=read(file);s=contexts[seal['context']]
        assert seal['candidate'] in protocol['candidate_catalog'][s['context']]
        verify_inner(data,s,seal['inner_year'],seal['candidate'],seal['budget'],protocol['signature'],inner_rows)
    # Genuinely separate seasonal fits form one predeclared complete PM route.
    seasonal=[rid('new_CUDA',s['context'],'selected') for s in protocol['contexts'] if s['scope']=='same_season']
    four=pd.concat([routes[k] for k in seasonal],ignore_index=True).sort_values('source_row').reset_index(drop=True)
    assert len(four)==84367 and four.source_row.is_unique
    key=rid('new_CUDA','CPM__weather__four_season_models','selected');routes[key]=four
    desc[key]={'route_id':key,'origin':'new_CUDA','context':'CPM__weather__four_season_models','strategy':'selected',
        'target':'CPM','spec':'weather','information_set':'shared39_genuine_season_models'}
    assembly_rows=compare_saved_assembly(routes,desc,protocol)
    old,old_desc=load_old_routes(data,x,model_rows);routes.update(old);desc.update(old_desc)
    # Exact original weather high-value tags are reused and independently reproduced.
    archived=pd.read_parquet(ROOT/'outputs/beijing_analysis_20261116/evaluation/OOF观测预测及高值标签_完整作图数据.parquet')
    for target in ['CPM','CO3']:
        reference=routes[rid('old_CPU',target+'__weather','xgb_global')]
        z=archived.loc[archived.target.eq(target)&archived.spec.eq('weather')].sort_values('source_row').reset_index(drop=True)
        pd.testing.assert_frame_equal(z[KEYS],reference[KEYS],check_exact=True)
        np.testing.assert_allclose(z.train_site_season_P75,reference.train_weather_site_season_P75,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(z.high_training_P75,reference.high_training_P75)
    paired=data.loc[data.Date.ge(pd.Timestamp(2018,3,1))&data.Date.lt(pd.Timestamp(2025,3,1))&data.CPM.notna()&data.CO3.notna()]
    assert len(paired)==82991 and int(paired.gas_complete.sum())==81738 and int((~paired.gas_complete).sum())==1253
    catalog=pd.DataFrame(desc.values());csv(catalog,'route_catalog.csv')
    table=performance_tables(routes,desc)
    gains=[] if audit_only else evaluate_gains(routes,desc)
    csv(pd.DataFrame(inner_rows),'inner_cache_independent_audit.csv');csv(pd.DataFrame(model_rows),'outer_model_independent_audit.csv')
    save(OUT/'independent_evaluation_complete.json',{'status':'passed','signature':protocol['signature'],
        'evaluation_script_sha256':sha(__file__),
        'source_sha256':sha(SOURCE),'producer_sha256':protocol['producer_sha256'],'no_training_performed':True,
        'CPU_native_replay_only':True,'new_contexts':len(protocol['contexts']),'new_inner_caches_checked':len(inner_rows),
        'all_outer_models_checked':len(model_rows),'all_outer_prediction_rows_replayed':int(sum(z['all_prediction_rows_CPU_replayed'] for z in model_rows)),
        'max_CPU_saved_prediction_error':max(z['max_CPU_GPU_saved_prediction_error'] for z in model_rows),
        'all_saved_assembly_metric_rows_reproduced':assembly_rows,'reported_routes':len(routes),'metric_rows':len(table),
        'high_event_definition':'original weather-model training-only site-season P75, season fallback for unseen site; same tags for every information set',
        'chemical_common_target_cohort':82991,'complete_gas_cohort':81738,'missing_gas_cohort':1253,
        'gain_CI_rows':len(gains),'gain_repeats':REPEATS,'block_days':[14,7,28],
        'no_outer_score_based_route_redefinition':True,'seconds':time.perf_counter()-started})
    print('INDEPENDENT_EVALUATION_COMPLETE',len(routes),'routes',len(gains),'intervals',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial-audit',action='store_true');p.add_argument('--audit-only',action='store_true')
    p.add_argument('--wait-for-complete',action='store_true')
    a=p.parse_args()
    if a.wait_for_complete:
        print('WAITING_FOR_FROZEN_TRAINING_COMPLETION',flush=True)
        while not (NEW/'complete.json').exists():time.sleep(20)
    main(partial=a.partial_audit,audit_only=a.audit_only)
