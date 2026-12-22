"""Fixed-configuration refits of the two matched conditional PM models on 14-day training blocks."""
import json, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from model_changsha_pm25_ozone import SOURCE,OUT,design_matrix,TEST_START

root=Path(__file__).resolve().parents[1]
dest=root/'outputs/导师方案核对_20261119/重抽样';dest.mkdir(parents=True,exist_ok=True)
shared=root/'outputs/汇报材料_20261119/同方案对照'
meta=json.loads((OUT/'建模元数据.json').read_text(encoding='utf8'))['models']['weather_o3']
for city in ['长沙','北京']:
    data=pd.read_csv(SOURCE) if city=='长沙' else pd.read_parquet(next((root/'outputs/beijing_preprocessing_20261116').glob('*全量.parquet')))
    data=data.dropna(subset=['CPM','CO3']).copy();data.Date=pd.to_datetime(data.Date)
    data=data.sort_values(['Date','Site']).reset_index(drop=True)
    x,spec,_=design_matrix(data);x=x[spec['weather_o3']]
    mask=data.Date<TEST_START
    tr=x.loc[mask].reset_index(drop=True);y=data.loc[mask,'CPM'].values
    obs=pd.read_parquet(shared/(city+'.parquet'))
    assert list(zip(data.loc[~mask,'Site'],data.loc[~mask,'Date']))==list(zip(obs.Site,obs.Date))
    midx=np.random.default_rng(619).choice(len(obs),1500,replace=False)
    sample=x.loc[~mask].iloc[midx];pop=obs.iloc[midx].reset_index(drop=True)
    ref=xgb.Booster();ref.load_model(OUT/'模型/weather_o3.ubj' if city=='长沙' else shared/'weather_o3.ubj')
    assert list(x.columns)==ref.feature_names
    config=meta['parameters'].copy()
    if city=='长沙':rnd=meta['selection']['rounds']
    else:
        chosen=pd.read_csv(shared/'weather_o3_validation.csv').query('selected==True').iloc[0]
        config.update(max_depth=int(chosen.depth),eta=float(chosen.learning_rate));rnd=int(chosen.rounds)
    config['nthread']=6
    # Point estimates and bootstrap draws use exactly the same reference records.
    positions=[x.columns.get_loc(c) for c in ['Day_RH','CO3']]
    mats=[xgb.DMatrix(sample.iloc[i:i+250],nthread=4) for i in range(0,len(sample),250)]
    def effects(model,check=False):
        model.set_param({'device':'cuda:0','nthread':4})
        out=[]
        for i,mat in enumerate(mats):
            a=model.predict(mat,pred_interactions=True)
            if check:
                np.testing.assert_allclose(a.sum(axis=(1,2)),pop.pred_weather_o3.iloc[i*250:(i+1)*250],atol=.006)
                np.testing.assert_allclose(a[:,positions[1],:].sum(axis=1),pop['sh_O₃'].iloc[i*250:(i+1)*250],atol=.006)
            out.append(a[:,positions,positions])
        return np.vstack(out)
    reference=effects(ref,True)
    dates=data.loc[mask,'Date'].reset_index(drop=True)
    quarter=((dates.dt.month-3)%12)//3
    starts=pd.to_datetime(dict(year=dates.dt.year-(dates.dt.month<3).astype(int),month=3+3*quarter,day=1))
    t=pd.DataFrame({'year':starts.dt.year,'season':quarter,'block':(dates-starts).dt.days//14})
    strata=[
        [z.index.to_numpy() for _,z in g.groupby('block')] for _,g in t.groupby(['year','season'])]
    assert sum(len(b) for st in strata for b in st)==len(tr)
    pth=dest/(city+'_draws.npz');draws=[];hashes=[]
    if pth.exists():
        saved=np.load(pth);draws=list(saved['effects']);hashes=list(saved['draw_sha'])
    for repeat in range(len(draws),100):
        gen=np.random.default_rng(31000+repeat)
        ix=np.concatenate([a[k] for a in strata for k in gen.integers(len(a),size=len(a))])
        model=xgb.train(config,xgb.DMatrix(tr.iloc[ix],label=y[ix],nthread=6),num_boost_round=rnd)
        draws.append(effects(model));hashes.append(hashlib.sha256(ix.tobytes()).hexdigest())
        if (repeat+1)%5==0:
            tmp=pth.with_suffix('.tmp.npz');np.savez_compressed(tmp,effects=np.array(draws),draw_sha=hashes);tmp.replace(pth)
            print(city,repeat+1,flush=True)
    assert len(set(hashes))==100
    results=[];curves=[]
    for j,field in enumerate(['Day_RH','CO3']):
        val=pop[field].to_numpy()
        for nbin in [15,20,25]:
            bins=pd.qcut(val,nbin,labels=False,duplicates='drop')
            levels=np.unique(bins);mid=np.array([np.median(val[bins==b]) for b in levels])
            def curve(values):return np.array([np.mean(values[bins==b]) for b in levels])
            def roots(av):
                return [(mid[i]-(mid[i+1]-mid[i])*av[i]/(av[i+1]-av[i]),int(np.sign(av[i+1]-av[i]))) for i in range(len(mid)-1) if av[i]*av[i+1]<0]
            refcurve=curve(reference[:,j]);anchors=roots(refcurve)
            curves.extend(dict(city=city,field=field,bins=nbin,x=m,y=v) for m,v in zip(mid,refcurve))
            candidates=[roots(curve(a[:,j])) for a in draws]
            for i,(r,sgn) in enumerate(anchors):
                left=(anchors[i-1][0]+r)/2 if i else mid[0]
                right=(anchors[i+1][0]+r)/2 if i+1<len(anchors) else mid[-1]
                matched=[]
                for cc in candidates:
                    eligible=[v for v,sign in cc if sign==sgn and left<=v<=right]
                    if eligible:matched.append(min(eligible,key=lambda v:abs(v-r)))
                lo,hi=np.quantile(matched,[.025,.975]) if matched else (np.nan,np.nan)
                results.append(dict(city=city,field=field,bins=nbin,direction=sgn,root=r,matches=len(matched),lo=lo,hi=hi))
    pd.DataFrame(results).to_csv(dest/(city+'_零点.csv'),index=False,encoding='utf-8-sig')
    pd.DataFrame(curves).to_csv(dest/(city+'_曲线.csv'),index=False,encoding='utf-8-sig')
    print(city,'complete',flush=True)
