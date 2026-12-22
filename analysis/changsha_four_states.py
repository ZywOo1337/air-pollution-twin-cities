"""Changsha-only, outcome-stratified attribution analysis. Train and evaluate on disjoint dates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from model_changsha_pm25_ozone import load_records, design_matrix, SOURCE, OUT, TEST_START

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'outputs/changsha_four_states_20261120'
DEST.mkdir(exist_ok=True)
states=['扩散较好 · PM偏高','扩散较好 · PM偏低','扩散较差 · PM偏高','扩散较差 · PM偏低']
def save(frame,name):
    frame.to_csv(DEST/name,index=False,encoding='utf-8-sig')

data=load_records(SOURCE)
train=data.Date.lt(TEST_START)
data['VC10']=data.Wind_speed*data.Day_BLH
def assign_state(t,vc_cut,pm_cut):
    return 1+2*t.VC10.lt(vc_cut).astype(int)+t.CPM.le(pm_cut).astype(int)
keys=['Site','get_season']
cuts=data.loc[train].groupby(keys).agg(vc50=('VC10','median'),pm50=('CPM','median'),reference_n=('CPM','size')).reset_index()
save(cuts,'本站同季训练期界线.csv')
data=data.merge(cuts,on=keys,how='left',validate='m:1')
data['state']=assign_state(data,data.vc50,data.pm50)
save(data[['source_excel_row','Site','Date','get_season','CPM','CO3','Day_RH','Day_SSR','Wind_speed','Day_BLH','VC10','vc50','pm50','Regime_code','state']].assign(state_name=data.state.map(dict(enumerate(states,1)))),'全部站点日四情景.csv')
sh_fields=['相对湿度','太阳辐射']
test=data.loc[~train].reset_index(drop=True)
def archived(route):
    t=pd.read_csv(OUT/f'测试集_SHAP_{route}.csv',parse_dates=['Date'])
    for c in ['source_excel_row','Site','Date']:
        assert (t[c]==test[c]).all()
    return t[sh_fields].to_numpy()
base=archived('weather_o3');gases=archived('gases_o3')
observed=[]
for k,s in enumerate(states,1):
    a=data[data.state==k];t=test[test.state==k]
    observed.append(dict(state=k,label=s,n=len(a),test_n=len(t),test_dates=t.Date.nunique(),sites=a.Site.nunique(),
       PM50=t.CPM.median(),O350=t.CO3.median(),vc_median=t.VC10.median(),
       RH_abs=np.abs(base[t.index,0]).mean(),SSR_abs=np.abs(base[t.index,1]).mean()))
save(pd.DataFrame(observed),'四情景样本与贡献.csv')

# Train draws and test draws are independent. Each date block keeps all its station observations.
def strata(t):
    q=(t.Date.dt.month-3)%12//3
    start=pd.to_datetime(dict(year=t.custom_year,month=3+3*q,day=1))
    blocks=t.assign(block=(t.Date-start).dt.days//14)
    return [[b.index.to_numpy() for _,b in g.groupby('block')] for _,g in blocks.groupby(['custom_year','get_season'])]
def draw(st,rng):
    return np.concatenate([a[i] for a in st for i in rng.integers(len(a),size=len(a))])
x,spec,_=design_matrix(data); cols=spec['weather_o3']; ids=[cols.index(c) for c in ['Day_RH','Day_SSR']]
xt=x.loc[train,cols].reset_index(drop=True); y=data.loc[train,'CPM'].to_numpy()
evalmat=xgb.DMatrix(x.loc[~train,cols],nthread=4)
meta=json.loads((OUT/'建模元数据.json').read_text(encoding='utf8'))['models']['weather_o3']
original=xgb.Booster();original.load_model(OUT/'模型/weather_o3.ubj')
original.set_param({'nthread':4})
np.testing.assert_allclose(original.predict(evalmat,pred_contribs=True)[:,ids],base,atol=.003)
trblocks=strata(data.loc[train].reset_index(drop=True));teblocks=strata(test)
saved=DEST/'阈值重训中间结果.npz'
if saved.exists():
    z=np.load(saved);sh=list(z['sh']);weights=list(z['weights'])
else:sh=[];weights=[]
for i in range(len(sh),100):
    ix=draw(trblocks,np.random.default_rng(42000+i))
    val=draw(teblocks,np.random.default_rng(93000+i))
    m=xgb.train(meta['parameters'],xgb.DMatrix(xt.iloc[ix],label=y[ix],nthread=4),num_boost_round=meta['selection']['rounds'])
    m.set_param({'device':'cuda:0'})
    sh.append(m.predict(evalmat,pred_contribs=True)[:,ids])
    weights.append(np.bincount(val,minlength=len(test)).astype(np.int16))
    if (i+1)%10==0:
        tmp=saved.with_suffix('.tmp.npz');np.savez_compressed(tmp,sh=sh,weights=weights);tmp.replace(saved)
        print('训练完成',i+1,flush=True)
sh=np.asarray(sh);weights=np.asarray(weights)
curves=[];cross=[];status=[]
def roots(x,d):
    out=[]
    for j in range(len(x)-1):
        if np.isfinite(d[j:j+2]).all() and d[j]*d[j+1]<0:
            out.append((x[j]-d[j]*(x[j+1]-x[j])/(d[j+1]-d[j]),int(np.sign(d[j+1]-d[j])),j))
    return out
for k in range(1,5):
    for form in ['magnitude','signed']:
        axis='CO3'
        transform=np.abs if form=='magnitude' else np.asarray
        r_by={}
        for bins in [8,12,10]:
            edges=np.unique(np.quantile(data.loc[train & data.state.eq(k),axis],np.arange(1,bins)/bins))
            bucket=np.searchsorted(edges,test[axis],side='left')
            xvals=[]; dif=[];boot=[];gas=[]
            for b in range(len(edges)+1):
                mask=test.state.eq(k).to_numpy()&(bucket==b)
                n=mask.sum();days=test.Date[mask].nunique();ok=n>=30 and days>=10
                xx=test.loc[mask,axis].median()
                avg=base[mask].mean(axis=0) if n else [np.nan]*2
                mag=np.abs(base[mask]).mean(axis=0) if n else [np.nan]*2
                pair=mag if form=='magnitude' else avg
                d=pair[0]-pair[1] if ok else np.nan
                w=weights[:,mask];den=w.sum(axis=1)
                bd=(w*(transform(sh[:,mask,0])-transform(sh[:,mask,1]))).sum(axis=1)/np.where(den,den,np.nan) if ok else np.full(100,np.nan)
                bdlo,bdhi=np.nanquantile(bd,[.025,.975]) if ok else [np.nan,np.nan]
                if bins==10 and form=='magnitude':
                    curves.append(dict(state=k,axis=axis,bin=b+1,x=xx,n=n,days=days,ok=int(ok),RH=avg[0],SSR=avg[1],absRH=mag[0],absSSR=mag[1],diff=d,lo=bdlo,hi=bdhi))
                xvals.append(xx);dif.append(d);boot.append(bd)
                gas.append((transform(gases[mask,0])-transform(gases[mask,1])).mean() if ok else np.nan)
            xvals=np.array(xvals);dif=np.array(dif);boot=np.array(boot);r_by[bins]=roots(xvals,dif)
            if bins==10:
                anchors=r_by[10]
                for ri,(r,sign,j) in enumerate(anchors):
                    # Only nearby matches in the same direction count; neighbouring anchors split the search region.
                    l=xvals[max(0,j-1)];u=xvals[min(len(xvals)-1,j+2)]
                    if ri:l=max(l,(anchors[ri-1][0]+r)/2)
                    if ri+1<len(anchors):u=min(u,(anchors[ri+1][0]+r)/2)
                    def match(rr):return [v for v,s,_ in rr if s==sign and l<=v<=u]
                    hits=[]
                    for vec in boot.T:
                        opts=match(roots(xvals,vec))
                        if opts:hits.append(min(opts,key=lambda v:abs(v-r)))
                    bounds=np.quantile(hits,[.025,.975]) if hits else [np.nan,np.nan]
                    changed=all(bool(match(r_by[n])) for n in (8,12))
                    gas_match=bool(match(roots(xvals,gas)))
                    cross.append(dict(state=k,axis=axis,form=form,point=r,direction=sign,matched=len(hits),lo=bounds[0],hi=bounds[1],bin_sensitivity=changed,gases_match=gas_match,stable=len(hits)>=80 and changed and gas_match))
                status.append(dict(state=k,axis=axis,form=form,supported=int(np.isfinite(dif).sum()),crossings=len(anchors),
                    crossings_8=len(r_by[8]),crossings_12=len(r_by[12]),gases_crossings=len(roots(xvals,gas)),
                    gases_rh_higher=int((np.array(gas)>0).sum()),
                    rh_higher=int((dif>0).sum()),ssr_higher=int((dif<0).sum()),
                    boot_rh=sum(np.isfinite(a).any() and np.nanquantile(a,.025)>0 for a in boot),
                    boot_ssr=sum(np.isfinite(a).any() and np.nanquantile(a,.975)<0 for a in boot)))
save(pd.DataFrame(curves),'两条曲线与样本支持.csv')
save(pd.DataFrame(cross,columns=['state','axis','form','point','direction','matched','lo','hi','bin_sensitivity','gases_match','stable']),'候选交点核验.csv')
save(pd.DataFrame(status),'各情景阈值判定.csv')
print(pd.DataFrame(observed).to_string(index=False));print(pd.DataFrame(status).to_string(index=False));print(pd.DataFrame(cross))
