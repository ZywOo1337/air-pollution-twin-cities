"""Discover sustained zero crossings in earlier time-held-out SHAP, then validate in later Changsha data."""
from changsha_factor_switch import OOF, STATES, OUT, ROOT, TEST_START, MET, np, pd
from model_changsha_pm25_ozone import SOURCE, SEASONS, design_matrix, load_records, xgb
import warnings
import sys

DEST=ROOT/'outputs/changsha_new_thresholds_20261120/self'
RAW={'气温':'Day_T2m','相对湿度':'Day_RH','边界层高度':'Day_BLH','近地面风速':'Wind_speed',
     '高空风速':'ws500','海平面气压':'Day_SLP','总云量':'Day_TCC','太阳辐射':'Day_SSR','降水':'Day_TP'}
KEY=['source_excel_row','Site','Date']


def roots(x,y):
    result=[]
    for j in range(len(x)-1):
        if y[j]*y[j+1]<0 and x[j+1]>x[j]:
            value=x[j]-y[j]*(x[j+1]-x[j])/(y[j+1]-y[j])
            result.append((j,int(np.sign(y[j+1])),value))
    return result


def make_grid(frame, sub, feat, field, edges, ncut=30, dcut=10, sims=None, weights=None):
    idx=np.flatnonzero(sub); x=frame[field].values[idx]; y=frame[feat].values[idx]; bins=np.searchsorted(edges,x)
    rows=[]; simulated=[]
    for j in range(len(edges)+1):
        pick=bins==j; ids=idx[pick]; n=len(ids); nday=frame.Date.iloc[ids].nunique()
        val=n>=ncut and nday>=dcut
        rows.append([np.median(x[pick]) if n else np.nan,y[pick].mean() if val else np.nan,n,nday])
        if sims is not None:
            if val:
                w=weights[:,ids]; den=w.sum(1)
                simulated.append(np.sum(sims[:,ids]*w,axis=1)/np.where(den,den,np.nan))
            else:
                simulated.append(np.full(len(sims),np.nan))
    grid=np.array(rows)
    return grid,np.array(simulated)


def main(gas=False):
    DEST.mkdir(exist_ok=True,parents=True)
    raw_fields={'CO':'CCO','NO₂':'CNO2','SO₂':'CSO2'} if gas else RAW
    prefix='self_gas' if gas else 'self'
    labels=pd.read_csv(STATES,parse_dates=['Date'])[KEY+['state']]
    raw=pd.read_csv(SOURCE,parse_dates=['Date'])
    raw['ws500']=np.hypot(raw.Day_U500,raw.Day_V500)
    labels=labels.merge(raw[KEY+list(raw_fields.values())+['custom_year','get_season']],on=KEY,validate='1:1')
    def read(path):
        df=pd.read_csv(path,parse_dates=['Date'])
        return df[KEY+list(raw_fields)].merge(labels,on=KEY,validate='1:1').sort_values(['Date','Site']).reset_index(drop=True)
    early=read(OOF.with_name(OOF.name.replace('weather_o3','gases_o3')) if gas else OOF).loc[lambda f:f.Date<TEST_START].reset_index(drop=True)
    if gas:
        test=read(OUT/'测试集_SHAP_gases_o3.csv')
        frame=load_records(SOURCE)
        x, spec, _=design_matrix(frame)
        use=frame.Date>=TEST_START; cols=spec['gases']
        model=xgb.Booster()
        model.load_model(OUT/'模型/gases.ubj');model.set_param({'nthread':4})
        contribution=model.predict(xgb.DMatrix(x.loc[use,cols],nthread=4),pred_contribs=True)
        assert frame.loc[use,KEY].reset_index(drop=True).equals(test[KEY])
        alt=test.copy()
        for f,col in raw_fields.items():alt[f]=contribution[:,cols.index(col)]
    else:
        test=read(OUT/'测试集_SHAP_weather_o3.csv');alt=read(OUT/'测试集_SHAP_gases_o3.csv')
    assert len(early)==17670 and len(test)==7304 and test[KEY].equals(alt[KEY])
    z=np.load(DEST.parent/'gas_model_refits.npz' if gas else ROOT/'outputs/changsha_factor_switch/weather_block_refits.npz')
    allsh=z['sh'];weight=z['weights']
    names=list(z['features'])
    assert allsh.shape==(100,len(test),len(names)) and set(raw_fields)<=set(names)
    curves=[]; candidates=[]; diagnostic=[]; bootcurve=[]; significance=[]
    for k in range(1,5):
        for f,field in raw_fields.items():
            ref=early.loc[early.state.eq(k),field].to_numpy()
            for nb in [8,12,10]:
                edge=np.unique(np.quantile(ref,np.arange(1,nb)/nb))
                g,bs=make_grid(test,test.state==k,f,field,edge,sims=allsh[:,:,names.index(f)] if nb==10 else None,weights=weight)
                if nb==8:r8=roots(*g[:,:2].T)
                if nb==12:r12=roots(*g[:,:2].T)
            gd,_=make_grid(early,early.state==k,f,field,edge)
            ga,_=make_grid(alt,alt.state==k,f,field,edge)
            ea=roots(*gd[:,:2].T)
            # Candidate registration uses discovery only. Require a persistent sign on both sides.
            ea=[(j,s,v) for j,s,v in ea if j>=1 and j+2<len(gd) and gd[j-1,1]*gd[j,1]>0 and gd[j+1,1]*gd[j+2,1]>0]
            for jj,(xx,yy,n,days) in enumerate(g):
                lo,hi=np.nanpercentile(bs[jj],[2.5,97.5]) if np.isfinite(bs[jj]).any() else [np.nan]*2
                curves.append(dict(state=k,feature=f,bin=jj+1,x=xx,y=yy,lo=lo,hi=hi,n=int(n),days=int(days),discovery_x=gd[jj,0],discovery_y=gd[jj,1]))
                bootcurve.append(bs[jj])
            for i,(j,s,v) in enumerate(ea):
                # Locate by same direction within +/- 1 additional bin beyond discovery bracketing centres.
                lo,hi=gd[j-1,0],gd[j+2,0]
                if i:lo=max(lo,(v+ea[i-1][2])/2)
                if i+1<len(ea):hi=min(hi,(v+ea[i+1][2])/2)
                def match(values):
                    candidates_at=[(jj,ss,vv) for jj,ss,vv in values if s==ss and lo<=vv<=hi]
                    return min(candidates_at,key=lambda t:abs(t[2]-v)) if candidates_at else None
                located=match(roots(*g[:,:2].T))
                hitpoints=[m[2] for vec in bs.T if (m:=match(roots(g[:,0],vec))) is not None]
                yrs=0;sn=0;season_ok=[]; discovery_years=0
                for yr in range(2018,2025):
                    data=early if yr<2023 else test
                    part,_=make_grid(data,(data.state==k)&(data.custom_year==yr),f,field,edge,ncut=12,dcut=4)
                    ok=bool(match(roots(*part[:,:2].T)))
                    if yr<2023:discovery_years+=ok
                    else:yrs+=ok
                for season in SEASONS:
                    part,_=make_grid(test,(test.state==k)&(test.get_season==season),f,field,edge,ncut=12,dcut=4)
                    enough=any(lo<=p<=hi and np.isfinite(t) for p,t in part[:,:2]) and np.sum(np.isfinite(part[:,1])&(part[:,0]>=lo)&(part[:,0]<=hi))>=2
                    if enough:sn+=1
                    if match(roots(*part[:,:2].T)):season_ok.append(season)
                ix=len(curves)-len(g)
                # Use fixed discovery-defined outer shoulder bins, not the best-looking validation bins.
                significance.append((ix+j-1,ix+j+2,s))
                okbins=all(match(rr) is not None for rr in [r8,r12]); gas=bool(match(roots(*ga[:,:2].T)))
                ci=np.quantile(hitpoints,[.025,.975]) if hitpoints else [np.nan]*2
                candidates.append(dict(state=k,feature=f,direction=s,discovery=v,window_lo=lo,window_hi=hi,
                      x=located[2] if located else np.nan,hits=len(hitpoints),lo=ci[0],hi=ci[1],bins_ok=okbins,
                      gases_ok=gas,discovery_years=discovery_years,test_years=yrs,supported_seasons=sn,
                      reproducing_seasons='、'.join(season_ok),season_count=len(season_ok)))
            diagnostic.append(dict(state=k,feature=f,discovery_candidates=len(ea),supported_test_bins=int(np.isfinite(g[:,1]).sum())))
    cur=pd.DataFrame(curves); b=np.array(bootcurve)
    # Simultaneous bootstrap max-t bands across the entire weather-feature/stratum/bin grid.
    use=np.isfinite(b).sum(axis=1)>=95
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        scale=np.nanstd(b,axis=1,ddof=1)
        valid=use&(scale>1e-8)&np.isfinite(cur.y.to_numpy())
        largest=np.nanmax(np.abs((b[valid]-np.nanmean(b[valid],axis=1,keepdims=True))/scale[valid,None]),axis=0)
        np.save(DEST/(prefix+'_maxima.npy'),largest)
        other=DEST/(('self' if gas else 'self_gas')+'_maxima.npy')
        if other.exists():largest=np.maximum(largest,np.load(other))
        qt=np.nanquantile(largest,.95)
    cur['sim_lo']=np.where(valid,cur.y-qt*scale,np.nan);cur['sim_hi']=np.where(valid,cur.y+qt*scale,np.nan)
    for item,(left,right,s) in zip(candidates,significance):
        l,r=cur.iloc[left],cur.iloc[right]
        robust=(l.sim_hi<0 and r.sim_lo>0) if s>0 else (l.sim_lo>0 and r.sim_hi<0)
        item['simultaneous_shoulders']=robust
        item['passes']=bool(robust and item['hits']>=80 and np.isfinite(item['x']) and item['bins_ok'] and item['gases_ok']
                            and item['discovery_years']>=3 and item['test_years']==2)
    cur.to_csv(DEST/(prefix+'_curves.csv'),index=False,encoding='utf-8-sig')
    result=pd.DataFrame(candidates)
    result.to_csv(DEST/(prefix+'_candidates.csv'),index=False,encoding='utf-8-sig')
    pd.DataFrame(diagnostic).to_csv(DEST/('gas_screened.csv' if gas else 'screened.csv'),index=False,encoding='utf-8-sig')
    print('candidates',len(result),'passing',result.passes.sum(),'max-t',qt,'band cells',valid.sum())
    print(result[result.passes].to_string(index=False),flush=True)


if __name__=='__main__':
    main('--gas' in sys.argv)
