"""Discovery-locked pairwise |SHAP| switch search on a common O3 axis."""
from itertools import combinations
from changsha_factor_switch import (ROOT, STATES, OOF, KEY, OUT, TEST_START, MET,
                                   joined, summarize, roots, np, pd)

D = ROOT/'outputs/changsha_new_thresholds_20261120/met_pairs'
D.mkdir(parents=True,exist_ok=True)
labels=pd.read_csv(STATES,parse_dates=['Date'])
history=joined(OOF,labels).loc[lambda t:t.Date<TEST_START].reset_index(drop=True)
test=joined(OUT/'测试集_SHAP_weather_o3.csv',labels)
alt=joined(OUT/'测试集_SHAP_gases_o3.csv',labels)
assert len(history)==17670 and test[KEY].equals(alt[KEY]) and len(test)==7304
with np.load(ROOT/'outputs/changsha_factor_switch/weather_block_refits.npz') as z:
    assert list(z['features'])==MET and len(z['weights'])==100
    boot=np.abs(z['sh']); w=z['weights']

def robust_roots(frame,a,b):
    d=(frame[a]-frame[b]).to_numpy()
    return [(j,s,v) for j,s,v in roots(frame.x.to_numpy(),d) if j>0 and j+2<len(d)
            and -s*d[j-1]>0 and s*d[j+2]>0]

rows=[]; values=[]; draws=[]; locs=[]
for state in range(1,5):
    grids={}; old={};edges_by={}
    for n in (8,12,10):
        e=np.unique(np.quantile(labels.loc[(labels.state==state)&(labels.Date<TEST_START),'CO3'],np.arange(1,n)/n))
        old[n],_=summarize(history,state,e);grids[n],bins=summarize(test,state,e);edges_by[n]=e
    frame=grids[10]; ref=old[10]
    other,_=summarize(alt,state,edges_by[10])
    bs=np.full((100,len(frame),len(MET)),np.nan)
    for q in range(len(frame)):
        if not frame.ok.iloc[q]:continue
        ix=(test.state==state).to_numpy() & (bins==q)
        bw=w[:,ix];den=bw.sum(axis=1)
        bs[:,q,:]=np.einsum('rn,rnf->rf',bw,boot[:,ix,:])/np.where(den,den,np.nan)[:,None]
    x=frame.x.to_numpy()
    for ia,ib in combinations(range(len(MET)),2):
        a,b=MET[ia],MET[ib]
        candidates=[]
        for j,sign,point in robust_roots(ref,a,b):
            l,r=ref.x.iloc[j-1],ref.x.iloc[j+2]
            def match(rr):return [v for _,s,v in rr if s==sign and l<=v<=r]
            if not all(match(robust_roots(old[n],a,b)) for n in (8,12)):continue
            hist=(ref[a]-ref[b]).to_numpy()
            strength=min(abs(hist[j-1:j+1].mean()),abs(hist[j+1:j+3].mean()))
            candidates.append((strength,j,sign,point,l,r))
        if not candidates:continue
        _,j,sign,point,l,r=max(candidates)
        def closest(rr):
            pts=[v for _,s,v in rr if s==sign and l<=v<=r]
            return min(pts,key=lambda v:abs(v-point)) if pts else np.nan
        hit=closest(robust_roots(frame,a,b)); gas=closest(robust_roots(other,a,b))
        binpass=all(np.isfinite(closest(robust_roots(grids[n],a,b))) for n in [8,12])
        d=(frame[a]-frame[b]).to_numpy()
        bd=bs[:,:,ia]-bs[:,:,ib]
        def boot_cross(arr):
            rr=[(k,s,v) for k,s,v in roots(x,arr) if k>=1 and k+2<len(arr) and -s*arr[k-1]>0 and s*arr[k+2]>0]
            return closest(rr)
        hits=np.array([boot_cross(v) for v in bd]); h=np.isfinite(hits)
        ci=np.quantile(hits[h],[.025,.975]) if h.any() else [np.nan,np.nan]
        # Test opposite signs over the same four discovery bin identities (two bin means on each flank).
        # Both margins are positive under the discovery direction.
        obs=[-sign*d[j-1:j+1].mean(),sign*d[j+1:j+3].mean()]
        res=np.column_stack([-sign*bd[:,j-1:j+1].mean(1),sign*bd[:,j+1:j+3].mean(1)])
        row=dict(state=state,a=a,b=b,before=b if sign==1 else a,after=a if sign==1 else b,
                 discovery=point,window_lo=l,window_hi=r,cross=hit,hits=int(h.sum()),conditional_lo=ci[0],
                 conditional_hi=ci[1],bins_ok=binpass,gas_cross=gas,margin_left=obs[0],margin_right=obs[1])
        rows.append(row);draws.append(res);locs.append(obs)
        for k,it in frame.iterrows():
            values.append(dict(state=state,a=a,b=b,x=it.x,n=it.n,dates=it.dates,ok=it.ok,
                               mean_a=it[a],mean_b=it[b],leader=it['first']))
R=pd.DataFrame(rows);obs=np.array(locs);reps=np.stack(draws,axis=1)
sd=np.nanstd(reps,axis=0,ddof=1); valid=np.isfinite(obs)&(sd>0)&(np.isfinite(reps).sum(axis=0)>=90)
standardized=np.where(valid[None,:,:],np.abs(reps-obs)/sd,np.nan)
crit=np.nanquantile(np.nanmax(standardized,axis=(1,2)),.95)
lower=np.where(valid,obs-crit*sd,np.nan)
R['simlo_left']=lower[:,0];R['simlo_right']=lower[:,1]
R['repeated']=R.cross.notna() & (R.hits>=80) & R.bins_ok & R.gas_cross.notna()
R['family_supported']=R.repeated & (lower.min(axis=1)>0)
R.to_csv(D/'screen.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(values).to_csv(D/'curves.csv',index=False,encoding='utf-8-sig')
print(len(R),'locked;',R.cross.notna().sum(),'reappeared;',R.repeated.sum(),'repeated;',R.family_supported.sum(),'family supported; multiplier',crit)
print(R.loc[R.cross.notna()].sort_values(['repeated','hits'],ascending=False).head(10).to_string(index=False))
