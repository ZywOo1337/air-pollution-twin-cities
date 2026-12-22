"""Plot every available test SHAP value and summarize its local behavior on the min–max axis."""
from changsha_rh_solar_minmax import EXPORT, FACTORS, N_DRAWS, RAW, load_normalized, np, pd, roots

GRID = np.linspace(0, 1, 101)
RADIUS = .10


def local_average(frame, radius, refits=None, sample_weights=None):
    original = frame[FACTORS].abs().to_numpy()
    mean = np.full((len(GRID), 2), np.nan)
    sims = np.full((len(GRID), 2, N_DRAWS), np.nan)
    counts = np.zeros((len(GRID), 2), dtype=int)
    days = counts.copy()
    effective_n = np.zeros((len(GRID), 2))
    dates = frame.Date.to_numpy()
    for k, field in enumerate(RAW):
        x = frame[field].to_numpy()
        within = (x>=0)&(x<=1)
        distance = abs(GRID[:, None] - x[None, :])/radius
        weight = np.maximum(0, 1-distance**3)**3
        weight[:,~within] = 0
        counts[:,k] = (weight>0).sum(axis=1)
        days[:,k] = [len(np.unique(dates[row>0])) for row in weight]
        total = weight.sum(axis=1)
        effective_n[:,k] = total**2/np.maximum((weight**2).sum(axis=1), np.finfo(float).tiny)
        use = (effective_n[:,k]>=30)&(days[:,k]>=10)
        mean[use,k] = (weight[use] @ original[:,k])/total[use]
        if refits is not None:
            w = weight[use]
            denominator = w @ sample_weights.T
            sims[use,k] = (w @ (sample_weights*refits[:,:,k]).T)/np.where(denominator>0,denominator,np.nan)
    return mean, sims, counts, days, effective_n


def matching(options, point, direction, gap=.08):
    return [p for _,s,p in options if s==direction and abs(p-point)<=gap]


def main():
    earlier,test,alternative,shap,weights,_ = load_normalized()
    point_table = test[['state','Date','Site',*RAW,*FACTORS]].copy()
    point_table[FACTORS] = point_table[FACTORS].abs()
    point_table.rename(columns=dict(zip([*RAW,*FACTORS],['rh_z','ssr_z','rh_shap','ssr_shap'])),inplace=True)
    point_table.to_csv(EXPORT/'极差标准化逐站日散点.csv',index=False,encoding='utf-8-sig')
    curves, cross, audit = [], [], []
    for state in range(1,5):
        mask = test.state.eq(state).to_numpy()
        recent = test[mask]
        mean,sims,n,days,ess = local_average(recent,RADIUS,shap[:,mask,:],weights[:,mask])
        diff = mean[:,0]-mean[:,1]
        boot = sims[:,0,:]-sims[:,1,:]
        both = np.isfinite(diff)
        limits = np.full((*mean.shape, 2), np.nan)
        supported = np.isfinite(sims).sum(axis=2)>=95
        limits[supported] = np.nanquantile(sims[supported],[.025,.975],axis=1).T
        for i,x in enumerate(GRID):
            lo, hi = np.nanquantile(boot[i],[.025,.975]) if np.isfinite(boot[i]).sum()>=95 else [np.nan,np.nan]
            curves.append(dict(state=state,z=x,RH=mean[i,0],SSR=mean[i,1],
                               rh_lo=limits[i,0,0],rh_hi=limits[i,0,1],
                               ssr_lo=limits[i,1,0],ssr_hi=limits[i,1,1],
                               rh_n=n[i,0],ssr_n=n[i,1],rh_days=days[i,0],ssr_days=days[i,1],
                               rh_effective_n=ess[i,0],ssr_effective_n=ess[i,1],
                               difference=diff[i],diff_lo=lo,diff_hi=hi))
        checks = [('test',.075,recent),('test',.125,recent),
                  ('earlier',RADIUS,earlier[earlier.state.eq(state)]),
                  ('gas_model',RADIUS,alternative[mask])]
        versions = []
        for name,radius,frame in checks:
            m,*_ = local_average(frame,radius)
            delta = m[:,0]-m[:,1]
            found = roots(GRID,delta)
            versions.append(found)
            audit.append(dict(state=state,period=name,radius=radius,common=int(np.isfinite(delta).sum()),
                              rh_higher=int((delta>0).sum()),crossings=len(found),
                              crossing_z=' '.join(f'{point:.5f}' for _,_,point in found)))
        raw = roots(GRID,diff)
        audit.append(dict(state=state,period='test',radius=RADIUS,common=int(both.sum()),
                          rh_higher=int((diff>0).sum()),crossings=len(raw),
                          crossing_z=' '.join(f'{point:.5f}' for _,_,point in raw)))
        boot_roots = [roots(GRID,row) for row in boot.T]
        for i,sign,v in raw:
            lo = GRID[np.isfinite(diff)].min()
            hi = GRID[np.isfinite(diff)].max()
            found = [matching(row,v,sign) for row in boot_roots]
            hit = [min(p,key=lambda at:abs(at-v)) for p in found if p]
            ci = np.quantile(hit,[.025,.975]) if hit else [np.nan,np.nan]
            passes = [int(bool(matching(row,v,sign))) for row in versions]
            flank_valid = v-.05>=lo and v+.05<=hi
            if flank_valid:
                left, right = max(0,i-5),min(len(GRID)-1,i+6)
                d1,d2 = -sign*boot[left],sign*boot[right]
                flank_valid = all(np.isfinite(d).sum()>=95 and np.nanquantile(d,.025)>0 for d in [d1,d2])
            cross.append(dict(state=state,z=v,y=np.interp(v,GRID[i:i+2],mean[i:i+2,0]),
                              hits=len(hit),conditional_lo=ci[0],conditional_hi=ci[1],narrow=passes[0],
                              broad=passes[1],earlier=passes[2],gas_model=passes[3],flanks=int(flank_valid),
                              stable=int(len(hit)>=80 and all(passes) and flank_valid)))
    cols = ['state','z','y','hits','conditional_lo','conditional_hi','narrow','broad','earlier','gas_model','flanks','stable']
    for records,file,fields in [(curves,'极差标准化局部平均曲线.csv',None),
                                (audit,'极差标准化局部平均敏感性.csv',None),
                                (cross,'极差标准化局部平均交点.csv',cols)]:
        pd.DataFrame(records,columns=fields).to_csv(EXPORT/file,index=False,encoding='utf-8-sig')
    print(pd.DataFrame(audit).to_string(index=False))
    print(pd.DataFrame(cross,columns=cols).to_string(index=False))


if __name__=='__main__':
    main()
