"""Compare RH and solar SHAP magnitudes on a shared min–max scale."""
import argparse

from changsha_rh_solar_percentiles import (
    DEST, EXPORT, FACTORS, KEY, N_DRAWS, OOF, OUT, RAW, STATES, TEST_START, joined, np, pd, roots
)


def estimate(frame, count, draws=None, weights=None):
    bounds = np.linspace(0, 1, count+1)
    centers = (bounds[:-1]+bounds[1:])/2
    means = np.full((count, 2), np.nan)
    sims = np.full((N_DRAWS, count, 2), np.nan)
    n = np.zeros((count, 2), dtype=int)
    n_dates = n.copy()
    shap = frame[FACTORS].abs().to_numpy()
    for j, feature in enumerate(RAW):
        x = frame[feature].to_numpy()
        valid = (x>=0)&(x<=1)
        bucket = np.searchsorted(bounds[1:-1], x)
        for i in range(count):
            keep = (bucket==i)&valid
            n[i,j] = keep.sum()
            n_dates[i,j] = frame.loc[keep,'Date'].nunique()
            if n[i,j]<30 or n_dates[i,j]<10:
                continue
            means[i,j] = shap[keep,j].mean()
            if draws is not None:
                w = weights[:,keep]
                total = w.sum(axis=1)
                sims[:,i,j] = (w*draws[:,keep,j]).sum(axis=1)/np.where(total,total,np.nan)
    return centers, means, sims, n, n_dates


def load_normalized():
    labels = pd.read_csv(STATES,parse_dates=['Date'])
    old = joined(OOF,labels).loc[lambda t:t.Date<TEST_START].copy()
    test = joined(OUT/'测试集_SHAP_weather_o3.csv',labels)
    alt = joined(OUT/'测试集_SHAP_gases_o3.csv',labels)
    ids = pd.read_csv(OUT/'测试集_SHAP_weather_o3.csv',usecols=KEY,parse_dates=['Date'])[KEY]
    assert len(old)==17670 and len(test)==7304 and test[KEY].equals(alt[KEY]) and test[KEY].equals(ids)
    train = labels.loc[labels.Date<TEST_START,RAW]
    mins = train.min()
    spans = train.max()-mins
    assert spans.gt(0).all()
    weather = labels.set_index(KEY)[RAW]
    audit = []
    for label, frame in [('discovery',old),('test',test),('gas_model',alt)]:
        x = weather.reindex(pd.MultiIndex.from_frame(frame[KEY]))
        normalized = (x-mins)/spans
        assert np.isfinite(normalized.to_numpy()).all()
        frame[RAW] = normalized.to_numpy()
        for field in RAW:
            audit.append(dict(period=label,field=field,limit_low=mins[field],limit_high=mins[field]+spans[field],
                              below_0=int(frame[field].lt(0).sum()),above_1=int(frame[field].gt(1).sum())))
    with np.load(DEST/'weather_block_refits.npz') as z:
        names = list(z['features'])
        refit = np.abs(z['sh'][:,:,[names.index(f) for f in FACTORS]])
        weights = z['weights']
    assert refit.shape == (N_DRAWS,len(test),2) and weights.shape == refit.shape[:2]
    return old,test,alt,refit,weights,audit


def main(bin_count=10):
    old,test,alt,refit,weights,audit = load_normalized()
    pd.DataFrame(audit).to_csv(EXPORT/'极差标准化参数与越界统计.csv',index=False,encoding='utf-8-sig')
    limits=pd.DataFrame(audit).query("period == 'test'").set_index('field')
    mins=limits.limit_low
    spans=limits.limit_high-mins
    curves, candidates, sensitivity = [], [], []
    for state in range(1,5):
        keep = test.state.eq(state).to_numpy()
        recent = test[keep]
        x, mean, draws, n, days = estimate(recent,bin_count,refit[:,keep,:],weights[:,keep])
        boot = draws[:,:,0]-draws[:,:,1]
        intervals = np.full((*mean.shape,2),np.nan)
        eligible = np.isfinite(draws).sum(axis=0)>=95
        if eligible.any():
            intervals[eligible] = np.nanquantile(draws[:,eligible],[.025,.975],axis=0).T
        for i, value in enumerate(x):
            lo, hi = np.nanquantile(boot[:,i],[.025,.975]) if np.isfinite(boot[:,i]).sum()>=95 else [np.nan,np.nan]
            curves.append(dict(state=state,z=value,RH=mean[i,0],SSR=mean[i,1],rh_n=n[i,0],
                               rh_lo=intervals[i,0,0],rh_hi=intervals[i,0,1],
                               ssr_lo=intervals[i,1,0],ssr_hi=intervals[i,1,1],
                               ssr_n=n[i,1],rh_days=days[i,0],ssr_days=days[i,1],diff_lo=lo,diff_hi=hi))
        observed = roots(x,mean[:,0]-mean[:,1])
        configs = [('test',recent,bin_count),('earlier',old[old.state.eq(state)],bin_count),
                   ('test',recent,round(.8*bin_count)),('test',recent,round(1.2*bin_count)),
                   ('other_model',alt[keep],bin_count)]
        scans = []
        for period, sub, count in configs:
            primary = period=='test' and count==bin_count
            if primary:
                gx, gy = x, mean
            else:
                gx, gy, *_ = estimate(sub,count)
            difference = gy[:,0]-gy[:,1]
            crossing = roots(gx,difference)
            if not primary:
                scans.append(crossing)
            sensitivity.append(dict(state=state,period=period,bins=count,common=int(np.isfinite(difference).sum()),
                                    rh_higher=int((difference>0).sum()),ssr_higher=int((difference<0).sum()),
                                    crossings=len(crossing),locations=' '.join(f'{z:.5f}' for _,_,z in crossing)))
        for idx,(i,sign,point) in enumerate(observed):
            low = x[max(0,i-1)]
            high = x[min(i+2,len(x)-1)]
            if idx:
                low = max(low,(observed[idx-1][2]+point)/2)
            if idx+1<len(observed):
                high = min(high,(observed[idx+1][2]+point)/2)

            def matches(options):
                return [p for _,d,p in options if d==sign and low<=p<=high]

            hits = []
            for trial in boot:
                found = matches(roots(x,trial))
                if found:
                    hits.append(min(found,key=lambda v:abs(v-point)))
            ci = np.quantile(hits,[.025,.975]) if hits else [np.nan,np.nan]
            checks = [bool(matches(crossing)) for crossing in scans]
            flanks = [sign*boot[:,i+1],-sign*boot[:,i]]
            supported = all(np.isfinite(v).sum()>=95 and np.nanquantile(v,.025)>0 for v in flanks)
            candidates.append(dict(state=state,z=point,y=np.interp(point,x[i:i+2],mean[i:i+2,0]),
                RH_equivalent=mins.Day_RH+point*spans.Day_RH,
                SSR_equivalent_W_m2=(mins.Day_SSR+point*spans.Day_SSR)/3600,
                before='太阳辐射' if sign>0 else '相对湿度',after='相对湿度' if sign>0 else '太阳辐射',
                hits=len(hits),conditional_lo=ci[0],conditional_hi=ci[1],earlier=int(checks[0]),
                fewer_bins=int(checks[1]),more_bins=int(checks[2]),gas_model=int(checks[3]),opposite_supported=int(supported),
                stable=int(len(hits)>=80 and all(checks) and supported)))
    prefix='极差标准化' if bin_count==10 else f'极差标准化{bin_count}组'
    pd.DataFrame(curves).to_csv(EXPORT/f'{prefix}双曲线.csv',index=False,encoding='utf-8-sig')
    header = ['state','z','y','RH_equivalent','SSR_equivalent_W_m2','before','after','hits','conditional_lo',
              'conditional_hi','earlier','fewer_bins','more_bins','gas_model','opposite_supported','stable']
    results = pd.DataFrame(candidates,columns=header)
    if bin_count==10:
        results=results.rename(columns={'fewer_bins':'eight','more_bins':'twelve'})
    results.to_csv(EXPORT/f'{prefix}交点核验.csv',index=False,encoding='utf-8-sig')
    checks = pd.DataFrame(sensitivity)
    checks.to_csv(EXPORT/f'{prefix}分箱敏感性.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(audit).to_string(index=False))
    print(results.to_string(index=False))
    print(checks.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bins',type=int,choices=(10,20),default=10)
    main(parser.parse_args().bins)
