"""Audit signed SHAP zero crossings separately from between-factor dominance."""
from review_changsha_context_crossings import (
    OUT, COLUMNS, SHAP, MIN_DATES, MIN_ROWS, crossings, interval, np, pd, write_csv,
)


def signed_curve(frame, feature, count, refits=None, weights=None):
    z = frame[COLUMNS[feature]+'_z'].to_numpy()
    phi = frame[SHAP[feature]].to_numpy()
    edges = np.linspace(0.,1.,count+1)
    x = (edges[1:]+edges[:-1])/2
    bucket = np.searchsorted(edges[1:-1],z,side='right')
    supported = (z>=0)&(z<=1)
    dates = frame.Date.to_numpy()
    y = np.full(count,np.nan)
    simulations = np.full((0 if refits is None else len(refits),count),np.nan)
    for b in range(count):
        rows = (bucket==b)&supported
        if rows.sum()<MIN_ROWS or len(np.unique(dates[rows]))<MIN_DATES:
            continue
        y[b] = phi[rows].mean()
        if refits is not None:
            w = weights[:,rows]
            denominator = w.sum(axis=1)
            simulations[:,b] = (refits[:,rows,feature]*w).sum(axis=1) / np.where(denominator>0,denominator,np.nan)
    return x,y,simulations


def evidence(x, y, d, scans, n_refit):
    candidates = crossings(x,y)
    rows = []
    for i,(root,sign,left) in enumerate(candidates):
        lo,hi = root-.10,root+.10
        if i:
            lo = max(lo,(root+candidates[i-1][0])/2)
        if i+1<len(candidates):
            hi = min(hi,(root+candidates[i+1][0])/2)

        def match(options):
            return [z for z,side,_ in options if lo<=z<=hi and side==sign]

        draws = []
        for sim in d:
            values = match(crossings(x,sim))
            if values:
                draws.append(min(values,key=lambda z:abs(z-root)))
        lo95,hi95 = interval(np.asarray(draws),10)
        earlier,*alternate = [bool(match(series)) for series in scans]
        left_supported = interval(d[:,left]*-sign,int(.9*n_refit))[0]>0
        right_supported = interval(d[:,left+1]*sign,int(.9*n_refit))[0]>0
        rows.append(dict(z=root, after_sign='正' if sign>0 else '负', hits=len(draws),
                         refits=n_refit,conditional_low=lo95,conditional_high=hi95,
                         early_match=earlier, number_alternate_bin_matches=sum(alternate),
                         both_flanks=left_supported and right_supported,
                         stable=len(draws)>=.8*n_refit and earlier and all(alternate)
                                and left_supported and right_supported))
    return rows


def shoulder(holdout, earlier, pooled, feature, root, after, phis, weights):
    z_name, shap_name = COLUMNS[feature]+'_z', SHAP[feature]
    result={}
    for name, low, high, direction in [('left',root-.17,root-.05,-after),('right',root+.05,root+.17,after)]:
        members = holdout[z_name].between(max(0.,low),min(1.,high)).to_numpy()
        n_days = holdout.loc[members,'Date'].nunique()
        w = weights[:,members]
        denominator = w.sum(axis=1)
        bootstrap = (w*phis[:,members,feature]).sum(axis=1)/np.where(denominator>0,denominator,np.nan)
        lo,hi = interval(bootstrap,90)
        reference = earlier.loc[earlier[z_name].between(max(0.,low),min(1.,high)),shap_name]
        base = pooled.loc[members,shap_name].mean()
        ok = bool(members.sum()>=MIN_ROWS and n_days>=MIN_DATES and np.isfinite(lo+hi)
                  and (lo>0 if direction>0 else hi<0) and len(reference)>=MIN_ROWS
                  and reference.mean()*direction>0)
        result.update({f'{name}_mean': holdout.loc[members,shap_name].mean(), f'{name}_lo':lo,
                       f'{name}_hi':hi,f'{name}_n':members.sum(),f'{name}_dates':n_days,
                       f'{name}_earlier_mean':reference.mean(),f'{name}_pooled_mean':base,
                       f'{name}_passes':ok})
    return result


def main():
    limits = pd.read_csv(OUT/'极差标准化参数.csv').set_index('feature')
    test = pd.read_csv(OUT/'留出期逐站SHAP.csv',parse_dates=['Date'])
    earlier = pd.read_csv(OUT/'逐年验证SHAP.csv',parse_dates=['Date'])
    for frame in (test,earlier):
        for f in COLUMNS:
            a,b = limits.loc[f,['train_min','train_max']]
            frame[f+'_z'] = (frame[f]-a)/(b-a)
    pooled = pd.read_csv(OUT.parents[1]/'changsha_pm25_ozone_model_20261106/测试集_SHAP_weather_o3.csv',
                         parse_dates=['Date']).rename(columns=dict(zip(['相对湿度','太阳辐射'],SHAP)))
    keys = ['source_excel_row','Site','Date']
    pd.testing.assert_frame_equal(test[keys],pooled[keys],check_exact=True)
    with np.load(OUT/'block_refits.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['source_excel_row'],test.source_excel_row)
        phi,weights = archive['phi'],archive['weights']
    output, curve = [], []
    for state in range(1,5):
        use = test.state.eq(state).to_numpy()
        part = test[use]
        early = earlier[earlier.state.eq(state)]
        for f,column in enumerate(COLUMNS):
            x,y,sims = signed_curve(part,f,20,phi[:,use],weights[:,use])
            compare = [signed_curve(early,f,20),*[signed_curve(part,f,n) for n in (12,16,24)]]
            alt_roots = [crossings(xx,yy) for xx,yy,_ in compare]
            a,b = limits.loc[column,['train_min','train_max']]
            for j,z in enumerate(x):
                lo,hi = interval(sims[:,j],90)
                curve.append(dict(state=state,feature=column,z=z,raw_value=a+(b-a)*z,
                                  heldout=y[j],early=compare[0][1][j],lo95=lo,hi95=hi))
            for finding in evidence(x,y,sims,alt_roots,len(phi)):
                sign = 1 if finding['after_sign']=='正' else -1
                flanks = shoulder(part,early,pooled[use],f,finding['z'],sign,phi[:,use],weights[:,use])
                both = flanks['left_passes'] and flanks['right_passes']
                spread = [a+(b-a)*finding[p] for p in ('conditional_low','conditional_high')]
                sensitivity = (both and finding['hits']>=80 and finding['early_match']
                               and finding['number_alternate_bin_matches']==3)
                pooled_match = bool(flanks['left_pooled_mean']*sign<0 and flanks['right_pooled_mean']*sign>0)
                output.append(dict(state=state,feature=column,raw_value=a+(b-a)*finding['z'],**finding,
                                   conditional_raw_low=spread[0],conditional_raw_high=spread[1],
                                   **flanks, broader_support=sensitivity, pooled_direction_match=pooled_match))
    result = pd.DataFrame(output)
    write_csv(result,OUT/'各因子SHAP过零点_交叉核验.csv')
    write_csv(pd.DataFrame(curve),OUT/'各因子带符号SHAP曲线.csv')
    print(result.round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
