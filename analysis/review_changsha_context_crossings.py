"""Check two-curve crossings after separately fitting the four Changsha contexts."""
from model_changsha_pm25_ozone import ROOT, SOURCE, TEST_START, write_csv, load_records, np, pd


OUT = ROOT / 'outputs/changsha_four_states_threshold_20261130/stratified'
COLUMNS = ['Day_RH','Day_SSR']
SHAP = ['RH_shap','SSR_shap']
PRIMARY_BINS = 20
BIN_CHECKS = (12,16,24)
MIN_ROWS, MIN_DATES = 30,10


def interval(draws, minimum):
    value = draws[np.isfinite(draws)]
    return np.quantile(value,[.025,.975]) if len(value)>=minimum else (np.nan,np.nan)


def bins_and_values(frame, count, mode='independent', boot=None, weights=None):
    edges = np.linspace(0.,1.,count+1)
    centers = (edges[1:] + edges[:-1]) / 2
    means = np.full((count,2),np.nan)
    means_signed = means.copy()
    frac = means.copy()
    ns = np.zeros_like(means,dtype=int)
    nd = ns.copy()
    dates = frame.Date.to_numpy()
    coordinates = frame[['RH_z','SSR_z']].to_numpy()
    signed = frame[SHAP].to_numpy()
    magnitudes = np.abs(signed)
    simulations = np.full((0 if boot is None else len(boot),count,2),np.nan)
    paired = (np.abs(coordinates[:,0]-coordinates[:,1])<=.10) & np.all((coordinates>=0)&(coordinates<=1),axis=1)
    diagonal = coordinates.mean(axis=1)
    for j in range(2):
        z = coordinates[:,j] if mode=='independent' else diagonal
        support = ((z>=0)&(z<=1)) if mode=='independent' else paired
        index = np.searchsorted(edges[1:-1],z,side='right')
        for b in range(count):
            where = (index==b)&support
            ns[b,j] = where.sum()
            nd[b,j] = len(np.unique(dates[where]))
            if ns[b,j]<MIN_ROWS or nd[b,j]<MIN_DATES:
                continue
            means[b,j] = magnitudes[where,j].mean()
            means_signed[b,j] = signed[where,j].mean()
            frac[b,j] = np.mean(signed[where,j]>0)
            if boot is not None:
                w = weights[:,where]
                total = w.sum(axis=1)
                simulations[:,b,j] = (w*np.abs(boot[:,where,j])).sum(axis=1)/np.where(total>0,total,np.nan)
    return centers,means,simulations,ns,nd,means_signed,frac


def crossings(x,y):
    items=[]
    for i in range(len(y)-1):
        a,b=y[i:i+2]
        if np.isfinite(a*b) and a*b<0:
            root = x[i] - a*(x[i+1]-x[i])/(b-a)
            items.append((root,int(np.sign(b)),i))
    return items


def main():
    file = OUT/'block_refits.npz'
    early = pd.read_csv(OUT/'逐年验证SHAP.csv',parse_dates=['Date'],float_precision='round_trip')
    test = pd.read_csv(OUT/'留出期逐站SHAP.csv',parse_dates=['Date'],float_precision='round_trip')
    assert len(test)==7304 and test.Site.nunique()==10
    records = load_records(SOURCE)
    train = records.loc[records.Date.lt(TEST_START),COLUMNS]
    mn, mx = train.min().to_numpy(),train.max().to_numpy()
    width = mx-mn
    assert np.all(width>0)
    for cohort in (early,test):
        cohort[['RH_z','SSR_z']] = (cohort[COLUMNS].to_numpy()-mn)/width
    with np.load(file,allow_pickle=False) as boot:
        np.testing.assert_array_equal(boot['source_excel_row'],test.source_excel_row)
        np.testing.assert_array_equal(boot['state'],test.state)
        phis,weights = boot['phi'],boot['weights']
    assert phis.shape==(100,len(test),2) and weights.shape==phis.shape[:2]
    minimum = int(np.ceil(.90*len(phis)))
    curves, roots, support, direction = [], [], [], []
    for s in range(1,5):
        is_state = test.state.eq(s).to_numpy()
        sub = test[is_state]
        b,w = phis[:,is_state],weights[:,is_state]
        ref = early[early.state.eq(s)]
        by_setting = {}
        for setting, part, count, mode in [
            ('主分析',sub,PRIMARY_BINS,'independent'), ('早期逐年',ref,PRIMARY_BINS,'independent'),
            ('同站点日配对',sub,PRIMARY_BINS,'paired'),
            *[(f'{k}等宽组',sub,k,'independent') for k in BIN_CHECKS],
            *[(str(y),ref[ref.explanation_year.eq(y)],PRIMARY_BINS,'independent') for y in range(2019,2023)],
        ]:
            x,m,sim,n,days,signed,frac = bins_and_values(part,count,mode,b if setting in ('主分析','同站点日配对') else None,
                                                         w if setting in ('主分析','同站点日配对') else None)
            diff = m[:,0]-m[:,1]
            d = sim[:,:,0]-sim[:,:,1]
            found = crossings(x,diff)
            by_setting[setting] = (x,m,d,found)
            support.append(dict(state=s, analysis=setting, n=len(part), n_dates=part.Date.nunique(),
                                common_bins=int(np.isfinite(diff).sum()), RH_gt=int((diff>0).sum()),
                                SSR_gt=int((diff<0).sum()),
                                crossing_locations=','.join(f'{z:.5f}' for z,_,_ in found)))
            if setting not in ('主分析','同站点日配对'):
                continue
            for j,center in enumerate(x):
                rlo,rhi=interval(sim[:,j,0],minimum)
                slo,shi=interval(sim[:,j,1],minimum)
                dlo,dhi=interval(d[:,j],minimum)
                curves.append(dict(state=s,analysis=setting,bins=count,form='magnitude',z=center,RH=m[j,0],SSR=m[j,1],
                                   rh_n=n[j,0],ssr_n=n[j,1],rh_days=days[j,0],ssr_days=days[j,1],
                                   rh_lo=rlo,rh_hi=rhi,ssr_lo=slo,ssr_hi=shi,diff_lo=dlo,diff_hi=dhi))
                direction.append(dict(state=s,analysis=setting,z=center,RH_mean_signed=signed[j,0],
                                      SSR_mean_signed=signed[j,1],RH_positive_share=frac[j,0],
                                      SSR_positive_share=frac[j,1],rh_n=n[j,0],ssr_n=n[j,1]))
        for setting in ('主分析','同站点日配对'):
            x,m,d,reported=by_setting[setting]
            for j,(root,sign,at) in enumerate(reported):
                lower,upper=root-.10,root+.10
                if j:
                    lower=max(lower,(root+reported[j-1][0])/2)
                if j+1<len(reported):
                    upper=min(upper,(root+reported[j+1][0])/2)

                def matched(options):
                    return [z for z,side,_ in options if sign==side and lower<=z<=upper]

                hits=[]
                for trial in d:
                    values=matched(crossings(x,trial))
                    if values:
                        hits.append(min(values,key=lambda z:abs(z-root)))
                flank_left=interval(-sign*d[:,at],minimum)[0]>0
                flank_right=interval(sign*d[:,at+1],minimum)[0]>0
                reproducible=[bool(matched(by_setting[tag][3])) for tag in ('早期逐年',*[f'{k}等宽组' for k in BIN_CHECKS])]
                lo,hi=interval(np.asarray(hits),10)
                stable=(setting=='主分析' and len(hits)>=80 and flank_left and flank_right and all(reproducible))
                roots.append(dict(state=s,analysis=setting,z=root,RH_original=mn[0]+root*width[0],
                                  SSR_original=mn[1]+root*width[1],after='RH' if sign>0 else 'SSR',
                                  bootstrap_hits=len(hits),refits=len(phis),conditional_lo=lo,conditional_hi=hi,
                                  left_distinguishable=flank_left,right_distinguishable=flank_right,
                                  early_match=reproducible[0],bins_match=all(reproducible[1:]),stable=stable))
    parameters=pd.DataFrame(curves)
    write_csv(parameters,OUT/'四情景单独模型_双曲线.csv')
    write_csv(parameters.loc[parameters.analysis.eq('主分析')],OUT/'四情景单独模型_主图分箱.csv')
    write_csv(pd.DataFrame(direction),OUT/'四情景单独模型_SHAP方向.csv')
    write_csv(pd.DataFrame(support),OUT/'四情景单独模型_分箱与时间敏感性.csv')
    summary=pd.DataFrame(roots,columns=['state','analysis','z','RH_original','SSR_original','after',
                                      'bootstrap_hits','refits','conditional_lo','conditional_hi',
                                      'left_distinguishable','right_distinguishable','early_match','bins_match','stable'])
    write_csv(summary,OUT/'四情景单独模型_候选交点.csv')
    write_csv(pd.DataFrame(dict(feature=COLUMNS,train_min=mn,train_max=mx,
                               outside_holdout=((test[COLUMNS].to_numpy()<mn)|(test[COLUMNS].to_numpy()>mx)).sum(axis=0))),
              OUT/'极差标准化参数.csv')
    print(pd.DataFrame(support).query('analysis in ["主分析","同站点日配对","早期逐年"]').to_string(index=False),flush=True)
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
