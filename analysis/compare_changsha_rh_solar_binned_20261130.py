"""Binned RH and radiation SHAP contrasts with date-block and refit uncertainty."""
from hashlib import sha256
import json

from changsha_rh_solar_percentiles import FACTORS, KEY, OOF, OUT, RAW, ROOT, STATES, TEST_START, joined, np, pd, roots
from changsha_factor_switch_boot import DEST as ARCHIVE


OUTPUT = ROOT / 'outputs/changsha_four_states_threshold_20261130/sensitivity'
ALTERNATIVE_MODEL = ROOT/'outputs/changsha_xgb_optimization_fixed_holdout/weather_history_SHAP.csv'
COUNTS = (8, 10, 12, 16, 20)
MAIN = 20
MIN_ROWS = 30
MIN_DATES = 10
MIN_BLOCKS = 4
REPEATS = 2000


def quantiles(data, minimum):
    finite = data[np.isfinite(data)]
    if len(finite) < minimum:
        return np.nan, np.nan
    return np.quantile(finite, [.025, .975])


def load():
    labels = pd.read_csv(STATES, parse_dates=['Date'])
    assert not labels.duplicated(KEY).any() and labels.Site.nunique() == 10
    training = labels.loc[labels.Date.lt(TEST_START), RAW]
    minimum, maximum = training.min(), training.max()
    assert len(training) == 28342 and (maximum > minimum).all()
    normalized = ((labels.set_index(KEY)[RAW]-minimum)/(maximum-minimum)).rename(
        columns={RAW[0]:'rh_z',RAW[1]:'ssr_z'})
    earlier = joined(OOF, labels).loc[lambda t: t.Date.lt(TEST_START)].reset_index(drop=True)
    dates = labels.Date.ge(TEST_START)
    validation = joined(OUT/'测试集_SHAP_weather_o3.csv', labels)
    alternate = joined(OUT/'测试集_SHAP_gases_o3.csv', labels)
    pd.testing.assert_frame_equal(validation[KEY],labels.loc[dates,KEY].reset_index(drop=True))
    pd.testing.assert_frame_equal(validation[KEY],alternate[KEY])
    assert len(validation)==7304 and len(earlier)==17670
    history = pd.read_csv(ALTERNATIVE_MODEL,parse_dates=['Date']).drop(columns='state')
    pd.testing.assert_frame_equal(validation[KEY],history[KEY])
    history['state'] = validation.state
    kmeans_labels = pd.read_csv(OUTPUT.parent/'四情景_逐站点日分组.csv',parse_dates=['Date'],
                               usecols=[*KEY,'state','state_kmeans'])
    pd.testing.assert_frame_equal(kmeans_labels[KEY+['state']],labels[KEY+['state']])
    alternative_kmeans = validation.drop(columns='state').merge(
        kmeans_labels[KEY+['state_kmeans']],on=KEY,validate='1:1').rename(columns={'state_kmeans':'state'})
    tables = [part.join(normalized,on=KEY,validate='1:1')
              for part in (earlier,validation,alternate,history,alternative_kmeans)]
    assert all(np.isfinite(part[['rh_z','ssr_z',*FACTORS]]).all().all() for part in tables)
    small_path = STATES.parent/'阈值重训中间结果.npz'
    with np.load(ARCHIVE/'weather_block_refits.npz') as full, np.load(small_path) as short:
        names = full['features'].tolist()
        refits = full['sh'][:,:,[names.index(name) for name in FACTORS]]
        weights = full['weights']
        np.testing.assert_array_equal(weights,short['weights'])
        np.testing.assert_allclose(refits,short['sh'],atol=.003,rtol=0.)
    assert refits.shape == (100,len(validation),2) and weights.shape == refits.shape[:2]
    day_groups = tables[1].groupby('Date').indices
    for selector in day_groups.values():
        assert np.equal(weights[:,selector],weights[:,selector[:1]]).all()
    return (*tables, refits, weights, minimum, maximum, small_path)


def block_indices(table, length):
    day = table.Date
    year = day.dt.year - day.dt.month.lt(3).astype(int)
    quarter = (day.dt.month-3)%12//3
    start = pd.to_datetime(dict(year=year, month=3+3*quarter, day=1))
    return pd.DataFrame(dict(year=year,quarter=quarter,block=(day-start).dt.days//length))


def design(table, length, seed):
    key = block_indices(table,length)
    block_id = key.groupby(['year','quarter','block']).ngroup().to_numpy()
    allocate = key.assign(code=block_id).groupby(['year','quarter']).code.unique()
    weights = np.zeros((REPEATS,block_id.max()+1),dtype=float)
    rng = np.random.default_rng(seed)
    for ids in allocate:
        weights[:,ids] = rng.multinomial(len(ids),[1./len(ids)]*len(ids),size=REPEATS)
    return weights, block_id


def two_curves(frame, nbin, sample, values=None, sample_weights=None, form='magnitude', equal_date=False):
    edges = np.linspace(0.,1.,nbin+1)
    centers = (edges[:-1]+edges[1:])/2.
    rw, ids = sample
    magnitudes = frame[FACTORS].to_numpy()
    if form=='magnitude':
        magnitudes = abs(magnitudes)
    nrefit = 0 if values is None else len(values)
    mean = np.full((nbin,2),np.nan)
    count = np.zeros((nbin,2),dtype=int)
    days = count.copy()
    support = count.copy()
    simulation = np.full((len(rw),nbin,2),np.nan)
    model_sim = np.full((nrefit,nbin,2),np.nan)
    for j,field in enumerate(('rh_z','ssr_z')):
        x = frame[field].to_numpy()
        window = np.searchsorted(edges[1:-1],x,side='right')
        for i in range(nbin):
            match = (window==i)&(x>=0.)&(x<=1.)
            dates = frame.loc[match,'Date']
            selected = ids[match]
            count[i,j],days[i,j],support[i,j] = match.sum(),dates.nunique(),np.unique(selected).size
            if count[i,j]<MIN_ROWS or days[i,j]<MIN_DATES or support[i,j]<MIN_BLOCKS:
                continue
            weight = np.ones(match.sum())
            if equal_date:
                weight = 1./dates.map(dates.value_counts()).to_numpy()
            measurement = magnitudes[match,j]
            mean[i,j] = np.average(measurement,weights=weight)
            totals = np.bincount(selected,weights=weight,minlength=rw.shape[1])
            totals_y = np.bincount(selected,weights=weight*measurement,minlength=rw.shape[1])
            denominator = rw@totals
            simulation[:,i,j] = (rw@totals_y)/np.where(denominator>0.,denominator,np.nan)
            if nrefit:
                v = abs(values[:,match,j]) if form=='magnitude' else values[:,match,j]
                w = sample_weights[:,match]*weight
                denominator = w.sum(axis=1)
                model_sim[:,i,j] = (v*w).sum(axis=1)/np.where(denominator>0.,denominator,np.nan)
    return centers,mean,simulation,model_sim,count,days,support


def summarize(curves, state, nbin, period, form):
    grid, mean, simulation, model_sim, count, days, support = curves
    diff = mean[:,0]-mean[:,1]
    basic = []
    for i,z in enumerate(grid):
        rh_interval = quantiles(simulation[:,i,0],REPEATS*.95)
        solar_interval = quantiles(simulation[:,i,1],REPEATS*.95)
        difference_interval = quantiles(simulation[:,i,0]-simulation[:,i,1],REPEATS*.95)
        refit_interval = quantiles(model_sim[:,i,0]-model_sim[:,i,1],95)
        basic.append(dict(state=state,bins=nbin,period=period,form=form,z=z,
            RH=mean[i,0],SSR=mean[i,1],rh_n=count[i,0],ssr_n=count[i,1],
            rh_days=days[i,0],ssr_days=days[i,1],rh_blocks=support[i,0],ssr_blocks=support[i,1],
            rh_lo=rh_interval[0],rh_hi=rh_interval[1],ssr_lo=solar_interval[0],ssr_hi=solar_interval[1],
            diff=diff[i],diff_lo=difference_interval[0],diff_hi=difference_interval[1],
            refit_diff_lo=refit_interval[0],refit_diff_hi=refit_interval[1]))
    return basic, roots(grid,diff)


def match(reps, direction, low, high):
    return [p for _,d,p in reps if d==direction and low<=p<=high]


def candidate_details(curve, observed, scans, state, minimum, maximum):
    grid, _, simulation, refits, *_ = curve
    date_diff = simulation[:,:,0]-simulation[:,:,1]
    refit_diff = refits[:,:,0]-refits[:,:,1]
    date_roots = [roots(grid,v) for v in date_diff]
    refit_roots = [roots(grid,v) for v in refit_diff]
    results = []
    for i,direction,point in observed:
        low,high = max(0.,point-.10),min(1.,point+.10)
        neighbors = [z for _,d,z in observed if d==direction and z!=point]
        if neighbors:
            low = max([low,*[(z+point)/2 for z in neighbors if z<point]])
            high = min([high,*[(z+point)/2 for z in neighbors if z>point]])
        checked = {label:bool(match(options,direction,low,high)) for label,options in scans.items()}
        date_hits = [min(found,key=lambda v:abs(v-point)) for r in date_roots if (found:=match(r,direction,low,high))]
        model_hits = [min(found,key=lambda v:abs(v-point)) for r in refit_roots if (found:=match(r,direction,low,high))]
        date_ci = quantiles(np.asarray(date_hits),1)
        model_ci = quantiles(np.asarray(model_hits),1)
        date_flanks = all(quantiles(v,REPEATS*.95)[0]>0. for v in (-direction*date_diff[:,i],direction*date_diff[:,i+1]))
        refit_flanks = all(quantiles(v,95)[0]>0. for v in (-direction*refit_diff[:,i],direction*refit_diff[:,i+1]))
        equivalent = minimum+point*(maximum-minimum)
        stable = len(date_hits)>=.8*REPEATS and len(model_hits)>=80 and date_flanks and refit_flanks
        stable &= all(checked.values())
        results.append(dict(state=state,z=point,direction=int(direction),
            before='SSR' if direction>0 else 'RH',after='RH' if direction>0 else 'SSR',
            RH_equivalent=equivalent[RAW[0]],SSR_equivalent_original=equivalent[RAW[1]],
            date_hit_rate=len(date_hits)/REPEATS,date_conditional_lo=date_ci[0],date_conditional_hi=date_ci[1],
            refit_hit_rate=len(model_hits)/100,refit_conditional_lo=model_ci[0],refit_conditional_hi=model_ci[1],
            date_flanks=int(date_flanks),refit_flanks=int(refit_flanks),stable=int(stable),**checked))
    return results


def shared_observations(frame):
    """Record whether RH and solar actually occupy the same normalized bin on a row."""
    bins = np.linspace(0.,1.,MAIN+1)
    output = []
    for state,sub in frame.groupby('state'):
        eligible = sub.rh_z.between(0,1) & sub.ssr_z.between(0,1)
        x,y = [np.searchsorted(bins[1:-1],sub[key],side='right') for key in ('rh_z','ssr_z')]
        for i in range(MAIN):
            shared = sub.loc[eligible & (x==i) & (y==i)]
            output.append(dict(state=state,z=(bins[i]+bins[i+1])/2,station_days=len(shared),
                               dates=shared.Date.nunique()))
    return pd.DataFrame(output)


def main():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    earlier,test,alternate,history,kmeans,refits,refit_weights,minimum,maximum,source = load()
    plans = [(f'test_{count}',test,count,14) for count in COUNTS]
    plans += [('test_20_l7',test,20,7),
             ('test_20_l28',test,20,28),('earlier_20',earlier,20,14),('other_xgb_20',alternate,20,14),
             ('weather_history_20',history,20,14),('alternative_kmeans_20',kmeans,20,14),
             ('first_year_20',test.loc[test.Date.lt(pd.Timestamp(2024,3,1))],20,14),
             ('last_year_20',test.loc[test.Date.ge(pd.Timestamp(2024,3,1))],20,14),
             ('equal_date_20',test,20,14)]
    extrapolation = []
    for name, period in [('test',test),('earlier',earlier)]:
        for state in range(1,5):
            sub = period.loc[period.state.eq(state)]
            extrapolation.append(dict(period=name,state=state,n=len(sub),dates=sub.Date.nunique(),
                rh_outside=int((~sub.rh_z.between(0,1)).sum()),ssr_outside=int((~sub.ssr_z.between(0,1)).sum())))
    pd.DataFrame(extrapolation).to_csv(OUTPUT/'分组样本与标准化越界记录.csv',index=False,encoding='utf-8-sig')
    shared_observations(test).to_csv(OUTPUT/'实际同箱站点日记录.csv',index=False,encoding='utf-8-sig')
    audit = dict(training_rows=28342,holdout_rows=len(test),earlier_oof_rows=len(earlier),
                 earlier_range=[str(earlier.Date.min().date()),str(earlier.Date.max().date())],
                 minimum=minimum.to_dict(),maximum=maximum.to_dict(),primary_bins=MAIN,
                 min_observations=MIN_ROWS,min_dates=MIN_DATES,min_blocks=MIN_BLOCKS,
                 bootstrap='2000 paired resamples of whole dated station blocks, stratified year and season',
                 archived_refits='100 archived fixed-parameter XGB date-block refits and independent held-out date blocks',
                 archived_refits_path=str(source.relative_to(ROOT)),archived_sha256=sha256(source.read_bytes()).hexdigest(),
                 threshold_rule='80% matched same-direction crossings in each resample, signs supported on both flanks, '
                 'consistent across main bin counts, weightings and periods',
                 note='The shared scale compares each variable at its own normalized level. Equivalent raw values need not co-occur.')
    (OUTPUT/'分箱与重抽样设置.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    ranking=[]
    for name,frame in [('weather_o3',test),('gases_o3',alternate),('weather_history',history)]:
        columns = [column for column in frame.columns[frame.columns.get_loc('近地面风速'):]
                   if column not in {'基准预测','state','rh_z','ssr_z'}]
        for group,part in frame.groupby('state'):
            importance=part[columns].abs().mean().sort_values(ascending=False)
            ranking.extend(dict(model=name,state=group,station_days=len(part),rank=rank,feature=feature,
                                 mean_abs_shap=value,mean_signed_shap=part[feature].mean())
                           for rank,(feature,value) in enumerate(importance.items(),1))
    pd.DataFrame(ranking).to_csv(OUTPUT/'四情景_SHAP贡献排名.csv',index=False,encoding='utf-8-sig')
    full_rows, sens, candidates = [], [], []
    for state in range(1,5):
        detected, main_curve = {}, None
        for name,source_frame,nbin,length in plans:
            selected = source_frame.state.eq(state).to_numpy()
            frame = source_frame.loc[selected].reset_index(drop=True)
            sample = design(frame,length,20261130+state*100+length)
            is_main = name=='test_20'
            curve = two_curves(frame,nbin,sample,refits[:,selected] if is_main else None,
                               refit_weights[:,selected] if is_main else None,equal_date=name=='equal_date_20')
            rows, found = summarize(curve,state,nbin,name,'magnitude')
            full_rows.extend(rows)
            detected[name] = found
            d = curve[1][:,0]-curve[1][:,1]
            supported_RH = sum(row['diff_lo']>0 for row in rows)
            supported_SSR = sum(row['diff_hi']<0 for row in rows)
            sens.append(dict(state=state,plan=name,bins=nbin,block_length=length,compared=int(np.isfinite(d).sum()),
                rh_higher=int((d>0).sum()),ssr_higher=int((d<0).sum()),rh_sign_supported=supported_RH,
                ssr_sign_supported=supported_SSR,roots=' '.join(f'{z:.6f}' for _,_,z in found)))
            if is_main:
                main_curve = curve
                signed = two_curves(frame,nbin,sample,refits[:,selected],refit_weights[:,selected],form='signed')
                full_rows.extend(summarize(signed,state,nbin,name,'signed')[0])
        observed = detected.pop('test_20')
        candidates.extend(candidate_details(main_curve,observed,detected,state,minimum,maximum))
    detail = pd.DataFrame(full_rows)
    detail.to_csv(OUTPUT/'极差标准化_各方案分箱曲线.csv',index=False,encoding='utf-8-sig')
    detail.loc[detail.period.eq('test_20')].to_csv(OUTPUT/'极差标准化_主图分箱数据.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sens).to_csv(OUTPUT/'极差标准化_敏感性.csv',index=False,encoding='utf-8-sig')
    res = pd.DataFrame(candidates)
    res.to_csv(OUTPUT/'极差标准化_候选交点核验.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(sens).to_string(index=False),flush=True)
    print(res.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
