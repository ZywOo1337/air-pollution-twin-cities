"""Compare paired humidity and solar SHAP under ventilation strata alone."""
from changsha_joint_weather_support import KEYS, MIN_BLOCKS, MIN_DATES, MIN_ROWS
from changsha_paired_rh_solar import BASE, POOLED, block_draws, percentile, weighted_ratio
from model_changsha_pm25_ozone import ROOT, json, np, pd, write_csv


OUT = ROOT/'outputs/changsha_manuscript_review/day_ahead/threshold_evidence/ventilation_only'
STRATA = ['Site', 'get_season', 'custom_year']
VENTILATION = ['较差', '较好']
MIN_STRATUM_ROWS = 3


def inputs():
    source = pd.read_csv(BASE/'四情景_逐站点日分组.csv', parse_dates=['Date'])
    hold = source[source.period.eq('留出期')].reset_index(drop=True)
    pooled = pd.read_csv(POOLED/'测试集_SHAP_weather_o3.csv', parse_dates=['Date'])
    pd.testing.assert_frame_equal(hold[KEYS], pooled[KEYS])
    hold = hold.assign(rh_shap=pooled['相对湿度'], solar_shap=pooled['太阳辐射'])
    early = pd.read_csv(BASE/'paired_rh_solar/滚动验证逐站点日SHAP.csv', parse_dates=['Date'])
    assert len(hold) == 7304 and len(early) == 14289
    early = early.rename(columns=dict(model1_rh='rh_shap', model1_solar='solar_shap'))
    for frame in (early, hold):
        frame['vent'] = frame.state.le(2).astype(int)
        frame['paired_difference'] = frame.rh_shap.abs() - frame.solar_shap.abs()
    np.testing.assert_array_equal(hold.vent.eq(1), hold.VC10.ge(hold.vc50))
    return early, hold


def simulation(part, indices, draws):
    loc = indices[part.index]
    n = np.bincount(loc, minlength=draws.shape[1])
    total = np.bincount(loc, weights=part.paired_difference, minlength=draws.shape[1])
    return weighted_ratio(draws @ total, draws @ n)


def common_strata(part):
    weights = part.groupby(STRATA+['vent'], observed=True).size().unstack(fill_value=0)
    if not {0, 1}.issubset(weights.columns):
        return iter(())
    support = weights.index[weights[[0, 1]].min(axis=1).ge(MIN_STRATUM_ROWS)]
    return (group for key, group in part.groupby(STRATA, observed=True) if key in support)


def evaluate(frame, window, edges):
    valid = frame[['Day_RH','rh_shap','solar_shap']].notna().all(axis=1) & frame.Day_RH.between(0, 100)
    frame = frame[valid].reset_index(drop=True)
    ids, draws = block_draws(frame)
    rows, resamples = [], []
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        eligible = frame.Day_RH.ge(low) & (frame.Day_RH.le(high) if high==100 else frame.Day_RH.lt(high))
        raw = frame[eligible]
        groups = list(common_strata(raw))
        for category, name in enumerate(VENTILATION):
            unweighted = raw[raw.vent.eq(category)]
            shared = [g[g.vent.eq(category)] for g in groups]
            for method, chunks in [('站点日等权',[unweighted]), ('同站同季同年等权',shared)]:
                if not chunks or unweighted.empty:
                    continue
                subset = pd.concat(chunks)
                n, dates, blocks = len(subset), subset.Date.nunique(), len(np.unique(ids[subset.index]))
                supported = n>=MIN_ROWS and dates>=MIN_DATES and blocks>=MIN_BLOCKS
                values = [g[['rh_shap', 'solar_shap']].abs().mean().to_numpy() for g in chunks]
                rh, solar = np.mean(values, axis=0)
                simulated = np.full(len(draws), np.nan)
                if supported:
                    estimates = np.vstack([simulation(g, ids, draws) for g in chunks])
                    defined = np.isfinite(estimates).sum(axis=0)
                    simulated = weighted_ratio(np.nansum(estimates, axis=0), defined)
                lo, hi = percentile(simulated, .98*len(draws))
                row = dict(period=window,method=method,ventilation=name,bin=i+1,low_RH=low,high_RH=high,
                           n=n,dates=dates,blocks=blocks,strata=subset.groupby(STRATA).ngroups,
                           rh_abs=rh,solar_abs=solar,delta=rh-solar,lo95=lo,hi95=hi,supported=supported)
                rows.append(row)
                resamples.append(simulated)
    table = pd.DataFrame(rows)
    table['sim_lo'], table['sim_hi'] = np.nan, np.nan
    for _, estimands in table.groupby('method'):
        supported = estimands.index[estimands.lo95.notna()]
        if not len(supported):
            continue
        simulations = np.vstack([resamples[j] for j in supported])
        point = table.loc[supported,'delta'].to_numpy()
        se = np.nanstd(simulations, axis=1, ddof=1)
        assert (se > 0).all()
        critical = np.nanquantile(np.nanmax(np.abs((simulations-point[:,None])/se[:,None]), axis=0), .95)
        table.loc[supported,'sim_lo'] = point-critical*se
        table.loc[supported,'sim_hi'] = point+critical*se
    return table


def adjacent(table):
    rows = []
    for (period,method,vent), group in table.groupby(['period','method','ventilation']):
        group = group[group.supported].sort_values('bin')
        for a,b in zip(group.itertuples(), group.iloc[1:].itertuples()):
            if b.bin!=a.bin+1 or a.delta*b.delta>=0:
                continue
            passes = (a.sim_hi<0 and b.sim_lo>0) or (a.sim_lo>0 and b.sim_hi<0)
            rows.append(dict(period=period,method=method,ventilation=vent,boundary_RH=a.high_RH,
                             delta_left=a.delta,delta_right=b.delta,simultaneous_switch=passes))
    return pd.DataFrame(rows,columns=['period','method','ventilation','boundary_RH',
                                      'delta_left','delta_right','simultaneous_switch'])


def main():
    early,hold = inputs()
    OUT.mkdir(parents=True,exist_ok=True)
    views = [('2019–2022',early), ('2023–2024',hold),
             *((str(year), part) for year,part in hold.groupby('custom_year'))]
    bins = [('每10个百分点', np.arange(0,101,10)), ('每5个百分点',np.arange(0,101,5))]
    result = []
    switches = []
    for name,edges in bins:
        all_times = [evaluate(frame,window,edges) for window,frame in views]
        full = pd.concat(all_times,ignore_index=True)
        switches.append(adjacent(full).assign(binning=name))
        result.append(full.assign(binning=name))
    table = pd.concat(result,ignore_index=True)
    changes = pd.concat(switches,ignore_index=True)
    write_csv(table, OUT/'仅按通风_湿度与辐射配对贡献.csv')
    write_csv(changes, OUT/'仅按通风_相邻区间方向切换.csv')
    details = dict(models='Pooled XGBoost with RH, SSR and O3. Archived time-out station-day SHAP.',
                   strata='Only historical station-season ventilation median. Target PM2.5 is not used to form groups.',
                   contrast='Same station-day paired |SHAP_RH| minus |SHAP_SSR|.',
                   standardization='Within each RH bin, equal weights for same site-season-study-year containing >=3 rows per ventilation stratum.',
                   bootstrap='2,000 14-day calendar blocks within year-season; both ventilation strata share date draws.',
                   interval='Simultaneous 95% max standardized-error bands across retained bins and ventilation groups, separately by period, binning, and estimator.',
                   bootstrap_condition='Both model and stratum eligibility fixed at the archive values.',
                   comparability='Within RH bin; observed radiation distributions may still differ by ventilation.')
    (OUT/'protocol.json').write_text(json.dumps(details,ensure_ascii=False,indent=2), encoding='utf-8')
    print(table.query('binning == "每10个百分点" and supported')[['period','method','ventilation','low_RH','n','delta','sim_lo','sim_hi']].round(3).to_string(index=False),flush=True)
    print(changes.round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
