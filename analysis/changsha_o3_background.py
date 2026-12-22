"""Check ozone-stratified RH and solar attribution in the Changsha four contexts."""
import hashlib

from changsha_joint_weather_support import inputs
from changsha_paired_rh_solar import BASE, KEYS, MIN_BLOCKS, MIN_DATES, MIN_ROWS, block_draws
from fit_changsha_four_context_threshold import matrix
from model_changsha_pm25_ozone import (
    OUT as POOLED, SOURCE, TEST_START, design_matrix, json, load_records, np, pd, write_csv, xgb,
)


OUT = BASE / 'o3_background'
WINDOWS = [(30, 50), (50, 70), (70, 80), (80, 90), (90, 100)]
PERIODS = ['early', 'holdout', '2023', '2024']
CELL_ROWS = 12
CELL_DATES = 3


def split_ozone(frame, training):
    thresholds = (training.groupby('get_season').CO3.quantile([1/3, .5, 2/3])
                  .unstack().set_axis(['q33', 'median', 'q67'], axis=1))
    cuts = thresholds.reindex(frame.get_season).to_numpy()
    value = frame.CO3.to_numpy()
    median = value > cuts[:, 1]
    tails = np.select([value <= cuts[:, 0], value >= cuts[:, 2]], [0, 1], default=-1)
    return frame.assign(median_split=median.astype(int), tails=tails), thresholds


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator>0)


def boot_means(values, mask, locations, draws):
    ids = locations[mask]
    counts = np.bincount(ids, minlength=draws.shape[1])
    totals = np.stack([np.bincount(ids, weights=values[mask, j], minlength=draws.shape[1])
                       for j in range(values.shape[1])], axis=1)
    return divide(draws @ totals, (draws @ counts)[:, None])


def grouped_evidence(frame, eligible, grade, locations):
    """Find common support within each season and 5-percentage-point humidity interval."""
    local = frame.assign(index=np.arange(len(frame)), rh5=(np.minimum(frame.Day_RH, 99.999)//5)*5)
    detail, overlaps = [], []
    for (season, bin_low), chunk in local[eligible & (grade>=0)].groupby(['get_season', 'rh5']):
        keys = chunk['index'].to_numpy()
        indices = [keys[grade[keys]==k] for k in (0, 1)]
        counts = [len(idx) for idx in indices]
        dates = [frame.Date.iloc[idx].nunique() for idx in indices]
        match = min(counts)>=CELL_ROWS and min(dates)>=CELL_DATES
        detail.append(dict(season=season, rh5=bin_low, low_n=counts[0], high_n=counts[1],
                           low_dates=dates[0], high_dates=dates[1], overlap=int(match)))
        if match:
            overlaps.append(indices)
    masks = [np.isin(np.arange(len(frame)), np.concatenate([idx[k] for idx in overlaps]))
             if overlaps else np.zeros(len(frame), bool) for k in (0, 1)]
    n = [int(mask.sum()) for mask in masks]
    dates = [frame.Date[mask].nunique() for mask in masks]
    nblocks = [len(np.unique(locations[mask])) for mask in masks]
    enough = min(n)>=MIN_ROWS and min(dates)>=MIN_DATES and min(nblocks)>=MIN_BLOCKS
    return overlaps, detail, n, dates, nblocks, enough


def standardized(values, overlaps, locations, draws, refits=None, weights=None):
    """Average within strata, assigning both ozone groups the same overlap weights."""
    masses = np.asarray([min(len(i) for i in strata) for strata in overlaps], dtype=float)
    masses /= masses.sum()
    point, simulation, refitted = [], [], []
    for grade in (0, 1):
        means, boots, repl = [], [], []
        for stratum in overlaps:
            idx = stratum[grade]
            means.append(values[idx].mean(axis=0))
            select = np.isin(np.arange(len(values)), idx)
            boots.append(boot_means(values, select, locations, draws))
            if refits is not None:
                w = weights[:, idx]
                repl.append(divide((w*refits[:, idx]).sum(axis=1), w.sum(axis=1)))
        point.append(masses @ np.asarray(means))
        simulation.append(np.einsum('i,ijk->jk', masses, np.asarray(boots)))
        if refits is not None:
            refitted.append(masses @ np.asarray(repl))
    return np.asarray(point), np.asarray(simulation), np.asarray(refitted)


def interval(draws, min_draws):
    valid = draws[np.isfinite(draws)]
    lo, hi = np.quantile(valid, [.025, .975]) if len(valid)>=min_draws else [np.nan, np.nan]
    return lo, hi, len(valid)


def native_pairs(model, x):
    model.set_param({'nthread': 2, 'device': 'cuda'})
    dm = matrix(x)
    phi = model.predict(dm, pred_contribs=True)
    all_pairs = model.predict(dm, pred_interactions=True)
    np.testing.assert_allclose(all_pairs.sum(axis=2, dtype=float), phi, rtol=2e-5, atol=.003)
    rh, sun, ozone = x.columns.get_indexer(['Day_RH', 'Day_SSR', 'CO3'])
    pr, ps = all_pairs[:, rh, ozone], all_pairs[:, sun, ozone]
    np.testing.assert_allclose(pr, all_pairs[:, ozone, rh], rtol=2e-5, atol=.003)
    np.testing.assert_allclose(ps, all_pairs[:, ozone, sun], rtol=2e-5, atol=.003)
    total = np.abs(phi[:, rh])-np.abs(phi[:, sun])
    without_pair = np.abs(phi[:, rh]-pr)-np.abs(phi[:, sun]-ps)
    return np.column_stack([total, without_pair, total-without_pair, pr, ps, abs(pr), abs(ps)])


def interaction_table(holdout, primary, locations, draws, hold_values):
    records = load_records(SOURCE)
    design, specs, _ = design_matrix(records)
    test = records.Date.ge(TEST_START)
    pd.testing.assert_frame_equal(holdout[KEYS], records.loc[test, KEYS].reset_index(drop=True))
    x = design.loc[test, specs['weather_o3']].reset_index(drop=True)
    selected = holdout.Day_RH.between(80, 90, inclusive='left').to_numpy()
    columns = ['D', 'D_minus_o3_pairs', 'D_component_from_pairs', 'signed_RH_O3_pair',
               'signed_SSR_O3_pair', 'abs_RH_O3_pair', 'abs_SSR_O3_pair']
    output, details = [], []
    for mode in (1, 2):
        for state in range(1, 5):
            mask = selected & holdout.state.eq(state).to_numpy()
            path = POOLED/'模型/weather_o3.ubj' if mode==1 else BASE/f'stratified/context_{state}.ubj'
            model = xgb.Booster()
            model.load_model(path)
            result = native_pairs(model, x.loc[mask])
            legacy = np.abs(hold_values[mode-1][mask])
            np.testing.assert_allclose(result[:, 0], legacy[:, 0]-legacy[:, 1], rtol=2e-4, atol=.003)
            full = np.zeros((len(holdout), len(columns)))
            full[mask] = result
            details.append(holdout.loc[mask, KEYS].assign(state=state, model=mode,
                                                         **dict(zip(columns, result.T))))
            overlap = primary[state]
            if not overlap:
                continue
            point, sampling, _ = standardized(full, overlap, locations, draws)
            for name, estimates, sim in [('low', point[0], sampling[0]), ('high', point[1], sampling[1]),
                                         ('high_minus_low',point[1]-point[0],sampling[1]-sampling[0])]:
                for j, col in enumerate(columns):
                    lo, hi, valid = interval(sim[:, j], int(.9*len(draws)))
                    output.append(dict(model=mode, state=state, group=name, component=col,
                                       mean=estimates[j], lo95=lo, hi95=hi, valid_draws=valid))
    return pd.DataFrame(output), pd.concat(details, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    holdout, _, _, _, archived = inputs()
    labels = pd.read_csv(BASE/'四情景_逐站点日分组.csv', parse_dates=['Date'])
    training = labels[labels.period.eq('训练期')]
    holdout, frozen = split_ozone(holdout, training)
    earlier = pd.read_csv(BASE/'paired_rh_solar/滚动验证逐站点日SHAP.csv', parse_dates=['Date'])
    earlier = earlier.merge(labels[KEYS+['CO3']], on=KEYS, validate='one_to_one')
    assert len(earlier)==14289 and len(holdout)==7304
    early_splits, cuts = [], [frozen.reset_index().assign(fold='holdout')]
    for year, frame in earlier.groupby('custom_year'):
        fold, levels = split_ozone(frame, labels[labels.custom_year.lt(year)])
        early_splits.append(fold)
        cuts.append(levels.reset_index().assign(fold=str(year)))
    earlier = pd.concat(early_splits, ignore_index=True)
    write_csv(pd.concat(cuts, ignore_index=True), OUT/'O3训练期季节分界.csv')
    hold_values = [
        pd.read_csv(POOLED/'测试集_SHAP_weather_o3.csv')[['相对湿度', '太阳辐射']].to_numpy(),
        pd.read_csv(BASE/'stratified/留出期逐站SHAP.csv')[['RH_shap', 'SSR_shap']].to_numpy(),
    ]
    early_values = [earlier[[f'model{m}_rh', f'model{m}_solar']].to_numpy() for m in (1, 2)]
    results, detailed, primary = [], [], {}
    for period in PERIODS:
        source = earlier if period=='early' else holdout
        keep = source.custom_year.eq(int(period)).to_numpy() if period.isdecimal() else np.ones(len(source), bool)
        frame = source.loc[keep].reset_index(drop=True)
        locations, draws = block_draws(frame)
        paired = []
        for raw in early_values if period=='early' else hold_values:
            phi = np.abs(raw[keep].astype(float))
            paired.append(np.column_stack([phi, phi[:, 0]-phi[:, 1]]))
        if period=='holdout':
            primary_locations, primary_draws = locations, draws
        for split in ['median_split', 'tails']:
            grade = frame[split].to_numpy()
            for lo, hi in WINDOWS:
                inside = frame.Day_RH.between(lo, hi, inclusive='both' if hi==100 else 'left').to_numpy()
                for state in range(1, 5):
                    mask = inside & frame.state.eq(state).to_numpy()
                    overlap, detail, n, dates, nblocks, supported = grouped_evidence(frame, mask, grade, locations)
                    core = dict(period=period, split=split, rh_low=lo, rh_high=hi, state=state)
                    detailed.extend(dict(**core, **row) for row in detail)
                    if period=='holdout' and split=='median_split' and (lo, hi)==(80, 90):
                        primary[state] = overlap if supported else []
                    for m, value in enumerate(paired, start=1):
                        published = archived[m-1] if period=='holdout' else {}
                        row = dict(**core, model=m, supported=int(supported), strata=len(overlap))
                        for o, tag in enumerate(['low','high']):
                            group = mask & (grade==o)
                            row.update({tag+'_raw_n':int(group.sum()), tag+'_raw_dates':frame.Date[group].nunique(),
                                        tag+'_n':n[o], tag+'_dates':dates[o], tag+'_blocks':nblocks[o]})
                            if group.any():
                                row[tag+'_raw_D'] = value[group,2].mean()
                        if supported:
                            point, draws_stat, repl = standardized(value, overlap, locations, draws,
                                                                  published.get('refits'), published.get('weights'))
                            for o, tag in enumerate(['low','high']):
                                row.update({tag+'_rh':point[o,0], tag+'_solar':point[o,1],tag+'_D':point[o,2]})
                                a,b,k = interval(draws_stat[o,:,2],int(.9*len(draws)))
                                row.update({tag+'_lo':a,tag+'_hi':b,tag+'_valid':k})
                                if len(repl):
                                    a,b,k = interval(repl[o],90)
                                    row.update({tag+'_refit_lo':a,tag+'_refit_hi':b,tag+'_refit_valid':k})
                            a,b,k = interval(draws_stat[1,:,2]-draws_stat[0,:,2],int(.9*len(draws)))
                            row.update(diff=point[1,2]-point[0,2], diff_lo=a,diff_hi=b,diff_valid=k)
                            if len(repl):
                                a,b,k = interval(repl[1]-repl[0],90)
                                row.update(diff_refit_lo=a,diff_refit_hi=b,diff_refit_valid=k)
                        results.append(row)
        print(f'O3 分层配对完成 {period}', flush=True)
    result = pd.DataFrame(results)
    write_csv(result, OUT/'四情景_O3背景与配对贡献.csv')
    write_csv(pd.DataFrame(detailed), OUT/'O3分层_季节湿度共同支持.csv')
    print(result[(result.period=='holdout')&(result.split=='median_split')&(result.rh_low==80)]
          .reindex(columns=['model','state','supported','strata','low_raw_n','high_raw_n','low_n',
                            'high_n','low_D','high_D','diff','diff_lo','diff_hi','diff_refit_lo',
                            'diff_refit_hi']).round(4).to_string(index=False), flush=True)
    exact, detail = interaction_table(holdout, primary, primary_locations, primary_draws, hold_values)
    write_csv(exact, OUT/'湿度80至90_O3交互项核对.csv')
    write_csv(detail, OUT/'湿度80至90_逐站点日模型交互.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        data=SOURCE.name, input_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        records={'early':len(earlier), 'holdout':len(holdout)},
        primary='RH 80 to <90; state 2; seasonal training medians; exploratory reused holdout',
        exploratory_windows=WINDOWS, ozone_sensitivity='seasonal training tercile tails',
        standardized='within each season x five RH percentage points; common stratum weight min(n low,n high)',
        cell_support=dict(n=CELL_ROWS, days=CELL_DATES),
        group_support=dict(n=MIN_ROWS, days=MIN_DATES, blocks=MIN_BLOCKS),
        uncertainty='14 calendar-day blocks; archived refits for total SHAP, 2000 fixed model draws for interactions',
        native_pair='each is a single off-diagonal element within the factor attribution row; model unchanged',
    ), ensure_ascii=False, indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
