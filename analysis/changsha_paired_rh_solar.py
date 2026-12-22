"""Validate RH/solar contribution switches on paired station-days across time."""
import hashlib

from changsha_joint_weather_support import KEYS, MIN_BLOCKS, MIN_DATES, MIN_ROWS, inputs
from fit_changsha_four_context_threshold import blocks, contexts, matrix, native_shap
from model_changsha_pm25_ozone import (
    OUT as POOLED, ROOT, SOURCE, design_matrix, json, load_records, np, pd, write_csv, xgb,
)


BASE = ROOT / 'outputs/changsha_four_states_threshold_20261130'
OUT = BASE / 'paired_rh_solar'
REPEATS = 2000
SEED = 42026
YEARS = range(2019, 2023)


def early_predictions():
    data = load_records(SOURCE)
    data['VC10'] = data.Wind_speed * data.Day_BLH
    feature, specs, _ = design_matrix(data)
    predictors = feature[specs['weather_o3']]
    chosen = json.loads((POOLED / '建模元数据.json').read_text(encoding='utf-8'))['models']['weather_o3']
    pooled_config = dict(chosen['parameters'], nthread=3)
    pooled_rounds = chosen['selection']['rounds']
    source = pd.read_csv(BASE / 'stratified/逐年验证SHAP.csv', parse_dates=['Date'])
    outputs = []
    for year in YEARS:
        cutoff = pd.Timestamp(year, 3, 1)
        fit = data.Date.lt(cutoff)
        held = data.Date.ge(cutoff) & data.Date.lt(pd.Timestamp(year + 1, 3, 1))
        fold = data.loc[held, [*KEYS, 'custom_year', 'get_season', 'Day_RH', 'Day_SSR']].reset_index(drop=True)
        archive = source[source.explanation_year.eq(year)].reset_index(drop=True)
        pd.testing.assert_frame_equal(fold[KEYS], archive[KEYS])
        labels = contexts(data, fit.to_numpy())[held]
        np.testing.assert_array_equal(labels, archive.state)
        model = xgb.train(pooled_config, matrix(predictors.loc[fit], data.CPM[fit]),
                          num_boost_round=pooled_rounds)
        _, phi, _ = native_shap(model, matrix(predictors.loc[held]), list(predictors.columns), 'cuda')
        outputs.append(fold.assign(
            state=labels, model1_rh=phi[:, 0], model1_solar=phi[:, 1],
            model2_rh=archive.RH_shap, model2_solar=archive.SSR_shap,
        ))
        print(f'滚动验证 SHAP 已核对并计算 {year}—{year+1}', flush=True)
    return pd.concat(outputs, ignore_index=True)


def block_draws(frame):
    strata = blocks(frame)
    indices = np.empty(len(frame), int)
    counts = []
    rng = np.random.default_rng(SEED)
    for group in strata:
        size = len(group)
        sampled = rng.integers(size, size=(REPEATS, size))
        for part, rows in enumerate(group):
            indices[rows] = len(counts)
            counts.append((sampled == part).sum(axis=1))
    return indices, np.stack(counts, axis=1)


def percentile(values, minimum):
    useful = values[np.isfinite(values)]
    return np.quantile(useful, [.025, .975]) if len(useful) >= minimum else [np.nan, np.nan]


def weighted_ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=denominator > 0)


def summarize(frame, values, weights, refits, metric, edges, period, model, scheme, location, draw):
    rows = []
    simulations = []
    grade = np.searchsorted(edges[1:-1], metric, side='right')
    inside = np.isfinite(metric) & (metric >= edges[0]) & (metric <= edges[-1])
    inside &= frame.Day_RH.between(0, 100).to_numpy()
    day = frame.Date.to_numpy()
    absolute = np.abs(np.asarray(values, dtype=np.float64))
    delta = absolute[:, 0] - absolute[:, 1]
    for state in range(1, 5):
        for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            use = frame.state.eq(state).to_numpy() & (grade == i) & inside
            n, nd, nb = int(use.sum()), len(np.unique(day[use])), len(np.unique(location[use]))
            supported = n >= MIN_ROWS and nd >= MIN_DATES and nb >= MIN_BLOCKS
            row = dict(period=period, model=model, scheme=scheme, state=state, bin=i+1, low=low,
                       high=high, n=n, dates=nd, blocks=nb, supported=int(supported))
            sims = np.full(REPEATS, np.nan)
            if n:
                rh, solar = absolute[use].mean(axis=0)
                equal_date = pd.Series(delta[use]).groupby(day[use]).mean().mean()
                row.update(rh=rh, solar=solar, difference=delta[use].mean(), equal_date=equal_date,
                           pct_rh_larger=100*(delta[use] > 0).mean(), x=np.median(metric[use]),
                           actual_rh_median=frame.Day_RH[use].median(),
                           actual_solar_median=frame.Day_SSR[use].median())
                if supported:
                    places = location[use]
                    counts = np.bincount(places, minlength=draw.shape[1])
                    totals = np.bincount(places, weights=delta[use], minlength=draw.shape[1])
                    sims = weighted_ratio(draw @ totals, draw @ counts)
                    row['lo95'], row['hi95'] = percentile(sims, .98*REPEATS)
                    if refits is not None:
                        w = weights[:, use]
                        repl = weighted_ratio((w*refits[:, use]).sum(axis=1), w.sum(axis=1))
                        row['refit_lo'], row['refit_hi'] = percentile(repl, 90)
            simulations.append(sims)
            rows.append(row)
    result = pd.DataFrame(rows)
    if 'lo95' in result:
        result['sim_lo'], result['sim_hi'] = np.nan, np.nan
        valid = result.lo95.notna()
        point = result.loc[valid, 'difference'].to_numpy()
        draws = np.asarray(simulations)[valid]
        if len(draws):
            errors = np.nanstd(draws, axis=1, ddof=1)
            assert np.all(errors > 0)
            critical = np.nanquantile(np.nanmax(np.abs((draws - point[:, None])/errors[:, None]),
                                                 axis=0), .95)
            result.loc[valid, 'sim_lo'] = point - critical*errors
            result.loc[valid, 'sim_hi'] = point + critical*errors
    return result


def compare(table):
    """Record early candidates and supported adjacent pairs first seen in the holdout."""
    rows = []
    for (scheme, state), group in table.groupby(['scheme', 'state']):
        lookup = group.set_index(['period', 'model', 'bin']).sort_index()
        development = group[group.period.eq('early') & group.model.eq(1)].sort_values('bin')
        for left, right in zip(development.itertuples(), development.iloc[1:].itertuples()):
            bins = [left.bin, right.bin]
            views = {(p, m): lookup.loc[(p, m), :].loc[bins]
                     for p in ['early', 'holdout', '2023', '2024'] for m in [1, 2]}
            crossed = {key: bool(view.supported.all()
                                  and view.difference.iloc[0] * view.difference.iloc[1] < 0)
                       for key, view in views.items()}
            origins = [key for key in views if key[0] in ('early', 'holdout') and crossed[key]]
            if not origins:
                continue
            origin = origins[0]
            direction = np.sign(views[origin].difference.to_numpy())
            row = dict(scheme=scheme, state=state, boundary=left.high, left_low=left.low,
                       right_high=right.high, direction_after=int(direction[1]),
                       first_seen=origin[0], first_seen_model=origin[1])
            for (period, model), view in views.items():
                good = bool(view.supported.all() and (direction*view.difference.to_numpy() > 0).all())
                prefix = f'{period}_m{model}'
                row[prefix+'_direction'] = int(good)
                row[prefix+'_support'] = int(view.supported.all())
                row[prefix+'_left'] = view.difference.iloc[0]
                row[prefix+'_right'] = view.difference.iloc[1]
                if period == 'holdout':
                    for field in ['sim', 'refit']:
                        signed = np.where(direction > 0, view[field+'_lo'], -view[field+'_hi'])
                        row[prefix+'_'+field] = int(good and (signed > 0).all())
            row['replicated'] = int(all(row[key] for key in (
                'early_m1_direction', 'early_m2_direction', 'holdout_m1_sim', 'holdout_m1_refit',
                'holdout_m2_sim', 'holdout_m2_refit',
                '2023_m1_direction', '2023_m2_direction', '2024_m1_direction', '2024_m2_direction',
            )))
            rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['scheme', 'state', 'boundary', 'replicated'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    holdout, _, minimum, maximum, archive = inputs()
    early = early_predictions()
    pooled = pd.read_csv(POOLED / '测试集_SHAP_weather_o3.csv', parse_dates=['Date'])
    split = pd.read_csv(BASE / 'stratified/留出期逐站SHAP.csv', parse_dates=['Date'])
    for archived in [pooled, split]:
        pd.testing.assert_frame_equal(holdout[KEYS], archived[KEYS])
    hold_values = [
        pooled[['相对湿度', '太阳辐射']].to_numpy(), split[['RH_shap', 'SSR_shap']].to_numpy(),
    ]
    early_values = [early[[f'model{m}_rh', f'model{m}_solar']].to_numpy() for m in (1, 2)]
    write_csv(early, OUT / '滚动验证逐站点日SHAP.csv')
    results = []
    for period in ['early', 'holdout', '2023', '2024']:
        source = early if period == 'early' else holdout
        mask = source.custom_year.eq(int(period)).to_numpy() if period in ['2023', '2024'] else np.ones(len(source), bool)
        frame = source.loc[mask].reset_index(drop=True)
        location, draw = block_draws(frame)
        rh = frame.Day_RH.to_numpy()
        solar = (frame.Day_SSR.to_numpy() - minimum[1])/(maximum[1] - minimum[1])
        for model, values in enumerate(early_values if period == 'early' else hold_values, start=1):
            boot = archive[model-1] if period == 'holdout' else {}
            for scheme, variable, edges in (
                ('RH10', rh, np.arange(0, 101, 10)),
                ('RH10shift', rh, np.r_[0, np.arange(5, 96, 10), 100]),
                ('RH5', rh, np.arange(0, 101, 5)),
                ('Solar10', solar, np.linspace(0, 1, 11)),
            ):
                findings = summarize(frame, values[mask], boot.get('weights'), boot.get('refits'),
                                     variable, edges, period, model, scheme, location, draw)
                results.append(findings)
    table = pd.concat(results, ignore_index=True)
    write_csv(table, OUT / '四情景_同站点日配对贡献.csv')
    result = compare(table)
    write_csv(result, OUT / '相邻区间切换_时间与模型验证.csv')
    (OUT / 'protocol.json').write_text(json.dumps(dict(
        source=str(SOURCE), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        metric='same-station-day absolute TreeSHAP for RH and SSR; paired difference = RH minus SSR',
        periods={'development':list(YEARS), 'holdout':[2023, 2024]},
        train_solar_minmax=[float(minimum[1]), float(maximum[1])],
        source_counts=[len(early), len(holdout)], seed=SEED,
        binning='10 RH percentage points primary, shifted 10, 5, and normalized solar sensitivity',
        min_support=dict(rows=MIN_ROWS, dates=MIN_DATES, blocks=MIN_BLOCKS),
        uncertainty='2,000 14-day date-block draws and simultaneous max standardized-error band per scale and model; archived 100 date-block refits on holdout',
        comparison='rolling models for early candidates, reused early years for historical hyperparameter tuning; independent-in-time holdout evaluation with previously inspected data',
    ), ensure_ascii=False, indent=2), encoding='utf-8')
    print(result[['scheme', 'state', 'boundary', 'replicated']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
