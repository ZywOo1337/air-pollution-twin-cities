"""Evaluate date-common corrections on forward-held-out Changsha station-day predictions."""
import argparse
from dataclasses import dataclass
from itertools import product

from compare_changsha_longer_memory import (
    ARMS, BASE, DEST, EIGHTH, KEYS, PAPER, TEST_START, YEARS, bootstrap_scores,
    dates_in_year, estimate_options, input_design, json, np, pd, prepare, scores,
)
from review_changsha_sixth_round import case_stats
from train_changsha_weather_optimization_v3 import CNY_TABLE
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


RAW = DEST / 'tenth_round'
REPORT = PAPER / '第十轮优化'
GASES = ('CCO', 'CNO2', 'CSO2', 'CO3')
MIX = (.25, .50, 1.)
FESTIVALS = pd.read_csv(CNY_TABLE, parse_dates=['CNY_date']).CNY_date


@dataclass(frozen=True)
class Recipe:
    weight: float
    clip: float
    leaves: int


RECIPES = {
    'regular': Recipe(0., 14., 5),
    'transient': Recipe(4., 20., 5),
    'transient_small': Recipe(3., 12., 3),
}


def earlier_reference(data, design):
    estimate = pd.DataFrame(index=data.index, columns=ARMS, dtype=float)
    baseline = pd.Series(np.nan, index=data.index)
    gate = json.loads((EIGHTH / 'locked_weights.json').read_text('utf-8'))['selection']
    assert gate.startswith('protect_'), 'Replaying these formulas requires the archived fixed gate.'
    earlier = pd.read_csv(PAPER / '第八轮优化' / '第八轮_权重候选_逐年验证.csv')
    expected = earlier[earlier.model.eq(gate)].set_index('year').RMSE
    for year in range(2017, 2023):
        valid = dates_in_year(data, year)
        with np.load(EIGHTH / f'arms_{year}.npz', allow_pickle=False) as cached:
            np.testing.assert_array_equal(cached['ids'], data.source_excel_row[valid].to_numpy())
            estimate.loc[valid, ARMS] = np.column_stack([cached[name] for name in ARMS])
        train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        p75p90 = np.quantile(data.CPM[train], [.75, .9])
        pred, _ = estimate_options(data, design, estimate, train & baseline.notna(), valid, p75p90, gate)
        baseline.loc[valid] = pred
        if year in expected.index:
            rmse = np.sqrt(np.mean(np.square(pred - data.CPM[valid])))
            np.testing.assert_allclose(rmse, expected.loc[year], atol=1e-8, rtol=0)
    return baseline


def daily_inputs(data, design, reference):
    columns = ['Day_BLH', 'Day_RH', 'Day_T2m', 'Day_SLP', 'Day_SSR', 'Day_TP']
    joined = data[['Date', 'Site', *GASES, *columns]].join(design[['ws10', 'VC_proxy', 'hist_CPM_lag1']])
    joined['reference'] = reference
    groups = joined.groupby('Date')
    x = groups[['reference', 'ws10', 'VC_proxy', 'hist_CPM_lag1', *GASES, *columns]].median()
    x['reference_IQR'] = groups.reference.quantile(.75) - groups.reference.quantile(.25)
    x['reference_minus_previous_pm'] = x.reference - x.hist_CPM_lag1
    joined = joined.join(joined.set_index(['Site', 'Date'])[list(GASES)].add_suffix('_prior'),
                         on=[joined.Site, joined.Date - pd.Timedelta(days=1)])
    for gas in GASES:
        now = np.log1p(joined[gas].clip(lower=0))
        prior = np.log1p(joined[f'{gas}_prior'].clip(lower=0))
        change = now - prior
        g = change.groupby(joined.Date)
        x[f'{gas}_change'] = g.median()
        x[f'{gas}_change_upper'] = g.quantile(.85)
        x[f'{gas}_change_positive_share'] = change.gt(0.).where(change.notna()).groupby(joined.Date).mean()
    for col in ['Day_BLH', 'Day_RH', 'Day_T2m', 'Day_SLP', 'VC_proxy']:
        x[f'{col}_day_change'] = x[col] - x[col].reindex(x.index - pd.Timedelta(days=1)).to_numpy()
    return x


def hourly_inputs(path, dates, day_start=0):
    h = pd.read_csv(path, parse_dates=['valid_time'])
    h = h.rename(columns={'lat': 'latitude', 'lon': 'longitude', '10u': 'u10', '10v': 'v10',
                          '2t': 't2m', '2d': 'd2m'})
    needed = {'valid_time', 'latitude', 'longitude', 'blh', 'u10', 'v10'}
    if not needed.issubset(h.columns):
        raise ValueError(f'Missing archive fields: {needed.difference(h.columns)}')
    assert not h.duplicated(['valid_time', 'latitude', 'longitude']).any()
    utc = pd.to_datetime(h.valid_time, utc=True)
    local = utc.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    h['date'] = (local - pd.Timedelta(hours=day_start)).dt.normalize()
    h['hour'] = local.dt.hour
    h = h[h.date.isin(dates)].copy()
    counts = h.groupby(['date', 'latitude', 'longitude']).valid_time.nunique().unstack([1, 2]).reindex(dates)
    assert counts.notna().all().all() and counts.eq(24).all().all()
    assert h[['blh', 'u10', 'v10']].notna().all().all() and h.blh.ge(0).all()
    if {'t2m', 'd2m'}.issubset(h.columns):
        assert h.t2m.between(220, 330).all() and h.d2m.between(200, 330).all()
        h['dewpoint_deficit'] = (h.t2m - h.d2m).clip(lower=0.)
    if 'msl' in h:
        assert h.msl.between(80000, 110000).all()
        h['msl_hpa'] = h.msl / 100.
    h['speed'] = np.hypot(h.u10, h.v10)
    h['ventilation'] = h.speed * h.blh
    h['low_ventilation'] = h.ventilation.lt(300).astype(float)
    h['weak_wind'] = h.speed.lt(1.5).astype(float)
    h['shallow'] = h.blh.lt(150.).astype(float)
    fields = ['blh', 'speed', 'u10', 'v10', 'ventilation', 'low_ventilation', 'weak_wind', 'shallow']
    fields += [x for x in ('dewpoint_deficit', 'msl_hpa') if x in h]
    hours = h.groupby(['date', 'hour'])[fields].mean().reset_index()
    featured = {}
    for label, start, stop in [('overnight', 0, 7), ('afternoon', 12, 18)]:
        g = hours.loc[hours.hour.between(start, stop - 1)].groupby('date')
        means = g[fields].mean()
        featured.update({f'{label}_{col}': means[col] for col in fields})
    full = hours.groupby('date')
    featured['day_low_ventilation'] = full.low_ventilation.mean()
    featured['day_ventilation_q10'] = full.ventilation.quantile(.10)
    featured['day_wind_reversal'] = np.hypot(featured['overnight_u10'] - featured['afternoon_u10'],
                                             featured['overnight_v10'] - featured['afternoon_v10'])
    result = pd.DataFrame(featured).add_prefix('era5_').reindex(dates)
    assert result.notna().all().all()
    coverage = RAW / f'era5_hourly_coverage_{day_start:02d}.json'
    coverage.write_text(json.dumps(dict(
        source=str(path), first_day=str(dates.min()), last_day=str(dates.max()),
        dates=len(dates), grid_count=counts.shape[1], hours_per_date_grid=24,
        time_zone='Asia/Shanghai', local_start_hour=day_start, inputs=result.columns.tolist(),
    ), ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def daily_targets(data, design, ref, use, peak):
    actual = data.CPM[use].to_numpy(dtype=float)
    prev = design.hist_CPM_lag1[use].to_numpy(dtype=float)
    daily = pd.DataFrame(dict(Date=data.Date[use], residual=actual - ref[use],
                              rise=(actual >= peak) & (actual - prev > 70.)))
    return daily.groupby('Date').agg(residual=('residual', 'mean'), rows=('residual', 'size'), rise=('rise', 'mean'))


def fit_correction(x, target, recipe):
    detector = HistGradientBoostingRegressor(max_iter=135, learning_rate=.055, max_leaf_nodes=recipe.leaves,
                                              min_samples_leaf=35, max_bins=64, l2_regularization=15.,
                                              early_stopping=False, random_state=20261125)
    weight = target.rows * (1. + recipe.weight * target.rise)
    detector.fit(x.loc[target.index], target.residual, sample_weight=weight / weight.mean())
    return detector


def correction(estimator, x, dates, recipe, share):
    unique = pd.DatetimeIndex(dates.unique())
    amount = pd.Series(np.clip(estimator.predict(x.loc[unique]), -recipe.clip, recipe.clip), index=unique)
    # Separate prespecified CNY mechanisms already sit in the reference model.
    apply = ~dates.isin(pd.concat([FESTIVALS + pd.Timedelta(days=i) for i in (-1, 0, 1)]))
    return share * dates.map(amount).to_numpy() * apply.to_numpy()


def metrics(data, design, use, train, estimate, limit):
    result = scores(data, design, use, train, estimate, limit)
    truth = data.CPM[use].to_numpy(dtype=float)
    lag = design.hist_CPM_lag1[use].to_numpy(dtype=float)
    mask = (truth >= limit) & (truth - lag > 70.)
    daily = pd.DataFrame(dict(date=data.Date[use], err=np.abs(estimate - truth))).loc[mask]
    result['rise_dates'] = int(daily.date.nunique())
    return result


def prevalidate(data, design, ref, designs):
    rows = []
    for year in YEARS:
        train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        valid = dates_in_year(data, year)
        peak = np.quantile(data.CPM[train], .9)
        target = daily_targets(data, design, ref, train & ref.notna(), peak)
        assert target.index.max() < data.Date[valid].min() < TEST_START
        baseline = ref[valid].to_numpy()
        rows.append(dict(year=year, inputs='reference', recipe='reference', share=0.,
                         **metrics(data, design, valid, train, baseline, peak)))
        for source, name in product(designs, RECIPES):
            recipe = RECIPES[name]
            fit = fit_correction(designs[source], target, recipe)
            delta = correction(fit, designs[source], data.Date[valid], recipe, 1.)
            for share in MIX:
                prediction = np.maximum(baseline + share * delta, 0.)
                rows.append(dict(year=year, inputs=source, recipe=name, share=share,
                                 **metrics(data, design, valid, train, prediction, peak)))
        print('日期残差对照已完成:', year, flush=True)
    return pd.DataFrame(rows)


def lock(annual):
    means = annual.drop(columns='year').groupby(['inputs', 'recipe', 'share'], as_index=False).mean(numeric_only=True)
    old = means.loc[means.inputs.eq('reference')].iloc[0]
    means['passes'] = (means.RMSE <= old.RMSE + .04) & (means.MAE <= old.MAE + .06)
    means['passes'] &= (means.P90_RMSE <= old.P90_RMSE + .10) & (means.fall_date_MAE <= old.fall_date_MAE + .35)
    means['passes'] &= (means.low1_bias.abs() <= abs(old.low1_bias) + .20)
    means['passes'] &= (means.low2_bias.abs() <= abs(old.low2_bias) + .20)
    means['loss'] = means.RMSE + .20 * means.rise_date_MAE
    chosen = []
    for source, group in means[~means.inputs.eq('reference')].groupby('inputs'):
        chosen.append(group.sort_values(['passes', 'loss', 'RMSE'], ascending=[False, True, True]).iloc[0])
    return means, pd.DataFrame(chosen)


def verify_holdout(data, design, previous, ref, designs, choices):
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    peak = np.quantile(data.CPM[train], .9)
    target = daily_targets(data, design, ref, train & ref.notna(), peak)
    assert target.index.max() < data.Date[valid].min()
    baseline = previous[BASE].to_numpy()
    names = [BASE]
    verification = {}
    for row in choices.itertuples(index=False):
        x = designs[row.inputs]
        recipe = RECIPES[row.recipe]
        fit = fit_correction(x, target, recipe)
        correction_values = correction(fit, x, data.Date[valid], recipe, row.share)
        name = f'{row.inputs}_residual'
        file = RAW / f'{name}.joblib'
        joblib.dump(fit, file)
        replay = correction(joblib.load(file), x, data.Date[valid], recipe, row.share)
        np.testing.assert_array_equal(replay, correction_values)
        previous[name] = np.maximum(baseline + correction_values, 0.)
        names.append(name)
        verification[name] = dict(fit_dates=len(target), records=len(previous), peak=float(peak),
                                  changed=int(np.sum(previous[name] != baseline)), maximum_replay_difference=0.)
    previous.to_csv(RAW / 'predictions.csv', index=False, encoding='utf-8-sig')
    (RAW / 'replay_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    results = bootstrap_scores(previous, names, peak)
    results.to_csv(REPORT / '第十轮_日期残差_统一验证.csv', index=False, encoding='utf-8-sig')
    y = previous.CPM.to_numpy(dtype=float)
    lag = design.hist_CPM_lag1[valid].to_numpy(dtype=float)
    off = ~previous.Date.isin(pd.concat([FESTIVALS + pd.Timedelta(days=i) for i in (-1, 0, 1)]))
    events = {'高浓度骤升': (y >= peak) & (y - lag > 70.),
              '高浓度回落': (y >= peak) & (y - lag < -30.),
              '实测200及以上': y >= 200.,
              '排除春节邻日的骤升': (y >= peak) & (y - lag > 70.) & off,
              '排除春节邻日的高浓度': (y >= peak) & off}
    checks = pd.DataFrame([case_stats(previous, mask, label, name, reference=BASE)
                           for label, mask in events.items() for name in names])
    checks.to_csv(REPORT / '第十轮_日期残差_骤升回落验证.csv', index=False, encoding='utf-8-sig')
    print(results[results.scope.isin(['全部', '训练期P90以上'])].round(5).to_string(index=False), flush=True)
    print(checks.round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hourly', type=str)
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    _, _, layouts = input_design(data, weather)
    design, _ = layouts[True]
    ref = earlier_reference(data, design)
    previous = pd.read_csv(EIGHTH / 'matched_predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    valid = data.Date.ge(TEST_START).to_numpy()
    pd.testing.assert_frame_equal(previous[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    assert valid.sum() == len(previous) == 7304
    complete_ref = ref.copy()
    complete_ref.loc[valid] = previous[BASE].to_numpy()
    x = daily_inputs(data, design, complete_ref)
    designs = {'daily': x}
    if args.hourly:
        h = hourly_inputs(args.hourly, x.index)
        designs['hourly'] = x.join(h, validate='1:1')
    (RAW / 'protocol.json').write_text(json.dumps(dict(
        years=YEARS, reference=BASE, train_residuals='Out-of-time reference predictions, from March 2017.',
        station_records='All station-days evaluated. Date-common residual is fitted after computing station errors.',
        selection='Historical RMSE plus 0.20 x rise-date MAE, constrained by overall, tail and fall errors.',
        features={key: value.columns.tolist() for key, value in designs.items()},
    ), ensure_ascii=False, indent=2), encoding='utf-8')
    with threadpool_limits(limits=3):
        annual = prevalidate(data, design, ref, designs)
        ranked, choices = lock(annual)
        annual.to_csv(REPORT / '第十轮_日期残差_逐年验证.csv', index=False, encoding='utf-8-sig')
        ranked.to_csv(REPORT / '第十轮_日期残差_候选汇总.csv', index=False, encoding='utf-8-sig')
        choices.to_csv(RAW / 'frozen_candidates.csv', index=False, encoding='utf-8-sig')
        print('逐年选择', choices.round(5).to_string(index=False), flush=True)
        verify_holdout(data, design, previous, ref, designs, choices)


if __name__ == '__main__':
    main()
