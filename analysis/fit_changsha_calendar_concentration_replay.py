"""Replay Changsha PM2.5 nowcasts with Beijing-local ERA5 days and exact pollution lags."""

import argparse
import hashlib
import json

from changsha_paired_rh_solar import block_draws
from compare_changsha_weather_day_windows import GRID, centered_weather, source_data
from fit_changsha_four_context_threshold import KEYS
from model_changsha_pm25_ozone import (
    ROOT, SEED, SOURCE, TEST_START, VALIDATION_WINDOWS, error_metrics, load_records,
    np, pd, write_csv, xgb,
)


DAY_AHEAD = ROOT / 'outputs/changsha_manuscript_review/day_ahead'
OUT = DAY_AHEAD / 'calendar_concentration'
ACCUMULATION = DAY_AHEAD / 'rh_diurnal/solar_alignment/ERA5逐格点日累计.csv'
REFERENCE = DAY_AHEAD / 'rh_diurnal/alignment/model_with_accum/北京时间日界线_逐站点日预测与归因.csv'
TEST_END = pd.Timestamp('2025-03-01')
DEPTHS = (2, 4, 6)
RATES = (.035, .07)
ROUNDS = (100, 220, 400)
RIDGE_ALPHA = 25.0

MODEL_LABELS = {
    'persistence_d1': '前一日 PM₂.₅ 持续性基线',
    'lag_anchor': '历史 PM₂.₅、O₃ 岭回归',
    'prior_only': '历史气象与污染物 XGBoost',
    'natural_weather_o3': '当日气象与 O₃ XGBoost',
    'natural_weather_lags_no_day0_o3': '当日气象与历史污染物 XGBoost',
    'natural_weather_pm_o3_lags': '当日气象、O₃ 与历史污染物 XGBoost',
    'lag_anchor_xgb': '历史岭回归基线＋当日 XGBoost 残差',
}


def exact_lag(table, keys, site, date, days):
    index = pd.MultiIndex.from_arrays((site, date - pd.Timedelta(days=days)), names=keys.names)
    return table.set_axis(keys).reindex(index).reset_index(drop=True).add_suffix(f'_d{days}')


def prepare_inputs():
    data = load_records(SOURCE)
    reference, receipt = source_data()
    weather = centered_weather(data, reference, 0)
    accum = pd.read_csv(ACCUMULATION, parse_dates=['Date']).loc[lambda x: x.window.eq('calendar_00_to_00')]
    assert accum.n_hour_endpoints.eq(24).all()
    mapping = data[['Date']].assign(latitude=data.Lat.mul(4).round().div(4),
                                    longitude=data.Lon.mul(4).round().div(4))
    matched = mapping.merge(accum, on=['Date', *GRID], how='left', sort=False, validate='many_to_one')
    assert matched.Date.equals(data.Date)
    assert matched[['ssr_24h_total', 'tp_24h_total']].notna().all().all()
    weather['Day_SSR'] = matched.ssr_24h_total / 1e6
    weather['Day_TP'] = matched.tp_24h_total * 1000

    phase = 2 * np.pi * (data.Date.dt.dayofyear - 1) / 365.25
    calendar = pd.DataFrame(dict(doy_sin=np.sin(phase), doy_cos=np.cos(phase),
                                 elapsed_years=(data.Date - data.Date.min()).dt.days / 365.25))
    calendar = pd.concat([calendar, pd.get_dummies(data.Site, prefix='site', dtype=float)], axis=1)
    key = pd.MultiIndex.from_frame(data[['Site', 'Date']])
    pollutants = data[['CPM', 'CO3']]
    lag_pollutants = pd.concat([exact_lag(pollutants, key, data.Site, data.Date, d) for d in (1, 2, 3)], axis=1)
    # Weather comes from a continuous ERA5 grid and can exist on a missing pollutant station-day.
    # Reconstruct lagged weather directly from original hourly records, including days absent from the monitor table.
    accum_lookup = accum.set_index([*GRID, 'Date'])
    lag_weather = []
    for days in (1, 2):
        prior = data.assign(Date=data.Date - pd.Timedelta(days=days))
        lag_date = prior.Date
        # The leading archive boundary is valid; any missing ERA5 hours stay NaN.
        complete = lag_date.ge(pd.Timestamp('2015-03-01'))
        available = centered_weather(prior.loc[complete].reset_index(drop=True), reference, 0)
        available.index = data.index[complete]
        available = available.reindex(data.index)
        key_lag = pd.MultiIndex.from_arrays([mapping.latitude, mapping.longitude, lag_date], names=[*GRID, 'Date'])
        available['Day_SSR'] = accum_lookup.ssr_24h_total.reindex(key_lag).to_numpy() / 1e6
        available['Day_TP'] = accum_lookup.tp_24h_total.reindex(key_lag).to_numpy() * 1000
        assert available.loc[complete].notna().all().all()
        lag_weather.append(available.add_suffix(f'_d{days}'))

    def features(*parts):
        return pd.concat([calendar, *parts], axis=1).astype(np.float32)

    anchor = features(lag_pollutants)
    current_o3 = data[['CO3']].rename(columns={'CO3': 'CO3_d0'})
    full = features(weather, current_o3, lag_pollutants)
    methods = {
        'prior_only': features(*lag_weather, lag_pollutants),
        'natural_weather_o3': features(weather, current_o3),
        'natural_weather_lags_no_day0_o3': features(weather, lag_pollutants),
        'natural_weather_pm_o3_lags': full,
        'lag_anchor_xgb': full,
    }
    return data, anchor, methods, lag_pollutants, receipt


def ridge_predictions(features, target, training, other):
    x = features.to_numpy(dtype=float)
    medians = np.nanmedian(x[training], axis=0)
    missing_columns = np.isnan(x[training]).any(axis=0)
    x = np.column_stack([np.where(np.isfinite(x), x, medians), np.isnan(x[:, missing_columns])])
    center = x[training].mean(axis=0)
    scale = x[training].std(axis=0)
    standard = (x - center) / np.where(scale > 0, scale, 1.)
    z_train = standard[training]
    y_mean = target[training].mean()
    coef = np.linalg.solve(z_train.T @ z_train + RIDGE_ALPHA * np.eye(z_train.shape[1]),
                           z_train.T @ (target[training] - y_mean))
    return y_mean + z_train @ coef, y_mean + standard[other] @ coef


def partitions(data, anchor, x, residual, train, validation, threads):
    y = data.CPM.to_numpy(dtype=float)
    if residual:
        train_anchor, valid_anchor = ridge_predictions(anchor, y, train, validation)
    else:
        train_anchor = np.zeros(np.count_nonzero(train))
        valid_anchor = np.zeros(np.count_nonzero(validation))
    train_x = xgb.DMatrix(x.loc[train], label=y[train] - train_anchor, nthread=threads)
    valid_x = xgb.DMatrix(x.loc[validation], nthread=threads)
    return train_x, valid_x, y[validation], valid_anchor


def booster_settings(threads):
    return dict(objective='reg:squarederror', tree_method='hist', nthread=threads, seed=SEED,
                min_child_weight=12, reg_lambda=10., max_bin=128, subsample=1., colsample_bytree=1.)


def tune_and_replay(method, data, anchor, x, training, hold, threads):
    residual = method == 'lag_anchor_xgb'
    folds = []
    for start, end in VALIDATION_WINDOWS:
        past = data.Date.lt(pd.Timestamp(start)).to_numpy()
        validation = data.Date.ge(pd.Timestamp(start)).to_numpy() & data.Date.lt(pd.Timestamp(end)).to_numpy()
        folds.append(partitions(data, anchor, x, residual, past, validation, threads))
    setting = booster_settings(threads)
    candidates = []
    for depth in DEPTHS:
        for rate in RATES:
            scores = []
            params = dict(setting, max_depth=depth, eta=rate)
            for train_x, valid_x, observed, offset in folds:
                fit = xgb.train(params, train_x, num_boost_round=max(ROUNDS))
                scores.append([error_metrics(observed, np.maximum(0, fit.predict(valid_x, iteration_range=(0, r)) + offset))['RMSE']
                               for r in ROUNDS])
            for rounds, first, second in zip(ROUNDS, *scores):
                candidates.append(dict(model=method, depth=depth, eta=rate, rounds=rounds,
                                       inner_2021_RMSE=first, inner_2022_RMSE=second,
                                       inner_RMSE_mean=(first + second) / 2))
    best = min(candidates, key=lambda row: row['inner_RMSE_mean'])
    for row in candidates:
        row['selected'] = row is best
    train_x, valid_x, _, offset = partitions(data, anchor, x, residual, training, hold, threads)
    params = dict(setting, max_depth=best['depth'], eta=best['eta'])
    fit = xgb.train(params, train_x, num_boost_round=best['rounds'])
    return np.maximum(0, fit.predict(valid_x) + offset), candidates, fit


def repeated_group_limits(data, training, value, quantile):
    group = ['Site', 'get_season']
    reference = data.loc[training, group].assign(value=value.loc[training]).groupby(group).value.quantile(quantile)
    limits = reference.reindex(pd.MultiIndex.from_frame(data[group]))
    return pd.Series(limits.to_numpy(), index=data.index)


def paired_estimates(held, prediction, cohorts):
    date_block, draws = block_draws(held)
    n_blocks = draws.shape[1]
    observed = held.CPM.to_numpy(dtype=float)
    losses = {name: (fit - observed)**2 for name, fit in prediction.items()}
    baselines = ['persistence_d1', 'natural_weather_o3', 'natural_weather_pm_o3_lags']
    rows, intervals = [], []
    cohorts = {**cohorts, **{f'year_{year}': held.custom_year.eq(year) for year in held.custom_year.unique()}}
    for cohort, mask in cohorts.items():
        take = np.asarray(mask, dtype=bool)
        n_dates = held.loc[take, 'Date'].nunique()
        blocks_in_cohort = np.bincount(date_block[take], minlength=n_blocks)
        denominator = draws @ blocks_in_cohort
        use = denominator > 0
        if not take.any():
            continue
        sampled = {name: np.sqrt((draws[use] @ np.bincount(date_block[take], weights=loss[take], minlength=n_blocks)) / denominator[use])
                   for name, loss in losses.items()}
        point = {name: error_metrics(observed[take], fitted[take]) for name, fitted in prediction.items()}
        for name, score in point.items():
            rows.append(dict(cohort=cohort, model=name, unique_dates=n_dates, **score))
            for baseline in baselines:
                if name == baseline:
                    continue
                effect = sampled[name] - sampled[baseline]
                lo, hi = np.quantile(effect, [.025, .975])
                intervals.append(dict(cohort=cohort, model=name, baseline=baseline,
                                      n=score['n'], unique_dates=n_dates, date_blocks=int(np.count_nonzero(blocks_in_cohort)),
                                      delta_RMSE=score['RMSE'] - point[baseline]['RMSE'], lo95=lo, hi95=hi,
                                      valid_resamples=len(effect)))
    return pd.DataFrame(rows), pd.DataFrame(intervals)


def abrupt_change_scores(held, prediction):
    rows = []
    available = held.CPM_d1.notna().to_numpy()
    observed_difference = (held.CPM - held.CPM_d1).to_numpy()
    previous = held.CPM_d1.to_numpy()
    for sign, cutoff in ((1, 'rise_threshold'), (-1, 'fall_threshold')):
        threshold = held[cutoff].to_numpy() * sign
        observed = (observed_difference[available] * sign) > threshold[available]
        for model, fitted in prediction.items():
            indicated = ((fitted - previous)[available] * sign) > threshold[available]
            hit = int(np.sum(indicated & observed))
            rows.append(dict(event=cutoff, model=model, evaluable=int(available.sum()), observed=int(observed.sum()),
                             predicted=int(indicated.sum()), hits=hit, recall=hit / observed.sum(),
                             precision=hit / indicated.sum() if indicated.any() else np.nan))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data, anchor, methods, lagged, hourly_receipt = prepare_inputs()
    train = data.Date.lt(TEST_START).to_numpy()
    hold = (data.Date.ge(TEST_START) & data.Date.lt(TEST_END)).to_numpy()
    held = data.loc[hold, [*KEYS, 'CPM', 'CO3', 'custom_year', 'get_season']].reset_index(drop=True)
    same_rows = pd.read_csv(REFERENCE, parse_dates=['Date'], usecols=KEYS)
    pd.testing.assert_frame_equal(held[KEYS], same_rows[KEYS])
    assert len(held) == 7304

    held = pd.concat([held, lagged.loc[hold].reset_index(drop=True)], axis=1)
    change = data.CPM - lagged.CPM_d1
    limits = {'pm_p90': (data.CPM, .90), 'pm_p95': (data.CPM, .95),
              'rise_threshold': (change, .90), 'fall_threshold': (change, .10)}
    for label, (source, q) in limits.items():
        held[label] = repeated_group_limits(data, train, source, q).loc[hold].to_numpy()
    held['has_exact_pm_d1'] = held.CPM_d1.notna()
    held['pm_at_least_p90'] = held.CPM.ge(held.pm_p90)
    held['pm_at_least_p95'] = held.CPM.ge(held.pm_p95)
    held['rise_above_history_p90'] = (held.CPM - held.CPM_d1).gt(held.rise_threshold)
    held['fall_below_history_p10'] = (held.CPM - held.CPM_d1).lt(held.fall_threshold)
    persistence_fallback = repeated_group_limits(data, train, data.CPM, .50).loc[hold].to_numpy()
    _, fit_anchor = ridge_predictions(anchor, data.CPM.to_numpy(dtype=float), train, hold)
    pred = {'persistence_d1': held.CPM_d1.fillna(pd.Series(persistence_fallback)).to_numpy(),
            'lag_anchor': np.maximum(0, fit_anchor)}
    search = []
    for name, x in methods.items():
        pred[name], candidates, model = tune_and_replay(name, data, anchor, x, train, hold, args.threads)
        search.extend(candidates)
        model.save_model(OUT / f'{name}.json')
        selected = next(row for row in candidates if row['selected'])
        print(name, selected, error_metrics(held.CPM.to_numpy(), pred[name]), flush=True)

    cohorts = {'all': np.ones(len(held), dtype=bool), 'exact_d1_available': held.has_exact_pm_d1,
               'high_pm_p90': held.pm_at_least_p90, 'high_pm_p95': held.pm_at_least_p95,
               'rapid_rise': held.rise_above_history_p90, 'rapid_fall': held.fall_below_history_p10,
               'high_pm_and_rapid_rise': held.pm_at_least_p90 & held.rise_above_history_p90}
    performance, intervals = paired_estimates(held, pred, cohorts)
    write_csv(performance, OUT / '北京时间自然日_PM模型性能.csv')
    write_csv(intervals, OUT / '北京时间自然日_配对14日块RMSE区间.csv')
    write_csv(held.assign(**pred), OUT / '北京时间自然日_逐站点日预测.csv')
    write_csv(pd.DataFrame(search), OUT / '北京时间自然日_选参.csv')
    write_csv(abrupt_change_scores(held, pred), OUT / '北京时间自然日_骤升骤降检测.csv')
    file_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (SOURCE, ACCUMULATION, REFERENCE)}
    declared_inputs = {name: x.columns.tolist() for name, x in methods.items()}
    declared_inputs.update(lag_anchor=anchor.columns.tolist(), persistence_d1=['CPM_d1'])
    meta = dict(test_from=str(TEST_START.date()), test_until_exclusive=str(TEST_END.date()), training_rows=int(train.sum()),
                test_rows=int(hold.sum()), inner_periods=VALIDATION_WINDOWS, tuning_metric='mean of two separate yearly RMSEs',
                fit_settings=booster_settings(args.threads), depths=DEPTHS, learning_rates=RATES, boosting_rounds=ROUNDS,
                ridge_alpha=RIDGE_ALPHA, models=MODEL_LABELS, feature_columns=declared_inputs, inputs_sha256=file_hashes,
                hourly_archive_receipt=hourly_receipt, exact_lag_matching='Site and Date minus exactly D calendar days',
                missing_d1_test_rows=int(held.CPM_d1.isna().sum()),
                lag_pm_persistence_missing_rule='observed PM site-season training median',
                natural_day_definition='00:00–24:00 Asia/Shanghai reconstructed hourly weather and ERA5 accumulations',
                pollutant_date_definition='date and scale as supplied; original intraday aggregation and release times unverified',
                deployment_scope='Any D0 weather or O3 requires same-day observed information. Previous-only methods are historical replays.',
                clipping='All model PM predictions clipped at zero in tuning and scoring',
                block_uncertainty='2000 paired date blocks, 14 days stratified by season-year, keeping stations clustered by date; fixed predictions',
                delta_definition='candidate RMSE minus baseline RMSE',
                extreme_definition='site × season thresholds fixed from observations before March 2023; P90 or P95 high level, '
                                   'above signed-change P90 or below signed-change P10 for exact previous calendar day')
    (OUT / '北京时间自然日_实验协议.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), 'utf-8')
    print(performance.loc[performance.cohort.eq('all')].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
