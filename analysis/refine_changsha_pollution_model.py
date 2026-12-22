"""Evaluate richer same-day PM2.5 models with selection confined to pre-2023 data."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

from optimize_changsha_fixed_holdout import (
    DEST, PAPER, TEST_START, YEARS, bootstrap_scores, error_metrics, matrix,
    np, params, pd, prepare, training, xgb,
)
from model_changsha_pm25_ozone import GASES
from test_changsha_history_features import POLLUTION_HISTORY, historical_features
from sklearn.linear_model import Ridge

RAW = DEST / 'second_round'
REPORT = PAPER / '第二轮优化'
ROUNDS = 550
CANDIDATES = [('all', 3, 1.), ('all', 5, 1.), ('all', 7, 1.),
              ('decay2', 5, 1.), ('all', 5, 1.6), ('decay2', 5, 1.6)]
ANCHOR_COLUMNS = [*GASES, 'CO3', 'hist_CPM_lag1', 'hist_CPM_mean_prev3',
                  'Day_RH', 'Day_T2m', 'Day_BLH', 'ws10', 'doy_sin',
                  'doy_cos', 'elapsed_years', 'cny_eve', 'cny_day0']
CHANGE_WEATHER = ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR', 'ws10', 'VC_proxy']


def make_design(data, weather):
    history, _, _ = historical_features(data)
    base = pd.concat([weather, history[['CO3', *POLLUTION_HISTORY]]], axis=1)
    design = base.join(data[GASES].astype(np.float32))
    assert base.shape[1] == 54 and 'CPM' not in design

    # Attach data by calendar date. A missing prior calendar day stays missing.
    lag_fields = [*CHANGE_WEATHER, *GASES, 'CPM']
    lag_rows = pd.concat([design[lag_fields[:-1]], data[['CPM']]], axis=1)
    lag_rows = lag_rows.assign(Site=data.Site, Date=data.Date + pd.Timedelta(days=1))
    lag_rows = data[['Date', 'Site']].merge(
        lag_rows, on=['Date', 'Site'], how='left', validate='one_to_one', sort=False,
    )
    np.testing.assert_allclose(lag_rows.CPM, base.hist_CPM_lag1, equal_nan=True)
    change = [f'delta_{name}' for name in CHANGE_WEATHER]
    for column, name in zip(change, CHANGE_WEATHER):
        design[column] = design[name] - lag_rows[name]
    for name in GASES:
        design[f'lag1_{name}'] = lag_rows[name]
        design[f'delta_{name}'] = design[name] - lag_rows[name]

    lag_date = data.Date - pd.Timedelta(days=1)
    daily = data.groupby('Date').CPM.agg(['sum', 'count'])
    regional = daily.reindex(lag_date).reset_index(drop=True)
    has_own = lag_rows.CPM.notna()
    other_n = regional['count'] - has_own.astype(int)
    design['other_sites_pm_lag1'] = (regional['sum'] - lag_rows.CPM.fillna(0)) / other_n.where(other_n.gt(0))
    design['delta_o3'] = data.CO3 - base.hist_CO3_lag1
    change += ['other_sites_pm_lag1', 'delta_o3']
    columns = {'continuity': [*base.columns, *change],
               'gases': [*base.columns, *GASES],
               'combined': list(design.columns)}
    columns['ridge_plus_xgb'] = columns['combined']
    assert len(design) == len(data) and design.index.equals(data.index)
    assert all(len(names) == len(set(names)) for names in columns.values())
    return design.astype(np.float32), columns


def fit_anchor(design, y, take, weights, columns=ANCHOR_COLUMNS):
    values = design[columns].to_numpy(dtype=float)
    sample = values[take]
    median = np.nanmedian(sample, axis=0)
    sample = np.where(np.isfinite(sample), sample, median)
    average = np.average(sample, axis=0, weights=weights)
    scale = np.sqrt(np.average(np.square(sample - average), axis=0, weights=weights))
    scale[scale == 0] = 1
    fitted = Ridge(alpha=150).fit((sample - average) / scale, y[take], sample_weight=weights)
    clean = np.where(np.isfinite(values), values, median)
    prediction = fitted.predict((clean - average) / scale)
    metadata = dict(columns=columns, median=median.tolist(), center=average.tolist(),
                    scale=scale.tolist(), coefficients=fitted.coef_.tolist(),
                    intercept=float(fitted.intercept_), alpha=150)
    return prediction, metadata


def fit_inputs(data, design, route, candidate, cutoff):
    policy, depth, tail = candidate
    take, weights = training(data, cutoff, policy, tail)
    y = data.CPM.to_numpy(dtype=float)
    offset, metadata = (0., None)
    if route == 'ridge_plus_xgb':
        offset, metadata = fit_anchor(design, y, take, weights)
    return take, weights, y - offset, offset, metadata, params(depth)


def validate(data, design, route, columns, candidate, year):
    policy, depth, tail = candidate
    directory = RAW / 'validation_curves'
    path = directory / f'{route}_{policy}_{depth}_{tail}_{year}_{ROUNDS}.npy'
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        assert cached.shape == (2, ROUNDS) and np.isfinite(cached).all()
        return cached
    cutoff = pd.Timestamp(year, 3, 1)
    take, weights, residual, _, _, parameters = fit_inputs(data, design, route, candidate, cutoff)
    valid = data.Date.ge(cutoff) & data.Date.lt(pd.Timestamp(year + 1, 3, 1))
    assert data.Date[take].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    peak = valid & data.CPM.ge(data.CPM[data.Date.lt(cutoff)].quantile(.90))
    assert peak.sum() > 0
    scores = {}
    xgb.train(parameters, matrix(design, residual, columns, take, weights), num_boost_round=ROUNDS,
              evals=[(matrix(design, residual, columns, valid), 'all'),
                     (matrix(design, residual, columns, peak), 'peak')],
              evals_result=scores, verbose_eval=False)
    curves = np.asarray([scores[scope]['rmse'] for scope in ('all', 'peak')])
    partial = path.with_suffix('.tmp.npy')
    np.save(partial, curves)
    partial.replace(path)
    return curves


def curve_row(route, candidate, curves, index, criterion):
    policy, depth, weight = candidate
    annual, high = curves[:, :, index].T
    return dict(route=route, history=policy, depth=depth, tail_weight=weight,
                rounds=int(index+1), criterion=criterion,
                cv_rmse=annual.mean(), cv_peak_rmse=high.mean(),
                **{f'RMSE_{year}': value for year, value in zip(YEARS, annual)},
                **{f'peak_RMSE_{year}': value for year, value in zip(YEARS, high)})


def select(results, routes):
    by_setting = {(route, candidate): np.stack([results[route, candidate, year] for year in YEARS])
                  for route in routes for candidate in CANDIDATES}
    direct = [curve_row(route, candidate, curve, curve[:, 0, :].mean(axis=0).argmin(), 'overall')
              for (route, candidate), curve in by_setting.items()]
    winners = {route: min((r for r in direct if r['route'] == route), key=lambda r: r['cv_rmse'])
               for route in routes}
    primary = min(winners.values(), key=lambda row: row['cv_rmse'])
    screened = []
    for (route, candidate), curve in by_setting.items():
        average, peak = curve.mean(axis=0)
        admissible = np.flatnonzero(average <= 1.03 * primary['cv_rmse'])
        if admissible.size:
            index = admissible[peak[admissible].argmin()]
            screened.append(curve_row(route, candidate, curve, index, 'high_concentration'))
    peak = min(screened, key=lambda row: (row['cv_peak_rmse'], row['cv_rmse']))
    return direct + screened, dict(refined=primary, high_tail=peak, **winners)


def evaluate(data, design, columns, winners):
    frame = pd.read_csv(DEST / '污染背景参照_逐站日预测.csv', parse_dates=['Date'])
    test = data.Date.ge(TEST_START)
    keys = ['source_excel_row', 'Date', 'Site', 'CPM', 'CO3']
    assert len(frame) == test.sum() == 7304
    pd.testing.assert_frame_equal(
        frame[keys], data.loc[test, keys].reset_index(drop=True), check_dtype=False,
    )
    predictions = {}
    model_files = {}
    for name, config in winners.items():
        route = config['route']
        candidate = (config['history'], config['depth'], config['tail_weight'])
        rounds = config['rounds']
        model_key = (route, *candidate, rounds)
        if model_key not in predictions:
            take, weights, residual, offset, anchor, parameters = fit_inputs(
                data, design, route, candidate, TEST_START,
            )
            model = xgb.train(parameters, matrix(design, residual, columns[route], take, weights),
                              num_boost_round=rounds)
            model.save_model(RAW / f'{name}.ubj')
            (RAW / f'{name}.json').write_text(json.dumps(
                dict(training=config, tree_parameters=parameters, tree_columns=columns[route], anchor=anchor),
                indent=2, ensure_ascii=False), encoding='utf-8')
            fitted = model.predict(matrix(design, residual, columns[route], test)).astype(float)
            if anchor is not None:
                fitted += offset[test.to_numpy()]
            predictions[model_key] = (fitted, name)
        frame[name], model_files[name] = predictions[model_key]
    (RAW / 'model_files.json').write_text(json.dumps(model_files, indent=2), encoding='utf-8')

    q90 = float(data.CPM[~test].quantile(.90))
    compare = ['pollution_memory', *winners]
    scores = bootstrap_scores(frame, compare, q90)
    days = []
    for year, subset in frame.groupby('custom_year'):
        for name in compare:
            days.append(dict(year=year, model=name,
                             **error_metrics(subset.CPM.to_numpy(), subset[name].to_numpy())))
    event = frame.CPM.ge(q90)
    events = []
    for name in compare:
        flag = frame[name].ge(q90)
        hits = int((flag & event).sum())
        count = int(flag.sum())
        events.append(dict(model=name, cutoff=q90, observed=int(event.sum()),
                           estimated=count, hits=hits,
                           recall=hits / event.sum(), precision=hits / count if count else np.nan))
    frame.to_csv(RAW / '逐站日预测.csv', index=False, encoding='utf-8-sig')
    scores.to_csv(REPORT / '第二轮_同样本验证及配对区间.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(days).to_csv(REPORT / '第二轮_逐年验证.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(events).to_csv(REPORT / '第二轮_高浓度识别.csv', index=False, encoding='utf-8-sig')
    print('训练期P90', q90, flush=True)
    print(scores[scores.model.isin(['pollution_memory', 'refined', 'high_tail'])].round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(events).round(3).to_string(index=False), flush=True)


def main():
    (RAW / 'validation_curves').mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    design, columns = make_design(data, weather)
    protocol = dict(selection_years=YEARS, heldout_start=str(TEST_START.date()),
                    candidates=CANDIDATES, rounds=ROUNDS, feature_sets=columns,
                    primary='Minimum average annual validation RMSE.',
                    high_tail='Minimum average annual P90 subset RMSE with overall RMSE at most 3% above primary.',
                    lag_policy='Prior calendar days only. Other-site PM2.5 excludes the target station.',
                    scope='Same-day estimation. The 2023–25 fixed holdout was examined in prior work.',
                    scenario_labels_used_for_training=False)
    (RAW / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    results = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(validate, data, design, route, names, candidate, year): (route, candidate, year)
                for route, names in columns.items() for candidate in CANDIDATES for year in YEARS}
        for done, job in enumerate(as_completed(jobs), 1):
            results[jobs[job]] = job.result()
            if done % 12 == 0:
                print(f'训练期验证 {done}/{len(jobs)}', flush=True)
    rows, winners = select(results, columns)
    assert max(row['rounds'] for row in winners.values()) < ROUNDS - 10, 'Extend the planned round grid.'
    pd.DataFrame(rows).to_csv(REPORT / '第二轮_训练期逐年选参.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([dict(model=name, **row) for name, row in winners.items()]).to_csv(
        REPORT / '第二轮_锁定参数.csv', index=False, encoding='utf-8-sig',
    )
    for name, row in winners.items():
        print(name, row['route'], row['rounds'], row['cv_rmse'], row['cv_peak_rmse'], flush=True)
    evaluate(data, design, columns, winners)


if __name__ == '__main__':
    main()
