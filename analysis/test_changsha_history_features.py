"""Nested annual evaluation of calendar-aligned weather and pollutant history."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import ROOT, SOURCE, design_matrix, load_records, write_csv
from validate_changsha_models_extended import OUT as VALIDATION, contexts, metrics, period

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = ROOT / 'outputs/changsha_model_improvement_20261108' / '历史过程参照'
SEED = 20261108
YEARS = list(range(2018, 2025))
WEATHER = ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR']
WEATHER_HISTORY = [name for column in WEATHER for name in
                   [f'hist_{column}_lag1', f'hist_{column}_mean_prev3']] + ['hist_Day_TP_sum_prev3']
POLLUTION_HISTORY = ['hist_CPM_lag1', 'hist_CPM_mean_prev3', 'hist_CPM_mean_prev7', 'hist_CO3_lag1']
INFORMATION = {
    'weather_history': '同日气象与O3、时间、站点，加过去气象',
    'pollutant_history': '同日气象与O3、时间、站点，加过去气象和已观测污染历史',
}
KEYS = ['source_excel_row', 'Date', 'Site']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=native), encoding='utf-8')
    temporary.replace(path)


def protocol(threads, workers):
    return {
        'information_sets': INFORMATION, 'source': str(SOURCE), 'seed': SEED,
        'base_features': 'Original 27 weather_o3 inputs, including same-day O3, calendar and site indicators.',
        'weather_history': WEATHER_HISTORY, 'additional_pollution_history': POLLUTION_HISTORY,
        'history_alignment': 'Within each site, reindex every calendar date, shift by one day first, '
                             'then calculate rolling statistics. Windows require all 3 or 7 calendar '
                             'observations. Missing days or incomplete starting windows remain NaN.',
        'source_values': 'Original Day_* and pollutant values. Units and within-day aggregation remain pending.',
        'pollutant_history_protocol': 'Rolling observed history. Earlier observed outcomes within an '
                                      'outer test year may enter a later test date. This is daily retrospective '
                                      'estimation with observed history available, including previous-day '
                                      'pollution. It is a richer information set and not a year-start forecast '
                                      'for an entire unobserved year.',
        'outer_research_years': YEARS,
        'inner_validation_years': 'outer_year-2 and outer_year-1, each trained on strictly earlier dates.',
        'candidate_grid': {'max_depth': [2, 4, 6], 'min_child_weight': [12, 30]},
        'fixed_parameters': {'eta': .05, 'lambda': 5., 'max_bin': 256, 'subsample': .85, 'colsample_bytree': .9},
        'round_selection': 'For each candidate, minimize the mean validation RMSE at the same round '
                           'across both inner years. Select candidate and round by this common curve. '
                           'Stable candidate order resolves exact ties.',
        'initial_round_budget': 1000, 'extension_trigger': 950, 'extended_round_budget': 2000,
        'extension': 'If the selected candidate common optimum is at least 950 in the 1000-round stage, '
                     'rerun all six candidates and both inner years for 2000 complete rounds, then reselect.',
        'early_stopping': False, 'outer_results_used_for_selection': False,
        'nthread_per_fit': threads, 'parallel_inner_fits': workers,
        'comparison': 'Historical information models are independently nested. Relative to the previous '
                      'strict OOF baseline, candidate grid and common-round selection also differ.',
    }


def historical_features(data):
    design, specs, _ = design_matrix(data)
    history = pd.DataFrame(index=data.index, columns=[*WEATHER_HISTORY, *POLLUTION_HISTORY], dtype=float)
    audits = []
    calendar = pd.date_range(data.Date.min(), data.Date.max())
    for site, part in data.groupby('Site', sort=True):
        expanded = part.set_index('Date').reindex(calendar)
        shifted = expanded[[*WEATHER, 'Day_TP', 'CPM', 'CO3']].shift(1)
        local = {}
        for column in WEATHER:
            local[f'hist_{column}_lag1'] = shifted[column]
            local[f'hist_{column}_mean_prev3'] = shifted[column].rolling(3, min_periods=3).mean()
        local['hist_Day_TP_sum_prev3'] = shifted.Day_TP.rolling(3, min_periods=3).sum()
        local['hist_CPM_lag1'] = shifted.CPM
        local['hist_CPM_mean_prev3'] = shifted.CPM.rolling(3, min_periods=3).mean()
        local['hist_CPM_mean_prev7'] = shifted.CPM.rolling(7, min_periods=7).mean()
        local['hist_CO3_lag1'] = shifted.CO3
        for name, values in local.items():
            history.loc[part.index, name] = values.reindex(part.Date).to_numpy()

        row_lags = np.column_stack([
            expanded.source_excel_row.shift(days).to_numpy() for days in range(1, 8)
        ])[calendar.get_indexer(part.Date)]
        counts3, counts7 = np.isfinite(row_lags[:, :3]).sum(axis=1), np.isfinite(row_lags).sum(axis=1)
        lag1_date = (part.Date - pd.Timedelta(days=1)).where(np.isfinite(row_lags[:, 0]))
        audit = part[KEYS].copy()
        audit['lag1_expected_date'] = part.Date - pd.Timedelta(days=1)
        audit['lag1_observed_date'] = lag1_date
        audit['lag1_source_excel_row'] = row_lags[:, 0]
        audit['prior3_start'] = part.Date - pd.Timedelta(days=3)
        audit['prior3_end'] = part.Date - pd.Timedelta(days=1)
        audit['prior3_observed_dates'] = counts3
        audit['prior7_start'] = part.Date - pd.Timedelta(days=7)
        audit['prior7_end'] = part.Date - pd.Timedelta(days=1)
        audit['prior7_observed_dates'] = counts7
        for count in [3, 7]:
            audit[f'prior{count}_source_rows_newest_to_oldest'] = [
                ','.join(str(int(value)) if np.isfinite(value) else 'NA' for value in row[:count])
                for row in row_lags
            ]
        assert audit.lag1_observed_date.dropna().lt(audit.Date.loc[audit.lag1_observed_date.notna()]).all()
        assert history.loc[part.index, 'hist_CPM_mean_prev3'].notna().equals(
            pd.Series(counts3 == 3, index=part.index)
        )
        assert history.loc[part.index, 'hist_CPM_mean_prev7'].notna().equals(
            pd.Series(counts7 == 7, index=part.index)
        )
        audits.append(audit)
    features = pd.concat([design, history.astype(np.float32)], axis=1)
    columns = {
        'weather_history': [*specs['weather_o3'], *WEATHER_HISTORY],
        'pollutant_history': [*specs['weather_o3'], *WEATHER_HISTORY, *POLLUTION_HISTORY],
    }
    assert len(columns['weather_history']) == 36 and len(columns['pollutant_history']) == 40
    audit = pd.concat(audits).sort_index()
    pd.testing.assert_frame_equal(audit[KEYS], data[KEYS])
    return features, columns, audit


def fit_inner(features, data, columns, parameters, validation_year, rounds, cache, signature):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved['signature']) != signature:
                raise ValueError(f'Inner checkpoint input/configuration changed: {cache}')
            return saved['rmse']
    start, stop = period(validation_year)
    train, valid = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
    if data.loc[train, 'Date'].max() >= data.loc[valid, 'Date'].min():
        raise AssertionError('Inner chronology is invalid')
    training = xgb.DMatrix(features.loc[train, columns], label=data.loc[train, 'CPM'],
                          nthread=parameters['nthread'])
    validation = xgb.DMatrix(features.loc[valid, columns], label=data.loc[valid, 'CPM'],
                            nthread=parameters['nthread'])
    result = {}
    xgb.train(parameters, training, num_boost_round=rounds, evals=[(validation, 'valid')],
              evals_result=result, verbose_eval=False)
    values = np.asarray(result['valid']['rmse'], dtype=float)
    if values.shape != (rounds,) or not np.isfinite(values).all():
        raise ValueError('Inner training did not produce the complete finite validation curve')
    temporary = cache.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, rmse=values, signature=np.asarray(signature))
    temporary.replace(cache)
    print('HISTORY_INNER_FINISHED', cache.stem, 'best', int(values.argmin() + 1), flush=True)
    return values


def choose_inside_fold(data, features, columns, name, year, base, cache_dir, signature, workers):
    candidates = list(itertools.product([2, 4, 6], [12, 30]))
    traces, summaries = [], []
    for budget in [1000, 2000]:
        curves = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = {}
            for index, (depth, child) in enumerate(candidates, 1):
                parameters = {**base, 'max_depth': depth, 'min_child_weight': child}
                for inner_year in [year - 2, year - 1]:
                    path = cache_dir / f'{name}_{year}_c{index:02d}_v{inner_year}_{budget}.npz'
                    future = executor.submit(fit_inner, features, data, columns, parameters,
                                             inner_year, budget, path, signature)
                    jobs[future] = (index, depth, child, inner_year)
            for future in as_completed(jobs):
                index, depth, child, inner_year = jobs[future]
                curve = future.result()
                curves[(index, inner_year)] = curve
                traces.append(pd.DataFrame({
                    'outer_year': year, 'information_set': name, 'candidate': index,
                    'max_depth': depth, 'min_child_weight': child, 'inner_validation_year': inner_year,
                    'round_budget': budget, 'round': np.arange(1, budget + 1), 'validation_RMSE': curve,
                }))
        stage = []
        for index, (depth, child) in enumerate(candidates, 1):
            mean = (curves[(index, year - 2)] + curves[(index, year - 1)]) / 2
            best = int(mean.argmin())
            stage.append({
                'outer_year': year, 'information_set': name, 'candidate': index,
                'max_depth': depth, 'min_child_weight': child, 'round_budget': budget,
                'rounds': best + 1, 'mean_inner_RMSE_at_common_round': mean[best],
                'earlier_inner_RMSE_at_common_round': curves[(index, year - 2)][best],
                'later_inner_RMSE_at_common_round': curves[(index, year - 1)][best],
            })
        chosen = min(stage, key=lambda row: row['mean_inner_RMSE_at_common_round'])
        for row in stage:
            row['selected_within_stage'] = row['candidate'] == chosen['candidate']
        summaries.extend(stage)
        if budget == 1000 and chosen['rounds'] >= 950:
            print('HISTORY_EXTEND_ALL_CANDIDATES', name, year, chosen['rounds'], flush=True)
            continue
        break
    chosen = {**chosen, 'max_budget_hit': chosen['rounds'] >= budget - 50}
    params = {**base, 'max_depth': chosen['max_depth'], 'min_child_weight': chosen['min_child_weight']}
    return chosen, params, pd.concat(traces, ignore_index=True), summaries


def run(out, threads, workers, protocol_only=False):
    out.mkdir(parents=True, exist_ok=True)
    rules = protocol(threads, workers)
    source_hash = digest(SOURCE)
    old_meta_path = VALIDATION / '严格嵌套年度验证元数据.json'
    old_meta = json.loads(old_meta_path.read_text(encoding='utf-8'))
    if source_hash != old_meta['source_sha256']:
        raise ValueError('Source differs from the verified strict OOF source')
    rules['source_sha256'] = source_hash
    write_json(out / '历史信息实验协议.json', rules)
    if protocol_only:
        print('HISTORY_PROTOCOL_SAVED', str(out), flush=True)
        return
    started = perf_counter()
    data = load_records(SOURCE)
    features, specs, audit = historical_features(data)
    write_csv(audit, out / '历史特征来源日期审计.csv')
    feature_rows = [
        {'information_set': name, 'position': index, 'feature': column,
         'source_missing_rows': int(features[column].isna().sum()),
         'source_missing_fraction': features[column].isna().mean()}
        for name, columns in specs.items() for index, column in enumerate(columns, 1)
    ]
    write_csv(pd.DataFrame(feature_rows), out / '历史模型特征与缺测.csv')
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest()
    signature = hashlib.sha256(json.dumps({
        'protocol': rules, 'feature_hash': fingerprint, 'xgboost': xgb.__version__
    }, sort_keys=True).encode()).hexdigest()
    cache = out / '.checkpoints'
    model_dir, prediction_dir = out / '模型', out / '逐折预测'
    for path in [cache, model_dir, prediction_dir]:
        path.mkdir(exist_ok=True)
    base = {
        'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
        'nthread': threads, 'seed': SEED, 'eta': .05, 'lambda': 5.,
        'max_bin': 256, 'subsample': .85, 'colsample_bytree': .9, 'device': 'cpu',
    }
    predictions = data[['source_excel_row', 'Date', 'Site', 'custom_year', 'get_season',
                        'Kmeans_cluster', 'Regime_code', 'CPM', 'CO3']].copy()
    predictions['prediction_status'] = 'warmup_no_OOF'
    predictions['outer_year'] = pd.Series(pd.NA, index=data.index, dtype='Int64')
    for name in INFORMATION:
        predictions['pred_' + name] = np.nan
    selections, traces, candidates, split_rows = [], [], [], []
    for year in YEARS:
        start, stop = period(year)
        train, test = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
        for role, mask in [('train', train), ('test', test)]:
            part = data.loc[mask]
            split_rows.append({'outer_year': year, 'role': role, 'n_records': len(part),
                               'n_dates': part.Date.nunique(), 'first_date': part.Date.min(),
                               'last_date': part.Date.max(), 'inner_validation_years': f'{year-2},{year-1}'})
        for name, columns in specs.items():
            print('HISTORY_OUTER_START', name, year, int(train.sum()), int(test.sum()), flush=True)
            chosen, params, curve, summary = choose_inside_fold(
                data, features, columns, name, year, base, cache, signature, workers
            )
            traces.append(curve)
            candidates.extend(summary)
            training = xgb.DMatrix(features.loc[train, columns], label=data.loc[train, 'CPM'], nthread=threads)
            model = xgb.train(params, training, num_boost_round=chosen['rounds'])
            fitted = model.predict(xgb.DMatrix(features.loc[test, columns], nthread=threads))
            if not np.isfinite(fitted).all():
                raise ValueError('Nonfinite outer prediction')
            model_path = model_dir / f'{name}_{year}.ubj'
            model.save_model(model_path)
            predictions.loc[test, 'pred_' + name] = fitted
            predictions.loc[test, 'prediction_status'] = 'nested_rolling_observed_history_OOF'
            predictions.loc[test, 'outer_year'] = year
            part = predictions.loc[test, [*KEYS, 'custom_year', 'get_season', 'CPM', 'CO3',
                                          'pred_' + name, 'prediction_status']].copy()
            write_csv(part, prediction_dir / f'{name}_{year}.csv')
            selections.append({**chosen, 'feature_count': len(columns), **params,
                               'model_sha256': digest(model_path)})
            write_csv(pd.DataFrame(selections), out / '历史模型各折参数与公共轮数.csv')
            write_csv(pd.DataFrame(candidates), out / '历史模型候选选择.csv')
            write_csv(predictions, out / '全部源行及历史模型OOF状态.csv')
            print('HISTORY_OUTER_FINISHED', name, year, chosen['rounds'],
                  metrics(data.loc[test, 'CPM'].to_numpy(), fitted), flush=True)
    expected = data.Date.ge(period(YEARS[0])[0]) & data.Date.lt(period(YEARS[-1])[1])
    oof = predictions.loc[expected].copy()
    if len(oof) != 24974 or oof[['pred_' + name for name in INFORMATION]].isna().any().any():
        raise ValueError('History features must retain all original 24,974 OOF source rows')
    reference_path = VALIDATION / '年度时间外OOF_全部站点日预测.csv'
    reference = pd.read_csv(reference_path, parse_dates=['Date'], float_precision='round_trip')
    if digest(reference_path) != old_meta['output_sha256'][reference_path.name]:
        raise ValueError('Original strict OOF prediction hash changed')
    pd.testing.assert_frame_equal(oof[KEYS].reset_index(drop=True), reference[KEYS])
    oof['pred_original_weather_o3'] = reference.pred_weather_o3.to_numpy()
    metric_rows = []
    for identity, part in contexts(oof, include_sites=True):
        for name in [*INFORMATION, 'original_weather_o3']:
            metric_rows.append({
                **identity, 'model': name, 'n_records': len(part), 'n_dates': part.Date.nunique(),
                'n_sites': part.Site.nunique(),
                **metrics(part.CPM.to_numpy(), part['pred_' + name].to_numpy()),
            })
    tables = {
        '历史模型年度OOF逐站日预测.csv': oof,
        '历史模型年度季节气象类站点指标.csv': pd.DataFrame(metric_rows),
        '历史模型完整内层学习曲线.csv': pd.concat(traces, ignore_index=True),
        '历史模型外层时间划分.csv': pd.DataFrame(split_rows),
    }
    for filename, table in tables.items():
        write_csv(table, out / filename)
    metadata = {
        'source_sha256': source_hash, 'source_records': len(data), 'OOF_records': len(oof),
        'original_strict_OOF_sha256': digest(reference_path), 'protocol_sha256': digest(out / '历史信息实验协议.json'),
        'feature_matrix_sha256': fingerprint, 'checkpoint_signature': signature,
        'history_audit_sha256': digest(out / '历史特征来源日期审计.csv'),
        'no_future_source_dates': True, 'all_original_OOF_rows_retained': True,
        'incomplete_calendar_windows_remain_NaN': True,
        'both_information_sets_independently_tuned_inside_outer_folds': True,
        'outer_results_used_for_selection': False, 'elapsed_seconds': perf_counter() - started,
        'original_comparison': 'Prior baseline used another grid and inner round rule. Comparisons to that '
                               'baseline combine historical input and training-protocol differences.',
        'pollutant_history_comparison': rules['pollutant_history_protocol'],
        'output_sha256': {filename: digest(out / filename) for filename in tables},
        'script_sha256': digest(Path(__file__)), 'xgboost': xgb.__version__,
    }
    write_json(out / '历史模型计算元数据.json', metadata)
    print('HISTORY_EXPERIMENT_COMPLETE', str(out), 'seconds', perf_counter() - started, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1:
        parser.error('Thread and worker counts must be positive')
    run(args.out, args.threads, args.workers, args.protocol_only)
