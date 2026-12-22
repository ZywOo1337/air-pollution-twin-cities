"""Time-held-out XGBoost comparisons for Changsha station-day PM2.5."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.analysis_libs').is_dir():
    sys.path.insert(0, str(ROOT / '.analysis_libs'))

import numpy as np
import pandas as pd
import xgboost as xgb

SOURCE = ROOT / 'outputs' / 'changsha_kmeans_for_advisor_annotated_20261106' / '长沙全部站点_Kmeans聚类结果.csv'
OUT = ROOT / 'outputs' / 'changsha_pm25_ozone_model_20261106'
SEASONS = ['春季', '夏季', '秋季', '冬季']
TEST_START = pd.Timestamp('2023-03-01')
VALIDATION_WINDOWS = [('2021-03-01', '2022-03-01'), ('2022-03-01', '2023-03-01')]
SEED = 20261106
MAX_ROUNDS = 600
GASES = ['CCO', 'CNO2', 'CSO2']
FEATURE_GROUPS = {
    '近地面风速': ['ws10'],
    '近地面风向': ['wd10_sin', 'wd10_cos'],
    '高空风速': ['ws500'],
    '高空风向': ['wd500_sin', 'wd500_cos'],
    '气温': ['Day_T2m'],
    '边界层高度': ['Day_BLH'],
    '相对湿度': ['Day_RH'],
    '海平面气压': ['Day_SLP'],
    '太阳辐射': ['Day_SSR'],
    '总云量': ['Day_TCC'],
    '降水': ['Day_TP'],
    '年内季节周期': ['doy_sin', 'doy_cos'],
    '长期时间趋势': ['elapsed_years'],
}
MODEL_NAMES = {
    'weather': '气象与时间、站点',
    'weather_o3': '气象与时间、站点 + O₃',
    'gases': '气象与时间、站点 + CO/NO₂/SO₂',
    'gases_o3': '气象与时间、站点 + CO/NO₂/SO₂ + O₃',
}


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.10g')


def load_records(path):
    data = pd.read_csv(path, float_precision='round_trip', parse_dates=['Date'])
    data = data.sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
    if len(data) != 35646 or data.Site.nunique() != 10 or data.duplicated(['Site', 'Date']).any():
        raise ValueError('Expected the verified Changsha table with 35,646 unique station-day rows from 10 sites.')
    raw_features = ['CPM', 'CO3', 'Wind_speed', 'Wind_from_deg', 'Day_U500', 'Day_V500'] + GASES
    raw_features += [c for fields in FEATURE_GROUPS.values() for c in fields if c.startswith('Day_')]
    if not np.isfinite(data[raw_features].to_numpy(dtype=float)).all():
        raise ValueError('Check nonfinite values in the pollutant and weather fields before training.')
    if not data.CPM.gt(0).all() or not data.CO3.gt(0).all():
        raise ValueError('Check nonpositive pollutant records before training.')
    return data


def design_matrix(data):
    features = data[['Day_T2m', 'Day_BLH', 'Day_RH', 'Day_SLP', 'Day_SSR', 'Day_TCC', 'Day_TP', *GASES, 'CO3']].copy()
    angle10 = np.deg2rad(data.Wind_from_deg)
    angle500 = np.arctan2(-data.Day_U500, -data.Day_V500)
    features['ws10'] = data.Wind_speed
    features['wd10_sin'] = np.sin(angle10)
    features['wd10_cos'] = np.cos(angle10)
    features['ws500'] = np.hypot(data.Day_U500, data.Day_V500)
    features['wd500_sin'] = np.sin(angle500)
    features['wd500_cos'] = np.cos(angle500)
    phase = 2 * np.pi * (data.Date.dt.dayofyear - 1) / 365.25
    features['doy_sin'] = np.sin(phase)
    features['doy_cos'] = np.cos(phase)
    features['elapsed_years'] = (data.Date - data.Date.min()).dt.days / 365.25
    site_indicators = pd.get_dummies(data.Site, prefix='site', dtype=np.float32)
    features = pd.concat([features, site_indicators], axis=1).astype(np.float32)
    groups = dict(FEATURE_GROUPS)
    groups['站点'] = list(site_indicators.columns)
    weather = [column for columns in groups.values() for column in columns]
    specs = {
        'weather': weather,
        'weather_o3': [*weather, 'CO3'],
        'gases': [*weather, *GASES],
        'gases_o3': [*weather, *GASES, 'CO3'],
    }
    groups.update({'O₃': ['CO3'], 'CO': ['CCO'], 'NO₂': ['CNO2'], 'SO₂': ['CSO2']})
    return features, specs, groups


def matrix(features, target, mask, columns, threads):
    return xgb.DMatrix(features.loc[mask, columns], label=target.loc[mask], nthread=threads)


def tune_and_fit(data, features, columns, name, threads):
    dates = data.Date
    target = data.CPM
    base = {
        'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
        'nthread': threads, 'seed': SEED, 'min_child_weight': 12, 'lambda': 2.0,
        'max_bin': 128, 'subsample': 1.0, 'colsample_bytree': 1.0,
    }
    windows = []
    for start, stop in VALIDATION_WINDOWS:
        train = dates < pd.Timestamp(start)
        valid = dates.ge(pd.Timestamp(start)) & dates.lt(pd.Timestamp(stop))
        windows.append((matrix(features, target, train, columns, threads),
                        matrix(features, target, valid, columns, threads)))

    candidates = []
    for depth, rate in itertools.product([3, 5], [.035, .07]):
        params = {**base, 'max_depth': depth, 'eta': rate}
        scores = []
        for train, valid in windows:
            history = {}
            xgb.train(params, train, num_boost_round=MAX_ROUNDS, evals=[(valid, 'valid')],
                      evals_result=history, verbose_eval=False)
            scores.append(np.asarray(history['valid']['rmse']))
        mean_score = np.mean(scores, axis=0)
        best = int(mean_score.argmin())
        candidates.append({
            'model': name, 'depth': depth, 'learning_rate': rate, 'rounds': best + 1,
            'validation_rmse_mean': float(mean_score[best]),
            'validation_2021_rmse': float(scores[0][best]), 'validation_2022_rmse': float(scores[1][best]),
        })
    chosen = min(candidates, key=lambda row: row['validation_rmse_mean'])
    chosen['selected'] = True
    for candidate in candidates:
        candidate.setdefault('selected', False)
    params = {**base, 'max_depth': chosen['depth'], 'eta': chosen['learning_rate']}
    model = xgb.train(params, matrix(features, target, dates < TEST_START, columns, threads),
                      num_boost_round=chosen['rounds'])
    return model, params, chosen, candidates


def error_metrics(truth, fitted):
    residual = np.asarray(fitted, dtype=float) - truth
    sse = float(np.dot(residual, residual))
    centered = truth - np.mean(truth)
    return {'n': len(truth), 'MAE': float(np.mean(np.abs(residual))),
            'RMSE': float(np.sqrt(sse / len(truth))), 'R2': float(1 - sse / np.dot(centered, centered)),
            'bias': float(np.mean(residual))}


def paired_intervals(test, prediction, block_days, repeats=2000):
    # Aggregate within date blocks before resampling. Each draw keeps all sites of each selected date together.
    date = test.Date
    season_month = test.get_season.map(dict(zip(SEASONS, [3, 6, 9, 12])))
    if season_month.isna().any():
        raise ValueError('Unknown season in the held-out records.')
    start = pd.to_datetime({'year': test.custom_year, 'month': season_month, 'day': 1})
    keys = pd.DataFrame({'year': test.custom_year, 'season': test.get_season,
                         'block': ((date - start).dt.days // block_days).astype(int), 'n': 1})
    for model, values in prediction.items():
        residual = values.astype(float) - test.CPM.to_numpy(dtype=float)
        keys[model + '_absolute'] = np.abs(residual)
        keys[model + '_square'] = residual ** 2
    blocks = keys.groupby(['year', 'season', 'block'], as_index=False, sort=True).sum()
    value_cols = [c for c in blocks.columns if c not in ['year', 'season', 'block']]
    rng = np.random.default_rng(SEED + block_days)
    intervals = []
    for season in ['全部', *SEASONS]:
        selection = blocks if season == '全部' else blocks[blocks.season == season]
        totals = np.zeros((repeats, len(value_cols)), dtype=float)
        for _, stratum in selection.groupby(['year', 'season'], sort=True):
            values = stratum[value_cols].to_numpy(dtype=float)
            index = rng.integers(0, len(values), size=(repeats, len(values)))
            totals += values[index].sum(axis=1)
        draw = pd.DataFrame(totals, columns=value_cols)
        actual = selection[value_cols].sum()
        for pair, baseline, added in [('主比较', 'weather', 'weather_o3'), ('共污染物调整', 'gases', 'gases_o3')]:
            for metric, loss in [('MAE', '_absolute'), ('RMSE', '_square')]:
                baseline_draw = draw[baseline + loss] / draw.n
                added_draw = draw[added + loss] / draw.n
                baseline_point = actual[baseline + loss] / actual.n
                added_point = actual[added + loss] / actual.n
                if metric == 'RMSE':
                    baseline_draw, added_draw = np.sqrt(baseline_draw), np.sqrt(added_draw)
                    baseline_point, added_point = np.sqrt(baseline_point), np.sqrt(added_point)
                lo, hi = np.quantile(baseline_draw - added_draw, [.025, .975])
                intervals.append({'comparison': pair, 'season': season, 'metric': metric,
                                  'block_days': block_days, 'n': int(actual.n), 'blocks': len(selection),
                                  'baseline': baseline_point, 'with_o3': added_point,
                                  'gain': baseline_point - added_point, 'lo95': lo, 'hi95': hi})
    return intervals


def grouped_shap(model, test_matrix, fitted, columns, groups):
    contributions = model.predict(test_matrix, pred_contribs=True, approx_contribs=False)
    fitted_total = contributions.astype(float).sum(axis=1)
    np.testing.assert_allclose(fitted_total, fitted, rtol=1e-5, atol=.004)
    output = pd.DataFrame(index=np.arange(len(fitted)))
    for label, group in groups.items():
        members = [columns.index(c) for c in group if c in columns]
        if members:
            output[label] = contributions[:, members].astype(float).sum(axis=1)
    output['基准预测'] = contributions[:, -1]
    np.testing.assert_allclose(output.sum(axis=1), fitted, rtol=1e-5, atol=.004)
    return output, float(np.max(np.abs(fitted_total - fitted)))


def run(source, out, threads):
    data = load_records(source)
    features, specs, groups = design_matrix(data)
    test_mask = data.Date >= TEST_START
    test = data.loc[test_mask].reset_index(drop=True)
    test_dates = set(test.Date)
    if test_dates.intersection(data.loc[~test_mask, 'Date']):
        raise AssertionError('A calendar date appears in both training and test.')
    out.mkdir(parents=True, exist_ok=True)
    models_dir = out / '模型'
    models_dir.mkdir(exist_ok=True)
    test_table = test[['source_excel_row', 'Site', 'Date', 'custom_year', 'get_season', 'Kmeans_cluster',
                       'Regime_code', 'CPM', 'CO3', 'Day_RH']].copy()
    training_meta, score_rows, search_rows, importance_rows = {}, [], [], []
    predictions, fitted_models = {}, {}
    for name, columns in specs.items():
        model, params, chosen, candidates = tune_and_fit(data, features, columns, name, threads)
        model.save_model(models_dir / f'{name}.ubj')
        holdout = matrix(features, data.CPM, test_mask, columns, threads)
        prediction = model.predict(holdout)
        predictions[name] = prediction
        test_table['pred_' + name] = prediction
        fitted_models[name] = (params, chosen['rounds'])
        search_rows.extend(candidates)
        info = {'label': MODEL_NAMES[name], 'features': columns, 'parameters': params, 'selection': chosen}
        if name.endswith('_o3'):
            shap, max_diff = grouped_shap(model, holdout, prediction, columns, groups)
            info['SHAP_max_additivity_error'] = max_diff
            keys = test[['source_excel_row', 'Site', 'Date', 'get_season', 'CO3', 'Day_RH']]
            write_csv(pd.concat([keys, shap], axis=1), out / f'测试集_SHAP_{name}.csv')
            test_table['O3_SHAP_' + name] = shap['O₃']
            for season in ['全部', *SEASONS]:
                select = np.ones(len(test), dtype=bool) if season == '全部' else test.get_season.eq(season).to_numpy()
                importance = shap.loc[select].drop(columns='基准预测').abs().mean().sort_values(ascending=False)
                for rank, (feature, value) in enumerate(importance.items(), start=1):
                    importance_rows.append({'model': name, 'season': season, 'rank': rank,
                                            'feature': feature, 'mean_abs_SHAP': value})
        training_meta[name] = info
        for season in ['全部', *SEASONS]:
            select = np.ones(len(test), dtype=bool) if season == '全部' else test.get_season.eq(season).to_numpy()
            score_rows.append({'model': name, 'season': season,
                               **error_metrics(test.CPM.to_numpy(dtype=float)[select], prediction[select])})
        print('MODEL_FINISHED', name, 'rounds', chosen['rounds'], 'test', score_rows[-5], flush=True)

    gains = paired_intervals(test, predictions, 14) + paired_intervals(test, predictions, 7)
    suspect = data.Site.eq('1335A') & data.Date.isin(pd.to_datetime(['2016-02-24', '2016-02-25']))
    flags = data.loc[suspect, ['source_excel_row', 'Date', 'Site', 'CPM', 'CO3']]
    assert len(flags) == 2 and not (suspect & test_mask).any()
    sensitivity = []
    for name in ['weather', 'weather_o3']:
        params, rounds = fitted_models[name]
        columns = specs[name]
        refit = xgb.train(params, matrix(features, data.CPM, ~test_mask & ~suspect, columns, threads),
                          num_boost_round=rounds)
        prediction = refit.predict(matrix(features, data.CPM, test_mask, columns, threads))
        sensitivity.append({'model': name, 'n_training_excluded': int(suspect.sum()),
                            **error_metrics(test.CPM.to_numpy(dtype=float), prediction)})

    splits = []
    for start, stop in VALIDATION_WINDOWS:
        for role, mask in [('train', data.Date.lt(start)), ('validation', data.Date.ge(start) & data.Date.lt(stop))]:
            part = data.loc[mask]
            splits.append({'fold': start, 'role': role, 'first_date': str(part.Date.min().date()),
                           'last_date': str(part.Date.max().date()), 'n': len(part),
                           'date_count': part.Date.nunique(), 'sites': part.Site.nunique()})
    for role, part in [('final_train', data.loc[~test_mask]), ('test', test)]:
        splits.append({'fold': 'final', 'role': role, 'first_date': str(part.Date.min().date()),
                       'last_date': str(part.Date.max().date()), 'n': len(part),
                       'date_count': part.Date.nunique(), 'sites': part.Site.nunique()})
    write_csv(pd.DataFrame(splits), out / '时间划分.csv')
    write_csv(pd.DataFrame(search_rows), out / '时间验证调参.csv')
    write_csv(pd.DataFrame(score_rows), out / '测试集模型指标.csv')
    write_csv(pd.DataFrame(gains), out / '臭氧增量误差与日期块区间.csv')
    write_csv(pd.DataFrame(importance_rows), out / '测试集_SHAP重要性.csv')
    write_csv(test_table, out / '测试集逐站逐日预测.csv')
    write_csv(flags, out / '待核查臭氧记录.csv')
    write_csv(pd.DataFrame(sensitivity), out / '待核查值剔除敏感性.csv')
    metadata = {
        'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'records': len(data), 'sites': data.Site.nunique(), 'test_records': len(test), 'test_days': test.Date.nunique(),
        'test_start': str(TEST_START.date()), 'test_end': str(test.Date.max().date()),
        'objective': 'Retrospective PM2.5 estimation with observed same-day covariates',
        'raw_pollutant_values': True, 'units_and_aggregation_pending': True,
        'Kmeans_labels_used_for_descriptive_figures_only': True, 'XGBoost': xgb.__version__,
        'NumPy': np.__version__, 'pandas': pd.__version__, 'python': sys.version.split()[0],
        'validation_windows_exclusive_end': VALIDATION_WINDOWS, 'max_rounds': MAX_ROUNDS,
        'bootstrap_repeats': 2000, 'bootstrap_nonoverlap_calendar_block_days': [14, 7],
        'bootstrap_strata': 'research year and season, all sites within a date jointly sampled',
        'SHAP': 'XGBoost exact pred_contribs, grouped by summing component attributions before mean absolute values',
        'RH_above_100_count_retained': int(data.Day_RH.gt(100).sum()),
        'suspect_rows_retained_in_primary': int(suspect.sum()), 'models': training_meta,
    }
    (out / '建模元数据.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print('MODEL_ANALYSIS_COMPLETE', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run(args.source, args.out, args.threads)
