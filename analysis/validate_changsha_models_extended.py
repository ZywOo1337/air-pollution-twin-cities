"""Strict nested rolling-year validation of Changsha station-day PM2.5 models.

Outer research years are March through the following February.  All model
selection for an outer year uses only its two preceding research years, each
validated against strictly earlier observations.  K-means labels are used only
to describe validation errors, never as predictors.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import (
    OUT as ORIGINAL, ROOT, SEASONS, SOURCE, design_matrix, load_records, matrix,
    write_csv,
)

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = ROOT / 'outputs/changsha_episode_analysis_20261108/模型验证'
SEED = 20261106
CALENDAR = ['doy_sin', 'doy_cos', 'elapsed_years']
MODELS = ['weather', 'weather_o3', 'weather_no_calendar',
          'weather_o3_no_calendar', 'gases', 'gases_o3']
LABELS = {
    'weather': '气象、时间、站点', 'weather_o3': '气象、时间、站点+O3',
    'weather_no_calendar': '气象、站点（无时间）',
    'weather_o3_no_calendar': '气象、站点+O3（无时间）',
    'gases': '气象、时间、站点+CO/NO2/SO2',
    'gases_o3': '气象、时间、站点+CO/NO2/SO2+O3',
    'season_median': '仅训练期季节PM2.5中位数',
}
VERSION = 'nested-annual-v1-20261108'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(type(value).__name__)


def period(year):
    return pd.Timestamp(year=int(year), month=3, day=1), pd.Timestamp(year=int(year) + 1, month=3, day=1)


def metrics(truth, fitted):
    truth, fitted = np.asarray(truth, dtype=float), np.asarray(fitted, dtype=float)
    if not len(truth) or not (np.isfinite(truth).all() and np.isfinite(fitted).all()):
        raise ValueError('Scores require nonempty, finite, exactly paired outcomes and predictions.')
    residual = fitted - truth
    centered = truth - truth.mean()
    total = np.dot(centered, centered)
    return {'MAE': float(np.abs(residual).mean()), 'RMSE': float(np.sqrt(np.square(residual).mean())),
            'R2': float(1 - np.dot(residual, residual) / total) if total > 0 else np.nan,
            'bias': float(residual.mean())}


def base_parameters(threads):
    return {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
            'nthread': threads, 'seed': SEED, 'lambda': 2., 'max_bin': 128,
            'subsample': 1., 'colsample_bytree': 1., 'device': 'cpu'}


def select_inside_year(data, features, columns, model_name, outer_year, threads,
                       max_rounds, early_stop, trace, trace_path):
    """Select using earlier outcomes only; no outer-test DMatrix is created here."""
    windows = []
    for year in [outer_year - 2, outer_year - 1]:
        start, stop = period(year)
        training = data.Date.lt(start)
        validation = data.Date.ge(start) & data.Date.lt(stop)
        if not training.any() or not validation.any():
            raise ValueError(f'Missing rolling inner observations for {outer_year}, {year}.')
        assert data.loc[training, 'Date'].max() < data.loc[validation, 'Date'].min()
        assert stop <= period(outer_year)[0]
        windows.append((year, training, validation,
                        matrix(features, data.CPM, training, columns, threads),
                        matrix(features, data.CPM, validation, columns, threads)))
    summaries = []
    for candidate, (depth, eta, child) in enumerate(itertools.product([2, 3, 4], [.03, .06], [12, 30]), 1):
        params = {**base_parameters(threads), 'max_depth': depth, 'eta': eta, 'min_child_weight': child}
        scores, rounds, indices = [], [], []
        started = perf_counter()
        for year, training, validation, train_matrix, valid_matrix in windows:
            fitted = xgb.train(params, train_matrix, num_boost_round=max_rounds,
                               evals=[(valid_matrix, 'inner_validation')],
                               early_stopping_rounds=early_stop, verbose_eval=False)
            best_round = int(fitted.best_iteration) + 1
            score = float(fitted.best_score)
            # Explicitly use the best iteration, rather than the trees after early stopping.
            predictions = fitted.predict(valid_matrix, iteration_range=(0, best_round))
            calculated = metrics(data.loc[validation, 'CPM'].to_numpy(), predictions)['RMSE']
            np.testing.assert_allclose(calculated, score, rtol=2e-7, atol=1e-5)
            row = {'outer_year': outer_year, 'model': model_name, 'candidate': candidate,
                   'inner_year': year, 'max_depth': depth, 'eta': eta, 'min_child_weight': child,
                   'best_round': best_round, 'best_RMSE': score,
                   'trained_rounds': int(fitted.num_boosted_rounds()),
                   'hit_round_limit': int(fitted.num_boosted_rounds()) == max_rounds,
                   'train_start': data.loc[training, 'Date'].min().date().isoformat(),
                   'train_end': data.loc[training, 'Date'].max().date().isoformat(),
                   'validation_start': data.loc[validation, 'Date'].min().date().isoformat(),
                   'validation_end': data.loc[validation, 'Date'].max().date().isoformat(),
                   'n_train': int(training.sum()), 'n_validation': int(validation.sum()),
                   'selected_candidate': False}
            indices.append(len(trace))
            trace.append(row)
            scores.append(score)
            rounds.append(best_round)
        # Round halves up, so the median of two integer best iterations is reproducible.
        outer_rounds = int(np.floor(np.median(rounds) + .5))
        summaries.append({'candidate': candidate, 'mean_RMSE': float(np.mean(scores)),
                          'rounds': outer_rounds, 'params': params, 'trace_indices': indices,
                          'inner_best_rounds': rounds})
        write_csv(pd.DataFrame(trace), trace_path)
        print('INNER_CANDIDATE', outer_year, model_name, candidate, '/12',
              f'RMSE={np.mean(scores):.5f}', 'best_rounds', rounds,
              f'seconds={perf_counter()-started:.2f}', flush=True)
    selected = min(summaries, key=lambda row: (row['mean_RMSE'], row['candidate']))
    for index in selected['trace_indices']:
        trace[index]['selected_candidate'] = True
    write_csv(pd.DataFrame(trace), trace_path)
    return selected


def contexts(table, include_sites=False):
    """Yield pooled and annual groups; no model is refit within these groups."""
    scopes = [('pooled', 'ALL', table)]
    scopes.extend(('annual', int(year), part) for year, part in table.groupby('outer_year', sort=True))
    for scope, year, part in scopes:
        yield {'scope': scope, 'outer_year': year, 'group_type': 'overall', 'group': '全部'}, part
        for season, sub in part.groupby('get_season', sort=False):
            yield {'scope': scope, 'outer_year': year, 'group_type': 'season', 'group': season}, sub
        for code, sub in part.groupby('Regime_code', sort=True):
            yield {'scope': scope, 'outer_year': year, 'group_type': 'regime', 'group': code}, sub
        if include_sites:
            for site, sub in part.groupby('Site', sort=True):
                yield {'scope': scope, 'outer_year': year, 'group_type': 'site', 'group': site}, sub


def evaluation_tables(oof):
    rows = []
    for identity, part in contexts(oof, include_sites=True):
        for model in [*MODELS, 'season_median']:
            rows.append({**identity, 'model': model, 'model_label': LABELS[model],
                         'n_records': len(part), 'n_dates': part.Date.nunique(),
                         'n_sites': part.Site.nunique(),
                         **metrics(part.CPM.to_numpy(), part['pred_' + model].to_numpy())})
    return pd.DataFrame(rows)


def date_block_table(oof, block_days=14):
    """Calendar blocks stay inside research-year × season and retain all stations."""
    month = oof.get_season.map(dict(zip(SEASONS, [3, 6, 9, 12])))
    if month.isna().any():
        raise ValueError('Unknown season for paired date blocks.')
    start = pd.to_datetime({'year': oof.custom_year, 'month': month, 'day': 1})
    work = oof[['outer_year', 'custom_year', 'get_season', 'Regime_code', 'Date', 'Site']].copy()
    work['calendar_block'] = ((oof.Date - start).dt.days // block_days).to_numpy(dtype=int)
    work['n_records'] = 1
    for model in MODELS:
        residual = oof['pred_' + model].to_numpy(dtype=float) - oof.CPM.to_numpy(dtype=float)
        work[model + '_absolute'] = np.abs(residual)
        work[model + '_square'] = residual ** 2
    return work


def paired_date_block_intervals(oof, block_days=14, repeats=2000):
    """Paired loss bootstrap for fixed OOF predictions, not retraining uncertainty."""
    blocks_source = date_block_table(oof, block_days)
    comparisons = [('主比较', 'weather', 'weather_o3'),
                   ('无时间特征敏感性', 'weather_no_calendar', 'weather_o3_no_calendar'),
                   ('其他气体敏感性', 'gases', 'gases_o3')]
    loss_columns = [model + suffix for model in MODELS for suffix in ['_absolute', '_square']]
    sums = ['n_records', *loss_columns]
    rows = []
    rng = np.random.default_rng(SEED + block_days)
    for identity, part in contexts(oof):
        work = blocks_source.loc[part.index]
        # Grouping a regime after defining the calendar blocks preserves all of its
        # observations within the original dates/blocks, without bridging seasons.
        blocks = work.groupby(['custom_year', 'get_season', 'calendar_block'], sort=True)[sums].sum().reset_index()
        total = blocks[sums].sum().to_numpy(dtype=float)
        draws = np.zeros((repeats, len(sums)), dtype=float)
        for _, stratum in blocks.groupby(['custom_year', 'get_season'], sort=True):
            values = stratum[sums].to_numpy(dtype=float)
            index = rng.integers(0, len(values), size=(repeats, len(values)))
            draws += values[index].sum(axis=1)
        enough = len(blocks) >= 5 and part.Date.nunique() >= 30
        for comparison, baseline, added in comparisons:
            for metric, suffix in [('MAE', '_absolute'), ('RMSE', '_square')]:
                base_index, added_index = sums.index(baseline + suffix), sums.index(added + suffix)
                baseline_draw, added_draw = draws[:, base_index] / draws[:, 0], draws[:, added_index] / draws[:, 0]
                baseline_point, added_point = total[base_index] / total[0], total[added_index] / total[0]
                if metric == 'RMSE':
                    baseline_draw, added_draw = np.sqrt(baseline_draw), np.sqrt(added_draw)
                    baseline_point, added_point = np.sqrt(baseline_point), np.sqrt(added_point)
                delta = added_draw - baseline_draw
                lo, hi = np.quantile(delta, [.025, .975]) if enough else [np.nan, np.nan]
                rows.append({**identity, 'comparison': comparison, 'baseline_model': baseline,
                             'added_model': added, 'metric': metric, 'n_records': len(part),
                             'n_dates': part.Date.nunique(), 'n_blocks': len(blocks),
                             'block_days': block_days, 'repeats': repeats, 'CI_supported': enough,
                             'baseline': baseline_point, 'with_O3': added_point,
                             'delta_added_minus_baseline': added_point - baseline_point,
                             'delta_lo95': lo, 'delta_hi95': hi,
                             'gain_baseline_minus_added': baseline_point - added_point,
                             'gain_lo95': -hi, 'gain_hi95': -lo})
    audit = blocks_source.groupby(['custom_year', 'get_season', 'calendar_block'], sort=True).agg(
        n_records=('n_records', 'sum'), n_dates=('Date', 'nunique'),
        first_date=('Date', 'min'), last_date=('Date', 'max'))
    loss = blocks_source.groupby(['custom_year', 'get_season', 'calendar_block'], sort=True)[loss_columns].sum()
    return pd.DataFrame(rows), audit.join(loss).reset_index()


def run(source, out, threads=4, first_year=2018, last_year=2024,
        max_rounds=1000, early_stop=60, repeats=2000):
    started = perf_counter()
    if min(threads, max_rounds, early_stop, repeats) < 1 or first_year > last_year:
        raise ValueError('Invalid positive runtime settings or outer-year range.')
    data = load_records(source)
    derived_year = data.Date.dt.year - data.Date.dt.month.lt(3).astype(int)
    np.testing.assert_array_equal(data.custom_year.to_numpy(dtype=int), derived_year)
    if data.Date.min() != pd.Timestamp('2015-03-01'):
        raise ValueError('elapsed_years requires the original fixed 2015-03-01 anchor.')
    original_metadata_path = ORIGINAL / '建模元数据.json'
    original = json.loads(original_metadata_path.read_text(encoding='utf-8'))
    if original['source_sha256'] != sha256(source):
        raise ValueError('The source no longer matches the original verified table.')
    features, specs, _ = design_matrix(data)
    # This transform is deterministic: the original known station schema and date
    # anchor do not estimate means, categories, scaling, or outcomes from test years.
    for name in ['weather', 'weather_o3', 'gases', 'gases_o3']:
        if specs[name] != original['models'][name]['features']:
            raise ValueError(f'Original feature schema has changed for {name}.')
    specs['weather_no_calendar'] = [c for c in specs['weather'] if c not in CALENDAR]
    specs['weather_o3_no_calendar'] = [c for c in specs['weather_o3'] if c not in CALENDAR]
    if any(any('cluster' in c.lower() or 'regime' in c.lower() for c in specs[name]) for name in MODELS):
        raise AssertionError('Regime labels must never be predictors.')
    site_columns = [c for c in features if c.startswith('site_')]
    if len(site_columns) != 10 or not features[site_columns].sum(axis=1).eq(1).all():
        raise ValueError('The fixed station dummy schema must encode exactly one station per row.')
    expected_elapsed = (data.Date - pd.Timestamp('2015-03-01')).dt.days.to_numpy() / 365.25
    np.testing.assert_allclose(features.elapsed_years, expected_elapsed, rtol=1e-7, atol=1e-6)
    out.mkdir(parents=True, exist_ok=True)
    (out / '逐折预测').mkdir(exist_ok=True)
    source_fields = ['source_excel_row', 'Date', 'Site', 'custom_year', 'get_season',
                     'Kmeans_cluster', 'Regime_code', 'Regime_description', 'CPM', 'CO3', 'Day_RH']
    predictions = data[source_fields].copy()
    predictions['outer_year'] = pd.Series(pd.NA, index=predictions.index, dtype='Int64')
    predictions['prediction_status'] = 'warmup_no_OOF_prediction'
    for name in [*MODELS, 'season_median']:
        predictions['pred_' + name] = np.nan
    trace, outer_parameters, split_rows, baseline_rows = [], [], [], []
    for outer_year in range(first_year, last_year + 1):
        fold_started = perf_counter()
        start, stop = period(outer_year)
        train = data.Date.lt(start)
        test = data.Date.ge(start) & data.Date.lt(stop)
        if not train.any() or not test.any():
            raise ValueError(f'Missing outer observations for {outer_year}.')
        assert data.loc[train, 'Date'].max() < data.loc[test, 'Date'].min()
        if predictions.loc[test, 'outer_year'].notna().any():
            raise AssertionError('An observation receives two OOF predictions.')
        for role, mask in [('train', train), ('test', test)]:
            part = data.loc[mask]
            split_rows.append({'outer_year': outer_year, 'role': role, 'n_records': len(part),
                               'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                               'first_date': part.Date.min(), 'last_date': part.Date.max(),
                               'inner_validation_years': f'{outer_year-2},{outer_year-1}'})
        print('OUTER_START', outer_year, 'train', int(train.sum()), 'test', int(test.sum()), flush=True)
        selections = {}
        for model_name in ['weather', 'weather_o3']:
            selections[model_name] = select_inside_year(
                data, features, specs[model_name], model_name, outer_year, threads,
                max_rounds, early_stop, trace, out / '嵌套内层调参完整轨迹.csv')
        for model_name in MODELS:
            selection_name = model_name if model_name in selections else 'weather_o3'
            selection = selections[selection_name]
            columns = specs[model_name]
            fitted = xgb.train(selection['params'], matrix(features, data.CPM, train, columns, threads),
                               num_boost_round=selection['rounds'])
            # The test outcomes are supplied only to the metric calculation below.
            testing = xgb.DMatrix(features.loc[test, columns], nthread=threads)
            fitted_values = fitted.predict(testing)
            if not np.isfinite(fitted_values).all():
                raise ValueError('A fitted outer model produced nonfinite predictions.')
            predictions.loc[test, 'pred_' + model_name] = fitted_values
            outer_parameters.append({'outer_year': outer_year, 'model': model_name,
                                     'selection_source': selection_name,
                                     'independently_tuned': model_name in selections,
                                     'selected_candidate': selection['candidate'],
                                     'inner_mean_best_RMSE': selection['mean_RMSE'],
                                     'rounds': selection['rounds'],
                                     'inner_best_rounds': json.dumps(selection['inner_best_rounds']),
                                     'feature_count': len(columns),
                                     **selection['params']})
            print('OUTER_MODEL', outer_year, model_name, 'rounds', selection['rounds'],
                  metrics(data.loc[test, 'CPM'].to_numpy(), fitted_values), flush=True)
        season_medians = data.loc[train].groupby('get_season')['CPM'].median()
        baseline = data.loc[test, 'get_season'].map(season_medians)
        if baseline.isna().any():
            raise ValueError('The training history lacks an outer-test season for the median baseline.')
        predictions.loc[test, 'pred_season_median'] = baseline.to_numpy()
        for season, median in season_medians.items():
            baseline_rows.append({'outer_year': outer_year, 'season': season, 'train_median_CPM': median,
                                  'n_training': int((train & data.get_season.eq(season)).sum())})
        predictions.loc[test, 'outer_year'] = outer_year
        predictions.loc[test, 'prediction_status'] = 'strict_nested_time_OOF'
        write_csv(predictions.loc[test], out / '逐折预测' / f'{outer_year}_全部站点日OOF预测.csv')
        write_csv(pd.DataFrame(outer_parameters), out / '各外折模型参数与轮数.csv')
        write_csv(pd.DataFrame(split_rows), out / '年度外层时间划分.csv')
        print('OUTER_FINISHED', outer_year, f'seconds={perf_counter()-fold_started:.1f}', flush=True)

    oof = predictions.loc[predictions.outer_year.notna()].copy()
    expected = data.custom_year.between(first_year, last_year)
    np.testing.assert_array_equal(oof.source_excel_row, data.loc[expected, 'source_excel_row'])
    if oof.duplicated(['Site', 'Date']).any() or oof.filter(like='pred_').isna().any().any():
        raise AssertionError('Missing or duplicated OOF station-day predictions.')
    scores = evaluation_tables(oof)
    intervals, blocks = paired_date_block_intervals(oof, block_days=14, repeats=repeats)
    outputs = {
        '全部原始站点日及OOF状态.csv': predictions,
        '年度时间外OOF_全部站点日预测.csv': oof,
        'OOF_年度季节气象类别与站点指标.csv': scores,
        'OOF_臭氧增量配对日期块置信区间.csv': intervals,
        'OOF_14日历天块审计.csv': blocks,
        '训练季节中位数基线.csv': pd.DataFrame(baseline_rows),
        '模型特征清单.csv': pd.DataFrame([{'model': name, 'feature_order': i, 'feature': feature}
                                          for name in MODELS for i, feature in enumerate(specs[name])]),
    }
    for name, frame in outputs.items():
        write_csv(frame, out / name)
    methodology = '''# 长沙PM2.5严格嵌套年度时间验证

外层研究年为3月1日至次年2月底；每折只使用该研究年开始前的站点日记录训练。
7个外层年度默认2018—2024，前三年2015—2017是首次训练历史，没有OOF预测。
内层为每个外测年前两个研究年的滚动验证，每个内层训练只含其验证年以前的数据。
天气时间站点与加入同日O3两个主模型各自选择12组参数；候选树深2/3/4、学习率0.03/0.06、最小叶权12/30。
内层上限1000轮，60轮早停；以两内层最佳RMSE的简单平均选参数。
外层轮数为所选参数在两内层最佳轮数的中位数（0.5向上取整）；外测年不早停、不选参。
无时间特征±O3、加入其他气体±O3四个敏感性规格统一使用该外折weather_o3参数和轮数，不独立调优。
所有外层模型均重新训练；不使用原保存全量模型或原2021/2022已调参数进行早期年份验证。
训练季节中位数基线只用该外折训练历史的PM2.5季节中位数，不使用测试值。

站点dummy列固定为原10站点清单，elapsed_years固定2015-03-01为锚点；这些确定性编码不从测试结果估计。
同一日全部站点都在时间分割的同一侧；无随机行切分，无跨站同日泄漏。
已有Kmeans气象类别仅用于误差分层，不是模型输入，类内也不重训模型。

配对区间对固定OOF预测误差按研究年×季节分层，对连续14日历天非重叠块有放回抽样2000次。
同块日期的所有现有站点记录共同抽取；季节末不足14天的尾块保留，缺测记录不补齐，所有OOF样本均参与。
该区间反映样本/日期块误差变动，不包含重新调参和拟合的不确定性。
delta=加入O3误差减去基线误差，负值表示改善；gain符号相反。
主比较允许两个规格分别在严格内层调优，敏感性对使用共同参数控制规格；不是污染物因果作用检验。

这是给定同日观测天气和污染物后的回顾性PM2.5估计，不是未来一天的预报。
原污染物单位及统计时间仍须核对，指标保持原表CPM量纲，不套用空气质量阈值。
风速沿用原日平均U/V合成矢量模，不等于先逐时取模再日平均的标量风速。
本次保留全部35,646条原始记录，包括原先标记的两条待核对O3值。
'''
    (out / '验证方法与解读.md').write_text(methodology, encoding='utf-8')
    metadata = {
        'version': VERSION, 'source': str(source.resolve()), 'source_sha256': sha256(source),
        'script_sha256': sha256(__file__), 'original_metadata_sha256': sha256(original_metadata_path),
        'source_records': len(data), 'OOF_records': len(oof), 'OOF_dates': oof.Date.nunique(),
        'OOF_sites': oof.Site.nunique(), 'warmup_records_without_OOF': int(predictions.outer_year.isna().sum()),
        'outer_research_years': list(range(first_year, last_year + 1)),
        'research_year': 'March 1 inclusive to next March 1 exclusive',
        'inner_years': 'outer_year-2 and outer_year-1, each trained on strictly earlier dates',
        'grid': {'max_depth': [2, 3, 4], 'eta': [.03, .06], 'min_child_weight': [12, 30]},
        'inner_max_rounds': max_rounds, 'inner_early_stopping_rounds': early_stop,
        'selection': 'mean of two inner best RMSE; ties use stable candidate order',
        'outer_rounds': 'median of selected inner best rounds, half rounded upward',
        'primary_independently_tuned_models': ['weather', 'weather_o3'],
        'sensitivity_parameter_source': 'same outer-fold weather_o3 selected params/rounds',
        'no_outer_test_selection_or_early_stopping': True,
        'all_outer_models_fit_from_scratch': True, 'Kmeans_predictor': False,
        'same_date_all_stations_same_side_of_split': True,
        'elapsed_years_anchor': '2015-03-01', 'fixed_site_columns': site_columns,
        'bootstrap': {'days': 14, 'repeats': repeats, 'strata': 'research_year x season',
                      'method': 'paired nonoverlapping calendar-block resampling',
                      'retain_partial_season_end_blocks': True,
                      'all_existing_records_of_each_date_sampled_together': True,
                      'minimum_total_blocks_for_CI': 5, 'minimum_dates_for_CI': 30,
                      'conditional_on_fitted_OOF_predictions': True},
        'same_day_observed_covariates': True, 'pollutant_units_and_aggregation_pending': True,
        'xgboost': xgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
        'elapsed_seconds': perf_counter() - started,
        'output_sha256': {name: sha256(out / name) for name in outputs},
    }
    (out / '严格嵌套年度验证元数据.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=native_json), encoding='utf-8')
    print('NESTED_VALIDATION_COMPLETE', len(oof), 'records', f'seconds={perf_counter()-started:.1f}', flush=True)
    print(scores.loc[(scores.scope == 'pooled') & (scores.group_type == 'overall')].to_string(index=False), flush=True)
    return oof, scores, intervals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--first-year', type=int, default=2018)
    parser.add_argument('--last-year', type=int, default=2024)
    parser.add_argument('--max-rounds', type=int, default=1000)
    parser.add_argument('--early-stop', type=int, default=60)
    parser.add_argument('--repeats', type=int, default=2000)
    args = parser.parse_args()
    run(args.source, args.out, args.threads, args.first_year, args.last_year,
        args.max_rounds, args.early_stop, args.repeats)
