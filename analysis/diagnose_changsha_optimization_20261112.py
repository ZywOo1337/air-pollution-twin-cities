"""Diagnose the frozen v2 PM failures before the next finite experiment.

No fitting, selection or edits to source/previous results. Log-scale errors below
score the same existing predictions; they are not log-target model predictions.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

from evaluate_changsha_dual_targets_v2 import (
    ROOT, SOURCE, TRAIN, BASE, KEYS, load_records, assert_keys, metric_values,
    thresholds, sha, save_json, save_csv,
)

OUT = ROOT / 'outputs/changsha_optimization_20261112/诊断'
OLD = ROOT / 'outputs/changsha_model_improvement_20261108'
SPECS = ['weather', 'weather_history', 'conditional_current']


def record_stats(part, target):
    y = part[target]
    return {'n_records': len(part), 'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
            'mean': y.mean(), 'median': y.median(), 'P10': y.quantile(.1), 'P25': y.quantile(.25),
            'P75': y.quantile(.75), 'P90': y.quantile(.9), 'P95': y.quantile(.95),
            'max': y.max(), 'skewness': y.skew()}


def contexts(frame):
    yield 'pooled', 'ALL', frame
    for scope, field in [('annual', 'outer_year'), ('season', 'get_season'),
                         ('regime', 'Regime_code'), ('site', 'Site')]:
        for value, part in frame.groupby(field, sort=True):
            yield scope, str(value), part
    for (year, season), part in frame.groupby(['outer_year', 'get_season'], sort=True):
        yield 'annual_season', f'{year}_{season}', part


def evaluate(part, column, global_sse=None):
    y, p = part.CPM.to_numpy(dtype=float), part[column].to_numpy(dtype=float)
    result = metric_values(y, p)
    residual = p - y
    square_sum = float(np.sum(residual ** 2))
    return {**result, 'n_records': len(part), 'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
            'observed_mean': part.CPM.mean(), 'observed_median': part.CPM.median(),
            'predicted_mean': part[column].mean(), 'observed_max': part.CPM.max(),
            'prediction_max': part[column].max(),
            'underestimation_fraction': float(np.mean(residual < 0)) if len(part) else np.nan,
            'SSE': square_sum, 'SSE_fraction_of_all_OOF': square_sum / global_sse if global_sse else np.nan,
            'RMSLE_existing_predictions_only': float(np.sqrt(np.mean((np.log1p(np.maximum(p, 0)) - np.log1p(y)) ** 2))) if len(part) else np.nan}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    source = load_records(SOURCE)
    wide = pd.read_csv(TRAIN / 'OOF_双目标各规格逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    ref = source[source.custom_year.between(2018, 2024)].reset_index(drop=True)
    assert_keys(wide, ref)
    frame = ref.copy()
    frame['outer_year'] = frame.custom_year
    current = {}
    for spec in SPECS:
        for family in ['XGB', 'Ridge']:
            model = spec + '__' + family
            column = 'pred_CPM__' + model
            frame[column] = wide[column]
            current[model] = column
    cuts = thresholds(source)
    cm = cuts[cuts.target.eq('CPM')].set_index('outer_year')
    for q in [.25, .5, .75, .90]:
        col = 'train_P' + str(int(100 * q))
        values = {year: source.loc[source.Date.lt(pd.Timestamp(year, 3, 1)), 'CPM'].quantile(q) for year in range(2018, 2025)}
        frame[col] = frame.outer_year.map(values)
    frame['concentration_band'] = np.select(
        [frame.CPM.lt(frame.train_P25), frame.CPM.lt(frame.train_P50),
         frame.CPM.lt(frame.train_P75), frame.CPM.lt(frame.train_P90)],
        ['below_train_P25', 'P25_to_P50', 'P50_to_P75', 'P75_to_P90'], default='at_or_above_train_P90')
    score_rows = []
    for model, column in current.items():
        total_sse = float(np.sum((frame[column] - frame.CPM) ** 2))
        for scope, group, part in contexts(frame):
            for tail in ['all', 'training_P75', 'training_P90']:
                chosen = part if tail == 'all' else part[part.CPM.ge(part['train_' + tail.split('_')[1]])]
                score_rows.append({'model': model, 'scope': scope, 'group': group, 'tail': tail,
                                   **evaluate(chosen, column, total_sse)})
    scores = pd.DataFrame(score_rows)
    distributions, shifts = [], []
    for target in ['CPM', 'CO3']:
        for year, part in source.groupby('custom_year', sort=True):
            distributions.append({'target': target, 'research_year': int(year), **record_stats(part, target)})
        for year in range(2018, 2025):
            start, stop = pd.Timestamp(year, 3, 1), pd.Timestamp(year + 1, 3, 1)
            train, test = source[source.Date.lt(start)], source[source.Date.ge(start) & source.Date.lt(stop)]
            a, b = record_stats(train, target), record_stats(test, target)
            shifts.append({'target': target, 'outer_year': year,
                           **{'train_' + k: v for k, v in a.items()}, **{'test_' + k: v for k, v in b.items()},
                           'test_train_mean_ratio': b['mean'] / a['mean'],
                           'test_train_P90_ratio': b['P90'] / a['P90'],
                           'test_above_train_P90_fraction': test[target].ge(a['P90']).mean()})
    bands = []
    for model, column in current.items():
        raw_res = frame[column].to_numpy() - frame.CPM.to_numpy()
        log_res = np.log1p(np.maximum(frame[column].to_numpy(), 0)) - np.log1p(frame.CPM.to_numpy())
        raw_total, log_total = float(np.sum(raw_res ** 2)), float(np.sum(log_res ** 2))
        for band, part in frame.groupby('concentration_band', sort=True):
            ix = part.index.to_numpy()
            bands.append({'model': model, 'concentration_band': band, **evaluate(part, column, raw_total),
                          'fraction_of_records': len(part) / len(frame),
                          'log1p_squared_error_sum': float(np.sum(log_res[ix] ** 2)),
                          'fraction_of_log1p_squared_error': float(np.sum(log_res[ix] ** 2) / log_total)})
    dates = []
    for model, column in current.items():
        for date, part in frame.groupby('Date', sort=True):
            dates.append({'model': model, 'Date': date, 'outer_year': part.outer_year.iloc[0],
                          'get_season': part.get_season.iloc[0], **evaluate(part, column)})
    events = pd.read_csv(BASE / '第三步个例/全部连续候选过程.csv', parse_dates=['start', 'end'])
    event_rows = []
    for event in events.itertuples(index=False):
        all_part = source[source.Date.between(event.start, event.end)]
        part = frame[frame.Date.between(event.start, event.end)]
        for model, column in current.items():
            event_rows.append({'event_id': event.event_id, 'category': event.category,
                               'start': event.start, 'end': event.end, 'days': event.days,
                               'dominant_regime': event.dominant_regime, 'model': model,
                               'n_source_records': len(all_part), 'core_OOF_complete': len(part) == len(all_part),
                               **evaluate(part, column)})
    event_table = pd.DataFrame(event_rows)
    old = pd.read_csv(OLD / '结果汇总/共同样本全部模型预测.csv', parse_dates=['Date'], float_precision='round_trip')
    assert_keys(old, ref)
    old_models = ['new_weather__xgb', 'new_weather__hybrid', 'new_weather',
                  'new_weather_o3__xgb', 'new_weather_o3__hybrid', 'new_weather_o3',
                  'ensemble_weather_o3', 'roundfix_weather_o3', 'weather_history', 'pollutant_history',
                  'persistence', 'tail_weight2', 'tail_weight4', 'tail_balanced_strict', 'tail_balanced_5pct']
    comparisons, seasonal_comparisons = [], []
    for model in old_models:
        column = 'pred_' + model
        part = frame.copy()
        part[column] = old[column]
        for tail in ['all', 'training_P90']:
            chosen = part if tail == 'all' else part[part.CPM.ge(part.train_P90)]
            comparisons.append({'batch': '20261108', 'model': model, 'tail': tail, **evaluate(chosen, column)})
            for season, season_part in chosen.groupby('get_season', sort=True):
                seasonal_comparisons.append({'batch': '20261108', 'model': model, 'season': season,
                                             'tail': tail, **evaluate(season_part, column)})
    for model, column in current.items():
        for tail in ['all', 'training_P90']:
            part = frame if tail == 'all' else frame[frame.CPM.ge(frame.train_P90)]
            comparisons.append({'batch': '20261111_v2', 'model': model, 'tail': tail, **evaluate(part, column)})
            for season, season_part in part.groupby('get_season', sort=True):
                seasonal_comparisons.append({'batch': '20261111_v2', 'model': model, 'season': season,
                                             'tail': tail, **evaluate(season_part, column)})
    policy_rows = []
    for year in range(2018, 2025):
        saved = json.loads((OLD / f'改进验证/逐外年/{year}/外层已拟合管线.json').read_text(encoding='utf-8'))
        for item in saved:
            policy_rows.append({k: item.get(k) for k in ['outer_year', 'infoset', 'family', 'policy',
                              'alpha', 'depth', 'child', 'selected_rounds', 'inner_mean_RMSE']})
    outputs = {'v2_PM分年季类别站点与高值残差.csv': scores,
               '原源各研究年污染物分布.csv': pd.DataFrame(distributions),
               '训练外测目标分布漂移.csv': pd.DataFrame(shifts),
               '原尺度与log尺度误差集中度.csv': pd.DataFrame(bands),
               'v2_PM逐日期误差.csv': pd.DataFrame(dates),
               '原150过程_PM固定OOF误差.csv': event_table,
               '旧新方案_相同键原生评分.csv': pd.DataFrame(comparisons),
               '旧新方案_同季节原生评分.csv': pd.DataFrame(seasonal_comparisons),
               '旧方案已选模型与时间权重策略.csv': pd.DataFrame(policy_rows)}
    for name, table in outputs.items():
        save_csv(table, OUT / name)
    inputs = [SOURCE, TRAIN / '运行协议.json', TRAIN / '双目标验证计算元数据.json',
              TRAIN / 'OOF_双目标各规格逐站日预测.csv', OLD / '结果汇总/共同样本全部模型预测.csv',
              BASE / '第三步个例/全部连续候选过程.csv']
    save_json({'status': 'complete', 'source_records': len(source), 'common_OOF_records': len(frame),
               'common_OOF_dates': frame.Date.nunique(), 'PM_models': list(current),
               'diagnosis_after_observing_previous_results': True,
               'log_metric_is_not_a_log_target_fit': True, 'no_models_fitted': True,
               'input_sha256': {str(p): sha(p) for p in inputs}, 'script_sha256': sha(__file__),
               'output_sha256': {name: sha(OUT / name) for name in outputs}}, OUT / '诊断计算元数据.json')
    print('OPTIMIZATION_DIAGNOSIS_COMPLETE', len(frame), 'scores', len(scores), flush=True)


if __name__ == '__main__':
    run()
