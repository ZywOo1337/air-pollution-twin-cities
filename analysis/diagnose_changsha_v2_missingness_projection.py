"""Finite, result-after diagnostic: missing past weather and nonnegative outputs.

No fitting, selection, change to the main gate, or overwrite of frozen outputs.
"""
import argparse
from pathlib import Path
import hashlib
import json

from evaluate_changsha_dual_targets_v2 import (
    ROOT, SOURCE, TRAIN, BASE, TARGETS, YEARS, KEYS, sha, read_json, save_json,
    save_csv, load_records, design_matrix, metric_values, assert_keys, thresholds,
)
import numpy as np
import pandas as pd

OUT = BASE / '第二步验收/补充诊断'


def protocol():
    return {
        'version': 'post-result-missingness-projection-diagnostic-20261111-v1',
        'post_result_diagnostic': True,
        'purpose': 'Describe whether larger past-rainfall grouped SHAP is concentrated in missing-history records; uniformly assess max(raw prediction,0).',
        'script_sha256': sha(__file__), 'source_sha256': sha(SOURCE),
        'training_protocol_sha256': sha(TRAIN / '运行协议.json'),
        'prediction_sha256': sha(TRAIN / 'OOF_双目标各规格逐站日预测.csv'),
        'history_SHAP_sha256': {target: sha(TRAIN / f'OOF_分组SHAP_{target}__weather_history.csv') for target in TARGETS},
        'keys': 'All original 24974 OOF source_excel_row/Site/Date keys, no exclusion.',
        'history': 'Independently within Site reindex full actual daily calendar; shift1 before lag1 and previous3 complete mean/sum. Keep NaN for missing source date.',
        'history_columns': ['hist_' + field + '_' + suffix for field in ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR']
                            for suffix in ['lag1', 'mean_prev3']] + ['hist_Day_TP_sum_prev3'],
        'performance_split': ['all', 'all9_complete', 'any_history_missing'],
        'performance_models': 'CPM/CO3 x weather/weather_history x XGB/Ridge; retain raw outputs.',
        'SHAP_split': 'Each target weather_history model, all 19 signed groups; all9 completeness and separately TP sum previous3 availability. No feature recomputation or SHAP adjustment.',
        'SHAP_statistics': ['n_records', 'n_dates', 'mean_abs_SHAP', 'mean_SHAP', 'rank',
                            'share_of_all19_mean_abs', 'subset_share_of_past_rainfall_absolute_contribution'],
        'projection': 'max(prediction,0) applied uniformly to all 16 distinct prediction columns, including both median references; no refit and no selection.',
        'projection_scores': 'all common OOF and target-specific outer-training P90; compare raw and projected RMSE/MAE/R2/bias, changed records.',
        'P90': 'Unchanged linear 90th percentile of all source target rows strictly before the corresponding outer March 1.',
        'no_bootstrap': True, 'no_hyperparameter_or_model_search': True,
        'original_SHAP_reconstructs_only_raw_prediction': True,
        'diagnostic_cannot_identify_missing_branch_causality': True,
        'no_frozen_output_or_final_gate_change': True,
    }


def construct_history(data):
    names = protocol()['history_columns']
    values = pd.DataFrame(np.nan, index=data.index, columns=names, dtype=float)
    prior_days = pd.Series(0, index=data.index, dtype=int)
    for _, part in data.groupby('Site', sort=True):
        expanded = part.set_index('Date').reindex(pd.date_range(data.Date.min(), data.Date.max(), freq='D'))
        observed = expanded.source_excel_row.notna().astype(int).shift(1)
        prior_days.loc[part.index] = observed.rolling(3, min_periods=3).sum().reindex(part.Date).fillna(0).astype(int).to_numpy()
        for field in ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR', 'Day_TP']:
            shifted = expanded[field].shift(1)
            if field == 'Day_TP':
                series = {'hist_Day_TP_sum_prev3': shifted.rolling(3, min_periods=3).sum()}
            else:
                series = {'hist_' + field + '_lag1': shifted,
                          'hist_' + field + '_mean_prev3': shifted.rolling(3, min_periods=3).mean()}
            for name, item in series.items():
                values.loc[part.index, name] = item.reindex(part.Date).to_numpy()
    return values.astype(np.float32), prior_days


def counts(part):
    return {'n_records': len(part), 'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique()}


def run(out=OUT, protocol_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = protocol()
    path = out / '诊断预定义协议.json'
    if path.exists():
        if read_json(path) != plan:
            raise ValueError('The frozen supplementary diagnostic changed.')
    elif protocol_only:
        save_json(plan, path)
    else:
        raise ValueError('First execute --protocol-only.')
    if protocol_only:
        print('DIAGNOSTIC_PROTOCOL_FROZEN', path, flush=True)
        return
    if (out / '补充诊断计算元数据.json').exists():
        raise ValueError('Supplementary diagnostics already complete; do not overwrite.')
    data = load_records(SOURCE)
    history, prior_days = construct_history(data)
    main = read_json(TRAIN / '运行协议.json')
    base, _, _ = design_matrix(data)
    weather = main['configurations']['CPM__weather']['features']
    total = pd.concat([base[weather], history], axis=1).astype(np.float32)
    total['CPM'], total['CO3'] = data.CPM.astype(np.float32), data.CO3.astype(np.float32)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(total, index=True).to_numpy().tobytes()).hexdigest()
    if fingerprint != main['feature_matrix_sha256']:
        raise AssertionError('Independent history reconstruction differs from fitted design.')
    selected = data.custom_year.between(2018, 2024)
    source = data.loc[selected].reset_index(drop=True)
    h = history.loc[selected].reset_index(drop=True)
    wide = pd.read_csv(TRAIN / 'OOF_双目标各规格逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    assert_keys(wide, source)
    complete = h.notna().all(axis=1).to_numpy()
    tp_complete = h.hist_Day_TP_sum_prev3.notna().to_numpy()
    masks = {'all': np.ones(len(wide), dtype=bool), 'all9_complete': complete, 'any_history_missing': ~complete}
    records = wide[[*KEYS, 'outer_year', 'get_season', 'Regime_code']].copy()
    records = pd.concat([records, h], axis=1)
    records['all9_history_complete'] = complete
    records['TP_prev3_complete'] = tp_complete
    records['n_missing_history_columns'] = h.isna().sum(axis=1)
    records['missing_pattern_1_is_missing'] = h.isna().astype(int).astype(str).agg(''.join, axis=1)
    records['prior3_observed_days'] = prior_days.loc[selected].to_numpy()
    records['lag1_calendar_date'] = records.Date - pd.Timedelta(days=1)
    records['prior3_calendar_start'] = records.Date - pd.Timedelta(days=3)
    records['prior3_calendar_end'] = records.Date - pd.Timedelta(days=1)
    missing_rows = []
    for name in h:
        mask = h[name].isna()
        missing_rows.append({'feature': name, 'missing_records': int(mask.sum()),
                             'missing_dates': int(wide.loc[mask, 'Date'].nunique()),
                             'missing_fraction': float(mask.mean())})
    patterns = records.groupby('missing_pattern_1_is_missing', sort=True).agg(
        n_records=('source_excel_row', 'size'), n_dates=('Date', 'nunique'),
        n_sites=('Site', 'nunique'), n_missing_columns=('n_missing_history_columns', 'first')).reset_index()
    score_rows, gains = [], []
    for target in TARGETS:
        for subset, mask in masks.items():
            part = wide.loc[mask]
            for spec in ['weather', 'weather_history']:
                for model in ['XGB', 'Ridge']:
                    column = f'pred_{target}__{spec}__{model}'
                    score_rows.append({'target': target, 'spec': spec, 'model': model, 'subset': subset,
                                       **counts(part), **metric_values(part[target], part[column])})
            for model in ['XGB', 'Ridge']:
                a = metric_values(part[target], part[f'pred_{target}__weather__{model}'])
                b = metric_values(part[target], part[f'pred_{target}__weather_history__{model}'])
                gains.append({'target': target, 'model': model, 'subset': subset, **counts(part),
                              'RMSE_gain_weather_minus_history': a['RMSE'] - b['RMSE'],
                              'MAE_gain_weather_minus_history': a['MAE'] - b['MAE'],
                              'bias_weather': a['bias'], 'bias_history': b['bias']})
    shap_rows, rainfall_rows = [], []
    for target in TARGETS:
        shap = pd.read_csv(TRAIN / f'OOF_分组SHAP_{target}__weather_history.csv', parse_dates=['Date'], float_precision='round_trip')
        assert_keys(shap, source)
        groups = list(main['configurations'][target + '__weather_history']['groups'])
        rainfall = '前期降水'
        total_abs_rain = float(shap[rainfall].abs().sum())
        for split, split_masks in [('all9', masks), ('TP_previous3', {
                'all': masks['all'], 'TP_complete': tp_complete, 'TP_missing': ~tp_complete})]:
            for subset, mask in split_masks.items():
                part = shap.loc[mask]
                meanabs = part[groups].abs().mean()
                rank = meanabs.rank(method='min', ascending=False)
                for group in groups:
                    shap_rows.append({'target': target, 'split': split, 'subset': subset, 'group': group,
                                      **counts(part), 'mean_abs_SHAP': meanabs[group],
                                      'mean_SHAP': part[group].mean(), 'rank': rank[group],
                                      'share_of_all19_mean_abs': meanabs[group] / meanabs.sum()})
                rainfall_rows.append({'target': target, 'split': split, 'subset': subset,
                                      **counts(part), 'record_fraction': len(part) / len(shap),
                                      'rainfall_mean_abs_SHAP': meanabs[rainfall],
                                      'rainfall_mean_SHAP': part[rainfall].mean(),
                                      'rainfall_rank_all19': rank[rainfall],
                                      'rainfall_absolute_contribution_fraction': float(part[rainfall].abs().sum() / total_abs_rain)})
    cut = thresholds(data)
    projections = wide[[*KEYS, 'outer_year', 'get_season', 'Regime_code', 'CPM', 'CO3']].copy()
    projection_rows = []
    for target in TARGETS:
        threshold = wide.outer_year.map(cut[cut.target.eq(target)].set_index('outer_year').training_P90)
        tail = wide[target].ge(threshold).to_numpy()
        for column in [c for c in wide if c.startswith('pred_' + target + '__')]:
            raw = wide[column].to_numpy(dtype=float)
            projected = np.maximum(raw, 0.)
            projections[column] = raw
            projections['nonnegative_' + column] = projected
            for subset, mask in [('all', masks['all']), ('training_P90', tail)]:
                for variant, values in [('raw', raw), ('nonnegative_projection', projected)]:
                    projection_rows.append({'target': target, 'prediction_column': column, 'variant': variant,
                                            'subset': subset, **counts(wide.loc[mask]),
                                            'n_raw_negative': int(np.sum(raw[mask] < 0)),
                                            'n_changed_by_projection': int(np.sum(raw[mask] != projected[mask])),
                                            **metric_values(wide.loc[mask, target], values[mask])})
    outputs = {'逐站日过去天气完整性.csv': records, '历史特征缺失计数.csv': pd.DataFrame(missing_rows),
               '历史特征缺失模式.csv': patterns, '完整性分层模型指标.csv': pd.DataFrame(score_rows),
               '完整性分层天气历史增量.csv': pd.DataFrame(gains),
               '完整性分层SHAP重要性.csv': pd.DataFrame(shap_rows),
               '前期降水贡献完整性摘要.csv': pd.DataFrame(rainfall_rows),
               '非负投影逐条预测.csv': projections, '非负投影总体与P90指标.csv': pd.DataFrame(projection_rows)}
    if protocol() != plan:
        raise AssertionError('Frozen input changed during diagnostic.')
    for name, frame in outputs.items():
        save_csv(frame, out / name)
    save_json({'status': 'PASS', 'post_result_diagnostic': True,
               'protocol_sha256': sha(path), 'source_records': len(data), 'OOF_records': len(wide),
               'OOF_complete_records': int(complete.sum()), 'OOF_incomplete_records': int((~complete).sum()),
               'nine_column_completeness_equals_TP3_completeness': bool(np.array_equal(complete, tp_complete)),
               'independent_feature_matrix_sha256': fingerprint,
               'raw_SHAP_and_predictions_unchanged': True, 'no_training_or_gate_change': True,
               'projection_prediction_columns': len([c for c in wide if c.startswith('pred_')]),
               'output_sha256': {name: sha(out / name) for name in outputs}}, out / '补充诊断计算元数据.json')
    print('SUPPLEMENTARY_DIAGNOSTIC_COMPLETE', int(complete.sum()), int((~complete).sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    run(args.out, args.protocol_only)
