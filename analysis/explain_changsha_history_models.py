"""Explain the 14 saved historical-information models on their own OOF rows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import SOURCE, design_matrix, load_records, write_csv
from test_changsha_history_features import (
    OUT as HISTORY, INFORMATION, WEATHER_HISTORY, POLLUTION_HISTORY,
    historical_features, digest, write_json,
)
from validate_changsha_models_extended import contexts, period

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = HISTORY / '解释核查'
KEYS = ['source_excel_row', 'Date', 'Site']
RECORDS = [
    *KEYS, 'outer_year', 'custom_year', 'get_season', 'Kmeans_cluster', 'Regime_code',
    'CPM', 'CO3', 'Day_RH', 'Day_BLH', 'Wind_speed', 'Day_T2m', 'Day_SSR',
]
CONTROLS = ['年内季节周期', '长期时间趋势', '站点']
PM_GROUP = '前期PM₂.₅'
HISTORY_GROUPS = {
    '前期湿度': ['hist_Day_RH_lag1', 'hist_Day_RH_mean_prev3'],
    '前期BLH': ['hist_Day_BLH_lag1', 'hist_Day_BLH_mean_prev3'],
    '前期气温': ['hist_Day_T2m_lag1', 'hist_Day_T2m_mean_prev3'],
    '前期辐射': ['hist_Day_SSR_lag1', 'hist_Day_SSR_mean_prev3'],
    '前期降水': ['hist_Day_TP_sum_prev3'],
    PM_GROUP: ['hist_CPM_lag1', 'hist_CPM_mean_prev3', 'hist_CPM_mean_prev7'],
    '前期O₃': ['hist_CO3_lag1'],
}
ATOL = .001


def group_mapping(data, columns):
    _, _, original = design_matrix(data)
    mapping = {**original, **HISTORY_GROUPS}
    mapping = {label: [name for name in members if name in columns]
               for label, members in mapping.items()}
    mapping = {label: members for label, members in mapping.items() if members}
    assigned = [name for members in mapping.values() for name in members]
    if len(assigned) != len(set(assigned)) or sorted(assigned) != sorted(columns):
        raise ValueError('Every fitted input must map to exactly one physical or control group')
    return mapping


def explain(model, design, mapping, prediction, threads, batch_rows):
    names = list(design.columns)
    index = {label: [names.index(name) for name in members] for label, members in mapping.items()}
    lag_names = [name for name in [*WEATHER_HISTORY, *POLLUTION_HISTORY] if name in names]
    grouped_parts, native_lag_parts = [], []
    maximum = {'native_sum_error': 0., 'grouped_sum_error': 0., 'saved_prediction_error': 0.}
    for start in range(0, len(design), batch_rows):
        stop = min(start + batch_rows, len(design))
        matrix = xgb.DMatrix(design.iloc[start:stop], nthread=threads)
        raw = model.predict(
            matrix, pred_contribs=True, approx_contribs=False, strict_shape=True
        )[:, 0]
        fitted = model.predict(matrix, output_margin=True)
        grouped = pd.DataFrame({
            label: raw[:, members].astype(float).sum(axis=1) for label, members in index.items()
        })
        grouped['原生基准'] = raw[:, -1]
        grouped['模型预测'] = fitted
        grouped['保存OOF预测'] = prediction[start:stop]
        grouped['归因重构预测'] = grouped[list(index)].sum(axis=1) + grouped['原生基准']
        local = {
            'native_sum_error': float(np.abs(raw.astype(float).sum(axis=1) - fitted).max()),
            'grouped_sum_error': float(np.abs(grouped['归因重构预测'] - fitted).max()),
            'saved_prediction_error': float(np.abs(fitted - prediction[start:stop]).max()),
        }
        maximum = {name: max(maximum[name], value) for name, value in local.items()}
        if max(local.values()) > ATOL or not np.isfinite(raw).all():
            raise ValueError(f'Exact history SHAP additivity or replay check failed: {local}')
        grouped_parts.append(grouped)
        native_lag_parts.append(pd.DataFrame({
            name: raw[:, names.index(name)].astype(float) for name in lag_names
        }))
    return pd.concat(grouped_parts, ignore_index=True), pd.concat(native_lag_parts, ignore_index=True), maximum


def rank_groups(table, group_names, name):
    rows = []
    for identity, part in contexts(table):
        magnitude = part[group_names].abs().mean().sort_values(ascending=False, kind='stable')
        ranks = magnitude.rank(method='min', ascending=False)
        total = magnitude.sum()
        physical = magnitude.drop(labels=CONTROLS)
        physical_ranks = physical.rank(method='min', ascending=False)
        for group in magnitude.index:
            values = part[group]
            rows.append({
                **identity, 'model': name, 'n_records': len(part), 'n_dates': part.Date.nunique(),
                'n_sites': part.Site.nunique(), 'feature': group, 'rank_all': int(ranks[group]),
                'rank_excluding_controls': int(physical_ranks[group]) if group in physical else np.nan,
                'mean_SHAP': values.mean(), 'median_SHAP': values.median(),
                'mean_abs_SHAP': magnitude[group],
                'share_mean_abs_all_groups': magnitude[group] / total if total else np.nan,
                'share_mean_abs_excluding_controls': magnitude[group] / physical.sum()
                if group in physical and physical.sum() else np.nan,
                'positive_share': values.gt(0).mean(),
            })
    return pd.DataFrame(rows)


def history_detail_tables(table, lag_values, mapping, name):
    summaries, pm_rows = [], []
    lag_to_group = {member: group for group, members in mapping.items() for member in members}
    groups = list(mapping)
    for identity, part in contexts(table):
        lag = lag_values.loc[part.index]
        importance = lag.abs().mean().sort_values(ascending=False, kind='stable')
        for feature, value in importance.items():
            summaries.append({
                **identity, 'model': name, 'n_records': len(part), 'feature': feature,
                'physical_group': lag_to_group[feature], 'mean_abs_SHAP': value,
                'mean_SHAP': lag[feature].mean(), 'rank_among_history_columns': int(
                    importance.rank(method='min', ascending=False)[feature]
                ),
            })
        if PM_GROUP not in mapping:
            continue
        magnitude = part[groups].abs().mean()
        physical = magnitude.drop(labels=CONTROLS)
        members = mapping[PM_GROUP]
        np.testing.assert_allclose(
            part[PM_GROUP], lag[members].sum(axis=1), rtol=0, atol=1e-10
        )
        component_sum = lag[members].abs().mean().sum()
        pm_rows.append({
            **identity, 'model': name, 'n_records': len(part), 'n_dates': part.Date.nunique(),
            'n_sites': part.Site.nunique(), 'PM_history_mean_abs_SHAP': magnitude[PM_GROUP],
            'PM_history_mean_SHAP': part[PM_GROUP].mean(),
            'PM_history_rank_all': int(magnitude.rank(method='min', ascending=False)[PM_GROUP]),
            'PM_history_rank_excluding_controls': int(physical.rank(method='min', ascending=False)[PM_GROUP]),
            'PM_history_share_all_groups': magnitude[PM_GROUP] / magnitude.sum(),
            'PM_history_share_excluding_controls': magnitude[PM_GROUP] / physical.sum(),
            'all_groups_mean_abs_sum': magnitude.sum(),
            'excluding_controls_mean_abs_sum': physical.sum(),
            'PM_history_component_mean_abs_sum': component_sum,
            'PM_group_abs_to_component_abs_ratio': magnitude[PM_GROUP] / component_sum if component_sum else np.nan,
            'O3_current_mean_abs_SHAP': magnitude['O₃'],
            'O3_history_mean_abs_SHAP': magnitude['前期O₃'],
        })
    return pd.DataFrame(summaries), pd.DataFrame(pm_rows)


def run(history, out, threads, batch_rows):
    started = perf_counter()
    meta_path = history / '历史模型计算元数据.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    if digest(SOURCE) != metadata['source_sha256']:
        raise ValueError('Source differs from the fitted history-model input')
    prediction_path = history / '历史模型年度OOF逐站日预测.csv'
    if digest(prediction_path) != metadata['output_sha256'][prediction_path.name]:
        raise ValueError('History OOF predictions differ from the saved metadata')
    data = load_records(SOURCE)
    features, specs, _ = historical_features(data)
    reference = pd.read_csv(prediction_path, parse_dates=['Date'], float_precision='round_trip')
    params_path = history / '历史模型各折参数与公共轮数.csv'
    parameters = pd.read_csv(params_path, float_precision='round_trip')
    expected = data.Date.ge('2018-03-01') & data.Date.lt('2025-03-01')
    pd.testing.assert_frame_equal(data.loc[expected, KEYS].reset_index(drop=True), reference[KEYS])
    if len(reference) != 24974 or reference.source_excel_row.duplicated().any():
        raise ValueError('Expected all 24,974 original OOF records')
    out.mkdir(parents=True, exist_ok=True)
    qa_rows, mapping_rows, ranks, lag_ranks, pm_summaries = [], [], [], [], []
    outputs, model_mappings = {}, {}
    for name, columns in specs.items():
        mapping = group_mapping(data, columns)
        expected_count = 20 if name == 'weather_history' else 22
        if len(mapping) != expected_count:
            raise ValueError('Unexpected number of history-model SHAP groups')
        model_mappings[name] = mapping
        for group, members in mapping.items():
            for feature in members:
                role = ('control' if group in CONTROLS else
                        'pollutant_history' if group in [PM_GROUP, '前期O₃'] else
                        'weather_history' if group in HISTORY_GROUPS else
                        'same_day_ozone' if group == 'O₃' else 'same_day_weather')
                mapping_rows.append({'model': name, 'physical_group': group, 'feature': feature,
                                     'feature_position': columns.index(feature) + 1, 'role': role})
        grouped_folds, lag_folds = [], []
        for year in range(2018, 2025):
            start, stop = period(year)
            mask = data.Date.ge(start) & data.Date.lt(stop)
            fold = reference.loc[reference.outer_year.eq(year)].reset_index(drop=True)
            pd.testing.assert_frame_equal(data.loc[mask, KEYS].reset_index(drop=True), fold[KEYS])
            selected = parameters.loc[
                parameters.outer_year.eq(year) & parameters.information_set.eq(name)
            ]
            if len(selected) != 1:
                raise ValueError('Exactly one selected original history model is required')
            selected = selected.iloc[0]
            model_path = history / '模型' / f'{name}_{year}.ubj'
            if digest(model_path) != selected.model_sha256:
                raise ValueError('Saved history model SHA256 differs')
            model = xgb.Booster()
            model.load_model(model_path)
            model.set_param({'nthread': threads, 'device': 'cpu'})
            if model.feature_names != columns or model.num_boosted_rounds() != selected['rounds']:
                raise ValueError('Saved history model columns or tree count differ')
            grouped, native_lags, qa = explain(
                model, features.loc[mask, columns], mapping, fold['pred_' + name].to_numpy(),
                threads, batch_rows
            )
            records = data.loc[mask, [column for column in RECORDS if column != 'outer_year']].reset_index(drop=True)
            records['outer_year'] = year
            records['model'] = name
            # Raw historical input values retain their original feature names.
            raw_lags = features.loc[mask, native_lags.columns].reset_index(drop=True)
            grouped_folds.append(pd.concat([records, raw_lags, grouped], axis=1))
            lag_folds.append(native_lags)
            qa_rows.append({
                'model': name, 'outer_year': year, 'n_records': len(fold),
                'feature_count': len(columns), 'group_count': len(mapping),
                'rounds': int(selected['rounds']), 'model_sha256': digest(model_path),
                'native_bias_min': grouped['原生基准'].min(), 'native_bias_max': grouped['原生基准'].max(),
                **qa,
            })
            print('HISTORY_SHAP_FOLD_VERIFIED', name, year, qa, flush=True)
        table = pd.concat(grouped_folds, ignore_index=True)
        native_table = pd.concat(lag_folds, ignore_index=True)
        pd.testing.assert_frame_equal(table[KEYS], reference[KEYS])
        if len(table) != 24974:
            raise ValueError('Incomplete history-model OOF explanation coverage')
        filename = f'逐站日_历史模型分组SHAP_{name}.csv'
        write_csv(table, out / filename)
        outputs[filename] = digest(out / filename)
        ranks.append(rank_groups(table, list(mapping), name))
        detail, pm_summary = history_detail_tables(table, native_table, mapping, name)
        lag_ranks.append(detail)
        if len(pm_summary):
            pm_summaries.append(pm_summary)
    tables = {
        '历史模型分组重要性.csv': pd.concat(ranks, ignore_index=True),
        '历史模型原始滞后列重要性.csv': pd.concat(lag_ranks, ignore_index=True),
        '前期PM归因占比.csv': pd.concat(pm_summaries, ignore_index=True),
        '逐折可加性核验.csv': pd.DataFrame(qa_rows),
        '历史模型特征分组映射.csv': pd.DataFrame(mapping_rows),
    }
    for filename, table in tables.items():
        write_csv(table, out / filename)
        outputs[filename] = digest(out / filename)
    pooled = tables['前期PM归因占比.csv']
    pooled = pooled.loc[pooled.scope.eq('pooled') & pooled.group_type.eq('overall')].iloc[0]
    annual = tables['前期PM归因占比.csv']
    annual = annual.loc[annual.scope.eq('annual') & annual.group_type.eq('overall')]
    notes = [
        f'污染历史模型在相同24,974条OOF记录上的R²约0.667。前期PM₂.₅组的重要性排名为'
        f'第{int(pooled.PM_history_rank_all)}，平均绝对分组SHAP为{pooled.PM_history_mean_abs_SHAP:.3f}，'
        f'占全部分组平均绝对SHAP之和的{pooled.PM_history_share_all_groups:.1%}，'
        f'排除时间和站点三控制组后为{pooled.PM_history_share_excluding_controls:.1%}。',
        f'各外年该组的重要性份额为{annual.PM_history_share_all_groups.min():.1%}至'
        f'{annual.PM_history_share_all_groups.max():.1%}。三列PM历史先逐条相加为一个归因组，'
        '再取绝对值和总体平均，避免把相互抵消的项重复计入组重要性。',
        '这些份额描述已拟合模型的归因幅度，并非R²的可分配份额。两历史信息集分别独立内层调优，'
        '含污染历史的模型依赖逐日已发生的PM和O₃观测。与旧基线的比较还同时包含网格和公共轮数选择规则变化。',
        '每个外折模型只解释自己的未见年份记录，分组值与原生基准完整还原保存预测。'
        '不同外折有不同模型基准，总体重要性是描述性汇总，本次不计算跨折统一过零阈值。',
    ]
    (out / '历史模型解释结论.md').write_text('\n\n'.join(notes), encoding='utf-8')
    result = {
        'source': str(SOURCE.resolve()), 'source_sha256': digest(SOURCE),
        'history_metadata_sha256': digest(meta_path), 'history_prediction_sha256': digest(prediction_path),
        'history_parameter_sha256': digest(params_path),
        'model_group_mapping': model_mappings, 'control_groups': CONTROLS,
        'grouping': 'Signed native SHAP components are summed per record, before absolute values and means.',
        'PM_history_share_denominator': 'Sum of mean absolute grouped SHAP values, including controls; '
                                       'a second column excludes the three control groups.',
        'schema': {
            'record_keys': KEYS, 'grouped_values': 'Physical/control group names in model_group_mapping',
            'native_bias': '原生基准', 'native_prediction': '模型预测', 'saved_prediction': '保存OOF预测',
            'reconstructed_prediction': '归因重构预测', 'raw_history_values': WEATHER_HISTORY + POLLUTION_HISTORY,
        },
        'records_per_model': 24974, 'outer_models_loaded': 14, 'models_refitted': False,
        'pred_contribs': True, 'approx_contribs': False, 'strict_shape': True,
        'absolute_QA_tolerance': ATOL,
        'max_QA_errors': {key: max(row[key] for row in qa_rows)
                          for key in ['native_sum_error', 'grouped_sum_error', 'saved_prediction_error']},
        'same_calendar_history_protocol': True, 'richer_observed_pollution_history_information': True,
        'information_sets_independently_inner_tuned': True,
        'different_fold_baselines': True, 'universal_cross_fold_threshold_calculated': False,
        'output_sha256': outputs, 'notes_sha256': digest(out / '历史模型解释结论.md'),
        'elapsed_seconds': perf_counter() - started, 'script_sha256': digest(Path(__file__)),
    }
    write_json(out / '历史模型SHAP计算元数据.json', result)
    print('HISTORY_SHAP_COMPLETE', str(out), pooled.to_dict(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=HISTORY)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-rows', type=int, default=4096)
    args = parser.parse_args()
    run(args.history, args.out, args.threads, args.batch_rows)
