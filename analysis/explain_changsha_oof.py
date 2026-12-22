"""Explain strictly held-out annual Changsha predictions with exact TreeSHAP.

The selected nested-validation parameters/rounds are replayed without any new
selection.  Different outer folds have different fitted-model SHAP baselines;
pooled attribution summaries must not be used to estimate one universal zero
crossing or a causal concentration threshold.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import (
    ROOT, SOURCE, design_matrix, load_records, matrix, write_csv,
)
from validate_changsha_models_extended import OUT as VALIDATION, contexts, period, sha256

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = VALIDATION / 'OOF解释'
FULL = ROOT / 'outputs/changsha_shap_full_bootstrap_20261107'
MODELS = ['weather_o3', 'gases_o3']
KEYS = ['source_excel_row', 'Site', 'Date']
RECORDS = [*KEYS, 'custom_year', 'get_season', 'Kmeans_cluster', 'Regime_code',
           'CPM', 'CO3', 'Day_RH', 'Wind_speed', 'Day_BLH']
PARAMETERS = ['objective', 'eval_metric', 'tree_method', 'nthread', 'seed', 'lambda',
              'max_bin', 'subsample', 'colsample_bytree', 'device', 'max_depth', 'eta',
              'min_child_weight']
INTEGER_PARAMETERS = ['nthread', 'seed', 'max_bin', 'max_depth', 'min_child_weight']
ATOL = .001


def assert_keys(actual, reference):
    pd.testing.assert_frame_equal(actual[KEYS].reset_index(drop=True),
                                  reference[KEYS].reset_index(drop=True), check_exact=True)


def exact_explanations(model, design, feature_groups, batch_rows=4096, threads=4):
    names = list(design.columns)
    groups = {label: [names.index(c) for c in columns if c in names]
              for label, columns in feature_groups.items()}
    groups = {label: indices for label, indices in groups.items() if indices}
    assigned = [i for indices in groups.values() for i in indices]
    if sorted(assigned) != list(range(len(names))):
        raise AssertionError('Every fitted input must belong to exactly one attribution group.')
    selected = {'RH': names.index('Day_RH'), 'O3': names.index('CO3'),
                'ws10': names.index('ws10'), 'BLH': names.index('Day_BLH')}
    grouped_records, interaction_records = [], []
    maxima = {name: 0. for name in ['ordinary_sum_error', 'grouped_sum_error',
                                  'interaction_row_sum_error', 'interaction_total_sum_error',
                                  'interaction_symmetry_error']}
    started = perf_counter()
    for start in range(0, len(design), batch_rows):
        stop = min(start + batch_rows, len(design))
        dm = xgb.DMatrix(design.iloc[start:stop], nthread=threads)
        values = model.predict(dm, pred_contribs=True, approx_contribs=False, strict_shape=True)[:, 0]
        prediction = model.predict(dm, output_margin=True)
        grouped = pd.DataFrame({label: values[:, index].astype(float).sum(axis=1)
                                for label, index in groups.items()})
        grouped['基准预测'] = values[:, -1]
        grouped['预测值'] = prediction
        ordinary_error = np.abs(values.sum(axis=1, dtype=float) - prediction)
        grouped_error = np.abs(grouped.drop(columns='预测值').sum(axis=1).to_numpy() - prediction)
        interaction = model.predict(dm, pred_interactions=True, approx_contribs=False,
                                    strict_shape=True)
        expected_shape = (stop - start, 1, len(names) + 1, len(names) + 1)
        if interaction.shape != expected_shape:
            raise ValueError(f'Unexpected native interaction array: {interaction.shape}')
        tensor = interaction[:, 0]
        row_error = np.abs(tensor.sum(axis=2, dtype=float) - values).max(axis=1)
        total_error = np.abs(tensor.sum(axis=(1, 2), dtype=float) - prediction)
        symmetry_error = np.abs(tensor - tensor.swapaxes(1, 2)).max(axis=(1, 2))
        pairs = {
            'Phi_RH_O3': tensor[:, selected['RH'], selected['O3']],
            'Phi_O3_RH': tensor[:, selected['O3'], selected['RH']],
        }
        pairs['2Phi_RH_O3'] = pairs['Phi_RH_O3'] + pairs['Phi_O3_RH']
        for label, index in selected.items():
            pairs['main_' + label] = tensor[:, index, index]
            pairs['SHAP_' + label] = values[:, index]
        pairs['bias'] = values[:, -1]
        pairs['prediction'] = prediction
        batch_max = {'ordinary_sum_error': ordinary_error.max(),
                     'grouped_sum_error': grouped_error.max(),
                     'interaction_row_sum_error': row_error.max(),
                     'interaction_total_sum_error': total_error.max(),
                     'interaction_symmetry_error': symmetry_error.max()}
        maxima = {key: max(maxima[key], float(batch_max[key])) for key in maxima}
        if max(batch_max.values()) > ATOL:
            raise ValueError(f'Native exact SHAP additivity or symmetry QA exceeded {ATOL}: {batch_max}')
        if not np.isfinite(grouped.to_numpy()).all() or not np.isfinite(pd.DataFrame(pairs).to_numpy()).all():
            raise ValueError('Nonfinite exact attribution values.')
        grouped_records.append(grouped)
        interaction_records.append(pd.DataFrame(pairs))
    return (pd.concat(grouped_records, ignore_index=True),
            pd.concat(interaction_records, ignore_index=True),
            {'seconds': perf_counter() - started, 'group_names': list(groups), **maxima})


def ranking_table(table, group_names, model, explanation_source):
    rows = []
    for identity, part in contexts(table):
        importance = part[group_names].abs().mean()
        ranks = importance.rank(method='min', ascending=False).astype(int)
        total = importance.sum()
        for feature in importance.sort_values(ascending=False, kind='stable').index:
            rows.append({**identity, 'model': model, 'explanation_source': explanation_source,
                         'n_records': len(part), 'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                         'feature': feature, 'rank': int(ranks[feature]),
                         'mean_abs_SHAP': importance[feature],
                         'share_mean_abs_SHAP': importance[feature] / total if total else np.nan})
    return pd.DataFrame(rows)


def direction_table(table, model, explanation_source, effect='ordinary_SHAP'):
    rows = []
    for identity, part in contexts(table):
        for feature, raw in [('相对湿度', 'Day_RH'), ('O₃', 'CO3')]:
            column = feature if effect == 'ordinary_SHAP' else ('main_RH' if raw == 'Day_RH' else 'main_O3')
            value = part[column].to_numpy(dtype=float)
            correlation = part[raw].rank().corr(part[column].rank())
            rows.append({**identity, 'model': model, 'explanation_source': explanation_source,
                         'effect': effect, 'feature': feature, 'n_records': len(part),
                         'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                         'mean_SHAP': value.mean(), 'median_SHAP': np.median(value),
                         'mean_abs_SHAP': np.abs(value).mean(),
                         'positive_share': np.mean(value > 1e-9),
                         'negative_share': np.mean(value < -1e-9),
                         'near_zero_share': np.mean(np.abs(value) <= 1e-9),
                         'raw_value_SHAP_spearman': correlation})
    return pd.DataFrame(rows)


def same_sample_comparison(oof_rank, full_rank):
    keys = ['scope', 'outer_year', 'group_type', 'group', 'feature']
    comparison = oof_rank.merge(full_rank, on=keys, suffixes=('_OOF', '_full_same_rows'),
                                validate='one_to_one')
    if not comparison.n_records_OOF.eq(comparison.n_records_full_same_rows).all():
        raise AssertionError('Full-fit versus OOF explanation samples differ.')
    comparison['rank_difference_OOF_minus_full'] = comparison['rank_OOF'] - comparison['rank_full_same_rows']
    rows = []
    for identity, part in comparison.groupby(keys[:-1], sort=False):
        first = dict(zip(keys[:-1], identity))
        spearman = part.mean_abs_SHAP_OOF.rank().corr(part.mean_abs_SHAP_full_same_rows.rank())
        top_oof = set(part.nsmallest(5, 'rank_OOF').feature)
        top_full = set(part.nsmallest(5, 'rank_full_same_rows').feature)
        rows.append({**first, 'n_features': len(part), 'n_records': int(part.n_records_OOF.iloc[0]),
                     'importance_spearman': spearman, 'top5_overlap': len(top_oof & top_full),
                     'top5_OOF': '、'.join(part.nsmallest(5, 'rank_OOF').feature),
                     'top5_full_same_rows': '、'.join(part.nsmallest(5, 'rank_full_same_rows').feature)})
    return comparison, pd.DataFrame(rows)


def run(source=SOURCE, validation=VALIDATION, full=FULL, out=OUT, threads=4, batch_rows=4096):
    started = perf_counter()
    source = Path(source)
    parameter_path = validation / '各外折模型参数与轮数.csv'
    prediction_path = validation / '年度时间外OOF_全部站点日预测.csv'
    validation_meta = json.loads((validation / '严格嵌套年度验证元数据.json').read_text(encoding='utf-8'))
    if sha256(source) != validation_meta['source_sha256']:
        raise ValueError('The source differs from the completed nested validation.')
    data = load_records(source)
    features, specs, groups = design_matrix(data)
    reference = pd.read_csv(prediction_path, parse_dates=['Date'], float_precision='round_trip')
    parameters = pd.read_csv(parameter_path, float_precision='round_trip')
    explained_mask = data.source_excel_row.isin(reference.source_excel_row)
    assert_keys(data.loc[explained_mask], reference)
    if len(reference) != 24974 or reference.duplicated(KEYS).any():
        raise ValueError('Expected all 24,974 strictly held-out station-day reference records.')
    out.mkdir(parents=True, exist_ok=True)
    (out / '模型').mkdir(exist_ok=True)
    grouped_models, interaction_models, model_groups, qa_rows = {}, {}, {}, []
    for model_name in MODELS:
        grouped_parts, interaction_parts = [], []
        for year in sorted(reference.outer_year.unique()):
            year = int(year)
            start, stop = period(year)
            training = data.Date.lt(start)
            testing = data.Date.ge(start) & data.Date.lt(stop)
            if data.loc[training, 'Date'].max() >= data.loc[testing, 'Date'].min():
                raise AssertionError('Temporal leakage in replayed outer model.')
            chosen = parameters.loc[parameters.outer_year.eq(year) & parameters.model.eq(model_name)]
            if len(chosen) != 1:
                raise ValueError('Exactly one previously selected specification is required.')
            record = chosen.iloc[0]
            params = {name: record[name] for name in PARAMETERS}
            params.update({name: int(params[name]) for name in INTEGER_PARAMETERS})
            params['nthread'] = threads
            rounds = int(record['rounds'])
            columns = specs[model_name]
            if int(record.feature_count) != len(columns):
                raise ValueError('Replayed feature count differs from the selected outer model.')
            print('OOF_EXPLAIN_START', model_name, year, 'rounds', rounds, 'rows', int(testing.sum()), flush=True)
            fitted = xgb.train(params, matrix(features, data.CPM, training, columns, threads),
                               num_boost_round=rounds)
            # No outer-year target is passed for model selection or early stopping.
            grouped, interactions, qa = exact_explanations(
                fitted, features.loc[testing, columns], groups, batch_rows, threads)
            fold_reference = reference.loc[reference.outer_year.eq(year)].reset_index(drop=True)
            assert_keys(data.loc[testing], fold_reference)
            replay_error = float(np.abs(grouped['预测值'].to_numpy() - fold_reference['pred_' + model_name]).max())
            if replay_error > 1e-5:
                raise ValueError(f'Refit did not reproduce the fixed OOF predictions: {replay_error}')
            keys = data.loc[testing, RECORDS].reset_index(drop=True)
            keys['outer_year'] = year
            keys['model'] = model_name
            grouped_parts.append(pd.concat([keys, grouped], axis=1))
            interaction_parts.append(pd.concat([keys, interactions], axis=1))
            model_groups[model_name] = qa.pop('group_names')
            model_path = out / '模型' / f'{model_name}_{year}.ubj'
            fitted.save_model(model_path)
            qa_rows.append({'model': model_name, 'outer_year': year, 'rounds': rounds,
                            'n_train': int(training.sum()), 'n_explained': int(testing.sum()),
                            'feature_count': len(columns), 'group_count': len(model_groups[model_name]),
                            'replayed_prediction_max_error': replay_error,
                            'bias_min': float(grouped['基准预测'].min()),
                            'bias_max': float(grouped['基准预测'].max()),
                            'saved_model_sha256': sha256(model_path), **qa})
            write_csv(pd.DataFrame(qa_rows), out / '逐折精确SHAP核验.csv')
            print('OOF_EXPLAIN_FINISHED', model_name, year, qa, 'replay_error', replay_error, flush=True)
        grouped_table = pd.concat(grouped_parts, ignore_index=True)
        interaction_table = pd.concat(interaction_parts, ignore_index=True)
        assert_keys(grouped_table, reference)
        assert_keys(interaction_table, reference)
        expected_groups = 15 if model_name == 'weather_o3' else 18
        if len(grouped_table) != len(reference) or len(model_groups[model_name]) != expected_groups:
            raise AssertionError('Incomplete model-specific OOF explanation coverage.')
        grouped_models[model_name], interaction_models[model_name] = grouped_table, interaction_table
        write_csv(grouped_table, out / f'逐站逐日_OOF分组SHAP_{model_name}.csv')
        write_csv(interaction_table, out / f'逐站逐日_OOF主效应与交互_{model_name}.csv')

    full_path = full / '全样本_SHAP_weather_o3.csv'
    full_model_path = full / '模型/weather_o3_full.ubj'
    full_table = pd.read_csv(full_path, parse_dates=['Date'], float_precision='round_trip')
    if full_table.duplicated(KEYS).any():
        raise ValueError('Duplicate full-fit SHAP reference keys.')
    reference_keys = data.loc[explained_mask, RECORDS].reset_index(drop=True)
    reference_keys['outer_year'] = reference.outer_year.to_numpy(dtype=int)
    full_columns = [*KEYS, *model_groups['weather_o3'], '基准预测']
    matched_full = reference_keys.merge(full_table[full_columns], on=KEYS, how='left',
                                        validate='one_to_one', indicator=True)
    if not matched_full['_merge'].eq('both').all():
        raise ValueError('Some OOF rows are absent from the full-fit SHAP table.')
    matched_full = matched_full.drop(columns='_merge')
    assert_keys(matched_full, reference)
    full_model = xgb.Booster()
    full_model.load_model(full_model_path)
    full_model.set_param({'nthread': threads, 'device': 'cpu'})
    if full_model.feature_names != specs['weather_o3']:
        raise ValueError('Full-model feature schema differs from the OOF specification.')
    full_prediction = full_model.predict(xgb.DMatrix(features.loc[explained_mask, specs['weather_o3']], nthread=threads))
    summed = matched_full[[*model_groups['weather_o3'], '基准预测']].sum(axis=1)
    full_error = float(np.abs(summed.to_numpy() - full_prediction).max())
    if full_error > ATOL:
        raise ValueError(f'Full-fit same-sample additivity QA failed: {full_error}')
    matched_full['预测值'] = full_prediction
    matched_full['model'] = 'full_weather_o3_same_OOF_rows'
    write_csv(matched_full, out / '相同OOF行_原全量模型分组SHAP.csv')

    rankings, directions = [], []
    for model_name in MODELS:
        rankings.append(ranking_table(grouped_models[model_name], model_groups[model_name], model_name, 'strict_time_OOF'))
        directions.append(direction_table(grouped_models[model_name], model_name, 'strict_time_OOF'))
        directions.append(direction_table(interaction_models[model_name], model_name, 'strict_time_OOF', effect='diagonal_main'))
    full_ranking = ranking_table(matched_full, model_groups['weather_o3'], 'full_weather_o3_same_OOF_rows', 'full_in_sample_same_OOF_rows')
    rankings.append(full_ranking)
    directions.append(direction_table(matched_full, 'full_weather_o3_same_OOF_rows', 'full_in_sample_same_OOF_rows'))
    rankings = pd.concat(rankings, ignore_index=True)
    directions = pd.concat(directions, ignore_index=True)
    comparison, comparison_summary = same_sample_comparison(
        rankings.loc[rankings.model.eq('weather_o3')], full_ranking)
    outputs = {
        'OOF及相同样本全量解释_分组重要性.csv': rankings,
        'OOF及相同样本全量解释_RH_O3方向.csv': directions,
        'OOF与全量_相同样本重要性逐项对照.csv': comparison,
        'OOF与全量_相同样本排名一致性.csv': comparison_summary,
    }
    for name, frame in outputs.items():
        write_csv(frame, out / name)
    notes = '''# 严格时间外OOF解释补充

本补充重放7个外层年度已选择的参数和轮数，重新拟合weather_o3与gases_o3共14个模型。
每个模型只训练其测试研究年开始前的历史，对应年度的未见记录全部被精确TreeSHAP解释。
没有重新选参数、重新早停、按类别拟合、或将Kmeans标签作为预测变量。
weather_o3为15个分组贡献，gases_o3为18个；风向sin/cos和站点dummy先求有符号贡献之和，再取绝对值汇总重要性。
原生精确交互矩阵同时输出RH、O3、近地面合成风速及BLH的对角主效应；RH–O3完整配对项为两个对称非对角元素之和。
逐折检查原生普通贡献、分组贡献和交互矩阵总和与预测的一致性，并核对重放预测与此前固定OOF预测。

每个年度的训练分布和TreeSHAP基准预测不同，OOF贡献解释其各自模型相对于该折基准的预测差异。
pooled重要性与贡献方向可用于描述外推解释的异质性，但不得把7个不同基准的SHAP直接合成一个统一过零阈值。
正贡献表示相对于该模型基准增加预测，并不等于该变量增高的因果效应；贡献与原值的秩相关也不是因果证明。
全量旧模型的15组重要性仅在完全相同的24,974条OOF参考记录上重新汇总；其模型训练见过这些记录，因此是同样本的拟合内解释对照，不能当作另一套外测结果。
本比较既改变了拟合训练窗口，也改变了每折选参/轮数，排名差异不能仅归因于过拟合。
gas敏感性沿用各折weather_o3选择的参数，不代表独立调优的最佳gas模型。
原始污染物单位和统计时间仍待核对；所有归因量沿用CPM原表模型输出量纲。
'''
    (out / 'OOF解释方法与边界.md').write_text(notes, encoding='utf-8')
    qa = pd.DataFrame(qa_rows)
    metadata = {
        'script_sha256': sha256(__file__), 'source_sha256': sha256(source),
        'selected_parameter_csv_sha256': sha256(parameter_path),
        'fixed_OOF_prediction_csv_sha256': sha256(prediction_path),
        'full_SHAP_csv_sha256': sha256(full_path), 'full_model_sha256': sha256(full_model_path),
        'n_refit_models': len(qa_rows), 'OOF_records_per_model': len(reference),
        'models': MODELS, 'group_names': model_groups, 'batch_rows': batch_rows, 'threads': threads,
        'xgboost': xgb.__version__, 'exact_native_SHAP': True, 'approx_contribs': False,
        'new_tuning_or_early_stopping': False, 'Kmeans_used_as_predictor': False,
        'different_fold_baselines': True, 'pooled_zero_crossing_estimated': False,
        'full_model_reference_records_are_identical_to_OOF_records': True,
        'full_reference_additivity_max_error': full_error,
        'max_QA_errors': {column: float(qa[column].max()) for column in qa if column.endswith('_error')},
        'absolute_QA_tolerance': ATOL, 'elapsed_seconds': perf_counter() - started,
        'output_sha256': {name: sha256(out / name) for name in outputs},
    }
    (out / 'OOF解释计算元数据.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    pooled_rank = rankings.loc[rankings.scope.eq('pooled') & rankings.group_type.eq('overall')]
    print('POOLED_RANKINGS', pooled_rank[['model', 'feature', 'rank', 'mean_abs_SHAP']].to_string(index=False), flush=True)
    print('POOLED_DIRECTION', directions.loc[directions.scope.eq('pooled') & directions.group_type.eq('overall')].to_string(index=False), flush=True)
    print('POOLED_RANK_AGREEMENT', comparison_summary.loc[comparison_summary.scope.eq('pooled') & comparison_summary.group_type.eq('overall')].to_string(index=False), flush=True)
    print('OOF_EXPLANATIONS_COMPLETE', f'seconds={perf_counter()-started:.1f}', out, flush=True)
    return rankings, directions, comparison_summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--validation', type=Path, default=VALIDATION)
    parser.add_argument('--full', type=Path, default=FULL)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-rows', type=int, default=4096)
    args = parser.parse_args()
    run(args.source, args.validation, args.full, args.out, args.threads, args.batch_rows)
