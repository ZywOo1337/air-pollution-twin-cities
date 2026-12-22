"""Change only the inner-validation round rule for fixed Changsha candidates."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import ROOT, SOURCE, design_matrix, load_records, matrix, write_csv
from validate_changsha_models_extended import OUT as VALIDATION, metrics, period, sha256
from explain_changsha_oof import INTEGER_PARAMETERS, PARAMETERS

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = ROOT / 'outputs' / 'changsha_model_improvement_20261108' / '轮数消融'
MODELS = ['weather', 'weather_o3']
KEYS = ['source_excel_row', 'Site', 'Date']


def common_round_curves(data, features, columns, parameters, year):
    models, windows, histories = [], [], []
    for inner_year in [year - 2, year - 1]:
        start, stop = period(inner_year)
        training = data.Date.lt(start)
        validation = data.Date.ge(start) & data.Date.lt(stop)
        assert data.loc[training, 'Date'].max() < data.loc[validation, 'Date'].min()
        assert stop <= period(year)[0]
        train = matrix(features, data.CPM, training, columns, 4)
        valid = matrix(features, data.CPM, validation, columns, 4)
        history = {}
        fitted = xgb.train(parameters, train, num_boost_round=1000,
                           evals=[(valid, 'validation')], evals_result=history,
                           verbose_eval=False)
        histories.append(np.asarray(history['validation']['rmse'], dtype=float))
        models.append(fitted)
        windows.append((inner_year, train, valid, validation))
    joint = np.mean(histories, axis=0)
    best_1000 = int(joint.argmin()) + 1
    extended = best_1000 >= 950
    if extended:
        for index, (_, train, valid, _) in enumerate(windows):
            history = {}
            models[index] = xgb.train(parameters, train, num_boost_round=1000,
                                       xgb_model=models[index], evals=[(valid, 'validation')],
                                       evals_result=history, verbose_eval=False)
            histories[index] = np.r_[histories[index], history['validation']['rmse']]
        joint = np.mean(histories, axis=0)
    selected_round = int(joint.argmin()) + 1
    for index, (_, _, valid, mask) in enumerate(windows):
        fitted = models[index]
        if fitted.num_boosted_rounds() != len(joint):
            raise AssertionError('Inner histories and fitted tree counts differ.')
        prediction = fitted.predict(valid, iteration_range=(0, selected_round))
        checked = metrics(data.loc[mask, 'CPM'].to_numpy(), prediction)['RMSE']
        np.testing.assert_allclose(checked, histories[index][selected_round - 1], rtol=2e-7, atol=1e-5)
    return pd.DataFrame({
        'round': np.arange(1, len(joint) + 1),
        'inner_year_1': windows[0][0], 'inner_year_2': windows[1][0],
        'RMSE_inner_1': histories[0], 'RMSE_inner_2': histories[1], 'RMSE_joint_mean': joint,
    }), selected_round, best_1000, extended


def comparison_table(predictions):
    rows = []
    parts = [('pooled', 'ALL', predictions)]
    parts.extend(('annual', int(year), group)
                 for year, group in predictions.groupby('outer_year', sort=True))
    for scope, year, group in parts:
        for model in MODELS:
            old = metrics(group.CPM.to_numpy(), group['old_' + model].to_numpy())
            new = metrics(group.CPM.to_numpy(), group['new_' + model].to_numpy())
            row = {'scope': scope, 'outer_year': year, 'model': model,
                   'n_records': len(group), 'n_dates': group.Date.nunique(),
                   'n_sites': group.Site.nunique()}
            for name in old:
                row['old_' + name] = old[name]
                row['new_' + name] = new[name]
                row['delta_new_minus_old_' + name] = new[name] - old[name]
            rows.append(row)
    return pd.DataFrame(rows)


def run(source=SOURCE, validation=VALIDATION, out=OUT):
    started = perf_counter()
    metadata_path = validation / '严格嵌套年度验证元数据.json'
    parameter_path = validation / '各外折模型参数与轮数.csv'
    prediction_path = validation / '年度时间外OOF_全部站点日预测.csv'
    prior = json.loads(metadata_path.read_text(encoding='utf-8'))
    if sha256(source) != prior['source_sha256']:
        raise ValueError('The input source differs from the completed nested validation.')
    data = load_records(source)
    features, specs, _ = design_matrix(data)
    reference = pd.read_csv(prediction_path, parse_dates=['Date'], float_precision='round_trip')
    parameters = pd.read_csv(parameter_path, float_precision='round_trip')
    mask = data.source_excel_row.isin(reference.source_excel_row)
    pd.testing.assert_frame_equal(data.loc[mask, KEYS].reset_index(drop=True), reference[KEYS], check_exact=True)
    if len(reference) != 24974 or reference.duplicated(KEYS).any():
        raise ValueError('Expected all 24,974 original OOF station-day rows.')
    predictions = reference[[*KEYS, 'outer_year', 'get_season', 'Regime_code', 'CPM']].copy()
    for model in MODELS:
        predictions['old_' + model] = reference['pred_' + model]
        predictions['new_' + model] = np.nan
    out.mkdir(parents=True, exist_ok=True)
    choices, curves, boundary_rows = [], [], []
    for year in sorted(reference.outer_year.unique()):
        year = int(year)
        start, stop = period(year)
        train = data.Date.lt(start)
        test = data.Date.ge(start) & data.Date.lt(stop)
        reference_mask = predictions.outer_year.eq(year)
        pd.testing.assert_frame_equal(data.loc[test, KEYS].reset_index(drop=True),
                                      predictions.loc[reference_mask, KEYS].reset_index(drop=True),
                                      check_exact=True)
        assert data.loc[train, 'Date'].max() < data.loc[test, 'Date'].min()
        for model in MODELS:
            iteration_start = perf_counter()
            selected = parameters[parameters.outer_year.eq(year) & parameters.model.eq(model)]
            if len(selected) != 1:
                raise ValueError('Each year and model must have exactly one old selected candidate.')
            record = selected.iloc[0]
            params = {name: record[name] for name in PARAMETERS}
            params.update({name: int(params[name]) for name in INTEGER_PARAMETERS})
            if params['nthread'] != 4 or params['tree_method'] != 'hist':
                raise ValueError('Expected the original four-thread histogram specification.')
            columns = specs[model]
            if int(record.feature_count) != len(columns):
                raise ValueError('Feature schema differs from the old candidate.')
            print('ROUND_ABLATION_START', year, model, 'candidate', int(record.selected_candidate), flush=True)
            curve, rounds, first_best, extended = common_round_curves(data, features, columns, params, year)
            curve['outer_year'], curve['model'] = year, model
            curve['selected_candidate'] = int(record.selected_candidate)
            curves.append(curve)
            old_round = int(record['rounds'])
            choice = {
                'outer_year': year, 'model': model, 'selected_candidate': int(record.selected_candidate),
                'old_round': old_round, 'new_round': rounds, 'old_inner_best_rounds': record.inner_best_rounds,
                'old_inner_mean_best_RMSE': float(record.inner_mean_best_RMSE),
                'new_joint_validation_RMSE': float(curve.RMSE_joint_mean.iloc[rounds - 1]),
                'joint_validation_RMSE_at_old_round': float(curve.RMSE_joint_mean.iloc[old_round - 1]),
                'new_inner_best_rounds': json.dumps([
                    int(curve.RMSE_inner_1.argmin()) + 1, int(curve.RMSE_inner_2.argmin()) + 1,
                ]),
                'joint_best_round_in_first_1000': first_best, 'extended_to_2000': extended,
                'full_inner_rounds': len(curve), 'new_best_near_final_limit': rounds >= len(curve) - 50,
                'feature_count': len(columns), **params,
            }
            fitted = xgb.train(params, matrix(features, data.CPM, train, columns, 4), num_boost_round=rounds)
            forecast = fitted.predict(xgb.DMatrix(features.loc[test, columns], nthread=4))
            if not np.isfinite(forecast).all():
                raise ValueError('The outer model produced nonfinite raw predictions.')
            predictions.loc[reference_mask, 'new_' + model] = forecast
            choices.append(choice)
            for role, split in [('train', train), ('test', test)]:
                part = data.loc[split]
                boundary_rows.append({'outer_year': year, 'model': model, 'role': role,
                                      'start': part.Date.min(), 'end': part.Date.max(),
                                      'n_records': len(part), 'n_dates': part.Date.nunique()})
            write_csv(pd.DataFrame(choices), out / '轮数选择对照.csv')
            write_csv(pd.concat(curves, ignore_index=True), out / '内层逐轮RMSE曲线.csv')
            print('ROUND_ABLATION_FINISHED', year, model, old_round, 'to', rounds,
                  'joint_RMSE', choice['new_joint_validation_RMSE'],
                  'extended', extended, f'seconds={perf_counter()-iteration_start:.1f}', flush=True)
    if predictions.filter(regex='^new_').isna().any().any():
        raise AssertionError('Some original OOF rows are missing new predictions.')
    scores = comparison_table(predictions)
    write_csv(predictions, out / '相同站点日_旧与共同轮数预测.csv')
    write_csv(scores, out / '逐年与总体误差对照.csv')
    write_csv(pd.DataFrame(boundary_rows), out / '外层时间边界核查.csv')
    notes = '''# 固定候选参数的轮数选择消融

本试验沿用旧年度嵌套验证中weather和weather_o3各7折已经选定的候选参数，含原seed、hist和4线程。
只替换轮数选择。两内层研究年各训练完整1000轮，在相同轮数上取两折验证RMSE的平均，选平均值最低的共同轮数。
若前1000轮的最优共同轮数至少950，两内层在相同参数下继续训练至2000轮，再选择共同轮数。
每个外层模型用外测年以前的全部历史重新拟合该轮数。外测年不参与选轮数或早停，raw预测保持原值。
旧预测直接取已交付的同模型OOF记录，共24,974条，与新预测逐条对齐。

该试验保留原来的候选参数选择，因此只能评估轮数规则的增量，尚未按共同轮数规则全面重新选择候选参数。
旧选择分数是两个内层各自最佳RMSE的平均，新选择分数是同轮数RMSE的平均，二者的优化目标不同。
表中另外记录了完整验证曲线在旧轮数处的共同RMSE，便于直接比较轮数规则。
本轮针对已使用过的历史回测资料进行方法诊断，结果用于说明改动敏感性。
'''
    (out / '轮数消融说明.md').write_text(notes, encoding='utf-8')
    output_names = ['轮数选择对照.csv', '内层逐轮RMSE曲线.csv', '相同站点日_旧与共同轮数预测.csv',
                    '逐年与总体误差对照.csv', '外层时间边界核查.csv', '轮数消融说明.md']
    metadata = {
        'source_sha256': sha256(source), 'old_parameter_sha256': sha256(parameter_path),
        'old_prediction_sha256': sha256(prediction_path), 'script_sha256': sha256(__file__),
        'models': MODELS, 'outer_years': sorted(map(int, reference.outer_year.unique())),
        'OOF_records': len(predictions), 'OOF_dates': predictions.Date.nunique(),
        'OOF_sites': predictions.Site.nunique(), 'inner_initial_rounds': 1000,
        'extension_trigger': 950, 'extended_rounds': 2000,
        'new_candidate_selection': False, 'fixed_selected_parameters': True,
        'outer_test_used_for_round_selection': False, 'raw_prediction_clipped': False,
        'nominal_inner_fits': 28, 'outer_fits': 14,
        'extended_inner_continuations': 2 * sum(choice['extended_to_2000'] for choice in choices),
        'xgboost': xgb.__version__, 'elapsed_seconds': perf_counter() - started,
        'output_sha256': {name: sha256(out / name) for name in output_names},
    }
    (out / '轮数消融元数据.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print('ROUND_ABLATION_COMPLETE', scores[scores.scope.eq('pooled')].to_string(index=False), flush=True)
    return predictions, scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--validation', type=Path, default=VALIDATION)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.source, args.validation, args.out)
