"""Replay inner-selected pipelines and check their complete additive explanations."""

import hashlib
import json
from pathlib import Path
import time

import improve_changsha_models as improved
from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, design_matrix, write_csv, FEATURE_GROUPS
from validate_changsha_models_extended import period
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


PARENT = ROOT / 'outputs' / 'changsha_model_improvement_20261108'
MODELS = PARENT / '改进验证'
OUT = PARENT / '种子稳定性'
SEEDS = list(range(20261106, 20261116))
INFOS = ['weather', 'weather_o3']
KEYS = ['source_excel_row', 'Date', 'Site']
GROUPS = [*FEATURE_GROUPS, '站点', 'O₃']
ATOL = .003


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linear_parts(saved, trend):
    scaler, ridge = saved['scaler'], saved['ridge']
    parts = scaler.transform(trend) * ridge.coef_
    groups = np.zeros((len(trend), len(GROUPS)))
    for i, name in enumerate(trend.columns):
        group = '站点' if name.startswith('site_') else ('长期时间趋势' if name == 'elapsed_years' else '年内季节周期')
        groups[:, GROUPS.index(group)] += parts[:, i]
    bias = np.full(len(trend), float(ridge.intercept_))
    prediction = ridge.predict(scaler.transform(trend))
    np.testing.assert_allclose(groups.sum(axis=1) + bias, prediction, rtol=1e-10, atol=1e-9)
    return groups, bias, prediction


def tree_parts(model, matrix, columns, mapping):
    prediction = model.predict(matrix).astype(float)
    raw = model.predict(matrix, pred_contribs=True, approx_contribs=False)
    values = np.zeros((len(prediction), len(GROUPS)))
    assigned = []
    for group, fields in mapping.items():
        if group not in GROUPS:
            continue
        indices = [columns.index(name) for name in fields if name in columns]
        if indices:
            values[:, GROUPS.index(group)] = raw[:, indices].sum(axis=1, dtype=float)
            assigned.extend(indices)
    if sorted(assigned) != list(range(len(columns))):
        raise ValueError('Each tree input must enter exactly one explanatory group')
    bias = raw[:, -1].astype(float)
    error = float(np.max(np.abs(values.sum(axis=1) + bias - prediction)))
    if error > ATOL:
        raise ValueError(f'Native tree attribution additivity error {error}')
    return values, bias, prediction, error


def replay_year(year, data, features, trend, mapping):
    folder = MODELS / '逐外年' / str(year)
    checkpoint = folder / '完成校验.json'
    while not checkpoint.exists():
        print('ENSEMBLE_WAITING_FOR_OUTER', year, flush=True)
        time.sleep(20)
    check = json.loads(checkpoint.read_text(encoding='utf-8'))
    for name, expected in check['artifact_sha256'].items():
        if digest(folder / name) != expected:
            raise ValueError('An input outer-fold artifact differs from its completed checkpoint')
    pipelines = json.loads((folder / '外层已拟合管线.json').read_text(encoding='utf-8'))
    reference = pd.read_csv(folder / '年度OOF预测.csv', parse_dates=['Date'])
    start, end = period(year)
    mask = data.Date.ge(start) & data.Date.lt(end)
    part = data.loc[mask].reset_index(drop=True)
    pd.testing.assert_frame_equal(reference[KEYS], part[KEYS])
    ensemble = reference[[*KEYS, 'CPM', 'outer_year', 'get_season', 'Regime_code']].copy()
    qa_rows, explanations, seed_frames = [], [], []
    for info in INFOS:
        selected = [row for row in pipelines if row['infoset'] == info and row['selected_overall_inside_inner']]
        if len(selected) != 1:
            raise ValueError('Each information set must have one inner-selected pipeline')
        selected = selected[0]
        family = selected['family']
        prefix = folder / '模型' / f'{info}__{family}'
        train, weights = improved.select_training(data, start, selected['policy'])
        linear_values = np.zeros((len(part), len(GROUPS)))
        linear_bias = np.zeros(len(part))
        base_prediction = np.zeros(len(part))
        training_target = data.loc[train, 'CPM'].to_numpy(dtype=float)
        if family in ['ridge', 'hybrid']:
            saved = joblib.load(Path(str(prefix) + '_trend.joblib'))
            linear_values, linear_bias, base_prediction = linear_parts(saved, trend.loc[mask])
            if family == 'hybrid':
                training_target = training_target - improved.ridge_predict((saved['scaler'], saved['ridge']), trend.loc[train])
        if family != 'ridge':
            columns = selected['tree_features']
            training_matrix = xgb.DMatrix(features.loc[train, columns], label=training_target, weight=weights,
                                          feature_names=columns, nthread=4)
            testing_matrix = xgb.DMatrix(features.loc[mask, columns], feature_names=columns, nthread=4)
        predictions = []
        mean_values = np.zeros_like(linear_values)
        mean_bias = np.zeros_like(linear_bias)
        seed_table = reference[KEYS].copy()
        native_error = complete_error = replay_error = 0.
        for seed in SEEDS:
            if family == 'ridge':
                values, bias, prediction = linear_values, linear_bias, base_prediction
            else:
                if seed == SEEDS[0]:
                    model = xgb.Booster({'nthread': 4})
                    model.load_model(Path(str(prefix) + '.ubj'))
                else:
                    params = {**improved.tree_params(selected['depth'], selected['child'], 4), 'seed': seed}
                    model = xgb.train(params, training_matrix, num_boost_round=int(selected['selected_rounds']))
                tree_values, tree_bias, residual_prediction, error = tree_parts(model, testing_matrix, columns, mapping)
                native_error = max(native_error, error)
                values = linear_values + tree_values
                bias = linear_bias + tree_bias
                prediction = base_prediction + residual_prediction
            complete_error = max(complete_error, float(np.max(np.abs(values.sum(axis=1) + bias - prediction))))
            if seed == SEEDS[0]:
                replay_error = float(np.max(np.abs(prediction - reference['pred_' + info])))
                if replay_error > ATOL:
                    raise ValueError(f'Original selected pipeline replay mismatch {replay_error}')
            predictions.append(prediction)
            seed_table[f'{info}_seed_{seed}'] = prediction
            mean_values += values / len(SEEDS)
            mean_bias += bias / len(SEEDS)
        predictions = np.asarray(predictions)
        ensemble['pred_ensemble_' + info] = predictions.mean(axis=0)
        ensemble['seed_sd_' + info] = predictions.std(axis=0, ddof=1)
        reconstructed = mean_values.sum(axis=1) + mean_bias
        error = float(np.max(np.abs(reconstructed - predictions.mean(axis=0))))
        if max(complete_error, error) > ATOL:
            raise ValueError('Complete additive pipeline explanations do not reproduce its prediction')
        attribution = reference[[*KEYS, 'CPM', 'outer_year', 'get_season', 'Regime_code']].copy()
        attribution[GROUPS] = mean_values
        attribution['完整管线基准'] = mean_bias
        attribution['完整管线预测'] = predictions.mean(axis=0)
        attribution['selected_family'] = family
        attribution['infoset'] = info
        explanations.append(attribution)
        seed_frames.append(seed_table)
        qa_rows.append({'outer_year': year, 'infoset': info, 'family': family, 'candidate_id': selected['candidate_id'],
                        'n_reference': len(part), 'seed_members': len(SEEDS), 'new_tree_fits': 0 if family == 'ridge' else 9,
                        'base_seed_model_reused': True, 'native_tree_additivity_max': native_error,
                        'complete_pipeline_additivity_max': complete_error, 'ensemble_additivity_max': error,
                        'base_seed_replay_max': replay_error, 'nonpositive_ensemble': int((predictions.mean(axis=0) <= 0).sum())})
        print('ENSEMBLE_INFO_DONE', year, info, family, qa_rows[-1], flush=True)
    output = OUT / '逐外年' / str(year)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(ensemble, output / '集成预测.csv')
    write_csv(pd.concat(explanations, ignore_index=True), output / '完整可加归因.csv')
    write_csv(seed_frames[0].merge(seed_frames[1], on=KEYS, validate='one_to_one'), output / '种子逐项预测.csv')
    write_csv(pd.DataFrame(qa_rows), output / '重放与可加性核验.csv')


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    predeclared = {'seeds': SEEDS, 'selection': 'Fixed prior inner-selected pipelines, no seed-dependent reselection.',
                   'seed_aggregation': 'Arithmetic mean, without selecting the best seed on outer outcomes.',
                   'new_tree_fits_max': 126, 'base_seed_model_reused': True,
                   'attribution': 'Centered linear component plus native residual-tree SHAP; both sum to complete prediction.',
                   'background_semantics': 'Linear centered at each fit training mean; tree uses native path-dependent expected values.',
                   'new_seed_models_persisted': False, 'reproducibility': 'Fixed source data, selected metadata and these seeds reproduce all members.'}
    (OUT / '运行协议.json').write_text(json.dumps(predeclared, ensure_ascii=False, indent=2), encoding='utf-8')
    data = load_records(SOURCE)
    features, _, mapping = design_matrix(data)
    trend = improved.trend_features(features)
    for year in range(2018, 2025):
        replay_year(year, data, features, trend, mapping)
    for source_name, output_name in [('集成预测.csv', '集成逐站日预测.csv'), ('完整可加归因.csv', '集成完整可加归因.csv'),
                                     ('种子逐项预测.csv', '全部种子逐项预测.csv'), ('重放与可加性核验.csv', '全部重放与可加性核验.csv')]:
        values = pd.concat([pd.read_csv(OUT / '逐外年' / str(y) / source_name, parse_dates=['Date'] if source_name != '重放与可加性核验.csv' else None)
                            for y in range(2018, 2025)], ignore_index=True)
        write_csv(values, OUT / output_name)
    result = pd.read_csv(OUT / '集成逐站日预测.csv')
    assert len(result) == 24974 and result.source_excel_row.is_unique
    meta = {**predeclared, 'source_sha256': digest(SOURCE), 'script_sha256': digest(Path(__file__)),
            'output_sha256': {p.name: digest(p) for p in OUT.glob('*.csv')},
            'n_reference': len(result), 'post_hoc_revision': True, 'raw_unclipped_predictions': True}
    (OUT / '集成解释计算元数据.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print('ENSEMBLE_AND_EXPLANATION_COMPLETE', OUT, flush=True)


if __name__ == '__main__':
    run()
