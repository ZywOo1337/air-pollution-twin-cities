"""Nested annual drift-aware PM2.5 pipelines; all choices stay inside outer training.

This is a retrospective revision of the previously inspected OOF experiment.
The fixed protocol is written before training; outer outcomes never select a
pipeline, its history strategy, regularization, or number of trees.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import ROOT, SOURCE, design_matrix, load_records, write_csv
from validate_changsha_models_extended import contexts, metrics, period, sha256

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


OUT = ROOT / 'outputs/changsha_model_improvement_20261108/改进验证'
OLD = ROOT / 'outputs/changsha_episode_analysis_20261108/模型验证/年度时间外OOF_全部站点日预测.csv'
VERSION = 'drift-aware-nested-v1-20261108'
SEED = 20261106
PRIMARY = ['weather', 'weather_o3']
INFOSETS = [*PRIMARY, 'gases_o3']
POLICIES = ['expanding', 'recent3', 'half_life2']
ALPHAS = [1., 10., 100.]
KEYS = ['source_excel_row', 'Site', 'Date']
RECORDS = [*KEYS, 'custom_year', 'get_season', 'Regime_code', 'Kmeans_cluster',
           'Regime_description', 'CPM', 'CO3', 'Day_RH', 'Wind_speed', 'Day_BLH']
PREDICTION_MODELS = ['weather', 'weather_o3', 'gases_o3', 'season_median',
                     *[f'{info}__{family}' for info in PRIMARY for family in ['xgb', 'ridge', 'hybrid']]]


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(value, path):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')


def protocol(source, threads):
    return {
        'version': VERSION, 'source': str(source.resolve()), 'source_sha256': sha256(source),
        'outer_years': list(range(2018, 2025)), 'research_year_start': 'March 1',
        'inner_years': 'outer_year-2, outer_year-1; each trained strictly before its start',
        'primary_infosets': PRIMARY, 'primary_candidates_each': 39,
        'gas_reference': 'gases_o3, 18 independently tuned XGB/history candidates',
        'xgb_grid': {'max_depth': [2, 4, 6], 'min_child_weight': [12, 30]},
        'xgb_fixed': {'objective': 'reg:squarederror', 'eta': .05, 'lambda': 5.,
                      'max_bin': 256, 'subsample': .85, 'colsample_bytree': .9,
                      'tree_method': 'hist', 'seed': SEED, 'nthread': threads, 'device': 'cpu'},
        'history_policies': {'expanding': 'all prior records, unit weights',
                             'recent3': 'prior three calendar research years, or all available if shorter',
                             'half_life2': 'all prior records; date decay half-life 2 years, mean weight 1'},
        'ridge_alphas': ALPHAS,
        'ridge_inputs': 'elapsed_years + sin/cos first and second annual harmonics + original 10 site dummies',
        'ridge_scaling': 'StandardScaler fitted only to the respective training records',
        'ridge_intercept_unpenalized': True, 'ridge_training_policy': 'expanding, unit weights',
        'hybrid': 'expanding Ridge(alpha) + XGB on its training residuals; joint alpha/XGB selection',
        'hybrid_tree_inputs': 'weather or weather+O3 only, exclude all calendar and site fields',
        'initial_rounds': 1000, 'extension_rounds': 2000,
        'extension_trigger': 'candidate mean-curve best common round >=950; refit its two inner folds to2000',
        'selection': 'smallest mean raw-PM RMSE across two inner years at a common round; stable candidate-order ties',
        'ridge_rounds': 0, 'outer_evaluation': 'never used for selection or early stopping',
        'raw_predictions_unclipped': True, 'Kmeans_predictor': False,
        'expected_logical_candidate_inner_evaluations_without_extensions': 1344,
        'prediction_task': 'retrospective same-day PM2.5 estimation with observed covariates',
        'source_flags': 'all source records retained; no cleaning chosen using validation error',
        'post_hoc_revision_of_previous_OOF_experiment': True,
    }


def tree_params(depth, child, threads):
    return {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
            'eta': .05, 'lambda': 5., 'max_bin': 256, 'subsample': .85,
            'colsample_bytree': .9, 'seed': SEED, 'nthread': threads, 'device': 'cpu',
            'max_depth': int(depth), 'min_child_weight': int(child)}


def candidates(info):
    rows = []
    for policy, (depth, child) in itertools.product(POLICIES, itertools.product([2, 4, 6], [12, 30])):
        rows.append({'family': 'xgb', 'policy': policy, 'alpha': None,
                     'depth': depth, 'child': child})
    if info in PRIMARY:
        rows.extend({'family': 'ridge', 'policy': 'expanding', 'alpha': alpha,
                     'depth': None, 'child': None} for alpha in ALPHAS)
        for alpha, (depth, child) in itertools.product(ALPHAS, itertools.product([2, 4, 6], [12, 30])):
            rows.append({'family': 'hybrid', 'policy': 'expanding', 'alpha': alpha,
                         'depth': depth, 'child': child})
    for index, row in enumerate(rows, 1):
        row['candidate_id'] = f'{info}-C{index:02d}'
        row['candidate_order'] = index
    return rows


def select_training(data, cutoff, policy):
    mask = data.Date.lt(cutoff)
    if policy == 'recent3':
        mask &= data.Date.ge(cutoff - pd.DateOffset(years=3))
    if not mask.any():
        raise ValueError('A policy selected no training records.')
    if policy == 'half_life2':
        age = (cutoff - data.loc[mask, 'Date']).dt.days.to_numpy(dtype=float)
        weights = np.exp2(-age / (2 * 365.25))
        weights /= weights.mean()
    else:
        weights = np.ones(int(mask.sum()), dtype=float)
    if not np.isfinite(weights).all() or not np.isclose(weights.mean(), 1.):
        raise AssertionError('Training weights must be finite and mean-normalized.')
    return mask, weights


def trend_features(features):
    columns = ['elapsed_years', 'doy_sin', 'doy_cos', *[c for c in features if c.startswith('site_')]]
    values = features[columns].astype(float).copy()
    values.insert(3, 'doy2_sin', 2 * values.doy_sin * values.doy_cos)
    values.insert(4, 'doy2_cos', values.doy_cos ** 2 - values.doy_sin ** 2)
    return values


def ridge_fit(trend, target, train, alpha, counts):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(trend.loc[train])
    fitted = Ridge(alpha=float(alpha), fit_intercept=True, solver='svd')
    fitted.fit(scaled, target.loc[train].to_numpy(dtype=float))
    counts['ridge_train_calls'] += 1
    return scaler, fitted


def ridge_predict(model, trend):
    scaler, fitted = model
    return fitted.predict(scaler.transform(trend))


def inner_contexts(data, features, trend, info, specs, outer_year, threads):
    output = []
    for year in [outer_year - 2, outer_year - 1]:
        start, stop = period(year)
        valid = data.Date.ge(start) & data.Date.lt(stop)
        if not valid.any():
            raise ValueError('An inner validation year is empty.')
        context = {'year': year, 'cutoff': start, 'valid': valid, 'ridge_cache': {}, 'matrix_cache': {}}
        for policy in POLICIES:
            train, weights = select_training(data, start, policy)
            if data.loc[train, 'Date'].max() >= data.loc[valid, 'Date'].min():
                raise AssertionError('Training overlaps a validation date.')
            columns = specs[info]
            dm_train = xgb.DMatrix(features.loc[train, columns], label=data.loc[train, 'CPM'],
                                   weight=weights, nthread=threads)
            dm_valid = xgb.DMatrix(features.loc[valid, columns], label=data.loc[valid, 'CPM'], nthread=threads)
            context['matrix_cache'][policy] = (train, weights, dm_train, dm_valid)
        output.append(context)
    return output


def get_ridge(context, data, trend, alpha, counts):
    if alpha not in context['ridge_cache']:
        train = data.Date.lt(context['cutoff'])
        model = ridge_fit(trend, data.CPM, train, alpha, counts)
        context['ridge_cache'][alpha] = {
            'model': model, 'train': train,
            'train_prediction': ridge_predict(model, trend.loc[train]),
            'valid_prediction': ridge_predict(model, trend.loc[context['valid']]),
        }
    return context['ridge_cache'][alpha]


def inner_curve(candidate, context, data, features, trend, specs, residual_specs,
                info, rounds, threads, counts, audit, phase):
    valid = context['valid']
    started = perf_counter()
    if candidate['family'] == 'ridge':
        ridge = get_ridge(context, data, trend, candidate['alpha'], counts)
        train = ridge['train']
        curve = np.array([metrics(data.loc[valid, 'CPM'], ridge['valid_prediction'])['RMSE']])
        weights = np.ones(int(train.sum()))
        raw_check = float(curve[0])
    else:
        params = tree_params(candidate['depth'], candidate['child'], threads)
        if candidate['family'] == 'hybrid':
            ridge = get_ridge(context, data, trend, candidate['alpha'], counts)
            train = ridge['train']
            weights = np.ones(int(train.sum()))
            columns = residual_specs[info]
            cache_key = ('hybrid', candidate['alpha'])
            if cache_key not in context['matrix_cache']:
                dm_train = xgb.DMatrix(features.loc[train, columns],
                                       label=data.loc[train, 'CPM'].to_numpy(dtype=float) - ridge['train_prediction'],
                                       nthread=threads)
                dm_valid = xgb.DMatrix(features.loc[valid, columns],
                                       label=data.loc[valid, 'CPM'].to_numpy(dtype=float) - ridge['valid_prediction'],
                                       nthread=threads)
                context['matrix_cache'][cache_key] = (dm_train, dm_valid)
            dm_train, dm_valid = context['matrix_cache'][cache_key]
            offset = ridge['valid_prediction']
        else:
            train, weights, dm_train, dm_valid = context['matrix_cache'][candidate['policy']]
            offset = np.zeros(int(valid.sum()), dtype=float)
        truth = data.loc[valid, 'CPM'].to_numpy(dtype=float)

        def raw_metric(prediction, unused_matrix):
            return 'raw_PM_RMSE', float(np.sqrt(np.mean((prediction.astype(float) + offset - truth) ** 2)))

        history = {}
        fitted = xgb.train(params, dm_train, num_boost_round=rounds,
                           evals=[(dm_valid, 'inner')], custom_metric=raw_metric,
                           evals_result=history, verbose_eval=False)
        counts['xgb_train_calls'] += 1
        curve = np.asarray(history['inner']['raw_PM_RMSE'], dtype=float)
        if len(curve) != rounds:
            raise AssertionError('A complete common-round validation curve is required.')
        check_round = int(curve.argmin()) + 1
        predictions = fitted.predict(dm_valid, iteration_range=(0, check_round)).astype(float) + offset
        raw_check = metrics(truth, predictions)['RMSE']
        np.testing.assert_allclose(raw_check, curve[check_round - 1], rtol=0, atol=1e-5)
    counts['logical_inner_evaluations'] += 1
    audit.append({'outer_year': int(context['outer_year']), 'infoset': info,
                  **candidate, 'inner_year': context['year'], 'phase': phase,
                  'fitted_rounds': 0 if candidate['family'] == 'ridge' else rounds,
                  'n_training': int(train.sum()), 'n_validation': int(valid.sum()),
                  'training_first': data.loc[train, 'Date'].min(),
                  'training_last': data.loc[train, 'Date'].max(),
                  'validation_first': data.loc[valid, 'Date'].min(),
                  'validation_last': data.loc[valid, 'Date'].max(),
                  'weight_mean': weights.mean(), 'weight_min': weights.min(), 'weight_max': weights.max(),
                  'weight_effective_n': weights.sum() ** 2 / np.square(weights).sum(),
                  'best_individual_RMSE': float(curve.min()), 'raw_metric_recheck_RMSE': raw_check,
                  'elapsed_seconds': perf_counter() - started})
    return curve


def tune_infoset(info, outer_year, data, features, trend, specs, residual_specs,
                 folder, threads, counts, shared_ridge_cache):
    contexts_ = inner_contexts(data, features, trend, info, specs, outer_year, threads)
    for context in contexts_:
        context['outer_year'] = outer_year
        # Ridge uses no weather/O3 inputs, so sharing the same training-only fit
        # across the two information sets is exact and avoids duplicate fits.
        context['ridge_cache'] = shared_ridge_cache.setdefault(context['year'], {})
    summaries, audit, curves = [], [], []
    for candidate in candidates(info):
        started = perf_counter()
        values = [inner_curve(candidate, context, data, features, trend, specs, residual_specs,
                              info, 1000, threads, counts, audit, 'initial') for context in contexts_]
        mean_curve = np.mean(values, axis=0)
        initial_round = 0 if candidate['family'] == 'ridge' else int(mean_curve.argmin()) + 1
        extended = candidate['family'] != 'ridge' and initial_round >= 950
        if extended:
            values = [inner_curve(candidate, context, data, features, trend, specs, residual_specs,
                                  info, 2000, threads, counts, audit, 'extension') for context in contexts_]
            mean_curve = np.mean(values, axis=0)
        best_index = int(mean_curve.argmin())
        best_round = 0 if candidate['family'] == 'ridge' else best_index + 1
        summaries.append({'outer_year': outer_year, 'infoset': info, **candidate,
                          'inner_mean_RMSE': float(mean_curve[best_index]), 'selected_rounds': best_round,
                          'initial_best_round': initial_round, 'extended_to_2000': extended,
                          'best_at_final_round_cap': best_round == len(mean_curve) and best_round != 0,
                          'inner_year1': contexts_[0]['year'], 'inner_year2': contexts_[1]['year'],
                          'inner_RMSE1_at_common_round': float(values[0][best_index]),
                          'inner_RMSE2_at_common_round': float(values[1][best_index]),
                          'elapsed_seconds': perf_counter() - started})
        curves.append(pd.DataFrame({'outer_year': outer_year, 'infoset': info,
                                    'candidate_id': candidate['candidate_id'], 'family': candidate['family'],
                                    'round': np.arange(1, len(mean_curve) + 1) if best_round else [0],
                                    'inner1_RMSE': values[0], 'inner2_RMSE': values[1],
                                    'mean_RMSE': mean_curve}))
        write_csv(pd.DataFrame(summaries), folder / f'{info}_内层候选汇总.csv')
        write_csv(pd.DataFrame(audit), folder / f'{info}_内层拟合审计.csv')
        print('IMPROVE_CANDIDATE', outer_year, info, candidate['candidate_id'], candidate['family'],
              candidate['policy'], 'rounds', best_round, f'RMSE={mean_curve[best_index]:.5f}',
              'extended', extended, f'seconds={perf_counter()-started:.2f}', flush=True)
    curve_table = pd.concat(curves, ignore_index=True)
    curve_table.to_csv(folder / f'{info}_内层完整学习曲线.csv.gz', index=False,
                       encoding='utf-8-sig', float_format='%.10g', compression='gzip')
    return summaries, audit


def save_ridge(model, features, prefix):
    scaler, fitted = model
    joblib.dump({'scaler': scaler, 'ridge': fitted, 'feature_names': list(features)},
                Path(str(prefix) + '.joblib'))
    original_coef = fitted.coef_ / scaler.scale_
    original_intercept = fitted.intercept_ - np.dot(original_coef, scaler.mean_)
    save_json({'features': list(features), 'standardized_coefficient': fitted.coef_,
               'coefficient_original_scale': original_coef, 'intercept_original_scale': original_intercept,
               'training_mean': scaler.mean_, 'training_scale': scaler.scale_, 'alpha': fitted.alpha},
              Path(str(prefix) + '.json'))


def outer_fit(candidate, data, features, trend, specs, residual_specs, info, year,
              folder, threads, counts, ridge_cache):
    start, stop = period(year)
    testing = data.Date.ge(start) & data.Date.lt(stop)
    train, weights = select_training(data, start, candidate['policy'])
    test_features = features.loc[testing]
    name = f'{info}__{candidate["family"]}'
    prefix = folder / '模型' / name
    prefix.parent.mkdir(exist_ok=True)
    base_prediction = np.zeros(int(testing.sum()))
    if candidate['family'] in ['ridge', 'hybrid']:
        alpha = float(candidate['alpha'])
        if alpha not in ridge_cache:
            ridge_cache[alpha] = ridge_fit(trend, data.CPM, train, alpha, counts)
        ridge = ridge_cache[alpha]
        base_prediction = ridge_predict(ridge, trend.loc[testing])
        save_ridge(ridge, trend.columns, Path(str(prefix) + '_trend'))
    if candidate['family'] == 'ridge':
        residual_prediction = np.zeros_like(base_prediction)
        columns = []
    else:
        columns = residual_specs[info] if candidate['family'] == 'hybrid' else specs[info]
        target = data.loc[train, 'CPM'].to_numpy(dtype=float)
        if candidate['family'] == 'hybrid':
            target = target - ridge_predict(ridge, trend.loc[train])
        dm_train = xgb.DMatrix(features.loc[train, columns], label=target, weight=weights, nthread=threads)
        params = tree_params(candidate['depth'], candidate['child'], threads)
        fitted = xgb.train(params, dm_train, num_boost_round=int(candidate['selected_rounds']))
        counts['xgb_train_calls'] += 1
        residual_prediction = fitted.predict(xgb.DMatrix(test_features[columns], nthread=threads)).astype(float)
        fitted.save_model(Path(str(prefix) + '.ubj'))
    prediction = base_prediction + residual_prediction
    if not np.isfinite(prediction).all():
        raise ValueError('An outer pipeline produced nonfinite predictions.')
    metadata = {**candidate, 'n_training': int(train.sum()),
                'training_first': str(data.loc[train, 'Date'].min().date()),
                'training_last': str(data.loc[train, 'Date'].max().date()),
                'n_test': int(testing.sum()), 'tree_features': columns,
                'trend_features': list(trend.columns) if candidate['family'] in ['ridge', 'hybrid'] else [],
                'training_weight_mean': weights.mean(), 'training_weight_min': weights.min(),
                'training_weight_max': weights.max(), 'nonpositive_count': int(np.sum(prediction <= 0)),
                'no_outer_test_selection': True, 'prediction_clipped': False}
    save_json(metadata, Path(str(prefix) + '_pipeline.json'))
    return prediction, base_prediction, residual_prediction, metadata


def score_table(predictions):
    rows = []
    for identity, part in contexts(predictions, include_sites=True):
        for model in PREDICTION_MODELS:
            value = part['pred_' + model].to_numpy(dtype=float)
            rows.append({**identity, 'model': model, 'n_records': len(part),
                         'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                         'nonpositive_count': int(np.sum(value <= 0)),
                         **metrics(part.CPM.to_numpy(dtype=float), value)})
    return pd.DataFrame(rows)


def aggregate(out, complete_years):
    summaries, audits, predictions, pipelines, count_rows = [], [], [], [], []
    for year in complete_years:
        folder = out / '逐外年' / str(year)
        for info in INFOSETS:
            summaries.append(pd.read_csv(folder / f'{info}_内层候选汇总.csv', float_precision='round_trip'))
            audits.append(pd.read_csv(folder / f'{info}_内层拟合审计.csv', float_precision='round_trip'))
        predictions.append(pd.read_csv(folder / '年度OOF预测.csv', parse_dates=['Date'], float_precision='round_trip'))
        pipelines.extend(json.loads((folder / '外层已拟合管线.json').read_text(encoding='utf-8')))
        checkpoint = json.loads((folder / '完成校验.json').read_text(encoding='utf-8'))
        count_rows.append({'outer_year': year, **checkpoint['counts'], 'elapsed_seconds': checkpoint['elapsed_seconds']})
    table = pd.concat(predictions, ignore_index=True)
    write_csv(pd.concat(summaries, ignore_index=True), out / '全部内层候选汇总.csv')
    write_csv(pd.concat(audits, ignore_index=True), out / '全部内层拟合审计.csv')
    write_csv(table, out / '年度时间外OOF_全部站点日预测.csv')
    write_csv(pd.DataFrame(count_rows), out / '实际拟合调用与耗时.csv')
    save_json(pipelines, out / '全部外层family管线.json')
    write_csv(score_table(table), out / 'OOF_年度季节气象类别与站点指标.csv')
    return table


def run(source=SOURCE, out=OUT, threads=4, resume=True):
    started = perf_counter()
    source, out = Path(source), Path(out)
    data = load_records(source)
    features, specs, _ = design_matrix(data)
    if data.Date.min() != pd.Timestamp('2015-03-01'):
        raise ValueError('The original fixed elapsed-year anchor has changed.')
    residual_specs = {info: [c for c in specs[info] if c not in ['elapsed_years', 'doy_sin', 'doy_cos']
                             and not c.startswith('site_')] for info in PRIMARY}
    if any('cluster' in c.lower() or 'regime' in c.lower() for columns in specs.values() for c in columns):
        raise AssertionError('Kmeans labels may only stratify evaluation.')
    trend = trend_features(features)
    reference = pd.read_csv(OLD, parse_dates=['Date'])
    expected = data.custom_year.between(2018, 2024)
    pd.testing.assert_frame_equal(data.loc[expected, KEYS].reset_index(drop=True), reference[KEYS])
    config = protocol(source, threads)
    signature = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / '运行协议.json'
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding='utf-8'))
        if previous.get('protocol_signature') != signature:
            raise ValueError('Output directory already has a different predeclared protocol.')
    else:
        save_json({**config, 'protocol_signature': signature, 'script_sha256_at_start': sha256(__file__),
                   'feature_names': specs, 'residual_tree_features': residual_specs,
                   'trend_features': list(trend.columns), 'xgboost': xgb.__version__,
                   'sklearn': sklearn.__version__}, protocol_path)
    print('PROTOCOL_WRITTEN', protocol_path, signature, flush=True)
    complete_years = []
    for year in range(2018, 2025):
        year_started = perf_counter()
        folder = out / '逐外年' / str(year)
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint_path = folder / '完成校验.json'
        if resume and checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
            if checkpoint['protocol_signature'] != signature:
                raise ValueError('An existing checkpoint differs from the declared protocol.')
            for filename, expected_hash in checkpoint['artifact_sha256'].items():
                if sha256(folder / filename) != expected_hash:
                    raise ValueError('A completed outer-fold artifact changed.')
            complete_years.append(year)
            print('REUSED_COMPLETED_OUTER', year, flush=True)
            continue
        print('IMPROVE_OUTER_START', year, flush=True)
        counts = {'xgb_train_calls': 0, 'ridge_train_calls': 0, 'logical_inner_evaluations': 0}
        shared_ridge_cache, all_summaries = {}, {}
        for info in INFOSETS:
            summaries, _ = tune_infoset(info, year, data, features, trend, specs, residual_specs,
                                         folder, threads, counts, shared_ridge_cache)
            all_summaries[info] = summaries
        start, stop = period(year)
        testing = data.Date.ge(start) & data.Date.lt(stop)
        part = data.loc[testing, RECORDS].reset_index(drop=True)
        part['outer_year'] = year
        part['prediction_status'] = 'revised_strict_nested_time_OOF'
        fitted_pipelines, outer_ridge_cache = [], {}
        for info in INFOSETS:
            summaries = all_summaries[info]
            selected = min(summaries, key=lambda r: (r['inner_mean_RMSE'], r['candidate_order']))
            families = ['xgb', 'ridge', 'hybrid'] if info in PRIMARY else ['xgb']
            for family in families:
                winner = min((r for r in summaries if r['family'] == family),
                             key=lambda r: (r['inner_mean_RMSE'], r['candidate_order']))
                prediction, base, residual, metadata = outer_fit(
                    winner, data, features, trend, specs, residual_specs, info, year,
                    folder, threads, counts, outer_ridge_cache)
                metadata['selected_overall_inside_inner'] = winner['candidate_id'] == selected['candidate_id']
                fitted_pipelines.append(metadata)
                if info in PRIMARY:
                    part['pred_' + info + '__' + family] = prediction
                    if family == 'hybrid':
                        part['pred_' + info + '__hybrid_base'] = base
                        part['pred_' + info + '__hybrid_residual'] = residual
                        np.testing.assert_allclose(base + residual, prediction, rtol=0, atol=1e-12)
                if winner['candidate_id'] == selected['candidate_id']:
                    part['pred_' + info] = prediction
                    part['selected_family_' + info] = family
                    part['selected_candidate_' + info] = winner['candidate_id']
            print('IMPROVE_OUTER_SELECTED', year, info, selected['candidate_id'], selected['family'],
                  selected['policy'], 'rounds', selected['selected_rounds'],
                  f'INNER_RMSE={selected["inner_mean_RMSE"]:.5f}', flush=True)
        training = data.Date.lt(start)
        season_median = data.loc[training].groupby('get_season').CPM.median()
        part['pred_season_median'] = part.get_season.map(season_median)
        if part.filter(like='pred_').isna().any().any():
            raise AssertionError('A family or overall OOF prediction is missing.')
        write_csv(part, folder / '年度OOF预测.csv')
        save_json(fitted_pipelines, folder / '外层已拟合管线.json')
        artifacts = ['年度OOF预测.csv', '外层已拟合管线.json']
        artifacts += [f'{info}_{suffix}' for info in INFOSETS for suffix in
                      ['内层候选汇总.csv', '内层拟合审计.csv', '内层完整学习曲线.csv.gz']]
        save_json({'protocol_signature': signature, 'outer_year': year, 'records': len(part),
                   'counts': counts, 'elapsed_seconds': perf_counter() - year_started,
                   'artifact_sha256': {filename: sha256(folder / filename) for filename in artifacts}}, checkpoint_path)
        complete_years.append(year)
        aggregate(out, complete_years)
        print('IMPROVE_OUTER_FINISHED', year, f'seconds={perf_counter()-year_started:.1f}',
              counts, 'raw_nonpositive', {model: int(part['pred_' + model].le(0).sum())
                                         for model in PREDICTION_MODELS}, flush=True)
    table = aggregate(out, complete_years)
    pd.testing.assert_frame_equal(table[KEYS], reference[KEYS])
    if len(table) != 24974 or table.duplicated(KEYS).any():
        raise AssertionError('The revised models must cover exactly the original OOF sample.')
    counts = pd.read_csv(out / '实际拟合调用与耗时.csv')
    summary = pd.read_csv(out / '全部内层候选汇总.csv')
    if len(summary) != 672:
        raise AssertionError('Expected 7 outer years × (39+39+18) candidate summaries.')
    nonpositive = []
    for model in PREDICTION_MODELS:
        mask = table['pred_' + model].le(0)
        p = table.loc[mask, [*KEYS, 'outer_year', 'CPM', 'pred_' + model]].copy()
        p['model'] = model
        p = p.rename(columns={'pred_' + model: 'prediction'})
        nonpositive.append(p)
    write_csv(pd.concat(nonpositive, ignore_index=True), out / '非正原生预测记录.csv')
    notes = '''# 长沙同日回顾估计的模型改进验证

本轮为查看旧OOF缺陷后设计的回溯修订实验。预先固定的运行协议、候选与选择规则保存在运行协议.json。
7个外测研究年为2018—2024，每折内验证仅用其前两个研究年，内训练严格早于内验证年。
两主信息集各39条候选管线；丰富同日气体输入仅作为独立调优的18条XGB参照。
训练历史政策、衰减权重、Ridge alpha、树参数与共同轮数均只由内层选择；外测成绩不挑总体赢家。
两内折比较相同轮数的平均原表PM2.5 RMSE；完整1000轮曲线若最优>=950，则仅该候选两内折延至2000轮。
Ridge训练只使用历史的时间、两阶年周期和固定站点指标；标准化均值/尺度只在相应训练集拟合。
混合管线为上述Ridge基线加气象（或气象+O3）残差树，残差树不再输入时间/站点；两个可加预测分量另存。
训练样本权重按日期给定，同日各站同权，再归一为均值1；内验证和外测指标始终按原站点日等权评分。
所有模型保留原始原生预测，不为了指标截为0；非正值数量/记录单列。
各family赢家与内层选出的总体管线都保存，但不能根据7个外年总体分数再反选部署模型并宣称独立外测。
已有Kmeans类别仅用来分层评价，不进入任何管线，也不进行类别内重训。
所有新预测使用与旧结果相同的24,974条未见年度站点日，原预测文件完全保留。
同日O3及其他气体是已观测解释变量，因此这是回顾估计，不是未来一天预报；气体参照的SHAP也是条件预测归因。
原始浓度单位与统计时间待核对；未套用空气质量阈值或删除原始flag记录。
'''
    (out / '改进模型验证说明.md').write_text(notes, encoding='utf-8')
    save_json({'version': VERSION, 'protocol_signature': signature, 'script_sha256': sha256(__file__),
               'source_sha256': sha256(source), 'reference_OOF_sha256': sha256(OLD),
               'records': len(table), 'dates': table.Date.nunique(), 'sites': table.Site.nunique(),
               'outer_years': complete_years, 'candidate_summaries': len(summary),
               'initial_logical_inner_evaluations': 1344,
               'actual_logical_inner_evaluations_including_extensions': int(counts.logical_inner_evaluations.sum()),
               'actual_xgb_train_calls_including_outer': int(counts.xgb_train_calls.sum()),
               'actual_ridge_train_calls_including_outer': int(counts.ridge_train_calls.sum()),
               'extended_candidates': int(summary.extended_to_2000.sum()),
               'candidates_best_at_2000_cap': int(summary.best_at_final_round_cap.sum()),
               'wall_seconds_current_invocation': perf_counter() - started,
               'training_seconds_all_completed_folds': float(counts.elapsed_seconds.sum()),
               'predictions_raw_unclipped': True, 'Kmeans_as_predictor': False,
               'output_prediction_sha256': sha256(out / '年度时间外OOF_全部站点日预测.csv'),
               'xgboost': xgb.__version__, 'sklearn': sklearn.__version__}, out / '改进验证计算元数据.json')
    scores = score_table(table)
    print('IMPROVE_COMPLETE', len(table), f'seconds={perf_counter()-started:.1f}', flush=True)
    print(scores.loc[scores.scope.eq('pooled') & scores.group_type.eq('overall')].to_string(index=False), flush=True)
    return table, scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    run(args.source, args.out, args.threads, not args.no_resume)
