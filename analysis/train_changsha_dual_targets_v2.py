"""Nested PM/O3 response models with weather-first and conditional specifications.

This prespecified follow-up is developed after reviewing earlier experiments;
its strictly earlier-date inner fits are not a claim of a new blind test.
No model fitted on all source years is produced by this script.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for option in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(option, '1')

from model_changsha_pm25_ozone import ROOT, SOURCE, design_matrix, load_records, write_csv
from test_changsha_history_features import WEATHER_HISTORY, historical_features
from validate_changsha_models_extended import contexts, metrics, period

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


OUT = ROOT / 'outputs/changsha_stage2_stage3_20261111/双目标验证'
REFERENCE = ROOT / 'outputs/changsha_episode_analysis_20261108/模型验证/年度时间外OOF_全部站点日预测.csv'
SOURCE_SHA = 'aff6990107b81e4a96bf2be334ccbd88c557bae9bb9bb49d8c868371c42f4b17'
SEED = 20261111
YEARS = list(range(2018, 2025))
TARGETS = ['CPM', 'CO3']
SPECIFICATIONS = ['weather', 'weather_history', 'conditional_current']
ALPHAS = [.1, 1., 10., 100., 1000.]
GRID = list(itertools.product([2, 4, 6], [12, 30]))
KEYS = ['source_excel_row', 'Site', 'Date']
RECORDS = [*KEYS, 'custom_year', 'get_season', 'Kmeans_cluster', 'Regime_code',
           'CPM', 'CO3', 'Day_RH', 'Wind_speed', 'Day_BLH']
HISTORY_GROUPS = {
    '前期相对湿度': ['hist_Day_RH_lag1', 'hist_Day_RH_mean_prev3'],
    '前期边界层高度': ['hist_Day_BLH_lag1', 'hist_Day_BLH_mean_prev3'],
    '前期气温': ['hist_Day_T2m_lag1', 'hist_Day_T2m_mean_prev3'],
    '前期太阳辐射': ['hist_Day_SSR_lag1', 'hist_Day_SSR_mean_prev3'],
    '前期降水': ['hist_Day_TP_sum_prev3'],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def json_write(value, path):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=native), encoding='utf-8')
    temp.replace(path)


def runtime():
    return {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__,
            'xgboost': xgb.__version__, 'sklearn': sklearn.__version__, 'joblib': joblib.__version__}


def params(depth, child, threads):
    return {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
            'device': 'cpu', 'nthread': threads, 'seed': SEED, 'eta': .05, 'lambda': 5.,
            'max_bin': 256, 'subsample': .85, 'colsample_bytree': .9,
            'max_depth': int(depth), 'min_child_weight': int(child)}


def prepare():
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError('The verified original station-day source changed.')
    data = load_records(SOURCE)
    base, specs, original_groups = design_matrix(data)
    all_history, _, audit = historical_features(data)
    weather = specs['weather']
    if len(weather) != 26 or len(WEATHER_HISTORY) != 9:
        raise ValueError('Expected 26 contemporary weather/control and nine past-weather columns.')
    pd.testing.assert_frame_equal(base[weather], all_history[weather], check_exact=True)
    features = pd.concat([base[weather], all_history[WEATHER_HISTORY]], axis=1).astype(np.float32)
    features['CPM'] = data.CPM.astype(np.float32)
    features['CO3'] = data.CO3.astype(np.float32)
    if data.Date.min() != pd.Timestamp('2015-03-01'):
        raise ValueError('The deterministic elapsed-year anchor must remain 2015-03-01.')
    groups = {name: columns for name, columns in original_groups.items() if set(columns).issubset(weather)}
    if len(groups) != 14:
        raise ValueError('The 26-column contemporaneous specification must map to 14 groups.')
    config = {}
    for target in TARGETS:
        other = 'CO3' if target == 'CPM' else 'CPM'
        for spec in SPECIFICATIONS:
            columns = [*weather]
            mapping = dict(groups)
            if spec == 'weather_history':
                columns.extend(WEATHER_HISTORY)
                mapping.update(HISTORY_GROUPS)
            elif spec == 'conditional_current':
                columns.append(other)
                mapping['同日O₃' if other == 'CO3' else '同日PM₂.₅'] = [other]
            expected = {'weather': (26, 14), 'weather_history': (35, 19), 'conditional_current': (27, 15)}[spec]
            if (len(columns), len(mapping)) != expected or target in columns:
                raise AssertionError('Target leakage or an incorrect feature/group specification.')
            if any(c in columns for c in ['CCO', 'CNO2', 'CSO2', 'hist_CPM_lag1',
                                          'hist_CPM_mean_prev3', 'hist_CPM_mean_prev7', 'hist_CO3_lag1']):
                raise AssertionError('No other gases or historical pollution are permitted in this experiment.')
            if spec != 'conditional_current' and any(c in columns for c in ['CPM', 'CO3']):
                raise AssertionError('The main weather specifications may not contain current pollution.')
            flattened = [column for members in mapping.values() for column in members]
            if sorted(flattened) != sorted(columns) or len(set(flattened)) != len(columns):
                raise AssertionError('Every model column must belong to exactly one signed SHAP group.')
            config[f'{target}__{spec}'] = {'target': target, 'spec': spec, 'features': columns, 'groups': mapping}
    # Verify historical weather against a separately constructed calendar-first
    # shift, rather than relying only on the imported helper's pollution checks.
    calendar = pd.date_range(data.Date.min(), data.Date.max())
    for _, part in data.groupby('Site', sort=True):
        expanded = part.set_index('Date').reindex(calendar)
        past = expanded[['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR', 'Day_TP']].shift(1)
        for column in ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR']:
            for suffix, values in [('lag1', past[column]),
                                   ('mean_prev3', past[column].rolling(3, min_periods=3).mean())]:
                np.testing.assert_allclose(features.loc[part.index, f'hist_{column}_{suffix}'],
                                           values.reindex(part.Date).to_numpy().astype(np.float32),
                                           rtol=0, atol=0, equal_nan=True)
        np.testing.assert_allclose(features.loc[part.index, 'hist_Day_TP_sum_prev3'],
                                   past.Day_TP.rolling(3, min_periods=3).sum().reindex(part.Date).to_numpy().astype(np.float32),
                                   rtol=0, atol=0, equal_nan=True)
    reference = pd.read_csv(REFERENCE, parse_dates=['Date'], float_precision='round_trip')
    expected = data.custom_year.between(2018, 2024)
    pd.testing.assert_frame_equal(data.loc[expected, KEYS].reset_index(drop=True), reference[KEYS])
    if len(reference) != 24974 or data.duplicated(['Site', 'Date']).any():
        raise ValueError('Expected all original unique station-day records and the fixed OOF keys.')
    keep_audit = [*['source_excel_row', 'Date', 'Site'], 'lag1_expected_date', 'lag1_observed_date',
                  'lag1_source_excel_row', 'prior3_start', 'prior3_end', 'prior3_observed_dates',
                  'prior3_source_rows_newest_to_oldest']
    return data, features, config, audit[keep_audit], reference


def make_protocol(config, features, threads, workers, batch_rows):
    helpers = ['model_changsha_pm25_ozone.py', 'test_changsha_history_features.py',
               'validate_changsha_models_extended.py']
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest()
    return {
        'version': 'dual-target-weather-first-v2-20261111', 'source': str(SOURCE), 'source_sha256': sha(SOURCE),
        'source_records': 35646, 'OOF_records_per_target_spec': 24974,
        'reference_OOF_sha256': sha(REFERENCE), 'script_sha256_at_start': sha(__file__),
        'helper_script_sha256': {name: sha(ROOT / 'analysis' / name) for name in helpers},
        'runtime': runtime(), 'feature_matrix_sha256': fingerprint, 'configurations': config,
        'targets': TARGETS, 'specifications': SPECIFICATIONS,
        'primary_scientific_specs': ['weather', 'weather_history'],
        'conditional_current_added_before_any_new_results': True,
        'conditional_scope': 'Weather plus the same-day other pollutant is conditional retrospective prediction; not a weather causal total effect.',
        'forbidden': 'Current target, CO/NO2/SO2, all past pollution, and Kmeans labels are excluded from every fitted input; both current pollutants excluded from primary weather specifications.',
        'outer_research_years': YEARS, 'year_definition': 'March 1 inclusive to next March 1 exclusive',
        'inner_years': 'outer_year-2 and outer_year-1; expanding histories strictly before each inner year',
        'same_date_all_station_rows_on_one_side': True, 'raw_station_days_retained': True,
        'historical_inputs': 'Within Site reindex actual calendar, shift1, lag1/complete previous3; missing dates remain NaN.',
        'XGB_grid': [{'candidate': i + 1, 'max_depth': d, 'min_child_weight': c} for i, (d, c) in enumerate(GRID)],
        'XGB_fixed': params(2, 12, threads), 'initial_rounds': 1000, 'extension_rounds': 2000,
        'round_selection': 'Per candidate mean of two raw-target RMSE curves at a common round; then stable-order global minimum.',
        'extension': 'If the 1000-round stage winning candidate optimum is >=950, rerun all six candidates and both inner years to2000 once, then reselect. No further extension.',
        'failed_flag': 'Final stage winning common optimum in its last50 rounds is flagged as round-budget unresolved; result is retained and not hidden.',
        'no_early_stopping_or_selection_on_outer_test': True,
        'ridge_alphas': ALPHAS, 'ridge_selection': 'Same two strictly earlier inner years; minimize mean raw-target RMSE, stable alpha order ties.',
        'ridge_preprocessing': 'Per fit median imputation (keep empty columns) then StandardScaler then Ridge with unpenalized intercept; all fit only on that fit training records.',
        'ridge_same_features_as_XGB_within_target_spec': True,
        'baselines': ['train season median', 'train Site x season median, fallback training season/global only'],
        'predictions': 'Raw native outputs, no clipping; nonpositive counts saved.',
        'SHAP': 'Exact native pred_contribs; signed sum within physical/circular/site groups before abs summary; all fixed OOF rows per configuration.',
        'SHAP_group_counts': {'weather': 14, 'weather_history': 19, 'conditional_current': 15},
        'interactions': 'Only conditional_current: exact matrix diagonal RH/other/ws10/BLH, ordinary contributions and symmetric RH-other pair sum; all OOF rows, no threshold bootstrap.',
        'interaction_batch_rows': batch_rows, 'native_QA_atol': .003,
        'maximum_outer_workers': workers, 'nthread_per_tree_fit': threads,
        'initial_inner_XGB_fits': 504, 'outer_XGB_fits': 42,
        'inner_Ridge_fits': 420, 'outer_Ridge_fits': 42,
        'additional_XGB_fit_budget_per_triggered_configuration_year': 12,
        'no_full_data_final_model_trained': True, 'outer_scores_never_choose_spec_or_family': True,
        'post_hoc_followup_to_prior_results_not_new_blind_test': True,
        'pollutant_units_and_intraday_aggregation_pending': True,
    }


def fit_ridge(x, target, alpha):
    pipeline = Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                         ('scaler', StandardScaler()),
                         ('ridge', Ridge(alpha=float(alpha), fit_intercept=True, solver='svd'))])
    pipeline.fit(x, target)
    return pipeline


def choose_models(data, features, setting, year, folder, threads):
    target, columns = setting['target'], setting['features']
    inner = []
    splits = []
    for inner_year in [year - 2, year - 1]:
        start, stop = period(inner_year)
        train, valid = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
        assert data.loc[train, 'Date'].max() < data.loc[valid, 'Date'].min()
        assert stop <= period(year)[0]
        train_matrix = xgb.DMatrix(features.loc[train, columns], label=data.loc[train, target], nthread=threads)
        valid_matrix = xgb.DMatrix(features.loc[valid, columns], label=data.loc[valid, target], nthread=threads)
        inner.append((inner_year, train, valid, train_matrix, valid_matrix))
        splits.append({'inner_year': inner_year, 'n_train': int(train.sum()), 'n_valid': int(valid.sum()),
                       'train_first': data.loc[train, 'Date'].min(), 'train_last': data.loc[train, 'Date'].max(),
                       'valid_first': data.loc[valid, 'Date'].min(), 'valid_last': data.loc[valid, 'Date'].max()})
    summaries, curves = [], []
    fit_calls = 0
    selected = None
    for budget in [1000, 2000]:
        stage = []
        for candidate, (depth, child) in enumerate(GRID, 1):
            validation_curves = []
            for inner_year, _, valid, training, validation in inner:
                history = {}
                fitted = xgb.train(params(depth, child, threads), training, num_boost_round=budget,
                                   evals=[(validation, 'inner')], evals_result=history, verbose_eval=False)
                fit_calls += 1
                values = np.asarray(history['inner']['rmse'], dtype=float)
                if values.shape != (budget,) or not np.isfinite(values).all():
                    raise ValueError('An inner fit did not produce a complete finite learning curve.')
                best = int(values.argmin()) + 1
                predictions = fitted.predict(validation, iteration_range=(0, best))
                np.testing.assert_allclose(metrics(data.loc[valid, target].to_numpy(), predictions)['RMSE'],
                                           values[best - 1], rtol=1e-7, atol=1e-5)
                validation_curves.append(values)
            mean = np.mean(validation_curves, axis=0)
            best_index = int(mean.argmin())
            stage.append({'candidate': candidate, 'depth': depth, 'child': child, 'budget': budget,
                          'rounds': best_index + 1, 'mean_inner_RMSE': float(mean[best_index]),
                          'inner1_RMSE_at_common_round': float(validation_curves[0][best_index]),
                          'inner2_RMSE_at_common_round': float(validation_curves[1][best_index])})
            curves.append(pd.DataFrame({'candidate': candidate, 'budget': budget,
                                        'round': np.arange(1, budget + 1), 'inner1_year': inner[0][0],
                                        'inner2_year': inner[1][0], 'inner1_RMSE': validation_curves[0],
                                        'inner2_RMSE': validation_curves[1], 'mean_RMSE': mean}))
        selected = min(stage, key=lambda row: (row['mean_inner_RMSE'], row['candidate']))
        for row in stage:
            row['stage_winner'] = row['candidate'] == selected['candidate']
        summaries.extend(stage)
        print('DUAL_INNER_STAGE', target, setting['spec'], year, budget,
              'candidate', selected['candidate'], 'rounds', selected['rounds'],
              f'RMSE={selected["mean_inner_RMSE"]:.5f}', flush=True)
        if budget == 1000 and selected['rounds'] >= 950:
            continue
        break
    selected = {**selected, 'round_budget_unresolved': selected['rounds'] >= selected['budget'] - 50,
                'extended_all_candidates': selected['budget'] == 2000}
    ridge_rows = []
    for order, alpha in enumerate(ALPHAS, 1):
        values = []
        for _, train, valid, _, _ in inner:
            model = fit_ridge(features.loc[train, columns], data.loc[train, target], alpha)
            prediction = model.predict(features.loc[valid, columns])
            values.append(metrics(data.loc[valid, target].to_numpy(), prediction)['RMSE'])
        ridge_rows.append({'alpha': alpha, 'candidate_order': order, 'mean_inner_RMSE': float(np.mean(values)),
                           'inner1_RMSE': values[0], 'inner2_RMSE': values[1]})
    ridge_selected = min(ridge_rows, key=lambda row: (row['mean_inner_RMSE'], row['candidate_order']))
    for row in ridge_rows:
        row['selected'] = row['alpha'] == ridge_selected['alpha']
    pd.concat(curves, ignore_index=True).to_csv(folder / 'XGB_完整内层学习曲线.csv.gz', index=False,
                                               encoding='utf-8-sig', float_format='%.12g', compression='gzip')
    write_csv(pd.DataFrame(summaries), folder / 'XGB_全部候选摘要.csv')
    write_csv(pd.DataFrame(ridge_rows), folder / 'Ridge_全部内层候选.csv')
    write_csv(pd.DataFrame(splits), folder / '内层训练验证日期.csv')
    return selected, ridge_selected, {'inner_XGB_fits': fit_calls, 'inner_Ridge_fits': 10}


def exact_shap(model, design, groups, batch_rows, threads, conditional_other=None):
    names = list(design.columns)
    positions = {name: [names.index(c) for c in members] for name, members in groups.items()}
    records, interaction_records = [], []
    errors = {'ordinary_sum': 0., 'grouped_sum': 0., 'interaction_row_sum': 0.,
              'interaction_total_sum': 0., 'interaction_symmetry': 0.}
    for start in range(0, len(design), batch_rows):
        stop = min(start + batch_rows, len(design))
        dm = xgb.DMatrix(design.iloc[start:stop], nthread=threads)
        contribution = model.predict(dm, pred_contribs=True, approx_contribs=False, strict_shape=True)[:, 0]
        prediction = model.predict(dm, output_margin=True)
        grouped = pd.DataFrame({name: contribution[:, ix].astype(float).sum(axis=1)
                                for name, ix in positions.items()})
        grouped['SHAP_bias'] = contribution[:, -1]
        grouped['prediction'] = prediction
        errors['ordinary_sum'] = max(errors['ordinary_sum'], float(np.abs(contribution.sum(axis=1, dtype=float) - prediction).max()))
        errors['grouped_sum'] = max(errors['grouped_sum'], float(np.abs(grouped.drop(columns='prediction').sum(axis=1) - prediction).max()))
        records.append(grouped)
        if conditional_other is not None:
            tensor = model.predict(dm, pred_interactions=True, approx_contribs=False, strict_shape=True)[:, 0]
            wanted = {'RH': names.index('Day_RH'), 'other': names.index(conditional_other),
                      'ws10': names.index('ws10'), 'BLH': names.index('Day_BLH')}
            rh, other = wanted['RH'], wanted['other']
            values = {'Phi_RH_other': tensor[:, rh, other], 'Phi_other_RH': tensor[:, other, rh],
                      'pair2Phi_RH_other': tensor[:, rh, other] + tensor[:, other, rh],
                      'SHAP_bias': contribution[:, -1], 'prediction': prediction}
            for label, index in wanted.items():
                values['ordinary_' + label] = contribution[:, index]
                values['main_' + label] = tensor[:, index, index]
            interaction_records.append(pd.DataFrame(values))
            errors['interaction_row_sum'] = max(errors['interaction_row_sum'], float(np.abs(tensor.sum(axis=2, dtype=float) - contribution).max()))
            errors['interaction_total_sum'] = max(errors['interaction_total_sum'], float(np.abs(tensor.sum(axis=(1, 2), dtype=float) - prediction).max()))
            errors['interaction_symmetry'] = max(errors['interaction_symmetry'], float(np.abs(tensor - tensor.swapaxes(1, 2)).max()))
    if max(errors.values()) > .003:
        raise ValueError(f'Exact native SHAP/interactions failed additivity/symmetry QA: {errors}')
    grouped = pd.concat(records, ignore_index=True)
    interaction = pd.concat(interaction_records, ignore_index=True) if interaction_records else None
    if not np.isfinite(grouped.to_numpy()).all() or (interaction is not None and not np.isfinite(interaction.to_numpy()).all()):
        raise ValueError('Nonfinite attribution results.')
    return grouped, interaction, errors


def medians(data, target, train, test):
    history = data.loc[train]
    overall = history[target].median()
    season = history.groupby('get_season')[target].median()
    site_season = history.groupby(['Site', 'get_season'])[target].median()
    test_data = data.loc[test]
    seasonal = test_data.get_season.map(season).fillna(overall)
    index = pd.MultiIndex.from_frame(test_data[['Site', 'get_season']])
    local = pd.Series(site_season.reindex(index).to_numpy(), index=test_data.index)
    fallback = local.isna()
    local = local.fillna(seasonal).fillna(overall)
    catalog = [{'target': target, 'baseline': 'season_median', 'season': key, 'Site': '', 'value': value}
               for key, value in season.items()]
    catalog.extend({'target': target, 'baseline': 'site_season_median', 'Site': key[0], 'season': key[1], 'value': value}
                   for key, value in site_season.items())
    return seasonal.to_numpy(), local.to_numpy(), catalog, int(fallback.sum())


def fold_run(data, features, setting, year, out, signature, threads, batch_rows):
    target, spec = setting['target'], setting['spec']
    folder = out / '逐外年' / str(year) / f'{target}__{spec}'
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder / '完成校验.json'
    if completed.exists():
        checkpoint = json.loads(completed.read_text(encoding='utf-8'))
        if checkpoint['signature'] != signature:
            raise ValueError('Cannot reuse a checkpoint after code, input, configuration, or runtime changes.')
        for name, expected in checkpoint['artifact_sha256'].items():
            if sha(folder / name) != expected:
                raise ValueError('A completed result/model/curve file changed: ' + str(folder / name))
        print('DUAL_REUSE_COMPLETE', year, target, spec, flush=True)
        return checkpoint
    started = perf_counter()
    print('DUAL_OUTER_START', year, target, spec, flush=True)
    selected, ridge_selected, counts = choose_models(data, features, setting, year, folder, threads)
    start, stop = period(year)
    train, test = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
    assert data.loc[train, 'Date'].max() < data.loc[test, 'Date'].min()
    columns = setting['features']
    training = xgb.DMatrix(features.loc[train, columns], label=data.loc[train, target], nthread=threads)
    model = xgb.train(params(selected['depth'], selected['child'], threads), training,
                      num_boost_round=int(selected['rounds']))
    counts['outer_XGB_fits'] = 1
    model.save_model(folder / 'XGB_winner.ubj')
    ridge = fit_ridge(features.loc[train, columns], data.loc[train, target], ridge_selected['alpha'])
    counts['outer_Ridge_fits'] = 1
    joblib.dump({'pipeline': ridge, 'feature_names': columns, 'target': target, 'spec': spec}, folder / 'Ridge_winner.joblib')
    raw_xgb = model.predict(xgb.DMatrix(features.loc[test, columns], nthread=threads))
    raw_ridge = ridge.predict(features.loc[test, columns])
    season, site_season, baseline_catalog, fallback_n = medians(data, target, train, test)
    part = data.loc[test, RECORDS].reset_index(drop=True)
    part['outer_year'] = year
    part['target'] = target
    part['spec'] = spec
    part['target_value'] = data.loc[test, target].to_numpy()
    part['pred_XGB'] = raw_xgb
    part['pred_Ridge'] = raw_ridge
    part['pred_season_median'] = season
    part['pred_site_season_median'] = site_season
    part['round_budget_unresolved'] = selected['round_budget_unresolved']
    if not np.isfinite(part[['pred_XGB', 'pred_Ridge', 'pred_season_median', 'pred_site_season_median']].to_numpy()).all():
        raise ValueError('Nonfinite raw predictions.')
    write_csv(part, folder / 'OOF预测.csv')
    other = ('CO3' if target == 'CPM' else 'CPM') if spec == 'conditional_current' else None
    grouped, interaction, errors = exact_shap(model, features.loc[test, columns], setting['groups'], batch_rows, threads, other)
    np.testing.assert_allclose(grouped.prediction, raw_xgb, rtol=0, atol=1e-6)
    write_csv(pd.concat([part[[*KEYS, 'custom_year', 'get_season', 'Regime_code', 'outer_year', 'target', 'spec', 'target_value']], grouped], axis=1),
              folder / 'OOF_分组SHAP.csv')
    artifacts = ['XGB_完整内层学习曲线.csv.gz', 'XGB_全部候选摘要.csv', 'Ridge_全部内层候选.csv',
                 '内层训练验证日期.csv', 'XGB_winner.ubj', 'Ridge_winner.joblib', 'OOF预测.csv', 'OOF_分组SHAP.csv']
    if interaction is not None:
        interaction['other_pollutant_column'] = other
        write_csv(pd.concat([part[[*KEYS, 'outer_year', 'get_season', 'Regime_code', 'target', 'spec', 'target_value', 'Day_RH', other]], interaction], axis=1),
                  folder / 'OOF_条件模型精确主效应与交互.csv')
        artifacts.append('OOF_条件模型精确主效应与交互.csv')
    write_csv(pd.DataFrame(baseline_catalog), folder / '训练中位数参照.csv')
    artifacts.append('训练中位数参照.csv')
    model_info = {
        'year': year, 'target': target, 'spec': spec, 'features': columns, 'groups': setting['groups'],
        'xgb_selection': selected, 'xgb_parameters': params(selected['depth'], selected['child'], threads),
        'ridge_selection': ridge_selected, 'ridge_imputer_training_statistics': ridge.named_steps['imputer'].statistics_,
        'ridge_scaler_training_mean': ridge.named_steps['scaler'].mean_,
        'ridge_scaler_training_scale': ridge.named_steps['scaler'].scale_,
        'ridge_scaled_coefficients': ridge.named_steps['ridge'].coef_,
        'ridge_intercept': ridge.named_steps['ridge'].intercept_,
        'n_train': int(train.sum()), 'n_test': int(test.sum()),
        'train_first': data.loc[train, 'Date'].min(), 'train_last': data.loc[train, 'Date'].max(),
        'test_first': data.loc[test, 'Date'].min(), 'test_last': data.loc[test, 'Date'].max(),
        'site_season_baseline_fallback_n': fallback_n,
        'metrics': {name: {**metrics(part.target_value.to_numpy(), part['pred_' + name].to_numpy()),
                           'nonpositive_count': int(part['pred_' + name].le(0).sum())}
                    for name in ['XGB', 'Ridge', 'season_median', 'site_season_median']},
        'SHAP_QA_max_error': errors, 'counts': counts,
    }
    json_write(model_info, folder / '模型与训练参数.json')
    artifacts.append('模型与训练参数.json')
    checkpoint = {'signature': signature, 'year': year, 'target': target, 'spec': spec,
                  'counts': counts, 'round_budget_unresolved': selected['round_budget_unresolved'],
                  'elapsed_seconds': perf_counter() - started,
                  'artifact_sha256': {name: sha(folder / name) for name in artifacts}}
    json_write(checkpoint, completed)
    print('DUAL_OUTER_FINISHED', year, target, spec, 'rounds', selected['rounds'],
          'unresolved', selected['round_budget_unresolved'],
          model_info['metrics']['XGB'], f'seconds={perf_counter()-started:.1f}', flush=True)
    return checkpoint


def summaries(table, groups, target, spec):
    rows = []
    for identity, part in contexts(table):
        importance = part[list(groups)].abs().mean()
        order = importance.sort_values(ascending=False, kind='stable').index
        ranks = importance.rank(method='min', ascending=False)
        for feature in order:
            values = part[feature].to_numpy(dtype=float)
            rows.append({**identity, 'target': target, 'spec': spec, 'feature': feature,
                         'n_records': len(part), 'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                         'rank': int(ranks[feature]), 'mean_abs_SHAP': importance[feature],
                         'mean_SHAP': values.mean(), 'median_SHAP': np.median(values),
                         'positive_share': np.mean(values > 1e-9), 'negative_share': np.mean(values < -1e-9)})
    return pd.DataFrame(rows)


def aggregate(data, config, out, reference, checkpoints):
    long_predictions, rank_tables, candidate_tables, ridge_tables, parameter_rows = [], [], [], [], []
    for name, setting in config.items():
        prediction_parts, shap_parts, pair_parts = [], [], []
        for year in YEARS:
            folder = out / '逐外年' / str(year) / name
            prediction_parts.append(pd.read_csv(folder / 'OOF预测.csv', parse_dates=['Date'], float_precision='round_trip'))
            shap_parts.append(pd.read_csv(folder / 'OOF_分组SHAP.csv', parse_dates=['Date'], float_precision='round_trip'))
            if setting['spec'] == 'conditional_current':
                pair_parts.append(pd.read_csv(folder / 'OOF_条件模型精确主效应与交互.csv', parse_dates=['Date'], float_precision='round_trip'))
            candidate_tables.append(pd.read_csv(folder / 'XGB_全部候选摘要.csv').assign(outer_year=year, target=setting['target'], spec=setting['spec']))
            ridge_tables.append(pd.read_csv(folder / 'Ridge_全部内层候选.csv').assign(outer_year=year, target=setting['target'], spec=setting['spec']))
            info = json.loads((folder / '模型与训练参数.json').read_text(encoding='utf-8'))
            parameter_rows.append({'outer_year': year, 'target': setting['target'], 'spec': setting['spec'],
                                   **info['xgb_selection'], 'ridge_alpha': info['ridge_selection']['alpha'],
                                   'n_train': info['n_train'], 'n_test': info['n_test'],
                                   'train_first': info['train_first'], 'train_last': info['train_last'],
                                   'test_first': info['test_first'], 'test_last': info['test_last']})
        prediction = pd.concat(prediction_parts, ignore_index=True)
        shap = pd.concat(shap_parts, ignore_index=True)
        for frame in [prediction, shap]:
            pd.testing.assert_frame_equal(frame[KEYS], reference[KEYS])
            if len(frame) != 24974:
                raise AssertionError('Incomplete model-specific OOF predictions or explanations.')
        write_csv(shap, out / f'OOF_分组SHAP_{name}.csv')
        rank_tables.append(summaries(shap, setting['groups'], setting['target'], setting['spec']))
        long_predictions.append(prediction)
        if pair_parts:
            pairs = pd.concat(pair_parts, ignore_index=True)
            pd.testing.assert_frame_equal(pairs[KEYS], reference[KEYS])
            write_csv(pairs, out / f'OOF_条件模型精确主效应与交互_{setting["target"]}.csv')
    long = pd.concat(long_predictions, ignore_index=True)
    wide = data.loc[data.custom_year.between(2018, 2024), RECORDS].reset_index(drop=True)
    wide['outer_year'] = wide.custom_year
    for name, setting in config.items():
        part = long.loc[long.target.eq(setting['target']) & long.spec.eq(setting['spec'])]
        pd.testing.assert_frame_equal(part[KEYS].reset_index(drop=True), wide[KEYS])
        for model in ['XGB', 'Ridge']:
            wide['pred_' + name + '__' + model] = part['pred_' + model].to_numpy()
        if setting['spec'] == 'weather':
            for model in ['season_median', 'site_season_median']:
                wide['pred_' + setting['target'] + '__' + model] = part['pred_' + model].to_numpy()
    all_source = data[RECORDS].copy()
    all_source['prediction_status'] = np.where(data.custom_year.between(2018, 2024), 'nested_time_OOF', 'warmup_without_OOF')
    all_source = all_source.merge(wide[[*KEYS, *[c for c in wide if c.startswith('pred_')]]], on=KEYS,
                                  how='left', validate='one_to_one', sort=False)
    pd.testing.assert_frame_equal(all_source[KEYS], data[KEYS])
    scores = []
    for target in TARGETS:
        for identity, part in contexts(wide, include_sites=True):
            for column in [c for c in wide if c.startswith('pred_' + target + '__')]:
                values = part[column].to_numpy(dtype=float)
                scores.append({**identity, 'target': target, 'prediction_column': column,
                               'n_records': len(part), 'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                               'nonpositive_count': int(np.sum(values <= 0)), **metrics(part[target].to_numpy(), values)})
    outputs = {'OOF_双目标各规格逐站日预测.csv': wide, 'OOF_六组合逐站日预测_长表.csv': long,
               '全部35646源行与OOF状态.csv': all_source, 'OOF_总体年度季节类别站点指标.csv': pd.DataFrame(scores),
               'OOF_分组SHAP重要性与方向.csv': pd.concat(rank_tables, ignore_index=True),
               '全部XGB内层候选摘要.csv': pd.concat(candidate_tables, ignore_index=True),
               '全部Ridge内层候选摘要.csv': pd.concat(ridge_tables, ignore_index=True),
               '各外折最终参数与时间边界.csv': pd.DataFrame(parameter_rows),
               '实际拟合次数与耗时.csv': pd.DataFrame([{k: v for k, v in item.items() if k != 'artifact_sha256'} | item['counts']
                                                       for item in checkpoints])}
    for filename, frame in outputs.items():
        write_csv(frame, out / filename)
    return outputs


def run(out=OUT, threads=4, workers=2, batch_rows=1024, protocol_only=False):
    started = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data, features, config, audit, reference = prepare()
    protocol = make_protocol(config, features, threads, workers, batch_rows)
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False, default=native).encode()).hexdigest()
    path = out / '运行协议.json'
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing['signature'] != signature:
            raise ValueError('Existing output protocol differs; use a new output directory, never overwrite prior evidence.')
    else:
        json_write({**protocol, 'signature': signature}, path)
    write_csv(audit, out / '过去天气_日期与源行审计.csv')
    write_csv(pd.DataFrame([{'configuration': name, 'position': i + 1, 'feature': column,
                             'all_source_missing_n': int(features[column].isna().sum())}
                            for name, setting in config.items() for i, column in enumerate(setting['features'])]),
              out / '输入特征与缺测清单.csv')
    print('DUAL_PROTOCOL_READY', path, signature, flush=True)
    if protocol_only:
        return
    checkpoints = []
    # Each target/spec/year directory has exactly one owner. Independent fits
    # are parallel; the only global writer is this main thread after joins.
    for year in YEARS:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = {executor.submit(fold_run, data, features, setting, year, out, signature, threads, batch_rows): name
                    for name, setting in config.items()}
            for future in as_completed(jobs):
                checkpoints.append(future.result())
        print('DUAL_YEAR_COMPLETE', year, 'completed_configuration_years', len(checkpoints), flush=True)
    outputs = aggregate(data, config, out, reference, checkpoints)
    count_names = ['inner_XGB_fits', 'outer_XGB_fits', 'inner_Ridge_fits', 'outer_Ridge_fits']
    metadata = {'signature': signature, 'source_sha256': sha(SOURCE), 'script_sha256': sha(__file__),
                'protocol_sha256': sha(path), 'runtime': runtime(), 'source_records': len(data),
                'OOF_records_per_configuration': len(reference), 'configurations': list(config),
                'configuration_years': len(checkpoints),
                'counts': {name: sum(item['counts'][name] for item in checkpoints) for name in count_names},
                'round_budget_unresolved_configuration_years': [f'{item["target"]}__{item["spec"]}__{item["year"]}'
                                                                 for item in checkpoints if item['round_budget_unresolved']],
                'no_full_data_model_trained': True, 'no_outer_selection': True,
                'elapsed_seconds': perf_counter() - started,
                'output_sha256': {name: sha(out / name) for name in outputs}}
    json_write(metadata, out / '双目标验证计算元数据.json')
    notes = '''# 双响应模型的解释范围

CPM和CO3各为独立响应，每个响应的天气26列、过去天气35列和条件27列规格分别在两先前年内层选参。
weather与weather_history不输入任何当日或过去污染物，包含时间和站点控制；过去天气按真实日历先shift再完整窗口聚合。
conditional_current只额外使用同日另一污染物，用于条件预测和RH×另一污染物交互核查，不能称纯气象总效应或因果作用。
Ridge使用相同输入，每次只在该fit训练集拟合中位数插补、标准化和正则系数；两个中位数参照仅来自严格先前训练资料。
外测不早停、不选规格/算法；XGB原生预测不裁零，触轮数上限的结果留flag。所有模型保留同一24974条OOF与原35646行源数据。
SHAP为各外折自身模型的精确普通贡献，先逐行有符号合组再取绝对汇总。各折基准不同，不合并寻找统一过零阈值。
条件模型的pair2Phi是RH与另一污染物两个对称非对角项之和；对角主效应、普通SHAP和配对项分别保留。
本实验没有训练最终全量模型、没有新的阈值Bootstrap；不使用原516轮模型的阈值区间解释新模型。
这是查看既有结果后制定的后续回溯实验，严格内外时间边界不等于新增年份盲测；原始浓度单位和日内时段仍待核实。
'''
    (out / '双目标建模与解释边界.md').write_text(notes, encoding='utf-8')
    print('DUAL_VALIDATION_COMPLETE', metadata['counts'], f'seconds={perf_counter()-started:.1f}', flush=True)
    score = outputs['OOF_总体年度季节类别站点指标.csv']
    print(score.loc[score.scope.eq('pooled') & score.group_type.eq('overall')].to_string(index=False), flush=True)
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--batch-rows', type=int, default=1024)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    if min(args.threads, args.workers, args.batch_rows) < 1:
        parser.error('Runtime counts must be positive.')
    run(args.out, args.threads, args.workers, args.batch_rows, args.protocol_only)
