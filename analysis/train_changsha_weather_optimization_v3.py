"""Prespecified weather-only follow-up: drift, season gating and finite tail check.

All selectors use the two years strictly preceding each outer research year.
The outer years have already been examined in earlier work: this is a
retrospective model-development comparison, not a new untouched blind test.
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

for _option in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_option, '1')

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS, write_csv
import train_changsha_dual_targets_v2 as v2
from validate_changsha_models_extended import contexts, metrics, period
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

OUT = ROOT / 'outputs/changsha_optimization_20261112/模型训练'
VERSION = 'weather-only-drift-season-gate-v3-20261112'
SEED = 20261111
YEARS = list(range(2018, 2025))
TARGETS = ['CPM', 'CO3']
ALPHAS = [1., 10., 100.]
POLICIES = ['expanding', 'recent3', 'half_life2']
GRID = list(itertools.product([2, 4, 6], [12, 30]))
SELECTORS = ['pooled', *SEASONS]
SPEC = 'weather_history_physics_calendar49'
CNY_TABLE = ROOT / 'outputs/changsha_optimization_20261112/春节日期_2015至2025_官方核对.csv'
CNY_COLUMNS = ['cny_relative_day', 'cny_eve', 'cny_day0', 'cny_week0_6', 'weekday_sin', 'weekday_cos']
KEYS = ['source_excel_row', 'Site', 'Date']
RECORDS = [*KEYS, 'custom_year', 'get_season', 'Kmeans_cluster', 'Regime_code',
           'CPM', 'CO3', 'Day_RH', 'Wind_speed', 'Day_BLH']
STRATEGIES = ['global', 'season_gate', 'direct', 'hybrid', 'xgb_expanding',
              'trend_ridge', 'tail_selected', 'tail_factor2',
              'season_median', 'site_season_median']
EXTRA_COLUMNS = ['VC_proxy', 'VPD_proxy', 'hist_VC_proxy_mean_prev3',
                 'hist_ws10_mean_prev3', 'hist_Day_TP_sum_prev7',
                 'hist_Day_SSR_mean_prev7', 'doy2_sin', 'doy2_cos']
EXTRA_GROUPS = {
    '通风耦合代理': ['VC_proxy', 'hist_VC_proxy_mean_prev3'],
    '温湿耦合代理': ['VPD_proxy'],
    '前期近地面风速': ['hist_ws10_mean_prev3'],
    '前期七日降水': ['hist_Day_TP_sum_prev7'],
    '前期七日太阳辐射': ['hist_Day_SSR_mean_prev7'],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v2.json_write(value, path)


def candidate_catalog():
    result = []
    for policy, (depth, child) in itertools.product(POLICIES, GRID):
        result.append({'family': 'direct', 'policy': policy, 'alpha': None,
                       'depth': depth, 'child': child})
    for alpha in ALPHAS:
        result.append({'family': 'ridge', 'policy': 'expanding', 'alpha': alpha,
                       'depth': None, 'child': None})
    for alpha, (depth, child) in itertools.product(ALPHAS, GRID):
        result.append({'family': 'hybrid', 'policy': 'expanding', 'alpha': alpha,
                       'depth': depth, 'child': child})
    for i, row in enumerate(result, 1):
        row.update(candidate_id=f'C{i:02d}', candidate_order=i)
    assert len(result) == 39
    return result


def prepare():
    """Return (data, X49, two-setting config, calendar/source audit, OOF keys).

    X contains only contemporary/past weather and deterministic time/site
    controls. Calendar lags are constructed before selecting any train/test
    window. Missing calendar observations remain NaN; no full-data imputation.
    """
    data, previous, old_config, audit, reference = v2.prepare()
    setting = old_config['CPM__weather_history']
    features = previous[setting['features']].copy()
    features['VC_proxy'] = features.ws10.astype(float) * features.Day_BLH.astype(float)
    # Derived VPD is a proxy evaluated from daily aggregates. Only this formula
    # caps RH; the observed RH column is retained unchanged, including >100.
    rh_fraction = np.clip(features.Day_RH.to_numpy(dtype=float), 0., 100.) / 100.
    temperature = features.Day_T2m.to_numpy(dtype=float)
    features['VPD_proxy'] = .6108 * np.exp(17.27 * temperature / (temperature + 237.3)) * (1 - rh_fraction)
    calendar = pd.date_range(data.Date.min(), data.Date.max())
    for _, part in data.groupby('Site', sort=True):
        expanded = features.loc[part.index].set_axis(pd.DatetimeIndex(part.Date)).reindex(calendar)
        past = expanded[['VC_proxy', 'ws10', 'Day_TP', 'Day_SSR']].shift(1)
        definitions = {
            'hist_VC_proxy_mean_prev3': past.VC_proxy.rolling(3, min_periods=3).mean(),
            'hist_ws10_mean_prev3': past.ws10.rolling(3, min_periods=3).mean(),
            'hist_Day_TP_sum_prev7': past.Day_TP.rolling(7, min_periods=7).sum(),
            'hist_Day_SSR_mean_prev7': past.Day_SSR.rolling(7, min_periods=7).mean(),
        }
        for column, series in definitions.items():
            features.loc[part.index, column] = series.reindex(part.Date).to_numpy()
    features['doy2_sin'] = 2 * features.doy_sin.astype(float) * features.doy_cos.astype(float)
    features['doy2_cos'] = features.doy_cos.astype(float) ** 2 - features.doy_sin.astype(float) ** 2
    dates = pd.read_csv(CNY_TABLE, parse_dates=['CNY_date'])
    if dates.calendar_year.duplicated().any() or set(dates.calendar_year) != set(range(2015, 2026)):
        raise ValueError('Require the verified fixed official CNY dates for2015..2025.')
    cny = data.Date.dt.year.map(dates.set_index('calendar_year').CNY_date)
    if cny.isna().any():
        raise ValueError('A source calendar year has no verified CNY date.')
    offset = (data.Date - cny).dt.days
    features['cny_relative_day'] = offset.where(offset.between(-21, 21), 32)
    features['cny_eve'] = offset.eq(-1).astype(float)
    features['cny_day0'] = offset.eq(0).astype(float)
    features['cny_week0_6'] = offset.between(0, 6).astype(float)
    week_phase = 2 * np.pi * data.Date.dt.dayofweek / 7
    features['weekday_sin'], features['weekday_cos'] = np.sin(week_phase), np.cos(week_phase)
    features = features[[*setting['features'], *EXTRA_COLUMNS, *CNY_COLUMNS]].astype(np.float32)
    groups = {name: list(members) for name, members in setting['groups'].items()}
    groups['年内季节周期'].extend(['doy2_sin', 'doy2_cos'])
    groups.update(EXTRA_GROUPS)
    groups['春节相位'] = CNY_COLUMNS[:4]
    groups['周内周期'] = CNY_COLUMNS[4:]
    trend_columns = ['elapsed_years', 'doy_sin', 'doy_cos', 'doy2_sin', 'doy2_cos',
                     *[c for c in features if c.startswith('site_')],
                     'cny_eve', 'cny_day0', 'cny_week0_6', 'weekday_sin', 'weekday_cos']
    original_trend = set(trend_columns) - set(CNY_COLUMNS)
    # The six new exogenous calendar controls deliberately remain in the tree
    # as well, allowing weather-calendar interactions after its linear baseline.
    residual_columns = [c for c in features if c not in original_trend]
    flattened = [c for members in groups.values() for c in members]
    assert len(features.columns) == 49 and len(groups) == 26
    assert len(trend_columns) == 20 and len(residual_columns) == 34
    assert set(trend_columns).intersection(residual_columns) == set(CNY_COLUMNS[1:])
    assert sorted(flattened) == sorted(features.columns) and len(set(flattened)) == 49
    assert np.isfinite(features[trend_columns].to_numpy()).all()
    assert not any(c in features for c in ['CPM', 'CO3', 'CCO', 'CNO2', 'CSO2'])
    assert not any('CPM' in c or 'CO3' in c for c in features)
    config = {f'{target}__{SPEC}': {'target': target, 'spec': SPEC,
              'features': list(features), 'groups': groups,
              'trend_features': trend_columns, 'residual_features': residual_columns}
              for target in TARGETS}
    return data, features, config, audit, reference


def tree_params(depth, child, threads):
    return {**v2.params(depth, child, threads), 'seed': SEED, 'disable_default_eval_metric': 1}


def select_training(data, cutoff, policy):
    mask = data.Date.lt(cutoff)
    if policy == 'recent3':
        mask &= data.Date.ge(cutoff - pd.DateOffset(years=3))
    if not mask.any():
        raise ValueError('Empty training history.')
    if policy == 'half_life2':
        age = (cutoff - data.loc[mask, 'Date']).dt.days.to_numpy(dtype=float)
        weights = np.exp2(-age / (2 * 365.25))
        weights /= weights.mean()
    else:
        weights = np.ones(int(mask.sum()), dtype=float)
    assert np.isfinite(weights).all() and np.isclose(weights.mean(), 1.)
    return mask, weights


def fit_trend(features, truth, train, columns, alpha):
    scaler = StandardScaler()
    values = scaler.fit_transform(features.loc[train, columns].astype(np.float64))
    ridge = Ridge(alpha=float(alpha), fit_intercept=True, solver='svd')
    ridge.fit(values, truth.loc[train].to_numpy(dtype=float))
    return {'scaler': scaler, 'ridge': ridge, 'feature_names': list(columns),
            'training_scaled_mean': values.mean(axis=0)}


def trend_predict(model, design):
    return model['ridge'].predict(model['scaler'].transform(design[model['feature_names']].astype(np.float64)))


def selectors_rmse(truth, prediction, seasons):
    error2 = np.square(np.asarray(prediction, dtype=float) - np.asarray(truth, dtype=float))
    values = [float(np.sqrt(error2.mean()))]
    for season in SEASONS:
        selected = np.asarray(seasons) == season
        if not selected.any():
            raise ValueError('Every inner validation year must contain all four seasons.')
        values.append(float(np.sqrt(error2[selected].mean())))
    return np.asarray(values, dtype=float)


def make_protocol(data, features, config, threads, workers):
    helpers = ['model_changsha_pm25_ozone.py', 'train_changsha_dual_targets_v2.py',
               'test_changsha_history_features.py', 'validate_changsha_models_extended.py']
    return {
        'version': VERSION, 'script_sha256_at_start': sha(__file__),
        'helper_script_sha256': {name: sha(ROOT / 'analysis' / name) for name in helpers},
        'runtime': v2.runtime(), 'source': str(SOURCE), 'source_sha256': sha(SOURCE),
        'feature_matrix_sha256': hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest(),
        'CNY_table': str(CNY_TABLE), 'CNY_table_sha256': sha(CNY_TABLE),
        'CNY_dates': pd.read_csv(CNY_TABLE).to_dict(orient='records'),
        'source_records': len(data), 'OOF_records_per_target': 24974,
        'reference_OOF_sha256': sha(v2.REFERENCE), 'configurations': config,
        'candidate_catalog': candidate_catalog(), 'candidates_per_target_outer': 39,
        'outer_research_years': YEARS, 'year_definition': 'March1 inclusive to next March1 exclusive',
        'inner_years': 'outer_year-2 and outer_year-1; respective training strictly before validation start',
        'selectors': SELECTORS,
        'selection': 'Each selector minimizes its unweighted raw-target RMSE averaged equally over two inner years at the same boosting round; stable candidate order and earliest round break ties.',
        'season_gate': 'Four independently inner-selected candidate/round routes; each fitted on the full-year historical training window. Outer routing uses only the known calendar season. No seasonal subset is used for fitting.',
        'policies': {'expanding': 'all prior records; unit weights', 'recent3': 'last3 calendar years before that fit cutoff; unit weights',
                     'half_life2': 'all prior records, exp2(-age_days/(2*365.25)), normalized mean1'},
        'hybrid': 'Expanding training-only standardized Ridge on20 time/site/calendar fields plus XGB on original-target residuals using34 fields:28 weather/history/derived plus the6 new calendar controls. Five controls appear in both additive components deliberately. Alpha and tree selected jointly.',
        'ridge_alphas': ALPHAS, 'ridge_intercept_unpenalized': True,
        'tree_parameters': tree_params(2, 12, threads), 'seed': SEED,
        'initial_rounds': 1000, 'extended_rounds': 2000,
        'extension_rule': 'If any global or four-season stage winner is a tree with selected common round>=950, rerun every36 tree candidate x both inner years to2000 once. Ridge candidates retained. No second extension.',
        'unresolved_round_flag': 'Any selected tree route in the last50 rounds of final budget is retained and flagged.',
        'tail_strategy': {'basis': 'global raw-RMSE inner winner', 'fixed_candidate_and_rounds': True,
                          'training_threshold': 'unweighted original-target P90 of that fit training window',
                          'weight_factor': 2, 'normalize_mean_weight': 1,
                          'hybrid_Ridge_unchanged': True,
                          'inner_adoption_rule': 'mean pooled RMSE<=1.02x baseline and mean P90-validation-subset RMSE strictly lower; both subsets use their respective training-P90 threshold',
                          'tolerance_is_prespecified_working_choice_not_standard': True,
                          'if_global_is_ridge': 'tail branch equals global; no tree is invented',
                          'outer_scores_never_select_weight_or_branch': True},
        'extra_feature_definitions': {'VC_proxy': 'ws10(daily U/V resultant modulus) x daily BLH; daily-aggregate ventilation proxy, not mean instantaneous ventilation coefficient',
             'VPD_proxy': '.6108 exp(17.27*T/(T+237.3))*(1-clip(RH,0,100)/100); T convention Celsius based on source values; daily-aggregate proxy, not a measured daily mean VPD',
             'hist_VC_proxy_mean_prev3': 'within-Site true calendar shift1 then complete3-day mean of VC_proxy',
             'hist_ws10_mean_prev3': 'within-Site true calendar shift1 then complete3-day mean of daily resultant speed',
             'hist_Day_TP_sum_prev7': 'shift1 then complete7-day sum of original daily TP values, units/intraday aggregation pending',
             'hist_Day_SSR_mean_prev7': 'shift1 then complete7-day mean of original daily SSR values, units/intraday aggregation pending',
             'doy2_sin/cos': 'second annual harmonic computed algebraically from original first harmonic'},
        'calendar_controls': {'cny_relative_day': 'Date minus that calendar-year official CNY; offsets[-21,21] retained, all other days32',
             'cny_eve': 'official CNY offset=-1', 'cny_day0': 'offset=0', 'cny_week0_6': 'offset in[0,6]',
             'weekday_sin/cos': 'sin/cos(2pi*Monday-zero weekday/7), not official workday or holiday status',
             'grouping': '春节相位4 and 周内周期2 are controls, never reported as weather contribution',
             'Ridge': 'eve/day0/week0_6 and weekday2 included; discontinuous relative_day excluded',
             'residual_tree': 'all6 controls retained to model interactions',
             'post_hoc_origin': 'Prespecified for this follow-up after earlier CNY-adjacent error review; dates are official, not fitted to pollutant peaks'},
        'VPD_RH_derived_only_clipped_records': int((~data.Day_RH.between(0, 100)).sum()),
        'original_RH_unchanged': True, 'calendar_missing_retained_NaN': True,
        'forbidden_inputs': 'All current/past pollutants, gases, Kmeans labels, high-value labels and future weather are excluded.',
        'SHAP': 'Exact native tree contributions and exact linear additive components saved separately and summed; signed group sum precedes abs. Seasonal-gate explanations are conditional on its calendar route, not unconditional SHAP of the switching function.',
        'all_raw_predictions_retained_without_clipping': True,
        'initial_inner_XGB_fits': 1008, 'inner_Ridge_fits_with_per_fold_cache': 84,
        'maximum_extra_inner_XGB_fits_if_every_fold_extends': 1008,
        'maximum_tail_inner_XGB_fits': 28,
        'outer_fits': 'Unique candidate+round routes only; global/4season/direct/hybrid/expanding/trend routes deduplicated. Additional factor2 tree only if global is a tree, kept even when rejected by inner rule.',
        'nthread_per_fit': threads, 'maximum_outer_workers': workers,
        'post_hoc_followup_not_new_blind_test': True,
        'no_outer_outcome_selection': True, 'no_final_full_data_model': True,
        'VPD_primary_formula_source': 'https://www.fao.org/4/X0490E/x0490e07.htm',
    }


def inner_contexts(data, features, setting, outer_year, threads):
    result = []
    for year in [outer_year - 2, outer_year - 1]:
        start, stop = period(year)
        valid = data.Date.ge(start) & data.Date.lt(stop)
        if stop > period(outer_year)[0]:
            raise AssertionError('Inner validation overlaps its outer test.')
        context = {'year': year, 'valid': valid, 'start': start, 'stop': stop,
                   'truth': data.loc[valid, setting['target']].to_numpy(dtype=float),
                   'seasons': data.loc[valid, 'get_season'].to_numpy(),
                   'matrices': {}, 'ridge': {}}
        for policy in POLICIES:
            train, weights = select_training(data, start, policy)
            assert data.loc[train, 'Date'].max() < data.loc[valid, 'Date'].min()
            training = xgb.DMatrix(features.loc[train, setting['features']],
                                   label=data.loc[train, setting['target']], weight=weights, nthread=threads)
            validation = xgb.DMatrix(features.loc[valid, setting['features']],
                                     label=context['truth'], nthread=threads)
            context['matrices'][('direct', policy)] = (train, weights, training, validation, np.zeros(int(valid.sum())))
        result.append(context)
    return result


def get_ridge(context, data, features, setting, alpha, counts):
    if alpha not in context['ridge']:
        train, _ = select_training(data, context['start'], 'expanding')
        model = fit_trend(features, data[setting['target']], train, setting['trend_features'], alpha)
        counts['inner_Ridge_fits'] += 1
        context['ridge'][alpha] = {'model': model, 'train': train,
             'training_prediction': trend_predict(model, features.loc[train]),
             'validation_prediction': trend_predict(model, features.loc[context['valid']])}
    return context['ridge'][alpha]


def candidate_inputs(candidate, context, data, features, setting, threads, counts):
    if candidate['family'] == 'direct':
        return context['matrices'][('direct', candidate['policy'])]
    ridge = get_ridge(context, data, features, setting, candidate['alpha'], counts)
    if candidate['family'] == 'ridge':
        return ridge['train'], np.ones(int(ridge['train'].sum())), None, None, ridge['validation_prediction']
    key = ('hybrid', candidate['alpha'])
    if key not in context['matrices']:
        train, valid = ridge['train'], context['valid']
        training = xgb.DMatrix(features.loc[train, setting['residual_features']],
                   label=data.loc[train, setting['target']].to_numpy(dtype=float) - ridge['training_prediction'], nthread=threads)
        validation = xgb.DMatrix(features.loc[valid, setting['residual_features']],
                   label=context['truth'] - ridge['validation_prediction'], nthread=threads)
        context['matrices'][key] = (train, np.ones(int(train.sum())), training, validation, ridge['validation_prediction'])
    return context['matrices'][key]


def inner_curve(candidate, context, data, features, setting, budget, threads, counts):
    train, weights, training, validation, offset = candidate_inputs(candidate, context, data, features, setting, threads, counts)
    if candidate['family'] == 'ridge':
        curve = selectors_rmse(context['truth'], offset, context['seasons'])[:, None]
        model = None
    else:
        def raw_metrics(prediction, unused):
            values = selectors_rmse(context['truth'], prediction.astype(float) + offset, context['seasons'])
            return [(f'raw_{i}', float(value)) for i, value in enumerate(values)]
        history = {}
        model = xgb.train(tree_params(candidate['depth'], candidate['child'], threads), training,
                          num_boost_round=budget, evals=[(validation, 'inner')],
                          custom_metric=raw_metrics, evals_result=history, verbose_eval=False)
        counts['inner_XGB_fits'] += 1
        curve = np.asarray([history['inner'][f'raw_{i}'] for i in range(len(SELECTORS))], dtype=float)
        if curve.shape != (5, budget):
            raise AssertionError('Incomplete pooled/season learning curves.')
        index = int(curve[0].argmin())
        prediction = model.predict(validation, iteration_range=(0, index + 1)).astype(float) + offset
        np.testing.assert_allclose(selectors_rmse(context['truth'], prediction, context['seasons']),
                                   curve[:, index], rtol=0, atol=1e-5)
    if not np.isfinite(curve).all():
        raise ValueError('Nonfinite validation curve.')
    audit = {'inner_year': context['year'], 'phase_budget': budget, **candidate,
             'fitted_rounds': 0 if model is None else budget,
             'n_training': int(train.sum()), 'n_validation': int(context['valid'].sum()),
             'training_first': data.loc[train, 'Date'].min(), 'training_last': data.loc[train, 'Date'].max(),
             'validation_first': data.loc[context['valid'], 'Date'].min(), 'validation_last': data.loc[context['valid'], 'Date'].max(),
             'weight_mean': weights.mean(), 'weight_min': weights.min(), 'weight_max': weights.max(),
             'weight_effective_n': weights.sum() ** 2 / np.square(weights).sum()}
    return curve, model, audit


def choose_row(rows, selector='pooled', family=None, policy=None):
    subset = [r for r in rows if r['selector'] == selector and
              (family is None or r['family'] == family) and (policy is None or r['policy'] == policy)]
    return dict(min(subset, key=lambda r: (r['mean_inner_RMSE'], r['candidate_order'])))


def tune(data, features, setting, year, folder, threads):
    counts = {'inner_XGB_fits': 0, 'inner_Ridge_fits': 0, 'tail_inner_XGB_fits': 0,
              'outer_XGB_fits': 0, 'outer_Ridge_fits': 0, 'tail_outer_XGB_fits': 0}
    inner = inner_contexts(data, features, setting, year, threads)
    all_rows, all_curves, audit = [], [], []
    final_models = None
    for budget in [1000, 2000]:
        stage = []
        best_pooled = (np.inf, 1000)
        for candidate in candidate_catalog():
            fitted = [inner_curve(candidate, c, data, features, setting, budget, threads, counts) for c in inner]
            curves = np.stack([f[0] for f in fitted], axis=0)
            mean = curves.mean(axis=0)
            frame = {'candidate_id': candidate['candidate_id'], 'budget': budget,
                     'round': np.arange(1, mean.shape[1] + 1) if candidate['family'] != 'ridge' else [0]}
            for i, selector in enumerate(SELECTORS):
                index = int(mean[i].argmin())
                row = {**candidate, 'selector': selector, 'budget': budget,
                       'rounds': index + 1 if candidate['family'] != 'ridge' else 0,
                       'mean_inner_RMSE': float(mean[i, index]),
                       'inner1_RMSE': float(curves[0, i, index]), 'inner2_RMSE': float(curves[1, i, index]),
                       'mean_pooled_RMSE_at_selected_round': float(mean[0, index]),
                       'round_budget_unresolved': candidate['family'] != 'ridge' and index + 1 > budget - 50}
                stage.append(row)
                for j in range(2):
                    frame[f'inner{j+1}_{selector}_RMSE'] = curves[j, i]
                frame[f'mean_{selector}_RMSE'] = mean[i]
            all_curves.append(pd.DataFrame(frame))
            audit.extend(f[2] for f in fitted)
            pooled = stage[-5]
            key = (pooled['mean_inner_RMSE'], candidate['candidate_order'])
            if key < best_pooled:
                best_pooled = key
                final_models = [f[1] for f in fitted]
            if candidate['candidate_order'] % 6 == 0 or candidate['candidate_order'] == 39:
                print('WEATHER_V3_INNER', year, setting['target'], budget, candidate['candidate_id'],
                      f'best pooled={best_pooled[0]:.5f}', flush=True)
        winners = {selector: choose_row(stage, selector) for selector in SELECTORS}
        for row in stage:
            row['stage_selector_winner'] = row['candidate_id'] == winners[row['selector']]['candidate_id']
        all_rows.extend(stage)
        trigger = any(r['family'] != 'ridge' and r['rounds'] >= 950 for r in winners.values())
        print('WEATHER_V3_STAGE', year, setting['target'], budget,
              {s: (r['candidate_id'], r['rounds']) for s, r in winners.items()}, 'extend', budget == 1000 and trigger, flush=True)
        if not (budget == 1000 and trigger):
            break
    write_csv(pd.DataFrame(all_rows), folder / '全部候选五选择器摘要.csv')
    write_csv(pd.DataFrame(audit), folder / '内层拟合与日期审计.csv')
    pd.concat(all_curves, ignore_index=True).to_csv(folder / '全部候选完整学习曲线.csv.gz', index=False,
         encoding='utf-8-sig', float_format='%.12g', compression='gzip')
    selected = {'global': winners['pooled'],
                'season_gate': {season: winners[season] for season in SEASONS},
                'direct': choose_row(stage, family='direct'),
                'hybrid': choose_row(stage, family='hybrid'),
                'xgb_expanding': choose_row(stage, family='direct', policy='expanding'),
                'trend_ridge': choose_row(stage, family='ridge')}
    return selected, inner, final_models, counts


def tail_check(selected, inner, retained_models, data, features, setting, threads, counts):
    candidate = selected['global']
    rows = []
    for context, baseline_model in zip(inner, retained_models):
        train, original_weights, _, validation, offset = candidate_inputs(candidate, context, data, features, setting, threads, counts)
        target = data.loc[train, setting['target']].to_numpy(dtype=float)
        threshold = float(np.quantile(target, .9))
        high = context['truth'] >= threshold
        if not high.any():
            raise ValueError('No validation records above training P90 for the tail rule.')
        if candidate['family'] == 'ridge':
            baseline = weighted = offset
        else:
            baseline = baseline_model.predict(validation, iteration_range=(0, int(candidate['rounds']))).astype(float) + offset
            weights = original_weights * np.where(target >= threshold, 2., 1.)
            weights /= weights.mean()
            columns = setting['features'] if candidate['family'] == 'direct' else setting['residual_features']
            labels = target
            if candidate['family'] == 'hybrid':
                labels = target - get_ridge(context, data, features, setting, candidate['alpha'], counts)['training_prediction']
            training = xgb.DMatrix(features.loc[train, columns], label=labels, weight=weights, nthread=threads)
            model = xgb.train(tree_params(candidate['depth'], candidate['child'], threads), training,
                              num_boost_round=int(candidate['rounds']))
            counts['tail_inner_XGB_fits'] += 1
            weighted = model.predict(validation).astype(float) + offset
        rows.append({'inner_year': context['year'], 'candidate_id': candidate['candidate_id'],
                     'family': candidate['family'], 'rounds': candidate['rounds'], 'threshold_P90': threshold,
                     'n_training': int(train.sum()), 'n_validation': len(context['truth']), 'n_P90_validation': int(high.sum()),
                     'baseline_RMSE': metrics(context['truth'], baseline)['RMSE'],
                     'factor2_RMSE': metrics(context['truth'], weighted)['RMSE'],
                     'baseline_P90_RMSE': metrics(context['truth'][high], baseline[high])['RMSE'],
                     'factor2_P90_RMSE': metrics(context['truth'][high], weighted[high])['RMSE']})
    summary = {name: float(np.mean([r[name] for r in rows])) for name in
               ['baseline_RMSE', 'factor2_RMSE', 'baseline_P90_RMSE', 'factor2_P90_RMSE']}
    summary['adopt_factor2'] = bool(candidate['family'] != 'ridge' and
            summary['factor2_RMSE'] <= 1.02 * summary['baseline_RMSE'] and
            summary['factor2_P90_RMSE'] < summary['baseline_P90_RMSE'])
    return summary, rows


def outer_pipeline(candidate, factor, data, features, setting, year, folder, threads, ridge_cache, counts):
    start, stop = period(year)
    train, weights = select_training(data, start, candidate['policy'])
    test = data.Date.ge(start) & data.Date.lt(stop)
    truth = data.loc[train, setting['target']].to_numpy(dtype=float)
    test_features = features.loc[test]
    pipeline_id = f'{candidate["candidate_id"]}_r{candidate["rounds"]}_w{factor}'
    ridge_model, ridge_path, tree_model, tree_path = None, None, None, None
    linear_prediction = np.zeros(int(test.sum()), dtype=float)
    tree_prediction = np.zeros(int(test.sum()), dtype=float)
    threshold = None
    if candidate['family'] in ['ridge', 'hybrid']:
        alpha = float(candidate['alpha'])
        if alpha not in ridge_cache:
            ridge_train, _ = select_training(data, start, 'expanding')
            fitted = fit_trend(features, data[setting['target']], ridge_train, setting['trend_features'], alpha)
            path = folder / 'models' / f'Ridge_trend_alpha{alpha:g}.joblib'
            joblib.dump(fitted, path)
            ridge_cache[alpha] = (fitted, path)
            counts['outer_Ridge_fits'] += 1
        ridge_model, ridge_path = ridge_cache[alpha]
        linear_prediction = trend_predict(ridge_model, test_features)
    tree_columns = []
    if candidate['family'] != 'ridge':
        tree_columns = setting['features'] if candidate['family'] == 'direct' else setting['residual_features']
        labels = truth if ridge_model is None else truth - trend_predict(ridge_model, features.loc[train])
        if factor == 2:
            threshold = float(np.quantile(truth, .9))
            weights = weights * np.where(truth >= threshold, 2., 1.)
            weights /= weights.mean()
        training = xgb.DMatrix(features.loc[train, tree_columns], label=labels, weight=weights, nthread=threads)
        tree_model = xgb.train(tree_params(candidate['depth'], candidate['child'], threads), training,
                               num_boost_round=int(candidate['rounds']))
        counts['tail_outer_XGB_fits' if factor == 2 else 'outer_XGB_fits'] += 1
        tree_path = folder / 'models' / f'{pipeline_id}.ubj'
        tree_model.save_model(tree_path)
        tree_prediction = tree_model.predict(xgb.DMatrix(test_features[tree_columns], nthread=threads)).astype(float)
    prediction = linear_prediction + tree_prediction
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite raw outer prediction.')
    descriptor = {**candidate, 'pipeline_id': pipeline_id, 'target': setting['target'], 'spec': SPEC,
        'factor': factor, 'tree_features': tree_columns,
        'trend_features': setting['trend_features'] if ridge_model is not None else [],
        'features': setting['features'], 'groups': setting['groups'],
        'model_path': str(tree_path) if tree_path is not None else None,
        'ridge_model_path': str(ridge_path) if ridge_path is not None else None,
        'tree_parameters': tree_params(candidate['depth'], candidate['child'], threads) if tree_model is not None else None,
        'n_training': int(train.sum()), 'n_test': int(test.sum()),
        'training_first': data.loc[train, 'Date'].min(), 'training_last': data.loc[train, 'Date'].max(),
        'test_first': data.loc[test, 'Date'].min(), 'test_last': data.loc[test, 'Date'].max(),
        'weight_mean': weights.mean(), 'weight_min': weights.min(), 'weight_max': weights.max(),
        'weight_effective_n': weights.sum() ** 2 / np.square(weights).sum(),
        'factor2_training_target_P90': threshold, 'nonpositive_count': int((prediction <= 0).sum()),
        'raw_prediction_clipped': False}
    return {'descriptor': descriptor, 'tree': tree_model, 'ridge': ridge_model,
            'prediction': prediction, 'linear_prediction': linear_prediction, 'tree_prediction': tree_prediction}


def additive_explanation(pipeline, design, groups, batch_rows, threads):
    """Native tree SHAP plus exact, centered linear additive components.

    This is an additive explanation of a hybrid, rather than a claim that a
    conditional linear SHAP game equals the native tree-path-dependent game.
    """
    n = len(design)
    linear = pd.DataFrame(0., index=np.arange(n), columns=list(groups))
    tree = linear.copy()
    linear_bias = np.zeros(n)
    tree_bias = np.zeros(n)
    linear_error = 0.
    tree_errors = {'ordinary_sum': 0., 'grouped_sum': 0.}
    if pipeline['ridge'] is not None:
        model = pipeline['ridge']
        values = model['scaler'].transform(design[model['feature_names']].astype(np.float64))
        center = np.asarray(model['training_scaled_mean'])
        values = (values - center) * model['ridge'].coef_
        positions = {c: i for i, c in enumerate(model['feature_names'])}
        for group, members in groups.items():
            keep = [positions[c] for c in members if c in positions]
            if keep:
                linear[group] = values[:, keep].sum(axis=1)
        linear_bias[:] = model['ridge'].intercept_ + np.dot(center, model['ridge'].coef_)
        linear_error = float(np.abs(linear.sum(axis=1).to_numpy() + linear_bias - pipeline['linear_prediction']).max())
        if linear_error > 1e-8:
            raise ValueError('Linear additive reconstruction failed.')
    if pipeline['tree'] is not None:
        columns = pipeline['descriptor']['tree_features']
        tree_groups = {name: [c for c in members if c in columns] for name, members in groups.items()}
        tree_groups = {name: members for name, members in tree_groups.items() if members}
        ordinary, _, native_errors = v2.exact_shap(pipeline['tree'], design[columns], tree_groups, batch_rows, threads)
        for group in tree_groups:
            tree[group] = ordinary[group].to_numpy()
        tree_bias = ordinary.SHAP_bias.to_numpy(dtype=float)
        tree_errors = native_errors
        np.testing.assert_allclose(ordinary.prediction, pipeline['tree_prediction'], rtol=0, atol=1e-6)
    combined = linear + tree
    result = pd.DataFrame({f'linear::{group}': linear[group] for group in groups})
    for group in groups:
        result[f'tree::{group}'] = tree[group]
        result[f'group::{group}'] = combined[group]
    result['linear_bias'] = linear_bias
    result['tree_bias'] = tree_bias
    result['linear_prediction'] = pipeline['linear_prediction']
    result['tree_prediction'] = pipeline['tree_prediction']
    result['prediction'] = pipeline['prediction']
    error = float(np.abs(combined.sum(axis=1).to_numpy() + linear_bias + tree_bias - pipeline['prediction']).max())
    if error > .003:
        raise ValueError('Hybrid summed explanation failed reconstruction.')
    return result, {'linear_sum': linear_error, 'combined_sum': error, **{'tree_' + k: v for k, v in tree_errors.items()}}


def fold_run(data, features, setting, year, out, signature, threads, batch_rows):
    target = setting['target']
    folder = out / '逐外年' / str(year) / target
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'models').mkdir(exist_ok=True)
    checkpoint_path = folder / '完成校验.json'
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        if checkpoint['signature'] != signature:
            raise ValueError('Cannot resume after code, dependency, feature or protocol changes.')
        for name, digest in checkpoint['artifact_sha256'].items():
            if sha(folder / name) != digest:
                raise ValueError('Completed artifact was changed: ' + str(folder / name))
        print('WEATHER_V3_REUSE', year, target, flush=True)
        return checkpoint
    started = perf_counter()
    print('WEATHER_V3_OUTER_START', year, target, flush=True)
    selected, inner, retained_models, counts = tune(data, features, setting, year, folder, threads)
    tail, tail_rows = tail_check(selected, inner, retained_models, data, features, setting, threads, counts)
    write_csv(pd.DataFrame(tail_rows), folder / '尾部策略内层选择.csv')
    del retained_models, inner
    start, stop = period(year)
    train, test = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
    assert data.loc[train, 'Date'].max() < data.loc[test, 'Date'].min()
    pipelines, ridge_cache, routes = {}, {}, {}

    def fit_route(candidate, factor=1):
        # The factor2 branch of a pure Ridge is exactly the original route.
        if candidate['family'] == 'ridge':
            factor = 1
        key = f'{candidate["candidate_id"]}_r{candidate["rounds"]}_w{factor}'
        if key not in pipelines:
            pipelines[key] = outer_pipeline(candidate, factor, data, features, setting, year, folder,
                                            threads, ridge_cache, counts)
        return key

    for name in ['global', 'direct', 'hybrid', 'xgb_expanding', 'trend_ridge']:
        routes[name] = fit_route(selected[name])
    routes['season_gate'] = {season: fit_route(selected['season_gate'][season]) for season in SEASONS}
    routes['tail_factor2'] = fit_route(selected['global'], 2)
    routes['tail_selected'] = routes['tail_factor2'] if tail['adopt_factor2'] else routes['global']
    part = data.loc[test, RECORDS].reset_index(drop=True)
    part['outer_year'], part['target'], part['spec'] = year, target, SPEC
    part['target_value'] = data.loc[test, target].to_numpy()
    seasons = part.get_season.to_numpy()
    for strategy in STRATEGIES[:8]:
        if strategy == 'season_gate':
            route = np.asarray([routes[strategy][s] for s in seasons])
            prediction = np.asarray([pipelines[key]['prediction'][i] for i, key in enumerate(route)])
        else:
            route = np.repeat(routes[strategy], len(part))
            prediction = pipelines[routes[strategy]]['prediction']
        part['pred_' + strategy] = prediction
        part['route_' + strategy] = route
    seasonal, site_seasonal, catalog, fallback_n = v2.medians(data, target, train, test)
    part['pred_season_median'], part['pred_site_season_median'] = seasonal, site_seasonal
    part['tail_factor2_inner_adopted'] = tail['adopt_factor2']
    write_csv(part, folder / 'OOF预测.csv')
    write_csv(pd.DataFrame(catalog), folder / '训练中位数参照.csv')
    # Compute each fitted pipeline once, then route the existing explanations.
    explanations, errors = {}, {}
    for key, pipeline in pipelines.items():
        explanations[key], errors[key] = additive_explanation(pipeline, features.loc[test], setting['groups'], batch_rows, threads)
    prefix = [*KEYS, 'outer_year', 'custom_year', 'get_season', 'Regime_code', 'target', 'spec', 'target_value']
    for strategy in STRATEGIES[:8]:
        routed = pd.DataFrame(index=np.arange(len(part)), columns=explanations[next(iter(explanations))].columns, dtype=float)
        for key in part['route_' + strategy].unique():
            mask = part['route_' + strategy].eq(key).to_numpy()
            routed.loc[mask] = explanations[key].loc[mask].to_numpy()
        np.testing.assert_allclose(routed.prediction, part['pred_' + strategy], rtol=0, atol=1e-6)
        table = pd.concat([part[prefix], routed], axis=1)
        table['strategy'], table['pipeline_id'] = strategy, part['route_' + strategy]
        write_csv(table, folder / f'OOF_可加解释_{strategy}.csv')
    metadata = {'outer_year': year, 'target': target, 'spec': SPEC, 'features': setting['features'],
        'groups': setting['groups'], 'trend_features': setting['trend_features'], 'residual_features': setting['residual_features'],
        'selection': selected, 'routes': routes, 'tail_inner_selection': tail,
        'pipelines': {key: value['descriptor'] for key, value in pipelines.items()},
        'n_train_expanding': int(train.sum()), 'n_test': int(test.sum()),
        'training_first': data.loc[train, 'Date'].min(), 'training_last': data.loc[train, 'Date'].max(),
        'test_first': data.loc[test, 'Date'].min(), 'test_last': data.loc[test, 'Date'].max(),
        'counts': counts, 'additive_explanation_QA': errors, 'site_season_baseline_fallback_n': fallback_n,
        'metrics': {name: {**metrics(part.target_value, part['pred_' + name]),
                          'nonpositive_count': int(part['pred_' + name].le(0).sum())} for name in STRATEGIES},
        'explanation_scope': 'Linear additive terms plus native tree SHAP. Season gate explains the already-conditioned route, not the unconditional switching function.',
        'no_outer_selection': True}
    json_write(metadata, folder / '模型与训练参数.json')
    artifacts = [p for p in folder.rglob('*') if p.is_file() and p != checkpoint_path]
    checkpoint = {'signature': signature, 'outer_year': year, 'target': target, 'spec': SPEC,
        'counts': counts, 'n_test': len(part), 'n_unique_fitted_pipelines': len(pipelines),
        'elapsed_seconds': perf_counter() - started,
        'artifact_sha256': {str(p.relative_to(folder)): sha(p) for p in artifacts}}
    json_write(checkpoint, checkpoint_path)
    print('WEATHER_V3_OUTER_FINISHED', year, target, 'pipelines', len(pipelines),
          'global', metadata['metrics']['global'], 'season_gate', metadata['metrics']['season_gate'],
          f'seconds={perf_counter()-started:.1f}', flush=True)
    return checkpoint


def manifest(config, out):
    folds = []
    for setting in config.values():
        for year in YEARS:
            folder = out / '逐外年' / str(year) / setting['target']
            folds.append({'outer_year': year, 'target': setting['target'], 'spec': SPEC,
                'columns': setting['features'], 'groups': setting['groups'],
                'metadata_path': str(folder / '模型与训练参数.json'),
                'prediction_path': str(folder / 'OOF预测.csv'),
                'checkpoint_path': str(folder / '完成校验.json'),
                'curve_path': str(folder / '全部候选完整学习曲线.csv.gz'),
                'selection_summary_path': str(folder / '全部候选五选择器摘要.csv'),
                'explanation_paths': {name: str(folder / f'OOF_可加解释_{name}.csv') for name in STRATEGIES[:8]},
                'model_paths': 'Metadata pipelines[route].model_path and .ridge_model_path; Ridge-only model_path is null',
                'prediction_columns': ['pred_' + s for s in STRATEGIES],
                'route_columns': ['route_' + s for s in STRATEGIES[:8]]})
    return {'version': VERSION, 'fold_descriptors': folds, 'keys': KEYS,
        'prepare_contract': '(data, features, config, audit, reference)',
        'configuration_keys': list(config), 'source_rows': 35646, 'OOF_rows_per_target': 24974,
        'outer_model_metadata': 'routes maps named strategy to pipeline_id; season_gate maps each season. pipelines holds reusable tree/Ridge descriptors. selection includes complete candidate and common round for each route.',
        'explanation_schema': 'linear::<group>, tree::<group>, group::<group>, linear_bias,tree_bias,linear_prediction,tree_prediction,prediction; every source key retained. Season_gate conditions on the known calendar route.',
        'consume_only_after_checkpoint_hash_validation': True}


def aggregate(data, config, out, reference, checkpoints, signature, started):
    all_predictions, all_candidates, fit_rows, selection_rows, rank_rows = [], [], [], [], []
    combined_wide = data.loc[data.custom_year.between(2018, 2024), RECORDS].reset_index(drop=True).copy()
    files = []
    for setting in config.values():
        target = setting['target']
        target_predictions = []
        explanations = {'global': [], 'season_gate': []}
        for year in YEARS:
            folder = out / '逐外年' / str(year) / target
            checkpoint = json.loads((folder / '完成校验.json').read_text(encoding='utf-8'))
            if checkpoint['signature'] != signature:
                raise ValueError('Mixed protocols in aggregation.')
            for name, digest in checkpoint['artifact_sha256'].items():
                if sha(folder / name) != digest:
                    raise ValueError('Changed per-fold output before aggregation.')
            part = pd.read_csv(folder / 'OOF预测.csv', parse_dates=['Date'], float_precision='round_trip')
            target_predictions.append(part)
            meta = json.loads((folder / '模型与训练参数.json').read_text(encoding='utf-8'))
            candidates = pd.read_csv(folder / '全部候选五选择器摘要.csv')
            candidates['outer_year'], candidates['target'] = year, target
            all_candidates.append(candidates)
            fit_rows.append({'outer_year': year, 'target': target, **meta['counts'],
                             'n_unique_fitted_pipelines': checkpoint['n_unique_fitted_pipelines'],
                             'elapsed_seconds': checkpoint['elapsed_seconds']})
            for strategy, row in meta['selection'].items():
                if strategy == 'season_gate':
                    for season, candidate in row.items():
                        selection_rows.append({'outer_year': year, 'target': target, 'strategy': strategy,
                                               'gate_season': season, **candidate})
                else:
                    selection_rows.append({'outer_year': year, 'target': target, 'strategy': strategy,
                                           'gate_season': '', **row})
            for strategy in explanations:
                explanations[strategy].append(pd.read_csv(folder / f'OOF_可加解释_{strategy}.csv',
                                                          parse_dates=['Date'], float_precision='round_trip'))
        predicted = pd.concat(target_predictions, ignore_index=True)
        pd.testing.assert_frame_equal(predicted[KEYS], reference[KEYS], check_exact=True)
        assert len(predicted) == 24974 and not predicted.duplicated(KEYS).any()
        for strategy in STRATEGIES:
            combined_wide[f'pred_{target}__{strategy}'] = predicted['pred_' + strategy].to_numpy()
        all_predictions.append(predicted)
        for strategy, pieces in explanations.items():
            table = pd.concat(pieces, ignore_index=True)
            pd.testing.assert_frame_equal(table[KEYS], reference[KEYS], check_exact=True)
            path = out / f'OOF_可加解释_{target}__{strategy}.csv'
            write_csv(table, path)
            files.append(path)
            for identity, subset in contexts(table, include_sites=True):
                combined = subset[[f'group::{g}' for g in setting['groups']]].abs().mean()
                denominator = float(combined.sum())
                ranks = combined.rank(ascending=False, method='min')
                for group in setting['groups']:
                    values = subset['group::' + group].to_numpy()
                    rank_rows.append({**identity, 'target': target, 'spec': SPEC, 'strategy': strategy,
                        'group': group, 'n_records': len(subset), 'n_dates': subset.Date.nunique(),
                        'mean_abs_combined_component': combined['group::' + group],
                        'mean_combined_component': values.mean(),
                        'positive_share': float(np.mean(values > 1e-9)),
                        'negative_share': float(np.mean(values < -1e-9)),
                        'mean_abs_linear_component': subset['linear::' + group].abs().mean(),
                        'mean_abs_tree_SHAP': subset['tree::' + group].abs().mean(),
                        'share_of_all_groups_pct': 100 * combined['group::' + group] / denominator,
                        'rank': int(ranks['group::' + group])})
    long = pd.concat(all_predictions, ignore_index=True)
    score_rows = []
    for target in TARGETS:
        for identity, part in contexts(long[long.target.eq(target)], include_sites=True):
            for strategy in STRATEGIES:
                score_rows.append({**identity, 'target': target, 'strategy': strategy, 'n_records': len(part),
                    'n_dates': part.Date.nunique(), **metrics(part.target_value, part['pred_' + strategy]),
                    'nonpositive_count': int(part['pred_' + strategy].le(0).sum())})
    exports = {'OOF_各策略逐站日预测_长表.csv': long,
               'OOF_双目标各策略逐站日预测.csv': combined_wide,
               '全部候选五选择器摘要.csv': pd.concat(all_candidates, ignore_index=True),
               '实际拟合次数与耗时.csv': pd.DataFrame(fit_rows),
               '各外折选择与共同轮数.csv': pd.DataFrame(selection_rows),
               'OOF_总体年度季节类别站点指标.csv': pd.DataFrame(score_rows),
               'OOF_global与季节门控_分组组件重要性.csv': pd.DataFrame(rank_rows)}
    for name, table in exports.items():
        path = out / name
        write_csv(table, path)
        files.append(path)
    counts = {key: int(sum(c['counts'][key] for c in checkpoints)) for key in checkpoints[0]['counts']}
    meta = {'version': VERSION, 'signature': signature, 'source_sha256': sha(SOURCE),
            'script_sha256_at_run': sha(__file__), 'runtime': v2.runtime(),
            'targets': TARGETS, 'spec': SPEC, 'source_rows': len(data), 'OOF_records_each_target': 24974,
            'completed_folds': len(checkpoints), 'counts': counts,
            'all_actual_tree_fit_calls': counts['inner_XGB_fits'] + counts['tail_inner_XGB_fits'] +
                                         counts['outer_XGB_fits'] + counts['tail_outer_XGB_fits'],
            'all_actual_Ridge_fit_calls': counts['inner_Ridge_fits'] + counts['outer_Ridge_fits'],
            'elapsed_seconds_this_invocation': perf_counter() - started,
            'output_sha256': {str(path.relative_to(out)): sha(path) for path in files},
            'fold_checkpoint_sha256': {f'{c["outer_year"]}/{c["target"]}': sha(out / '逐外年' / str(c['outer_year']) / c['target'] / '完成校验.json') for c in checkpoints},
            'selection_uses_outer_results': False, 'raw_predictions_clipped': False,
            'no_new_blind_test_claim': True}
    json_write(meta, out / '优化训练计算元数据.json')
    print('WEATHER_V3_ALL_COMPLETE', counts, f'seconds={perf_counter()-started:.1f}', flush=True)
    print(pd.DataFrame(score_rows).query('scope == "pooled" and group_type == "overall"').to_string(index=False), flush=True)
    return meta


def run(out=OUT, threads=4, workers=2, batch_rows=1024, protocol_only=False):
    started = perf_counter()
    out = Path(out)
    data, features, config, audit, reference = prepare()
    protocol = make_protocol(data, features, config, threads, workers)
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True, default=v2.native, ensure_ascii=False).encode('utf-8')).hexdigest()
    protocol['signature'] = signature
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / '运行协议.json'
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding='utf-8'))
        if previous != protocol:
            raise ValueError('Protocol, source, code, dependencies or features changed. Use a new output directory.')
    else:
        json_write(protocol, protocol_path)
    json_write(manifest(config, out), out / '输出schema与模型描述.json')
    write_csv(audit, out / '过去天气_日期与源行审计.csv')
    write_csv(pd.DataFrame({'position': np.arange(1, len(features.columns) + 1), 'feature': list(features),
                           'all_source_missing_n': features.isna().sum().to_numpy()}), out / '输入特征与缺测清单.csv')
    source = data[RECORDS].copy()
    source['is_OOF'] = data.custom_year.between(2018, 2024)
    write_csv(source, out / '全部35646源行与OOF状态.csv')
    print('WEATHER_V3_PROTOCOL_READY', signature, 'features', features.shape, flush=True)
    if protocol_only:
        return protocol
    jobs = [(setting, year) for year in YEARS for setting in config.values()]
    checkpoints = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fold_run, data, features, setting, year, out, signature, threads, batch_rows):
                   (year, setting['target']) for setting, year in jobs}
        for future in as_completed(futures):
            checkpoints.append(future.result())
            print('WEATHER_V3_PROGRESS', len(checkpoints), '/', len(jobs), futures[future], flush=True)
    checkpoints.sort(key=lambda c: (c['outer_year'], c['target']))
    return aggregate(data, config, out, reference, checkpoints, signature, started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--batch-rows', type=int, default=1024)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    if args.threads < 1 or args.workers < 1 or args.batch_rows < 1:
        parser.error('threads/workers/batch-rows must be positive')
    run(args.out, args.threads, args.workers, args.batch_rows, args.protocol_only)
