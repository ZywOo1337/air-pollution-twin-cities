"""Compare fixed Changsha OOF predictions on identical station-day records."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS, load_records, write_csv
from validate_changsha_models_extended import contexts, metrics, period, sha256

import numpy as np
import pandas as pd


BASE = ROOT / 'outputs' / 'changsha_model_improvement_20261108'
OLD = ROOT / 'outputs/changsha_episode_analysis_20261108/模型验证/年度时间外OOF_全部站点日预测.csv'
NEW = BASE / '改进验证/年度时间外OOF_全部站点日预测.csv'
HISTORY = BASE / '历史过程参照/历史模型年度OOF逐站日预测.csv'
ROUNDS = BASE / '轮数消融/相同站点日_旧与共同轮数预测.csv'
ENSEMBLE = BASE / '种子稳定性/集成逐站日预测.csv'
PERSISTENCE = BASE / '历史过程参照/历史持久性基线.csv'
TAIL = BASE / '高值加权消融/高值加权OOF预测.csv'
TAIL_BALANCED = BASE / '高值平衡消融/高值平衡OOF预测.csv'
OUT = BASE / '结果汇总'
KEYS = ['source_excel_row', 'Site', 'Date']
SEED = 20261108


def aligned_input(path, reference):
    frame = pd.read_csv(path, parse_dates=['Date'], float_precision='round_trip')
    if len(frame) != len(reference) or frame.source_excel_row.duplicated().any():
        raise ValueError(f'{path}: expected all {len(reference):,} unique OOF row identifiers.')
    if set(frame.source_excel_row) != set(reference.source_excel_row):
        raise ValueError(f'{path}: OOF row identifiers differ from the fixed reference.')
    frame = frame.set_index('source_excel_row').loc[reference.source_excel_row].reset_index()
    pd.testing.assert_frame_equal(frame[KEYS], reference[KEYS], check_exact=True)
    for column in ['CPM', 'custom_year', 'get_season', 'Regime_code', 'outer_year']:
        if column in frame:
            pd.testing.assert_series_equal(frame[column], reference[column], check_names=False,
                                            check_dtype=False, check_exact=True)
    return frame


def information_tier(model):
    if model.startswith('tail_balanced_'):
        return '气象与同日O3，内层高值误差目标与总体误差约束选择混合系数'
    if model in ['persistence', 'history_mean']:
        return '仅过去实测PM2.5，缺失时用该折训练站点季节中位数回退'
    if model.startswith('tail_weight'):
        return '气象与同日O3，固定XGBoost家族参数后改变高值训练权重'
    if model.endswith('__ridge'):
        return '仅线性趋势、年周期与站点'
    if 'pollutant_history' in model:
        return '同日气象与O3及过去气象、已观测污染历史'
    if 'weather_history' in model:
        return '同日气象与O3及过去气象'
    if 'gases' in model:
        return '含同日CO/NO2/SO2的丰富协变量参照'
    if 'season_median' in model:
        return '仅训练期季节目标中位数'
    if 'weather_o3' in model or 'expanding_no_history' in model:
        return '气象与同日O3候选信息集'
    return '气象候选信息集'


def attach_predictions(joint, frame, mapping, source_name, catalog):
    for source_column, model in mapping.items():
        if source_column not in frame:
            raise ValueError(f'{source_name}: missing {source_column}.')
        values = frame[source_column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'{source_name}: incomplete or nonfinite raw predictions in {source_column}.')
        output_column = 'pred_' + model
        if output_column in joint:
            raise ValueError(f'A prediction column would be overwritten: {output_column}.')
        joint[output_column] = values
        component = model.endswith('__hybrid_base') or model.endswith('__hybrid_residual')
        catalog.append({
            'model': model, 'prediction_column': output_column, 'input_batch': source_name,
            'source_column': source_column, 'role': 'additive_component' if component else 'complete_prediction',
            'information_set': information_tier(model), 'raw_unclipped': True,
            'outer_score_used_to_choose_model': False,
        })


def load_predictions(source, old, new, history, rounds, ensemble=None,
                     no_lag_reference=None, no_lag_column='pred_expanding_no_history',
                     persistence=None, tail=None, tail_balanced=None):
    data = load_records(source)
    joint = data.loc[data.custom_year.between(2018, 2024)].reset_index(drop=True).copy()
    joint['outer_year'] = joint.custom_year.astype(int)
    if len(joint) != 24974 or joint.duplicated(KEYS).any():
        raise ValueError('Expected the original 24,974 OOF station-day source records.')
    catalog, paths = [], {'source': Path(source)}
    for name, path in [('old', old), ('new', new), ('history', history), ('roundfix', rounds)]:
        frame = aligned_input(path, joint)
        paths[name] = Path(path)
        if name in ['old', 'new']:
            mapping = {column: name + '_' + column[5:] for column in frame if column.startswith('pred_')}
        elif name == 'history':
            mapping = {'pred_weather_history': 'weather_history', 'pred_pollutant_history': 'pollutant_history'}
        else:
            mapping = {'new_weather': 'roundfix_weather', 'new_weather_o3': 'roundfix_weather_o3'}
            for model in ['weather', 'weather_o3']:
                np.testing.assert_allclose(frame['old_' + model], joint['pred_old_' + model], rtol=0, atol=1e-7)
        if not mapping:
            raise ValueError(f'{path}: no prediction columns were found.')
        attach_predictions(joint, frame, mapping, name, catalog)
        for column in frame:
            if column.startswith('selected_family_') or column.startswith('selected_candidate_'):
                joint[name + '_' + column] = frame[column]
    if ensemble is not None:
        frame = aligned_input(ensemble, joint)
        paths['ensemble'] = Path(ensemble)
        attach_predictions(joint, frame, {
            'pred_ensemble_weather': 'ensemble_weather',
            'pred_ensemble_weather_o3': 'ensemble_weather_o3',
        }, 'ensemble', catalog)
    if no_lag_reference is not None:
        frame = aligned_input(no_lag_reference, joint)
        paths['expanding_no_history'] = Path(no_lag_reference)
        attach_predictions(joint, frame, {no_lag_column: 'expanding_no_history'},
                           'expanding_no_history', catalog)
    if persistence is not None:
        frame = aligned_input(persistence, joint)
        paths['persistence'] = Path(persistence)
        np.testing.assert_allclose(frame.pred_pollutant_history, joint.pred_pollutant_history,
                                   rtol=1e-9, atol=1e-7)
        attach_predictions(joint, frame, {
            'pred_persistence': 'persistence', 'pred_history_mean': 'history_mean',
        }, 'persistence', catalog)
        for column in ['lag1_available', 'history3_available']:
            joint[column] = frame[column]
    if tail is not None:
        frame = aligned_input(tail, joint)
        paths['tail_weighting'] = Path(tail)
        np.testing.assert_allclose(frame.pred_tail_baseline_xgb, joint.pred_new_weather_o3__xgb,
                                   rtol=1e-9, atol=1e-7)
        attach_predictions(joint, frame, {
            'pred_tail_weight2': 'tail_weight2', 'pred_tail_weight4': 'tail_weight4',
        }, 'tail_weighting', catalog)
    if tail_balanced is not None:
        frame = aligned_input(tail_balanced, joint)
        paths['tail_balanced'] = Path(tail_balanced)
        for supplied, existing in [
            ('pred_main_selected', 'pred_new_weather_o3'),
            ('pred_tail_weight2', 'pred_tail_weight2'),
            ('pred_tail_weight4', 'pred_tail_weight4'),
        ]:
            if supplied in frame and existing in joint:
                np.testing.assert_allclose(frame[supplied], joint[existing], rtol=1e-9, atol=1e-7)
        for suffix in ['strict', '5pct']:
            needed = ['lambda_' + suffix, 'tail_weight_' + suffix, 'pred_main_selected',
                      'pred_tail_weight2', 'pred_tail_weight4']
            if all(column in frame for column in needed):
                coefficient = frame['lambda_' + suffix].to_numpy(dtype=float)
                factor = frame['tail_weight_' + suffix].to_numpy(dtype=int)
                if not np.isin(coefficient, [0., .25, .5, .75, 1.]).all():
                    raise ValueError('The tail-balanced file contains an undeclared blend coefficient.')
                if not np.isin(factor[coefficient > 0], [2, 4]).all():
                    raise ValueError('The tail-balanced file contains an undeclared weighted endpoint.')
                endpoint = np.where(factor == 4, frame.pred_tail_weight4, frame.pred_tail_weight2)
                expected = (1. - coefficient) * frame.pred_main_selected + coefficient * endpoint
                np.testing.assert_allclose(frame['pred_tail_balanced_' + suffix], expected,
                                           rtol=1e-9, atol=1e-7)
        attach_predictions(joint, frame, {
            'pred_tail_balanced_strict': 'tail_balanced_strict',
            'pred_tail_balanced_5pct': 'tail_balanced_5pct',
        }, 'tail_balanced', catalog)
    catalog = pd.DataFrame(catalog)
    required = ['old_weather', 'old_weather_o3', 'old_gases_o3',
                'new_weather', 'new_weather_o3', 'new_gases_o3']
    if not set(required).issubset(catalog.model):
        raise ValueError('One or more predefined old/new information sets are absent.')
    thresholds = []
    for year in sorted(joint.outer_year.unique()):
        start, _ = period(year)
        training = data.loc[data.Date.lt(start)]
        cuts = training.CPM.quantile([.75, .90], interpolation='linear')
        chosen = joint.outer_year.eq(year)
        joint.loc[chosen, 'train_CPM_P75'] = cuts.loc[.75]
        joint.loc[chosen, 'train_CPM_P90'] = cuts.loc[.90]
        thresholds.append({
            'outer_year': int(year), 'training_first': training.Date.min(),
            'training_last': training.Date.max(), 'n_training_records': len(training),
            'n_training_dates': training.Date.nunique(), 'CPM_P75': cuts.loc[.75], 'CPM_P90': cuts.loc[.90],
            'reference': '全部历史源站点日CPM，所有模型共用，未按新模型训练窗另改',
            'tail_rule': 'CPM >= corresponding outer-fold training quantile',
        })
    joint['high_train_P75'] = joint.CPM.ge(joint.train_CPM_P75)
    joint['high_train_P90'] = joint.CPM.ge(joint.train_CPM_P90)
    return joint, catalog, pd.DataFrame(thresholds), paths


def score_predictions(joint, catalog, nonnegative=False):
    rows = []
    complete = catalog[catalog.role.eq('complete_prediction')]
    for identity, part in contexts(joint, include_sites=True):
        for tail, mask in [('all', np.ones(len(part), dtype=bool)),
                           ('training_P75', part.high_train_P75.to_numpy()),
                           ('training_P90', part.high_train_P90.to_numpy())]:
            subset = part.loc[mask]
            truth = subset.CPM.to_numpy(dtype=float)
            for record in complete.itertuples(index=False):
                raw = subset[record.prediction_column].to_numpy(dtype=float)
                prediction = np.maximum(raw, 0) if nonnegative else raw
                error = metrics(truth, prediction) if len(subset) else {
                    name: np.nan for name in ['MAE', 'RMSE', 'R2', 'bias']
                }
                rows.append({
                    **identity, 'tail': tail, 'model': record.model, 'information_set': record.information_set,
                    'prediction_postprocess': 'max(raw,0)' if nonnegative else 'raw',
                    'n_records': len(subset), 'n_dates': subset.Date.nunique(), 'n_sites': subset.Site.nunique(),
                    'raw_nonpositive_count': int((raw <= 0).sum()),
                    'negative_count': int((prediction < 0).sum()),
                    'constraint_changed_count': int((raw < 0).sum()) if nonnegative else 0,
                    'nonpositive_count': int((prediction <= 0).sum()),
                    'underestimation_share': float((prediction < truth).mean()) if len(subset) else np.nan,
                    **error,
                })
    return pd.DataFrame(rows)


def comparison_catalog(models):
    proposed = [
        ('new_weather_vs_old', 'old_weather', 'new_weather', '相同候选信息集，管线由各自内层选择'),
        ('new_weather_o3_vs_old', 'old_weather_o3', 'new_weather_o3', '相同候选信息集，管线由各自内层选择'),
        ('new_gases_o3_vs_old', 'old_gases_o3', 'new_gases_o3', '丰富同日气体参照，新规格独立调优'),
        ('roundfix_weather_vs_old', 'old_weather', 'roundfix_weather', '固定旧候选参数，仅改共同轮数'),
        ('roundfix_weather_o3_vs_old', 'old_weather_o3', 'roundfix_weather_o3', '固定旧候选参数，仅改共同轮数'),
        ('weather_history_vs_old', 'old_weather_o3', 'weather_history', '增加过去气象，同时训练协议也改变'),
        ('weather_history_vs_expanding_no_history', 'expanding_no_history', 'weather_history',
         '同扩展历史及候选协议，增加过去气象'),
        ('pollutant_history_vs_weather_history', 'weather_history', 'pollutant_history',
         '增加已观测过去污染信息，两个规格各自内层选择'),
        ('pollutant_history_vs_persistence', 'persistence', 'pollutant_history',
         '过去污染物持久性与丰富同日/历史信息模型的预测比较'),
        ('pollutant_history_vs_history_mean', 'history_mean', 'pollutant_history',
         '过去污染物均值基线与丰富同日/历史信息模型的预测比较'),
        ('tail_weight2_vs_fixed_xgb', 'new_weather_o3__xgb', 'tail_weight2',
         '固定信息集及XGBoost家族内层赢家，仅将训练P90高值权重乘2'),
        ('tail_weight4_vs_fixed_xgb', 'new_weather_o3__xgb', 'tail_weight4',
         '固定信息集及XGBoost家族内层赢家，仅将训练P90高值权重乘4'),
        ('O3_increment_old', 'old_weather', 'old_weather_o3', '旧协议同日O3条件预测增量'),
        ('O3_increment_new', 'new_weather', 'new_weather_o3', '新协议同日O3候选信息集增量'),
        ('ensemble_weather_vs_old', 'old_weather', 'ensemble_weather', '固定内层选定管线的种子平均对照'),
        ('ensemble_weather_o3_vs_old', 'old_weather_o3', 'ensemble_weather_o3', '固定内层选定管线的种子平均对照'),
        ('ensemble_weather_vs_new', 'new_weather', 'ensemble_weather', '固定新管线的种子平均与原种子'),
        ('ensemble_weather_o3_vs_new', 'new_weather_o3', 'ensemble_weather_o3', '固定新管线的种子平均与原种子'),
        ('O3_increment_ensemble', 'ensemble_weather', 'ensemble_weather_o3', '种子平均的同日O3候选信息集增量'),
    ]
    for balanced, cap in [('tail_balanced_strict', '1.00'), ('tail_balanced_5pct', '1.05')]:
        for baseline in ['old_weather_o3', 'new_weather_o3', 'new_weather_o3__xgb',
                         'tail_weight2', 'tail_weight4']:
            proposed.append((balanced + '_vs_' + baseline, baseline, balanced,
                             '同一候选信息集；内层总体RMSE上限' + cap
                             + '倍约束下选择高值平衡混合，未按外测选择cap'))
    return pd.DataFrame([
        {'comparison': name, 'baseline_model': baseline, 'comparison_model': added,
         'information_and_protocol_change': description, 'available': baseline in models and added in models}
        for name, baseline, added, description in proposed
    ])


def loss_blocks(joint, complete, days, selection=None):
    first_month = joint.get_season.map(dict(zip(SEASONS, [3, 6, 9, 12])))
    if first_month.isna().any() or not joint.outer_year.eq(joint.custom_year).all():
        raise ValueError('Season or research-year labels differ from the fixed OOF protocol.')
    anchors = pd.to_datetime({'year': joint.custom_year, 'month': first_month, 'day': 1})
    identities = joint[['outer_year', 'custom_year', 'get_season', 'Date', 'Site']].copy()
    identities['calendar_block'] = ((joint.Date - anchors).dt.days // days).astype(int)
    losses = identities.copy()
    if selection is not None:
        selection = np.asarray(selection, dtype=bool)
        if selection.shape != (len(joint),):
            raise ValueError('A conditional loss mask must align to every original OOF record.')
    losses['n_records'] = 1 if selection is None else selection.astype(int)
    loss_columns = ['n_records']
    for record in complete.itertuples(index=False):
        residual = joint[record.prediction_column].to_numpy(dtype=float) - joint.CPM.to_numpy(dtype=float)
        losses[record.model + '_absolute'] = (np.abs(residual) if selection is None
                                               else np.where(selection, np.abs(residual), 0.))
        losses[record.model + '_square'] = (residual ** 2 if selection is None
                                             else np.where(selection, residual ** 2, 0.))
        loss_columns.extend([record.model + '_absolute', record.model + '_square'])
    keys = ['outer_year', 'custom_year', 'get_season', 'calendar_block']
    blocks = losses.groupby(keys, sort=True)[loss_columns].sum()
    audit = identities.groupby(keys, sort=True).agg(
        n_dates=('Date', 'nunique'), n_sites=('Site', 'nunique'),
        first_date=('Date', 'min'), last_date=('Date', 'max'),
    )
    if selection is not None:
        chosen = identities.loc[selection].groupby(keys, sort=True).agg(
            n_selected_dates=('Date', 'nunique'), n_selected_sites=('Site', 'nunique'))
        audit = audit.join(chosen)
        audit[['n_selected_dates', 'n_selected_sites']] = audit[
            ['n_selected_dates', 'n_selected_sites']].fillna(0).astype(int)
    blocks = blocks.join(audit).reset_index()
    blocks['block_days'] = days
    return blocks, loss_columns


def paired_intervals(joint, catalog, comparisons, block_days=14, repeats=2000, annual=True,
                     selection=None):
    complete = catalog[catalog.role.eq('complete_prediction')]
    blocks, loss_columns = loss_blocks(joint, complete, block_days, selection)
    parts = [('pooled', 'ALL', blocks)]
    if annual:
        parts.extend(('annual', int(year), group) for year, group in blocks.groupby('outer_year', sort=True))
    rng = np.random.default_rng(SEED + block_days)
    rows = []
    for scope, year, part in parts:
        actual = part[loss_columns].sum().to_numpy(dtype=float)
        draws = np.zeros((repeats, len(loss_columns)), dtype=float)
        for _, stratum in part.groupby(['custom_year', 'get_season'], sort=True):
            values = stratum[loss_columns].to_numpy(dtype=float)
            selections = rng.integers(0, len(values), size=(repeats, len(values)))
            draws += values[selections].sum(axis=1)
        n_dates = int(part.n_dates.sum() if selection is None else part.n_selected_dates.sum())
        positive_blocks = int(part.n_records.gt(0).sum())
        supported = positive_blocks >= 5 and n_dates >= 30 and actual[0] > 0
        for comparison in comparisons[comparisons.available].itertuples(index=False):
            for metric, suffix in [('MAE', '_absolute'), ('RMSE', '_square')]:
                baseline_index = loss_columns.index(comparison.baseline_model + suffix)
                added_index = loss_columns.index(comparison.comparison_model + suffix)
                baseline_draws = np.divide(draws[:, baseline_index], draws[:, 0],
                                           out=np.full(repeats, np.nan), where=draws[:, 0] > 0)
                added_draws = np.divide(draws[:, added_index], draws[:, 0],
                                        out=np.full(repeats, np.nan), where=draws[:, 0] > 0)
                baseline = actual[baseline_index] / actual[0] if actual[0] > 0 else np.nan
                added = actual[added_index] / actual[0] if actual[0] > 0 else np.nan
                if metric == 'RMSE':
                    baseline_draws, added_draws = np.sqrt(baseline_draws), np.sqrt(added_draws)
                    baseline, added = np.sqrt(baseline), np.sqrt(added)
                gains = baseline_draws - added_draws
                valid_gains = gains[np.isfinite(gains)]
                ci_supported = supported and len(valid_gains) >= .95 * repeats
                lower, upper = np.quantile(valid_gains, [.025, .975]) if ci_supported else (np.nan, np.nan)
                rows.append({
                    'scope': scope, 'outer_year': year, 'comparison': comparison.comparison,
                    'baseline_model': comparison.baseline_model, 'comparison_model': comparison.comparison_model,
                    'information_and_protocol_change': comparison.information_and_protocol_change,
                    'metric': metric, 'block_days': block_days, 'repeats': repeats,
                    'n_records': int(actual[0]), 'n_dates': n_dates, 'n_blocks': len(part),
                    'CI_supported': ci_supported, 'baseline': baseline, 'comparison_value': added,
                    'gain_baseline_minus_comparison': baseline - added,
                    'gain_lo95': lower, 'gain_hi95': upper,
                    'delta_comparison_minus_baseline': added - baseline,
                    'delta_lo95': -upper, 'delta_hi95': -lower,
                    **({} if selection is None else {
                        'tail': 'training_P90', 'n_calendar_dates': int(part.n_dates.sum()),
                        'n_positive_tail_blocks': positive_blocks,
                        'n_zero_tail_count_draws': int((draws[:, 0] <= 0).sum()),
                        'valid_bootstrap_draws': len(valid_gains),
                        'conditional_on_fixed_predictions_and_observed_high_records': True,
                    }),
                })
    return pd.DataFrame(rows), blocks


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def run(source=SOURCE, old=OLD, new=NEW, history=HISTORY, rounds=ROUNDS,
        out=OUT, repeats=2000, ensemble=None, no_lag_reference=None,
        no_lag_column='pred_expanding_no_history', persistence=None, tail=None,
        tail_balanced=None):
    started = perf_counter()
    if repeats < 1:
        raise ValueError('The number of bootstrap draws must be positive.')
    joint, catalog, thresholds, inputs = load_predictions(
        source, old, new, history, rounds, ensemble, no_lag_reference, no_lag_column,
        persistence, tail, tail_balanced)
    scores = score_predictions(joint, catalog)
    constrained_scores = score_predictions(joint, catalog, nonnegative=True)
    sensitivity_keys = ['scope', 'outer_year', 'group_type', 'group', 'tail', 'model']
    constrained_changes = scores.merge(constrained_scores, on=sensitivity_keys,
                                       suffixes=('_raw', '_max0'), validate='one_to_one')
    for metric in ['MAE', 'RMSE', 'R2', 'bias']:
        constrained_changes['delta_' + metric + '_max0_minus_raw'] = (
            constrained_changes[metric + '_max0'] - constrained_changes[metric + '_raw'])
    for metric in ['MAE', 'RMSE']:
        values = constrained_changes['delta_' + metric + '_max0_minus_raw'].dropna()
        if (values > 1e-8).any():
            raise AssertionError('Nonnegative constraint unexpectedly increased ' + metric)
    complete = catalog[catalog.role.eq('complete_prediction')]
    comparisons = comparison_catalog(set(complete.model))
    primary_intervals, audit = paired_intervals(joint, catalog, comparisons, repeats=repeats)
    sensitivity = [paired_intervals(joint, catalog, comparisons, days, repeats, annual=False)[0]
                   for days in [7, 28]]
    intervals = pd.concat([primary_intervals, *sensitivity], ignore_index=True)
    tail_intervals, tail_audits = [], []
    if tail_balanced is not None:
        tail_names = ['ensemble_weather_o3_vs_old'] + [
            name + '_vs_' + baseline
            for name in ['tail_balanced_strict', 'tail_balanced_5pct']
            for baseline in ['old_weather_o3', 'new_weather_o3']]
        tail_comparisons = comparisons[comparisons.comparison.isin(tail_names)].copy()
        if len(tail_comparisons) != 5 or not tail_comparisons.available.all():
            raise ValueError('P90 comparisons require both balanced models and the fixed ensemble reference.')
        for days in [7, 14, 28]:
            interval, tail_audit = paired_intervals(
                joint, catalog, tail_comparisons, days, repeats, annual=False,
                selection=joint.high_train_P90.to_numpy(dtype=bool))
            tail_intervals.append(interval)
            tail_audits.append(tail_audit)
        tail_intervals = pd.concat(tail_intervals, ignore_index=True)
        tail_audits = pd.concat(tail_audits, ignore_index=True)
        if len(tail_intervals) != 30:
            raise AssertionError('Expected 5 P90 comparisons × 2 metrics × 3 block lengths.')
    # Check every point estimate against the independently calculated common-sample scores.
    overall_scores = scores[scores.group_type.eq('overall') & scores['tail'].eq('all')]
    for row in intervals.itertuples(index=False):
        subset = overall_scores[overall_scores.scope.eq(row.scope)
                                & overall_scores.outer_year.astype(str).eq(str(row.outer_year))]
        baseline = subset.loc[subset.model.eq(row.baseline_model), row.metric].iloc[0]
        added = subset.loc[subset.model.eq(row.comparison_model), row.metric].iloc[0]
        np.testing.assert_allclose([row.baseline, row.comparison_value], [baseline, added], rtol=1e-10, atol=1e-8)
    if tail_balanced is not None:
        tail_scores = scores[scores.scope.eq('pooled') & scores.group_type.eq('overall')
                             & scores['tail'].eq('training_P90')].set_index('model')
        for row in tail_intervals.itertuples(index=False):
            np.testing.assert_allclose(
                [row.baseline, row.comparison_value],
                [tail_scores.loc[row.baseline_model, row.metric],
                 tail_scores.loc[row.comparison_model, row.metric]], rtol=1e-10, atol=1e-8)
    out.mkdir(parents=True, exist_ok=True)
    joint.to_csv(out / '共同样本全部模型预测.csv', index=False, encoding='utf-8-sig',
                 float_format='%.17g', date_format='%Y-%m-%d')
    tables = {
        '模型清单与信息集.csv': catalog, '训练期高值阈值.csv': thresholds,
        '总体年季类别站点与高值段误差.csv': scores, '预定义配对比较清单.csv': comparisons,
        '非负约束_同样本评分敏感性.csv': constrained_scores,
        '非负约束_相对原生评分变化.csv': constrained_changes,
        '固定OOF误差_配对日期块区间.csv': intervals, '14日历天块与配对损失审计.csv': audit,
    }
    if tail_balanced is not None:
        tables['训练P90高值段_配对日期块区间.csv'] = tail_intervals
        tables['训练P90高值段_日期块损失与支持审计.csv'] = tail_audits
    for name, table in tables.items():
        write_csv(table, out / name)
    notes = '''# 长沙共同样本误差与固定OOF配对区间

所有输入按source_excel_row合并，再逐条核对Date、Site和已有目标/分组字段。
各批必须覆盖完全相同的24,974条年度OOF记录。所有原生预测保留，包括非正值和混合模型两个分量。
只有完整预测参与误差评分；Ridge基线与残差分量供加总核查，不各自当成完整模型。
总体、研究年、季节、原气象类别和站点均报告全部记录、训练期P75和P90高值段。
每个外测年的高值阈值固定取该年开始前全部原始训练CPM站点日分位点，采用CPM>=阈值，所有模型共用。
记录等权评分，报告非正预测数及低估比例。浓度单位与统计时段仍待核对。
另表统一以max(raw,0)评分，仅作为非负约束敏感性。共同样本原始预测与主评分仍保留原生输出。
raw_nonpositive_count计原生值<=0，negative_count计参与本表评分的值<0；constraint_changed_count计被约束改动的记录。
SHAP解释对应原生模型输出，非负约束没有重新拟合模型，也没有据外测分数选择是否应用。

配对区间对固定OOF误差按研究年×季节分层抽取连续14日历天非重叠块，重复2000次。
各块同日期全部现有站点一同抽取，季末尾块与缺测日的原有记录均保留。
同一scope内所有模型共享每次抽样，因此损失差为配对比较。14日块报告总体与7个研究年，7/28日块只报告总体敏感性。
gain为基线误差减比较模型误差，正值表示降低误差；delta符号相反。
区间反映固定已拟合OOF预测的日期块抽样变动，不包含重新训练、调参或重新聚类的变异。

新主预测采用每外折内层选出的管线。各family结果完整保留，不用外测总体分数反选主模型。
同日其他气体和历史污染物属于更丰富的信息集，比较清单注明变化内容。
历史污染物模型允许按天取得已发生的观测，属于滚动日回顾估计信息协议。
可选种子平均仅汇总已固定的内层管线。无历史同协议参照只有提供完整文件时才参与相应比较。
可选持久性参照采用前一日实测PM2.5，缺失时回退至该外折训练站点×季节目标中位数；前三日均值缺失时依次回退至前一日和训练中位数。
可选高值加权消融固定该折气象+O3的XGBoost家族内层赢家参数、轮数和时间权重，再将该次训练P90及以上记录权重乘2或4并重归一。
两倍率完整并列，未重新内层调优，也未按外测误差选取其一。高值加权只与同信息集原XGBoost家族预测配对，不与外折可能选中的Ridge或混合主预测混淆。
可选高值平衡混合仅在两内层年份选择加权端点及混合系数，分别保留总体RMSE上限为主候选1.00倍与1.05倍的两个设计。
两种约束均完整报告，外测只计算固定规则后的预测及区间，未据外测分数选择约束或混合系数。
另表训练P90专属区间只报告总体，比较集成与旧模型及两平衡设计各相对旧模型和单种子主模型，共5项×2指标×7/14/28日块长=30行。
P90重抽保留全部原日历块及与全年相同的分层抽样，块内损失和记录数只计固定训练P90及以上记录；每次抽样按实际高值记录数归一。
区间条件于固定OOF预测和已经观察到的高值子集，不将全年区间当作高值区间。零高值的抽样次数及有效次数另有记录。
'''
    notes = notes.replace('重复2000次', f'重复{repeats}次')
    (out / '共同样本比较说明.md').write_text(notes, encoding='utf-8')
    names = ['共同样本全部模型预测.csv', *tables, '共同样本比较说明.md']
    metadata = {
        'script_sha256': sha256(__file__),
        'inputs': {name: {'path': str(path.resolve()), 'sha256': sha256(path)} for name, path in inputs.items()},
        'records': len(joint), 'dates': joint.Date.nunique(), 'sites': joint.Site.nunique(),
        'complete_models': complete.model.tolist(),
        'additive_components': catalog.loc[catalog.role.eq('additive_component'), 'model'].tolist(),
        'include_ensemble': ensemble is not None, 'include_expanding_no_history': no_lag_reference is not None,
        'include_persistence': persistence is not None, 'include_tail_weighting': tail is not None,
        'include_tail_balanced': tail_balanced is not None,
        'P90_conditional_comparison_rows': len(tail_intervals) if tail_balanced is not None else 0,
        'P90_bootstrap_retains_all_calendar_blocks': True,
        'P90_bootstrap_conditioning': 'fixed OOF predictions and observed CPM >= fixed outer-training P90',
        'available_comparisons': comparisons.loc[comparisons.available, 'comparison'].tolist(),
        'unavailable_optional_comparisons': comparisons.loc[~comparisons.available, 'comparison'].tolist(),
        'outer_scores_used_for_model_selection': False, 'raw_predictions_clipped': False,
        'separate_nonnegative_scoring_sensitivity': 'max(raw,0), all complete raw models on identical records',
        'high_tail_training_reference': 'all source records strictly before each outer year starts',
        'high_tail_percentiles': [.75, .90], 'high_tail_comparison': '>=',
        'bootstrap_repeats': repeats, 'primary_block_days': 14, 'overall_sensitivity_block_days': [7, 28],
        'bootstrap_conditional_on_fixed_predictions': True,
        'numpy': np.__version__, 'pandas': pd.__version__, 'elapsed_seconds': perf_counter() - started,
        'output_sha256': {name: sha256(out / name) for name in names},
    }
    (out / '共同样本比较元数据.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')
    print('IMPROVEMENT_EVALUATION_COMPLETE', len(joint), 'rows', len(complete), 'complete models',
          len(intervals), 'paired intervals', f'seconds={perf_counter()-started:.1f}', out, flush=True)
    return joint, scores, intervals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--old', type=Path, default=OLD)
    parser.add_argument('--new', type=Path, default=NEW)
    parser.add_argument('--history', type=Path, default=HISTORY)
    parser.add_argument('--rounds', type=Path, default=ROUNDS)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--repeats', type=int, default=2000)
    parser.add_argument('--include-ensemble', action='store_true')
    parser.add_argument('--ensemble', type=Path, default=ENSEMBLE)
    parser.add_argument('--no-lag-reference', type=Path)
    parser.add_argument('--no-lag-column', default='pred_expanding_no_history')
    parser.add_argument('--include-persistence', action='store_true')
    parser.add_argument('--persistence-reference', type=Path, default=PERSISTENCE)
    parser.add_argument('--include-tail', action='store_true')
    parser.add_argument('--tail-reference', type=Path, default=TAIL)
    parser.add_argument('--include-tail-balanced', action='store_true')
    parser.add_argument('--tail-balanced-reference', type=Path, default=TAIL_BALANCED)
    args = parser.parse_args()
    run(args.source, args.old, args.new, args.history, args.rounds, args.out, args.repeats,
        args.ensemble if args.include_ensemble else None, args.no_lag_reference, args.no_lag_column,
        args.persistence_reference if args.include_persistence else None,
        args.tail_reference if args.include_tail else None,
        args.tail_balanced_reference if args.include_tail_balanced else None)
