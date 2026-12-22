"""Independent scoring/paired-date-block framework for the 2026-11-12 runs.

Scientific evaluation rules are frozen separately from producer path bindings.
The adapters for producer checkpoints are bound after their schemas are fixed.
This module never fits or chooses models using outer test outcomes.
"""
import argparse
import hashlib
from pathlib import Path
import json

from evaluate_changsha_dual_targets_v2 import (
    ROOT, SOURCE, KEYS, TARGETS, SEASONS, YEARS, load_records, sha, read_json,
    save_json, save_csv, metric_values, thresholds, assert_keys,
)
import numpy as np
import pandas as pd

BASE = ROOT / 'outputs/changsha_optimization_20261112'
OUT = BASE / '独立评价'
V2 = ROOT / 'outputs/changsha_stage2_stage3_20261111/双目标验证'
OLD = ROOT / 'outputs/changsha_model_improvement_20261108/结果汇总'
SEED = 20261112
REPEATS = 2000


def scientific_protocol():
    return {
        'version': 'optimization-independent-evaluation-20261112-v2-calendar-before-fit',
        'source_sha256': sha(SOURCE), 'expected_source_rows': 35646,
        'target_fields': TARGETS, 'outer_research_years': YEARS,
        'expected_common_OOF_keys_per_target': 24974,
        'source_key_order': KEYS, 'OOF_order': 'Date,Site',
        'research_year': 'March 1 inclusive to next March 1 exclusive',
        'information_tiers': {
            'met_calendar49': '43 contemporary/past-weather/physical/time/site columns plus4 exogenous Spring-Festival and2 weekday columns; no current or historical pollution',
            'pollution_history55': 'met_calendar49 plus CPM and CO3 each lag1/complete previous3 mean/complete previous7 mean; rolling already observed history',
            'conditional56': 'history55 plus same-day other pollutant; current target forbidden',
        },
        'required_completion_groups': {'main_weather': 14, 'catboost_weather': 14,
                                       'history55_and_conditional56': 28},
        'before_all_required_complete': 'only completed-checkpoint independent audit; no final pooled performance or winner publication',
        'selection_audit': {
            'global_and_four_seasons': 'independently reproduce same-round means of the two strictly earlier inner years and stable candidate-order ties',
            'main_extension': 'if any prespecified global/season winner optimum >=950 at1000, repeat every36 tree candidates x2 inner at2000 once; check each producer frozen protocol for route-family scope',
            'catboost_extension': 'if global or any season optimum >=1520 at1600, repeat all6 x2 inner at3200 once',
            'history_extension': 'producer-frozen6depth/child grid,1000->2000 rule; verify every route and no outer-label selection',
            'outer_gate': 'calendar season alone chooses the independently inner-selected seasonal route; no classifier trained on outer targets',
        },
        'predictions': 'raw native outputs; no selective clipping, row deletion or outer winner selection',
        'models': 'all prespecified global/season gates, available family routes and frozen tailfactor2 constrained sensitivity; CatBoost both routes; history55/conditional56 separately',
        'calendar_group_scope': 'Spring-Festival4 and weekday2 are exogenous calendar controls, never counted as meteorological drivers. Their date table and derivation are fingerprinted and checked before model replay.',
        'prefit_input_revision': 'Root added6 exogenous calendar controls after observing old v2 failure dates and before any new fit; the prior43/49/50 naming draft is retained. Evaluation metrics, key sets and CI rules unchanged.',
        'references': {
            'both_targets': ['v2_weather_XGB', 'v2_history_XGB', 'v2_weather_Ridge',
                             'v2_history_Ridge', 'training_season_median', 'training_site_season_median',
                             'own_target_lag1_persistence'],
            'PM_only': ['old_weather_hybrid', 'old_weather_o3_hybrid', 'old_pollutant_history'],
            'old_reference_scope': 'different finite tuning protocols/information tiers are labeled; comparisons do not make old OOF untouched blind data',
        },
        'persistence': 'real calendar within Site lag1; missing lag1 falls back only to that outer prior-training Site x season median, then prior-training season/global. Save source date/row and fallback. Also report identical lag1-available subset.',
        'score_contexts': ['pooled', 'annual', 'season', 'regime', 'site', 'annual_season'],
        'score_subsets': ['all', 'training_P75', 'training_P90', 'own_lag1_available'],
        'tail_threshold': 'target-specific linear quantile of all source observations strictly before each outer March1, independent of selected fit window',
        'metrics': ['RMSE', 'MAE', 'R2', 'bias_prediction_minus_observed', 'nonpositive_count', 'underestimation_share'],
        'paired_CI': {
            'seed': SEED, 'draws': REPEATS, 'metrics': ['RMSE', 'MAE'],
            'primary14_all_contexts': ['pooled', 'annual', 'season'],
            'primary14_P90_contexts': ['pooled', 'season'],
            'sensitivity7_28_all_and_P90_contexts': ['pooled', 'season'],
            'critical_PM_summer': 'main global/season_gate and CatBoost global/season_gate vs train-season median, actual Ridge references, v2_history_XGB and old pure-weather hybrid on identical summer keys',
            'resampling': 'nonoverlapping calendar blocks anchored at season start in research-year x season; observed partial final block retained; same number of blocks with replacement per stratum, all station rows of each date together',
            'conditional_context': 'season-specific CI resamples only all-record blocks in that season; P90 keeps empty-tail blocks in that complete context universe',
            'normalization': 'sum selected loss divided by sampled selected record count, square root before RMSE difference',
            'positive_gain': 'baseline minus comparison',
            'interval': 'unadjusted percentile2.5/97.5; descriptive conditional on fixed OOF predictions',
            'support': '>=5 blocks with selected records,>=30 unique selected dates,>=95% finite draws; report zero-tail draws and do not fabricate unsupported CI',
        },
        'model_replay': 'each selected saved pipeline replayed on its entire corresponding outer row set, including calendar gate, hybrid base+residual, selected transform and any constrained blend; hashes/features/keys required',
        'no_target_leakage': 'current own target, target-defined class/quantile and future history forbidden; source history calendar alignment independently rebuilt',
        'no_training_or_optimization_by_evaluator': True,
        'method_development_after_prior_results_not_new_blind_test': True,
        'producer_paths': 'immutable path/schema binding file added separately before final evaluation; scientific rules here do not change with path names',
        'reference_sha256': {'v2_wide': sha(V2 / 'OOF_双目标各规格逐站日预测.csv'),
                            'old_common_predictions': sha(OLD / '共同样本全部模型预测.csv')},
    }


def freeze_protocol(out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / '评价科学协议.json'
    body = scientific_protocol()
    if path.exists():
        if read_json(path) != body:
            raise ValueError('Frozen scientific evaluation rules or references changed.')
    else:
        save_json(body, path)
    return path


def build_persistence(source, reference, target):
    indexed = source.set_index(['Site', 'Date'])
    previous = pd.MultiIndex.from_arrays([reference.Site, reference.Date - pd.Timedelta(days=1)], names=['Site', 'Date'])
    values = indexed[target].reindex(previous).to_numpy(dtype=float)
    source_ids = indexed.source_excel_row.reindex(previous).to_numpy()
    available = np.isfinite(values)
    fallback = np.full(len(reference), np.nan)
    fallback_type = np.full(len(reference), 'lag1_observed', dtype=object)
    for year in YEARS:
        use = reference.outer_year.eq(year).to_numpy()
        past = source[source.Date.lt(pd.Timestamp(year, 3, 1))]
        part = reference.loc[use]
        local = past.groupby(['Site', 'get_season'])[target].median().reindex(
            pd.MultiIndex.from_frame(part[['Site', 'get_season']])).to_numpy(dtype=float)
        season = part.get_season.map(past.groupby('get_season')[target].median()).to_numpy(dtype=float)
        local = np.where(np.isfinite(local), local, season)
        local = np.where(np.isfinite(local), local, past[target].median())
        fallback[use] = local
    prediction = np.where(available, values, fallback)
    fallback_type[~available] = 'prior_training_site_season_median_with_season_global_fallback'
    if not np.isfinite(prediction).all():
        raise AssertionError('Persistence baseline incomplete.')
    return pd.DataFrame({**{k: reference[k].to_numpy() for k in KEYS}, 'target': target,
                         'prediction': prediction, 'lag1_available': available,
                         'lag1_expected_date': reference.Date - pd.Timedelta(days=1),
                         'lag1_source_excel_row': source_ids, 'fallback_type': fallback_type})


def score_contexts(frame):
    yield 'pooled', 'ALL', frame
    for scope, field in [('annual', 'outer_year'), ('season', 'get_season'),
                         ('regime', 'Regime_code'), ('site', 'Site')]:
        for group, part in frame.groupby(field, sort=True):
            yield scope, str(group), part
    for (year, season), part in frame.groupby(['outer_year', 'get_season'], sort=True):
        yield 'annual_season', f'{year}_{season}', part


def score_model(frame, target, model, prediction, lag_available):
    rows = []
    part = frame.copy()
    part['prediction'] = np.asarray(prediction, dtype=float)
    part['lag_available'] = lag_available
    if not np.isfinite(part.prediction).all():
        raise AssertionError('Never score a silently reduced successful subset.')
    for scope, group, context in score_contexts(part):
        for subset in ['all', 'training_P75', 'training_P90', 'own_lag1_available']:
            if subset == 'all':
                chosen = context
            elif subset == 'own_lag1_available':
                chosen = context[context.lag_available]
            else:
                chosen = context[context[target].ge(context[subset])]
            residual = chosen.prediction - chosen[target]
            rows.append({'target': target, 'model': model, 'scope': scope, 'group': group, 'subset': subset,
                         'n_records': len(chosen), 'n_dates': chosen.Date.nunique(), 'n_sites': chosen.Site.nunique(),
                         'nonpositive_count': int(chosen.prediction.le(0).sum()),
                         'underestimation_share': residual.lt(0).mean(),
                         **metric_values(chosen[target], chosen.prediction)})
    return pd.DataFrame(rows)


def block_losses(frame, target, prediction_columns, days, selection):
    month = frame.get_season.map(dict(zip(SEASONS, [3, 6, 9, 12])))
    anchor = pd.to_datetime({'year': frame.outer_year, 'month': month, 'day': 1})
    if month.isna().any() or not frame.outer_year.eq(frame.custom_year).all():
        raise AssertionError('Calendar block identity mismatch.')
    selected = np.asarray(selection, dtype=bool)
    if selected.shape != (len(frame),):
        raise AssertionError('Selection must align to complete context rows.')
    loss = frame[['outer_year', 'get_season', 'Date', 'Site']].copy()
    loss['calendar_block'] = ((frame.Date - anchor).dt.days // days).astype(int)
    loss['n_records'] = selected.astype(int)
    fields = ['n_records']
    for model, column in prediction_columns.items():
        error = frame[column].to_numpy(dtype=float) - frame[target].to_numpy(dtype=float)
        loss[model + '__absolute'] = np.where(selected, np.abs(error), 0.)
        loss[model + '__square'] = np.where(selected, error ** 2, 0.)
        fields += [model + '__absolute', model + '__square']
    group = ['outer_year', 'get_season', 'calendar_block']
    blocks = loss.groupby(group, sort=True)[fields].sum()
    dates = loss.groupby(group, sort=True).Date.nunique()
    taildates = loss[selected].groupby(group, sort=True).Date.nunique()
    blocks['n_calendar_dates'] = dates
    blocks['n_selected_dates'] = taildates.reindex(blocks.index).fillna(0).astype(int)
    return blocks.reset_index(), fields


def paired_context_ci(frame, target, columns, catalog, days, scope, group, subset):
    if scope == 'annual':
        frame = frame[frame.outer_year.eq(int(group))]
    elif scope == 'season':
        frame = frame[frame.get_season.eq(group)]
    elif scope != 'pooled':
        raise ValueError('CI context not prespecified.')
    mask = np.ones(len(frame), dtype=bool) if subset == 'all' else frame[target].ge(frame.training_P90).to_numpy()
    blocks, fields = block_losses(frame, target, columns, days, mask)
    values = blocks[fields].sum().to_numpy(dtype=float)
    seed_context = hashlib.sha256(f'{target}|{days}|{scope}|{group}|{subset}'.encode()).digest()
    rng = np.random.default_rng(SEED + int.from_bytes(seed_context[:4], 'little'))
    draws = np.zeros((REPEATS, len(fields)), dtype=float)
    draw_hash = hashlib.sha256()
    for _, stratum in blocks.groupby(['outer_year', 'get_season'], sort=True):
        source_values = stratum[fields].to_numpy(dtype=float)
        choices = rng.integers(0, len(stratum), size=(REPEATS, len(stratum)))
        draws += source_values[choices].sum(axis=1)
        draw_hash.update(choices.tobytes())
    dates, positive = int(blocks.n_selected_dates.sum()), int(blocks.n_records.gt(0).sum())
    rows = []
    for pair in catalog.itertuples(index=False):
        if pair.baseline_model not in columns or pair.comparison_model not in columns:
            raise AssertionError('A required comparison model is missing, not optional successful-case scoring.')
        for metric, suffix in [('RMSE', '__square'), ('MAE', '__absolute')]:
            i, j = fields.index(pair.baseline_model + suffix), fields.index(pair.comparison_model + suffix)
            a = values[i] / values[0] if values[0] else np.nan
            b = values[j] / values[0] if values[0] else np.nan
            ad = np.divide(draws[:, i], draws[:, 0], out=np.full(REPEATS, np.nan), where=draws[:, 0] > 0)
            bd = np.divide(draws[:, j], draws[:, 0], out=np.full(REPEATS, np.nan), where=draws[:, 0] > 0)
            if metric == 'RMSE':
                a, b, ad, bd = np.sqrt(a), np.sqrt(b), np.sqrt(ad), np.sqrt(bd)
            valid = (ad - bd)[np.isfinite(ad - bd)]
            supported = positive >= 5 and dates >= 30 and len(valid) >= .95 * REPEATS
            lo, hi = np.quantile(valid, [.025, .975]) if supported else (np.nan, np.nan)
            rows.append({'target': target, 'scope': scope, 'group': group, 'subset': subset,
                         'comparison': pair.comparison, 'baseline_model': pair.baseline_model,
                         'comparison_model': pair.comparison_model, 'metric': metric, 'block_days': days,
                         'repeats': REPEATS, 'n_records': int(values[0]), 'n_dates': dates,
                         'n_blocks': len(blocks), 'n_positive_blocks': positive,
                         'n_zero_count_draws': int(np.sum(draws[:, 0] == 0)), 'valid_draws': len(valid),
                         'CI_supported': supported, 'baseline': a, 'comparison_value': b,
                         'gain_baseline_minus_comparison': a - b, 'gain_lo95': lo, 'gain_hi95': hi,
                         'draw_indices_sha256': draw_hash.hexdigest()})
    return pd.DataFrame(rows), blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    path = freeze_protocol()
    if args.protocol_only:
        print('OPTIMIZATION_EVALUATION_SCIENCE_FROZEN', path, flush=True)
        return
    binding = OUT / '生产结果接口绑定.json'
    if not binding.exists():
        print('WAITING_FOR_FROZEN_PRODUCER_DESCRIPTORS', binding, flush=True)
        return
    raise RuntimeError('Producer adapters must be fixed and audited before the final-evaluation entry point is enabled.')


if __name__ == '__main__':
    main()
