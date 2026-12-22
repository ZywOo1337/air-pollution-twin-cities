"""Gated, observation-first stage-three Changsha case and control screening."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import ROOT, SOURCE, load_records
import screen_changsha_episodes as legacy
import match_changsha_episode_controls as matching

import numpy as np
import pandas as pd


BASE = ROOT / 'outputs/changsha_stage2_stage3_20261111'
OUT = BASE / '第三步个例'
GATE = BASE / '第二步验收gate.json'
OLD = ROOT / 'outputs/changsha_episode_analysis_20261108/个例筛选'
PROTOCOL_NAME = '第三步预冻结协议_v2.json'
KEYS = ['source_excel_row', 'Date', 'Site']
LABELS = {
    'humid_pm': '季内高湿低边界层PM₂.₅相对高值',
    'photo_o3': '季内偏暖强辐射O₃相对高值',
    'compound': 'PM₂.₅与O₃同站同日相对高值',
}
UNUSED_EXPLANATION_COLUMNS = ['O3_SHAP_median', 'RH_SHAP_median', 'pair2phi_median',
                              'pair_positive_fraction']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=native), encoding='utf-8')


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g', date_format='%Y-%m-%d')


def fingerprints():
    files = {
        'source': SOURCE, 'quality_flags': legacy.QC,
        'source_loader': Path(load_records.__code__.co_filename),
        'screen_helper': Path(legacy.__file__), 'matching_helper': Path(matching.__file__),
        'script': Path(__file__), 'old_screen_metadata': OLD / '筛选计算元数据.json',
        'old_all_events': OLD / '全部连续候选过程.csv',
        'old_sensitivity_counts': OLD / '筛选规则敏感性.csv',
        'old_sensitivity_overlaps': OLD / '候选过程敏感性逐项.csv',
    }
    return {name: {'path': str(path.resolve()), 'sha256': digest(path)} for name, path in files.items()}


def protocol(gate):
    return {
        'version': 'stage3-observed-v2-20261111', 'gate_path': str(Path(gate).resolve()),
        'gate_rule': 'The gate must exist and allow_observational_screening must be JSON true.',
        'oof_key_contract': 'gate.oof_keys_path: verified common finite dual-target OOF source keys; '
                            'gate.oof_keys_sha256 is required; exact research-year 2018–2024 source '
                            'keys must match. Relative paths resolve against the new stage root. Optional '
                            'oof_prediction_columns permits explicitly filtering nonfinite/warmup predictions.',
        'input_fingerprints': fingerprints(), 'expected_source_rows': 35646, 'expected_sites': 10,
        'expected_verified_dual_target_oof_rows': 24974,
        'expected_primary_events': 150,
        'expected_primary_category_counts': {'humid_pm': 11, 'photo_o3': 72, 'compound': 67},
        'primary': {'quantile': .75, 'pollutant_reference': 'all original years within Site × season',
                    'weather_reference': 'all original station-day rows within season',
                    'min_observed_sites': 8, 'min_valid_weather_rows': 8,
                    'no_input_flagged_rows_on_date': True, 'station_fraction': .5, 'min_days': 2,
                    'continuity': 'consecutive calendar dates within one research year and season'},
        'category_conditions': {
            'humid_pm': 'PM >= Site-season P75 AND RH >= season P75 AND BLH <= season P25',
            'photo_o3': 'O3 >= Site-season P75 AND T >= season P75 AND SSR >= season P75',
            'compound': 'PM >= Site-season P75 AND O3 >= Site-season P75 at the same station/date'},
        'source_preservation': 'All 35,646 original rows and source identifiers retained; shared weather '
                               'station-day records are not averaged or discarded.',
        'sensitivity': {'reference_modes': ['all_years', 'within_year'],
                        'quantiles': [.7, .75, .8, .9], 'station_fractions': [.5, .6, .7],
                        'durations': [2, 3, 4], 'scenarios': 72,
                        'core_coverage': 'max intersection days / original primary event days',
                        'year_P75_ranking_reference': ['within_year', .75, .5, 2],
                        'P80_ranking_reference': ['all_years', .8, .5, 2]},
        'controls': {
            'maximum_per_event': 2, 'same_research_year_season_duration': True,
            'dominant_regime': 'window mode of daily dominant regime; ties sorted lexically',
            'exclusion': 'Only this case core ±2 days is excluded, not every other event core. '
                         'Other-category observed events may be eligible if all control target rules hold.',
            'target_rule': 'window median target percentile <= .5; compound requires both targets '
                           'and daily compound_fraction <= .2',
            'weather_fields': matching.WEATHER, 'weather_scale': 'IQR of all quality-valid >=8-site '
                             'dates within the same research year and season',
            'distance': 'standardized weather L2 + 1.0 × regime composition L1',
            'strict_caliper': {'weather_L2_max': 2., 'regime_L1_max': 1.},
            'diagnostic_only_relaxed_caliper': {'weather_L2_max': 2.5, 'regime_L1_max': 1.5},
            'two_controls': 'control cores do not overlap; no automatic relaxation; explicit no_match'},
        'recommendation': {
            'eligibility': 'complete actual dual-target OOF core coverage AND within-year P75 '
                           'max_core_coverage >= .5 AND at least one strict control',
            'maximum_recommended_per_category': 2, 'maximum_backup_per_category': 2,
            'sorting': ['priority_tier ascending', 'within_year_P75_core_coverage descending',
                        'P80_core_coverage descending', 'n_controls_strict descending',
                        'days descending', 'mean_support_fraction descending', 'start ascending'],
            'separation': 'Both cores expanded by ±2 days must not intersect within a category; '
                          'backup cores also avoid recommendations and each other.',
            'cross_category_overlap': 'Allowed and explicitly identified; no fixed seasonal quota',
            'not_used': ['SHAP direction or magnitude', 'model error or R2',
                         'unverified hourly/emission/chemical-boundary availability']},
        'P90': 'Separate observed-condition table under both references, not a quota or prerequisite; '
               'all-years humid_pm count expected 0 and within-year count expected 1 are checked.',
        'model_diagnostics': 'Root may join model diagnostics later. No SHAP files are loaded here.',
        'preparation_window': 'core start minus 4 days to core end plus 2 days is a data-check window, '
                              'not a demonstrated sufficient chemistry spin-up.',
        'simulations_executed': False, 'concentration_units_and_O3_aggregation': 'pending confirmation',
    }


def check_protocol(out, gate):
    path = out / PROTOCOL_NAME
    if not path.exists():
        raise ValueError('Write --protocol-only before any actual screening.')
    saved = json.loads(path.read_text(encoding='utf-8'))
    if saved != protocol(gate):
        raise ValueError('Frozen protocol or input/helper hashes changed; no screening was performed.')
    return saved


def read_gate(gate, source_hash):
    gate = Path(gate)
    if not gate.exists():
        raise ValueError('Stage-two acceptance gate is absent; observation screening is blocked.')
    state = json.loads(gate.read_text(encoding='utf-8'))
    if state.get('allow_observational_screening') is not True:
        raise ValueError('Stage-two gate does not explicitly allow observation screening.')
    if 'source_sha256' in state and state['source_sha256'] != source_hash:
        raise ValueError('Stage-two gate refers to a different source.')
    supplied = state.get('oof_keys_path')
    if not supplied:
        raise ValueError('The acceptance gate must supply oof_keys_path.')
    path = Path(supplied)
    path = path if path.is_absolute() else BASE / path
    if not path.is_file():
        raise ValueError('The accepted dual-target OOF-key file is absent.')
    if not state.get('oof_keys_sha256'):
        raise ValueError('The acceptance gate must freeze oof_keys_sha256.')
    if state['oof_keys_sha256'] != digest(path):
        raise ValueError('The accepted OOF-key file fingerprint changed.')
    return state, path.resolve(), digest(gate)


def read_source_and_oof(oof_path, gate):
    data = load_records(SOURCE)
    qc = pd.read_csv(legacy.QC)
    if qc.source_excel_row.duplicated().any() or not set(qc.source_excel_row).issubset(data.source_excel_row):
        raise ValueError('Quality flags must identify distinct existing source rows.')
    data['input_flag'] = data.source_excel_row.isin(qc.source_excel_row)
    data['valid_weather'] = data.Day_RH.between(0, 100) & data.Day_BLH.gt(0) & data.Day_SSR.ge(0)
    data['valid_weather'] &= np.isfinite(data[legacy.VARIABLES]).all(axis=1)
    oof = pd.read_csv(oof_path, parse_dates=['Date'], float_precision='round_trip')
    if not set(KEYS).issubset(oof) or oof.source_excel_row.duplicated().any():
        raise ValueError('OOF keys must contain unique source_excel_row, Date and Site.')
    if not set(oof.source_excel_row).issubset(data.source_excel_row):
        raise ValueError('OOF keys contain unknown source rows.')
    expected = data.set_index('source_excel_row').loc[oof.source_excel_row].reset_index()
    pd.testing.assert_frame_equal(oof[KEYS].reset_index(drop=True), expected[KEYS], check_dtype=False)
    columns = gate.get('oof_prediction_columns', [])
    if columns:
        if len(columns) != 2 or not set(columns).issubset(oof):
            raise ValueError('Exactly two explicit target prediction columns are required when provided.')
        oof = oof.loc[np.isfinite(oof[columns].to_numpy(dtype=float)).all(axis=1)]
    if len(oof) != 24974:
        raise ValueError('The verified dual-target complete OOF file must retain all 24,974 original keys.')
    fixed = data.loc[data.custom_year.between(2018, 2024), KEYS]
    pd.testing.assert_frame_equal(
        oof[KEYS].sort_values('source_excel_row').reset_index(drop=True),
        fixed.sort_values('source_excel_row').reset_index(drop=True), check_dtype=False)
    data['has_dual_target_oof'] = data.source_excel_row.isin(oof.source_excel_row)
    # Pure legacy summary/event helpers expect these columns. They are deliberately
    # missing placeholders, never loaded from SHAP and removed from every output.
    for name in ['O3_SHAP', 'RH_SHAP', 'pair2phi']:
        data[name] = np.nan
    return data, oof


def observed_daily(flagged):
    return legacy.daily_summary(flagged).drop(columns=UNUSED_EXPLANATION_COLUMNS, errors='ignore')


def observed_events(daily, fraction=.5, min_days=2, quantile=.75, mode='all_years'):
    # Event helper's unused explanation fields remain NaN and never affect flags,
    # interval formation, rank, peak date, or subsequent recommendation ordering.
    compatible = daily.copy()
    for column in ['O3_SHAP_median', 'RH_SHAP_median', 'pair2phi_median']:
        compatible[column] = np.nan
    result = legacy.events_from_daily(compatible, fraction, min_days, quantile, mode)
    return result.drop(columns=UNUSED_EXPLANATION_COLUMNS, errors='ignore')


def recompute_sensitivity(data, primary):
    settings, overlaps, p90_parts = [], [], []
    p90_counts = []
    for mode, quantile in itertools.product(['all_years', 'within_year'], [.7, .75, .8, .9]):
        daily = observed_daily(legacy.flag_records(data, quantile, mode))
        for fraction, duration in itertools.product([.5, .6, .7], [2, 3, 4]):
            events = observed_events(daily, fraction, duration, quantile, mode)
            for category in LABELS:
                part = events[events.category.eq(category)] if not events.empty else events
                settings.append({'reference_mode': mode, 'quantile': quantile,
                                 'station_fraction': fraction, 'min_days': duration, 'category': category,
                                 'n_events': len(part), 'n_core_dates': int(part.days.sum()) if len(part) else 0})
            for event in primary.itertuples(index=False):
                candidates = events[events.category.eq(event.category)] if not events.empty else events
                coverage = max((max(0, (min(event.end, row.end) - max(event.start, row.start)).days + 1)
                                / event.days for row in candidates.itertuples(index=False)), default=0.)
                overlaps.append({'event_id': event.event_id, 'reference_mode': mode, 'quantile': quantile,
                                 'station_fraction': fraction, 'min_days': duration,
                                 'max_core_coverage': coverage, 'retained_half_core': coverage >= .5})
            if quantile == .9 and fraction == .5 and duration == 2:
                diagnostic = events.copy()
                if len(diagnostic):
                    diagnostic['base_event_id'] = diagnostic.event_id
                    diagnostic['event_id'] = 'P90-' + mode + '-' + diagnostic.event_id
                p90_parts.append(diagnostic)
                for category in LABELS:
                    p90_counts.append({'reference_mode': mode, 'category': category,
                                       'n_events': int(diagnostic.category.eq(category).sum()) if len(diagnostic) else 0})
    return (pd.DataFrame(settings), pd.DataFrame(overlaps),
            pd.concat(p90_parts, ignore_index=True), pd.DataFrame(p90_counts))


def choose_disjoint(candidates, count=2):
    chosen = []
    for row in candidates:
        if not any(row['control_start'] <= other['control_end'] and
                   row['control_end'] >= other['control_start'] for other in chosen):
            chosen.append(row)
        if len(chosen) >= count:
            break
    return chosen


def all_event_controls(daily, events):
    matched, diagnostics, counts = [], [], []
    for event in events.itertuples(index=False):
        forbidden = set(pd.date_range(event.start - pd.Timedelta(days=2), event.end + pd.Timedelta(days=2)))
        candidates, failure = matching._matching_candidates(daily, event, forbidden)
        for row in candidates:
            row['strict_caliper_pass'] = row['weather_distance'] <= 2. and row['regime_composition_L1'] <= 1.
            row['relaxed_caliper_pass'] = row['weather_distance'] <= 2.5 and row['regime_composition_L1'] <= 1.5
            for name in matching.WEATHER[event.category]:
                row['delta_IQR_' + name] = (row['control_' + name] - row['case_' + name]) / row['scale_IQR_' + name]
        strict = choose_disjoint([row for row in candidates if row['strict_caliper_pass']])
        relaxed = choose_disjoint([row for row in candidates if row['relaxed_caliper_pass']])
        for row in candidates:
            row['chosen_strict'] = any(row['control_start'] == item['control_start'] for item in strict)
            diagnostics.append({**matching._base_fields(event), **row})
        for rank in [1, 2]:
            row = strict[rank - 1] if rank <= len(strict) else {
                'match_status': 'no_match',
                'reason': failure or ('固定低目标与天气/类别caliper条件下无可用对照'
                                      if not strict else '无法找到不与第一个对照重叠的第二个严格对照')}
            matched.append({**matching._base_fields(event), 'match_rank': rank,
                            'uncaliper_candidate_windows': len(candidates), **row})
        counts.append({'event_id': event.event_id, 'n_controls_strict': len(strict),
                       'n_controls_relaxed_diagnostic': len(relaxed),
                       'n_uncaliper_candidate_windows': len(candidates),
                       'n_strict_candidate_windows': sum(row['strict_caliper_pass'] for row in candidates),
                       'n_relaxed_candidate_windows': sum(row['relaxed_caliper_pass'] for row in candidates),
                       'no_match_reason': '' if strict else failure or '固定条件与严格caliper下无对照'})
    diagnostic_table = pd.DataFrame(diagnostics) if diagnostics else pd.DataFrame(columns=[
        'event_id', 'category', 'control_start', 'control_end', 'weather_distance',
        'regime_composition_L1', 'strict_caliper_pass', 'relaxed_caliper_pass', 'chosen_strict'])
    return pd.DataFrame(matched), diagnostic_table, pd.DataFrame(counts)


def padded_overlap(left, right, pad=2):
    delta = pd.Timedelta(days=pad)
    return left.start - delta <= right.end + delta and left.end + delta >= right.start - delta


def qualify_and_select(events, data, overlaps, control_counts):
    result = events.merge(control_counts, on='event_id', validate='one_to_one')
    for mode, quantile, name in [('within_year', .75, 'within_year_P75_core_coverage'),
                                 ('all_years', .8, 'P80_core_coverage')]:
        chosen = overlaps[overlaps.reference_mode.eq(mode) & overlaps['quantile'].eq(quantile)
                          & overlaps.station_fraction.eq(.5) & overlaps.min_days.eq(2)]
        result[name] = result.event_id.map(chosen.set_index('event_id').max_core_coverage)
    for index, event in result.iterrows():
        core = data[data.Date.between(event.start, event.end)]
        result.loc[index, 'n_core_records'] = len(core)
        result.loc[index, 'n_core_oof_records'] = int(core.has_dual_target_oof.sum())
        result.loc[index, 'core_oof_record_fraction'] = core.has_dual_target_oof.mean()
    result['oof_complete'] = result.n_core_records.eq(result.n_core_oof_records)
    result['within_year_P75_supported'] = result.within_year_P75_core_coverage.ge(.5)
    result['has_strict_control'] = result.n_controls_strict.ge(1)
    result['eligible_recommendation'] = result.oof_complete & result.within_year_P75_supported & result.has_strict_control
    result['priority_tier'] = np.select(
        [result.eligible_recommendation, result.oof_complete & result.has_strict_control,
         result.oof_complete, result.has_strict_control], [0, 1, 2, 3], default=4)
    sorting = ['category', 'priority_tier', 'within_year_P75_core_coverage', 'P80_core_coverage',
               'n_controls_strict', 'days', 'mean_support_fraction', 'start']
    result = result.sort_values(sorting, ascending=[True, True, False, False, False, False, False, True],
                                kind='stable').reset_index(drop=True)
    result['priority_rank'] = result.groupby('category').cumcount() + 1
    result['original_observation_rank'] = result['rank']
    result['selection_status'] = 'not_selected'
    result['selection_reason'] = ''
    for category in LABELS:
        accepted = []
        for index, event in result[result.category.eq(category)].iterrows():
            failures = []
            if not event.oof_complete:
                failures.append('核心双目标OOF未完整覆盖')
            if not event.within_year_P75_supported:
                failures.append('年内P75连续过程覆盖不足原核心一半')
            if not event.has_strict_control:
                failures.append('无严格匹配对照')
            if failures:
                result.loc[index, 'selection_reason'] = '；'.join(failures)
                continue
            overlaps_ids = [item.event_id for item in accepted if padded_overlap(event, item)]
            if overlaps_ids:
                result.loc[index, 'selection_reason'] = '同类核心±2日与更高优先级过程重叠：' + '|'.join(overlaps_ids)
                continue
            status = 'recommended' if len(accepted) < 2 else 'backup' if len(accepted) < 4 else 'not_selected'
            if status == 'not_selected':
                result.loc[index, 'selection_reason'] = '固定每类最多2推荐与2候补名额已满'
                continue
            result.loc[index, 'selection_status'] = status
            result.loc[index, 'selection_reason'] = '满足预冻结资格，按观测/核心覆盖/严格对照优先级排序'
            accepted.append(event)
    chosen = result[result.selection_status.ne('not_selected')]
    for index, event in result.iterrows():
        other = chosen[chosen.category.ne(event.category)]
        result.loc[index, 'cross_category_core_overlap_ids'] = '|'.join(
            row.event_id for row in other.itertuples(index=False)
            if event.start <= row.end and event.end >= row.start)
        result.loc[index, 'cross_category_buffer_overlap_ids'] = '|'.join(
            row.event_id for row in other.itertuples(index=False) if padded_overlap(event, row))
    result['category_label'] = result.category.map(LABELS)
    return result


def preparation_and_interface(events):
    chosen = events[events.selection_status.ne('not_selected')].copy()
    preparation = matching.preparation_table(chosen)
    if len(preparation):
        preparation = preparation.merge(chosen[['event_id', 'selection_status', 'priority_rank',
                                                 'original_observation_rank']],
                                          on='event_id', validate='one_to_one')
    interface = events[['event_id', 'category', 'start', 'end', 'days', 'selection_status',
                        'n_core_records', 'n_core_oof_records', 'core_oof_record_fraction', 'oof_complete',
                        'within_year_P75_core_coverage', 'P80_core_coverage', 'n_controls_strict']].copy()
    interface['model_diagnostics_status'] = '待根任务按原键关联双目标OOF诊断；此表不含SHAP或误差择选'
    interface['hourly_data_status'] = '待补'
    interface['emissions_status'] = '待补'
    interface['chemical_boundary_status'] = '待补'
    return preparation, interface


def run(out=OUT, gate=GATE, protocol_only=False):
    out, gate = Path(out), Path(gate)
    out.mkdir(parents=True, exist_ok=True)
    if protocol_only:
        if (out / '第三步计算元数据_v2.json').exists():
            raise ValueError('Completed screening exists; do not overwrite its frozen protocol.')
        save_json(out / PROTOCOL_NAME, protocol(gate))
        print('STAGE3_PROTOCOL_ONLY_READY', out / PROTOCOL_NAME, 'GATE', gate, flush=True)
        return
    started = perf_counter()
    frozen = check_protocol(out, gate)
    accepted, oof_path, gate_hash = read_gate(gate, frozen['input_fingerprints']['source']['sha256'])
    if (out / '第三步计算元数据_v2.json').exists():
        raise ValueError('This version already completed; preserve its output rather than overwrite it.')
    oof_hash = digest(oof_path)
    data, oof = read_source_and_oof(oof_path, accepted)
    flagged = legacy.flag_records(data)
    daily = observed_daily(flagged)
    for category in LABELS:
        daily[category + '_qualifies'] = daily.n_sites.ge(8) & daily.quality_ok & daily[category + '_fraction'].ge(.5)
    events = observed_events(daily)
    old_meta = json.loads((OLD / '筛选计算元数据.json').read_text(encoding='utf-8'))
    if old_meta['source_sha256'] != frozen['input_fingerprints']['source']['sha256']:
        raise ValueError('The old screening used a different original source.')
    if len(events) != 150 or events.groupby('category').size().to_dict() != frozen['expected_primary_category_counts']:
        raise ValueError('Recomputed primary events do not reproduce the original 150 processes.')
    old_events = pd.read_csv(OLD / '全部连续候选过程.csv', parse_dates=['start', 'end', 'peak_date'])
    check_columns = ['event_id', 'category', 'start', 'end', 'days', 'get_season', 'custom_year', 'dominant_regime']
    pd.testing.assert_frame_equal(events[check_columns], old_events[check_columns], check_dtype=False)
    scenarios, overlaps, p90, p90_counts = recompute_sensitivity(data, events)
    if len(scenarios) != 216 or len(overlaps) != 150 * 72:
        raise ValueError('Expected all 72 sensitivity scenarios, three category counts and every original event.')
    old_scenarios = pd.read_csv(OLD / '筛选规则敏感性.csv')
    pd.testing.assert_frame_equal(scenarios, old_scenarios, check_dtype=False)
    old_overlaps = pd.read_csv(OLD / '候选过程敏感性逐项.csv')
    pd.testing.assert_frame_equal(overlaps, old_overlaps, check_dtype=False, rtol=1e-8, atol=1e-10)
    humid_counts = p90_counts[p90_counts.category.eq('humid_pm')].set_index('reference_mode').n_events
    if humid_counts.to_dict() != {'all_years': 0, 'within_year': 1}:
        raise ValueError('The separate P90 humid-PM scarcity diagnostic no longer reproduces 0/1 events.')
    matches, matching_diagnostic, control_counts = all_event_controls(daily, events)
    final = qualify_and_select(events, data, overlaps, control_counts)
    recommended = final[final.selection_status.eq('recommended')].copy()
    backup = final[final.selection_status.eq('backup')].copy()
    preparation, interface = preparation_and_interface(final)
    summary = overlaps.groupby(['event_id', 'reference_mode']).agg(
        n_scenarios=('retained_half_core', 'size'), retained_scenarios=('retained_half_core', 'sum'),
        mean_core_coverage=('max_core_coverage', 'mean')).reset_index()
    station_rows = flagged.drop(columns=['O3_SHAP', 'RH_SHAP', 'pair2phi'], errors='ignore')
    if len(station_rows) != 35646 or not station_rows.source_excel_row.equals(data.source_excel_row):
        raise ValueError('Every original station-day row must be preserved in order.')
    tables = {
        '逐站逐日判定.csv': station_rows, '逐日个例判定.csv': daily,
        '全部连续候选过程.csv': events, '全部过程资格与优先级.csv': final,
        '全部过程_严格匹配对照.csv': matches, '匹配对照窗口诊断.csv': matching_diagnostic,
        '推荐模拟候选.csv': recommended, '候补模拟候选.csv': backup,
        '筛选规则敏感性.csv': scenarios, '候选过程敏感性逐项.csv': overlaps,
        '候选过程敏感性汇总.csv': summary, '极端P90连续过程.csv': p90,
        'P90事件计数.csv': p90_counts, '百分位参考阈值.csv': legacy.threshold_table(data),
        '模型诊断接口清单.csv': interface, 'WRF-Chem资料准备清单.csv': preparation,
    }
    # Check the gate and all fixed source/helper fingerprints again before committing results.
    if digest(gate) != gate_hash or digest(oof_path) != oof_hash or protocol(gate) != frozen:
        raise ValueError('A gate, verified OOF file, original source or helper changed during computation.')
    for name, table in tables.items():
        save_csv(table, out / name)
    save_json(out / '第三步计算元数据_v2.json', {
        'protocol_sha256': digest(out / PROTOCOL_NAME), 'gate_path': str(gate.resolve()),
        'gate_sha256': gate_hash, 'gate_allow_observational_screening': True,
        'verified_oof_path': str(oof_path), 'verified_oof_sha256': oof_hash,
        'verified_oof_records': len(oof), 'source_sha256': digest(SOURCE),
        'source_records': len(data), 'source_sites': data.Site.nunique(), 'source_dates': data.Date.nunique(),
        'all_source_keys_preserved': True, 'primary_events': len(events), 'sensitivity_scenarios': 72,
        'primary_event_boundaries_reproduced': True, 'original_72_sensitivity_reproduced': True,
        'events_with_strict_control': int(final.n_controls_strict.ge(1).sum()),
        'events_eligible_recommendation': int(final.eligible_recommendation.sum()),
        'recommended_by_category': recommended.category.value_counts().to_dict(),
        'backup_by_category': backup.category.value_counts().to_dict(),
        'selection_uses_SHAP_or_model_errors': False, 'cross_event_controls_allowed': True,
        'automatic_caliper_relaxation': False, 'actual_WRF_runs': 0,
        'input_fingerprints': frozen['input_fingerprints'],
        'output_sha256': {name: digest(out / name) for name in tables},
        'elapsed_seconds': perf_counter() - started,
    })
    print('STAGE3_V2_COMPLETE', len(data), 'rows', len(events), 'events',
          len(recommended), 'recommended', len(backup), 'backup', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--gate', type=Path, default=GATE)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    run(args.out, args.gate, args.protocol_only)
