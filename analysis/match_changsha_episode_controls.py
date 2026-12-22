"""Match exploratory Changsha episode controls and list future simulation inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / 'outputs' / 'changsha_episode_analysis_20261108' / '个例筛选'
WEATHER = {
    'humid_pm': ['ws_median', 'BLH_median', 'T_median', 'SSR_median'],
    'photo_o3': ['ws_median', 'BLH_median', 'RH_median'],
    'compound': ['ws_median', 'BLH_median', 'T_median', 'RH_median'],
}
TARGETS = {
    'humid_pm': ['PM_percentile_median'],
    'photo_o3': ['O3_percentile_median'],
    'compound': ['PM_percentile_median', 'O3_percentile_median'],
}
DAILY_COLUMNS = [
    'Date', 'get_season', 'custom_year', 'n_sites', 'quality_ok',
    'PM_percentile_median', 'O3_percentile_median', 'RH_median', 'BLH_median',
    'ws_median', 'T_median', 'SSR_median', 'dominant_regime',
    'compound_fraction', 'humid_pm_fraction', 'photo_o3_fraction',
]
EVENT_COLUMNS = ['event_id', 'category', 'start', 'end', 'days', 'peak_date', 'dominant_regime', 'rank']
DESIGN_NOTE = '探索性匹配，仅控制所列天气条件；排放、前体物和输送历史仍需核查。'
REGIME_NOTE = '事件与对照窗口的最常见逐日气象类别相同；类别组成L1距离以1倍权重加入匹配距离。'


def read_inputs(folder):
    daily = pd.read_csv(folder / '逐日个例判定.csv', parse_dates=['Date'])
    events = pd.read_csv(folder / '推荐模拟候选.csv', parse_dates=['start', 'end', 'peak_date'])
    for frame, columns in [(daily, DAILY_COLUMNS), (events, EVENT_COLUMNS)]:
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}')
    daily = daily.sort_values('Date', kind='stable').reset_index(drop=True)
    if daily.Date.isna().any() or daily.Date.duplicated().any():
        raise ValueError('Expected one valid row per calendar date.')
    quality = daily.quality_ok.astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if quality.isna().any():
        raise ValueError('quality_ok must contain explicit boolean values.')
    daily['quality_ok'] = quality
    if events.event_id.duplicated().any() or not events.category.isin(WEATHER).all():
        raise ValueError('Expected distinct event identifiers and known event categories.')
    if events[['start', 'end', 'peak_date', 'dominant_regime']].isna().any().any():
        raise ValueError('Event dates and dominant regimes must be present.')
    duration = (events.end - events.start).dt.days + 1
    if not duration.eq(events.days).all() or duration.lt(1).any():
        raise ValueError('Event days must equal the inclusive consecutive calendar duration.')
    return daily, events


def _base_fields(event):
    return {
        'event_id': event.event_id, 'category': event.category, 'event_rank': event.rank,
        'event_start': event.start, 'event_end': event.end, 'event_days': int(event.days),
        'event_peak_date': event.peak_date, 'event_dominant_regime': event.dominant_regime,
        'event_regime_persistence': float(getattr(event, 'regime_persistence', np.nan)),
        'regime_rule': REGIME_NOTE, 'design_note': DESIGN_NOTE,
    }


def _matching_candidates(daily, event, forbidden):
    """Return ranked windows passing all fixed matching conditions."""
    calendar = pd.date_range(event.start, event.end, freq='D')
    indexed = daily.set_index('Date', drop=False)
    if not calendar.isin(indexed.index).all():
        return [], '推荐事件核心日期资料不完整'
    case = indexed.loc[calendar]
    if not (case.quality_ok & case.n_sites.ge(8)).all():
        return [], '推荐事件核心含质量未达标或不足8站日期'
    if case.get_season.nunique() != 1 or case.custom_year.nunique() != 1:
        return [], '推荐事件跨研究年或季节，无法按固定层匹配'
    if case.dominant_regime.mode().iloc[0] != event.dominant_regime:
        return [], '推荐事件主导类别与逐日表的窗口众数不一致'
    case_composition = case.dominant_regime.value_counts(normalize=True)
    season, research_year = case.get_season.iloc[0], case.custom_year.iloc[0]
    stratum = daily[daily.get_season.eq(season) & daily.custom_year.eq(research_year)]
    valid = stratum[stratum.quality_ok & stratum.n_sites.ge(8)]
    fields = WEATHER[event.category]
    iqr = valid[fields].quantile(.75) - valid[fields].quantile(.25)
    case_weather = case[fields].median()
    if not np.isfinite(iqr).all() or iqr.le(0).any():
        return [], '同研究年同季节的匹配天气变量存在零或无效四分位距'
    if not np.isfinite(case[fields].to_numpy()).all():
        return [], '推荐事件匹配天气变量含缺失或非有限值'

    valid = valid[~valid.Date.isin(forbidden)].set_index('Date', drop=False)
    candidates = []
    for start in valid.index:
        dates = pd.date_range(start, periods=int(event.days), freq='D')
        if not dates.isin(valid.index).all():
            continue
        window = valid.loc[dates]
        if window.dominant_regime.mode().iloc[0] != event.dominant_regime:
            continue
        targets = window[TARGETS[event.category]]
        if not np.isfinite(targets.to_numpy()).all() or not targets.median().le(.5).all():
            continue
        if event.category == 'compound' and not window.compound_fraction.le(.2).all():
            continue
        weather = window[fields]
        if not np.isfinite(weather.to_numpy()).all():
            continue
        weather_distance = float(np.linalg.norm(((weather.median() - case_weather) / iqr).to_numpy()))
        control_composition = window.dominant_regime.value_counts(normalize=True)
        class_difference = case_composition.subtract(control_composition, fill_value=0)
        composition_distance = float(class_difference.abs().sum())
        result = {
            'match_status': 'matched', 'reason': '满足固定条件，按天气距离与类别组成L1距离之和排序',
            'get_season': season, 'custom_year': research_year,
            'control_start': dates[0], 'control_end': dates[-1], 'control_days': len(dates),
            'control_min_sites': int(window.n_sites.min()), 'weather_distance': weather_distance,
            'regime_composition_L1': composition_distance, 'regime_composition_weight': 1.,
            'matching_distance': weather_distance + composition_distance,
            'event_regime_persistence': float(case_composition.loc[event.dominant_regime]),
            'control_regime_persistence': float(control_composition.loc[event.dominant_regime]),
            'event_regime_composition': json.dumps(case_composition.to_dict(), sort_keys=True),
            'control_regime_composition': json.dumps(control_composition.to_dict(), sort_keys=True),
            'matched_weather_fields': ','.join(fields),
            'iqr_reference': '同研究年同季节质量达标且至少8站的所有日期',
            'control_PM_percentile_median': window.PM_percentile_median.median(),
            'control_O3_percentile_median': window.O3_percentile_median.median(),
            'control_compound_fraction_max': window.compound_fraction.max(),
            'target_rule': '目标污染物的窗口百分位中位数≤0.5',
        }
        if event.category == 'compound':
            result['target_rule'] += '，且每日双高站点比例≤0.2'
        for name in fields:
            result['case_' + name] = case_weather[name]
            result['control_' + name] = weather[name].median()
            result['scale_IQR_' + name] = iqr[name]
        candidates.append(result)
    return sorted(candidates, key=lambda row: (row['matching_distance'], row['control_start'])), ''


def match_controls(daily, events):
    """Select at most two mutually disjoint controls for each recommended event."""
    forbidden = set()
    for event in events.itertuples(index=False):
        forbidden.update(pd.date_range(event.start - pd.Timedelta(days=2), event.end + pd.Timedelta(days=2)))
    results = []
    for event in events.itertuples(index=False):
        candidates, failure = _matching_candidates(daily, event, forbidden)
        chosen = []
        for candidate in candidates:
            overlap = any(
                candidate['control_start'] <= previous['control_end']
                and candidate['control_end'] >= previous['control_start']
                for previous in chosen
            )
            if not overlap:
                chosen.append(candidate)
            if len(chosen) == 2:
                break
        for rank in (1, 2):
            selected = chosen[rank - 1] if len(chosen) >= rank else {
                'match_status': 'no_match',
                'reason': failure or (
                    '固定条件下无同日数连续对照窗口' if not candidates
                    else '其余合格窗口与首个对照重叠，无法得到第二个独立对照'
                ),
            }
            results.append({**_base_fields(event), 'match_rank': rank,
                            'eligible_windows': len(candidates), **selected})
    return pd.DataFrame(results, columns=None if results else [
        'event_id', 'category', 'match_rank', 'match_status', 'reason',
    ])


def preparation_table(events):
    rows = []
    for event in events.itertuples(index=False):
        rows.append({
            **_base_fields(event),
            'data_check_start': event.start - pd.Timedelta(days=4),
            'data_check_end': event.end + pd.Timedelta(days=2),
            'window_note': '核心前4日至结束后2日为候选资料核查窗；最终预热与正式分析时段待配置确定。',
            'native_pollutant_units_status': '待补',
            'native_ozone_aggregation_status': '待补',
            'native_RH_radiation_definition_status': '待补',
            'hourly_observations_status': '待补',
            'met_initial_boundary_status': '待补',
            'chem_initial_boundary_status': '待补',
            'emissions_year_species_status': '待补',
            'domain_grid_status': '待补',
            'chemistry_radiation_configuration_status': '待补',
            'evaluation_observations_status': '待补',
            'time_zone_and_hourly_alignment_status': '待补',
            'simulation_execution_status': '候选，尚待资料与配置核查',
        })
    return pd.DataFrame(rows, columns=None if rows else [
        'event_id', 'category', 'event_start', 'event_end', 'data_check_start', 'data_check_end',
    ])


def run(input_dir, out):
    daily, events = read_inputs(input_dir)
    matches = match_controls(daily, events)
    preparation = preparation_table(events)
    out.mkdir(parents=True, exist_ok=True)
    for frame, name in [(matches, '匹配对照.csv'), (preparation, 'WRF-Chem资料准备清单.csv')]:
        frame.to_csv(out / name, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d', float_format='%.8g')
    print('EPISODE_CONTROLS_READY', len(events), 'events',
          matches.match_status.value_counts().to_dict(), out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run(args.input_dir, args.out or args.input_dir)
