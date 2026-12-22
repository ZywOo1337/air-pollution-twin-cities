"""Run separate P90 and humid concurrent-enhancement episode diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path

from screen_changsha_episodes import (
    OUT, QC, SOURCE, daily_summary, events_from_daily, flag_records, read_inputs, write_csv,
)

import pandas as pd


QUANTILES = [.70, .75, .80, .90]
MODES = ['all_years', 'within_year']
LABEL = '高湿PM₂.₅与O₃同站同日并发增强（诊断）'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(out):
    original_files = [
        OUT / '逐站逐日判定.csv', OUT / '逐日个例判定.csv',
        OUT / '全部连续候选过程.csv', OUT / '推荐模拟候选.csv',
    ]
    original_hashes = {str(path): digest(path) for path in original_files}
    primary_columns = pd.read_csv(OUT / '全部连续候选过程.csv', nrows=0).columns.tolist()
    out.mkdir(parents=True, exist_ok=True)
    rules = {
        'scope': 'Separate exploratory observed-condition diagnostics using the existing screening functions.',
        'primary_candidate_list': str(OUT / '全部连续候选过程.csv'),
        'primary_recommendation_list': str(OUT / '推荐模拟候选.csv'),
        'percentile_reference_modes': {
            'all_years': 'Pollutant thresholds within station and season over all original years.',
            'within_year': 'Pollutant thresholds within station, research year and season.',
        },
        'weather_reference': 'All original records within each season in both reference modes.',
        'P90_conditions': {
            'humid_pm': 'Same station and date PM >= P90, RH >= seasonal P90 and BLH <= seasonal P10.',
            'photo_o3': 'Same station and date O3 >= P90, temperature >= seasonal P90 and SSR >= seasonal P90.',
            'compound': 'Same station and date PM >= P90 and O3 >= P90.',
        },
        'humid_concurrent_condition': 'Same station and date PM >= pollutant Pq, O3 >= pollutant Pq '
                                      'and RH >= seasonal Pq, with q in .70/.75/.80/.90.',
        'source_quality': 'Retain the original records. Qualifying dates require at least eight observed '
                          'stations, at least eight valid-weather rows and no source-verification flags.',
        'station_fraction': .5, 'consecutive_days': 2,
        'continuity': 'Consecutive calendar dates within the same season and research year.',
        'diagnostic_count_definitions': {
            'nqualifyingdays': 'All qualifying dates, including isolated dates.',
            'nevents': 'Continuous runs of at least two qualifying dates.',
            'nstationrows': 'Original station-day rows satisfying the humid concurrent condition on qualifying dates.',
            'nallstationrows': 'All observed original station-day rows on qualifying dates.',
        },
        'interpretation': 'Relative observed enhancements support candidate screening. Chemical mechanisms '
                          'and pollutant measurement units require independent evidence.',
    }
    (out / '极端与高湿并发诊断规则.json').write_text(
        json.dumps(rules, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    data, metadata = read_inputs()
    if digest(SOURCE) != metadata['source_sha256']:
        raise ValueError('Source SHA256 does not match the full-model metadata')
    extreme, humid_events, diagnostics = [], [], []
    for mode in MODES:
        for quantile in QUANTILES:
            flagged = flag_records(data, quantile=quantile, mode=mode)
            daily = daily_summary(flagged)
            if quantile == .90:
                p90 = events_from_daily(
                    daily, fraction=.5, min_days=2, quantile=quantile, mode=mode
                ).reindex(columns=primary_columns)
                p90['base_event_id'] = p90.event_id
                p90['event_id'] = 'P90-' + mode + '-' + p90.event_id.astype(str)
                extreme.append(p90)
                print('EXTREME_P90', mode, p90.category.value_counts().to_dict(), flush=True)

            target_daily = daily.copy()
            target_daily['compound_fraction'] = daily.humid_compound_fraction
            candidates = events_from_daily(
                target_daily, fraction=.5, min_days=2, quantile=quantile, mode=mode
            ).reindex(columns=primary_columns)
            selected = candidates.loc[candidates.category.eq('compound')].copy()
            selected['base_event_id'] = selected.event_id
            selected['event_id'] = (
                f'HC-q{int(round(100 * quantile))}-' + mode + '-' + selected.event_id.astype(str)
            )
            selected['category'] = 'humid_compound_diagnostic'
            selected['category_label'] = LABEL
            for index, event in selected.iterrows():
                original_core = daily.loc[daily.Date.between(event.start, event.end)]
                selected.loc[index, 'compound_fraction_mean'] = original_core.compound_fraction.mean()
            humid_events.append(selected)

            qualifying = (
                daily.n_sites.ge(8) & daily.quality_ok & daily.humid_compound_fraction.ge(.5)
            )
            dates = daily.loc[qualifying, 'Date']
            qualifying_rows = flagged.Date.isin(dates)
            continuous_dates = pd.DatetimeIndex([])
            for event in selected.itertuples():
                continuous_dates = continuous_dates.union(pd.date_range(event.start, event.end))
            core_rows = flagged.Date.isin(continuous_dates)
            diagnostics.append({
                'reference_mode': mode, 'quantile': quantile, 'station_fraction': .5, 'min_days': 2,
                'nqualifyingdays': int(qualifying.sum()), 'nevents': len(selected),
                'nstationrows': int((qualifying_rows & flagged.humid_compound).sum()),
                'nallstationrows': int(qualifying_rows.sum()),
                'ncontinuous_core_days': len(continuous_dates),
                'ncontinuous_support_stationrows': int((core_rows & flagged.humid_compound).sum()),
                'ncontinuous_all_stationrows': int(core_rows.sum()),
                'qualifying_dates': '|'.join(dates.dt.strftime('%Y-%m-%d')),
            })
            print('HUMID_CONCURRENT', mode, quantile, 'dates', int(qualifying.sum()),
                  'events', len(selected), flush=True)

    outputs = {
        '极端P90连续过程.csv': pd.concat(extreme, ignore_index=True),
        '高湿并发增强诊断.csv': pd.DataFrame(diagnostics),
        '高湿并发增强连续过程.csv': pd.concat(humid_events, ignore_index=True),
    }
    for filename, table in outputs.items():
        write_csv(table, out / filename)
    if any(digest(Path(path)) != checksum for path, checksum in original_hashes.items()):
        raise ValueError('An original primary screening output changed during the diagnostic run')
    result = {
        'source': str(SOURCE.resolve()), 'source_sha256': metadata['source_sha256'],
        'source_records': len(data), 'quality_flags': str(QC.resolve()),
        'quality_flags_sha256': digest(QC),
        'screening_script_sha256': digest(Path(__file__).with_name('screen_changsha_episodes.py')),
        'diagnostic_script_sha256': digest(Path(__file__)),
        'primary_output_sha256': original_hashes,
        'outputs_sha256': {filename: digest(out / filename) for filename in outputs},
        'extreme_P90_event_counts': [
            {'reference_mode': mode, 'category': category,
             'n_events': int((outputs['极端P90连续过程.csv'].reference_mode.eq(mode)
                              & outputs['极端P90连续过程.csv'].category.eq(category)).sum())}
            for mode in MODES for category in ['humid_pm', 'photo_o3', 'compound']
        ],
        'diagnostic_counts': diagnostics,
    }
    (out / '极端与高湿并发诊断元数据.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('EXTREME_AND_HUMID_DIAGNOSTICS_COMPLETE', str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out)
