"""Screen observed, multi-station, continuous Changsha process candidates."""

import hashlib
import itertools
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, write_csv
from report_changsha_shap_comparison import KEYS, verify_sha
import numpy as np
import pandas as pd


OUT = ROOT / 'outputs' / 'changsha_episode_analysis_20261108' / '个例筛选'
FULL = ROOT / 'outputs' / 'changsha_shap_full_bootstrap_20261107'
QC = OUT.parent / '质控' / '需核查的原始站点记录.csv'
LABELS = {'humid_pm': '季内高湿低边界层颗粒物增强', 'photo_o3': '季内偏暖强辐射臭氧增强',
          'compound': 'PM₂.₅与O₃同站同日并发增强'}
PREFIXES = {'humid_pm': 'HUM', 'photo_o3': 'SUN', 'compound': 'DUAL'}
VARIABLES = ['Wind_speed', 'Day_BLH', 'Day_RH', 'Day_T2m', 'Day_SSR', 'CPM', 'CO3']
DAILY_NAMES = {'Wind_speed': 'ws', 'Day_BLH': 'BLH', 'Day_RH': 'RH', 'Day_T2m': 'T', 'Day_SSR': 'SSR',
               'CPM': 'PM', 'CO3': 'O3'}
SEED = 20261108


def read_inputs():
    metadata = json.loads((FULL / 'bootstrap_shap_metadata.json').read_text(encoding='utf-8'))
    verify_sha(SOURCE, metadata['source_sha256'])
    data = load_records(SOURCE)
    shap = pd.read_csv(FULL / '全样本_SHAP_weather_o3.csv', parse_dates=['Date'])
    pairs = pd.read_csv(FULL / '全样本_湿度臭氧SHAP交互.csv', parse_dates=['Date'])
    pd.testing.assert_frame_equal(data[KEYS], shap[KEYS])
    pd.testing.assert_frame_equal(data[KEYS], pairs[KEYS])
    for feature, name in [('O₃', 'O3_SHAP'), ('相对湿度', 'RH_SHAP')]:
        data[name] = shap[feature]
    data['pair2phi'] = pairs.weather_o3_2Phi_RH_O3
    checks = pd.read_csv(QC)
    data['input_flag'] = data.source_excel_row.isin(checks.source_excel_row)
    data['valid_weather'] = data.Day_RH.between(0, 100) & data.Day_BLH.gt(0) & data.Day_SSR.ge(0)
    data['valid_weather'] &= np.isfinite(data[VARIABLES]).all(axis=1)
    return data, metadata


def pollutant_reference(data, mode):
    keys = ['Site', 'get_season'] if mode == 'all_years' else ['Site', 'custom_year', 'get_season']
    return data.groupby(keys, sort=False, observed=True)


def flag_records(data, quantile=.75, mode='all_years'):
    flagged = data.copy()
    pollutant_groups = pollutant_reference(data, mode)
    for column, name in [('CPM', 'PM'), ('CO3', 'O3')]:
        flagged[name + '_threshold'] = pollutant_groups[column].transform('quantile', q=quantile)
        flagged[name + '_high'] = flagged[column].ge(flagged[name + '_threshold'])
        flagged[name + '_percentile'] = pollutant_groups[column].rank(method='average', pct=True)
    weather_groups = data.groupby('get_season', observed=True)
    for column, name in [('Day_RH', 'RH'), ('Day_T2m', 'T'), ('Day_SSR', 'SSR')]:
        flagged[name + '_threshold'] = weather_groups[column].transform('quantile', q=quantile)
        flagged[name + '_high'] = flagged[column].ge(flagged[name + '_threshold'])
    flagged['BLH_threshold'] = weather_groups.Day_BLH.transform('quantile', q=1 - quantile)
    flagged['BLH_low'] = flagged.Day_BLH.le(flagged.BLH_threshold)
    valid = flagged.valid_weather
    flagged['humid_pm'] = valid & flagged.PM_high & flagged.RH_high & flagged.BLH_low
    flagged['photo_o3'] = valid & flagged.O3_high & flagged.T_high & flagged.SSR_high
    flagged['compound'] = valid & flagged.PM_high & flagged.O3_high
    flagged['humid_compound'] = flagged.compound & flagged.RH_high
    return flagged


def threshold_table(data):
    rows = []
    for mode in ['all_years', 'within_year']:
        keys = ['Site', 'get_season'] if mode == 'all_years' else ['Site', 'custom_year', 'get_season']
        for key, group in pollutant_reference(data, mode):
            identity = dict(zip(keys, key))
            for variable in ['CPM', 'CO3']:
                for q in [.70, .75, .80, .90]:
                    rows.append({**identity, 'reference_mode': mode, 'variable': variable,
                                 'quantile': q, 'threshold': group[variable].quantile(q), 'n_reference': len(group)})
    for season, group in data.groupby('get_season', observed=True):
        for variable in ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR']:
            for high_q in [.70, .75, .80, .90]:
                q = 1 - high_q if variable == 'Day_BLH' else high_q
                rows.append({'get_season': season, 'reference_mode': 'season_weather', 'variable': variable,
                             'quantile': q, 'threshold': group[variable].quantile(q), 'n_reference': len(group)})
    return pd.DataFrame(rows)


def daily_summary(flagged):
    grouped = flagged.groupby('Date', sort=True)
    daily = grouped.agg(get_season=('get_season', 'first'), custom_year=('custom_year', 'first'),
                        n_sites=('Site', 'nunique'), n_valid_weather=('valid_weather', 'sum'),
                        n_input_flags=('input_flag', 'sum'))
    daily['quality_ok'] = daily.n_valid_weather.ge(8) & daily.n_input_flags.eq(0)
    for column, name in DAILY_NAMES.items():
        daily[name + '_median'] = grouped[column].median()
        daily[name + '_Q1'] = grouped[column].quantile(.25)
        daily[name + '_Q3'] = grouped[column].quantile(.75)
    for variable in ['PM', 'O3']:
        daily[variable + '_percentile_median'] = grouped[variable + '_percentile'].median()
    for category in [*LABELS, 'humid_compound']:
        daily[category + '_n_sites'] = grouped[category].sum()
        daily[category + '_fraction'] = daily[category + '_n_sites'] / daily.n_sites
    for column in ['O3_SHAP', 'RH_SHAP', 'pair2phi']:
        daily[column + '_median'] = grouped[column].median()
    daily['pair_positive_fraction'] = grouped.pair2phi.apply(lambda x: x.gt(0).mean())
    regime_counts = flagged.groupby(['Date', 'Regime_code']).size().rename('n').reset_index()
    dominant = regime_counts.sort_values(['Date', 'n', 'Regime_code'], ascending=[True, False, True]).drop_duplicates('Date').set_index('Date')
    daily['dominant_regime'] = dominant.Regime_code
    daily['dominant_regime_fraction'] = dominant.n / daily.n_sites
    daily['n_weather_vectors'] = flagged.drop_duplicates(['Date', 'Wind_speed', 'Wind_from_deg', 'Day_BLH']).groupby('Date').size()
    return daily.reset_index()


def events_from_daily(daily, fraction=.5, min_days=2, quantile=.75, mode='all_years'):
    rows = []
    for category in LABELS:
        qualified = daily.n_sites.ge(8) & daily.quality_ok & daily[category + '_fraction'].ge(fraction)
        selected = daily.loc[qualified].copy()
        breaks = selected.Date.diff().dt.days.ne(1) | selected.get_season.ne(selected.get_season.shift())
        breaks |= selected.custom_year.ne(selected.custom_year.shift())
        for _, group in selected.groupby(breaks.cumsum()):
            if len(group) < min_days:
                continue
            severity = group.PM_percentile_median if category == 'humid_pm' else group.O3_percentile_median
            if category == 'compound':
                severity = group[['PM_percentile_median', 'O3_percentile_median']].min(axis=1)
            peak = group.loc[(group[category + '_fraction'] * severity).idxmax()]
            # Sorting uses observed duration, multi-site support, then percentile intensity.
            row = {'event_id': PREFIXES[category] + '-' + group.Date.min().strftime('%Y%m%d'),
                   'category': category, 'category_label': LABELS[category], 'start': group.Date.min(), 'end': group.Date.max(),
                   'days': len(group), 'get_season': group.get_season.iloc[0], 'custom_year': int(group.custom_year.iloc[0]),
                   'peak_date': peak.Date, 'min_available_sites': int(group.n_sites.min()),
                   'mean_support_fraction': group[category + '_fraction'].mean(),
                   'minimum_support_fraction': group[category + '_fraction'].min(),
                   'severity_percentile': float(severity.mean()),
                   'compound_fraction_mean': group.compound_fraction.mean(),
                   'humid_compound_fraction_mean': group.humid_compound_fraction.mean(),
                   'dominant_regime': group.dominant_regime.mode().iloc[0],
                   'regime_persistence': group.dominant_regime.eq(group.dominant_regime.mode().iloc[0]).mean(),
                   'regime_sequence': '|'.join(group.dominant_regime),
                   'quantile': quantile, 'station_fraction_rule': fraction, 'min_days_rule': min_days,
                   'reference_mode': mode}
            for column in [*['PM_median', 'O3_median', 'RH_median', 'BLH_median', 'ws_median', 'T_median', 'SSR_median'],
                           'O3_SHAP_median', 'RH_SHAP_median', 'pair2phi_median']:
                row[column] = group[column].median()
            rows.append(row)
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result = result.sort_values(['category', 'days', 'mean_support_fraction', 'severity_percentile', 'start'],
                                ascending=[True, False, False, False, True]).reset_index(drop=True)
    result['rank'] = result.groupby('category').cumcount() + 1
    return result


def select_recommendations(events):
    selected = []
    for category in LABELS:
        accepted = []
        for row in events[events.category.eq(category)].itertuples():
            if any(row.start <= other.end + pd.Timedelta(days=2) and row.end >= other.start - pd.Timedelta(days=2) for other in accepted):
                continue
            accepted.append(row)
            selected.append(row._asdict())
            if len(accepted) == 3:
                break
    return pd.DataFrame(selected).drop(columns='Index', errors='ignore')


def sensitivity(data, primary):
    settings, overlaps = [], []
    for mode, q in itertools.product(['all_years', 'within_year'], [.70, .75, .80, .90]):
        daily = daily_summary(flag_records(data, q, mode))
        for fraction, duration in itertools.product([.5, .6, .7], [2, 3, 4]):
            events = events_from_daily(daily, fraction, duration, q, mode)
            for category in LABELS:
                part = events[events.category.eq(category)] if not events.empty else events
                settings.append({'reference_mode': mode, 'quantile': q, 'station_fraction': fraction,
                                 'min_days': duration, 'category': category, 'n_events': len(part),
                                 'n_core_dates': int(part.days.sum()) if len(part) else 0})
            for event in primary.itertuples():
                same = events[events.category.eq(event.category)] if not events.empty else events
                coverage = 0.
                for other in same.itertuples():
                    intersection = max(0, (min(event.end, other.end) - max(event.start, other.start)).days + 1)
                    coverage = max(coverage, intersection / event.days)
                overlaps.append({'event_id': event.event_id, 'reference_mode': mode, 'quantile': q,
                                 'station_fraction': fraction, 'min_days': duration,
                                 'max_core_coverage': coverage, 'retained_half_core': coverage >= .5})
        print('SCREEN_SENSITIVITY', mode, q, flush=True)
    return pd.DataFrame(settings), pd.DataFrame(overlaps)


def event_shap_intervals(data, recommendations, metadata):
    verify_sha(FULL / 'bootstrap_shap.npz', metadata['output_sha256'])
    with np.load(FULL / 'bootstrap_shap.npz', allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['row_ids'], data.source_excel_row)
        features = list(arrays['feature_names'])
        outputs = []
        for event in recommendations.itertuples():
            mask = data.Date.between(event.start, event.end).to_numpy()
            for effect in ['main', 'total']:
                point = arrays['baseline_' + effect][mask].mean(axis=0)
                means = arrays['bootstrap_' + effect][:, mask].mean(axis=1)
                lower, upper = np.quantile(means, [.025, .975], axis=0)
                for index, feature in enumerate(features):
                    outputs.append({'event_id': event.event_id, 'effect': effect, 'feature': feature,
                                    'n_records': int(mask.sum()), 'baseline_mean': point[index],
                                    'refit_mean_lo95': lower[index], 'refit_mean_hi95': upper[index],
                                    'positive_refit_fraction': (means[:, index] > 0).mean(),
                                    'reference_records': 'All station-day rows in the event core, fixed across 100 global refits.'})
    return pd.DataFrame(outputs)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {'pollutant_quantile_reference': 'All original years, site by season; yearly site by season sensitivity.',
                'weather_reference': 'All original years by season, fixed across stations.',
                'primary_quantile': .75, 'min_observed_sites': 8, 'primary_station_fraction': .5,
                'primary_consecutive_days': 2, 'category_conditions': {
                    'humid_pm': 'PM >= P75 AND RH >= seasonal P75 AND BLH <= seasonal P25',
                    'photo_o3': 'O3 >= P75 AND temperature >= seasonal P75 AND SSR >= seasonal P75',
                    'compound': 'PM >= P75 AND O3 >= P75, at the same station and on the same date'},
                'scope': 'Exploratory relative enhancement rules, chemical pathways pending validation.',
                'sensitivity': '2 reference schemes x 4 quantiles x 3 station fractions x 3 durations = 72 scenarios',
                'ordering': ['consecutive days descending', 'mean station support descending', 'percentile severity descending', 'start ascending'],
                'recommended_per_category': 3, 'within_category_separation_days': 2,
                'peak_date': 'Earliest maximum of daily station support times PM percentile (humid), O3 percentile (photo), or minimum of the two (compound); raw concentration peak dates are reported separately.',
                'quality': 'At least 8 valid-weather station rows and no source-check flags on that date; original rows retained.',
                'missing_dates_and_season_boundaries': 'Interrupt events.', 'seed': SEED}
    (OUT / '筛选规则.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    data, metadata = read_inputs()
    flagged = flag_records(data)
    daily = daily_summary(flagged)
    for category in LABELS:
        daily[category + '_qualifies'] = daily.n_sites.ge(8) & daily.quality_ok & daily[category + '_fraction'].ge(.5)
    events = events_from_daily(daily)
    recommended = select_recommendations(events)
    scenarios, overlaps = sensitivity(data, events)
    summary = overlaps.groupby(['event_id', 'reference_mode']).agg(
        n_scenarios=('retained_half_core', 'size'), retained_scenarios=('retained_half_core', 'sum'),
        mean_core_coverage=('max_core_coverage', 'mean')).reset_index()
    intervals = event_shap_intervals(data, recommended, metadata)
    source_columns = ['source_excel_row', 'Site', 'Date', 'get_season', 'custom_year', 'Regime_code',
                      'CPM', 'CO3', 'Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR', 'Wind_speed',
                      'input_flag', 'valid_weather', 'PM_threshold', 'O3_threshold', 'RH_threshold', 'BLH_threshold',
                      'T_threshold', 'SSR_threshold', 'PM_percentile', 'O3_percentile', *LABELS, 'humid_compound']
    for name, table in [('逐站逐日判定.csv', flagged[source_columns]), ('逐日个例判定.csv', daily),
                        ('全部连续候选过程.csv', events), ('推荐模拟候选.csv', recommended),
                        ('百分位参考阈值.csv', threshold_table(data)), ('筛选规则敏感性.csv', scenarios),
                        ('候选过程敏感性逐项.csv', overlaps), ('候选过程敏感性汇总.csv', summary),
                        ('推荐个例SHAP重训区间.csv', intervals)]:
        write_csv(table, OUT / name)
    result = {'rows': len(data), 'dates': data.Date.nunique(), 'source_sha256': metadata['source_sha256'],
              'bootstrap_sha256': metadata['output_sha256'], 'n_events': len(events), 'n_recommended': len(recommended),
              'n_scenarios': 72, 'events_by_category': events.groupby('category').size().to_dict(),
              'record_date_alignment_verified': True, 'selection_uses_SHAP_or_model_errors': False,
              'source_document': 'User-provided research design, step 3.',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / '筛选计算元数据.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('EPISODE_SCREEN_COMPLETE', result, flush=True)


if __name__ == '__main__':
    run()
