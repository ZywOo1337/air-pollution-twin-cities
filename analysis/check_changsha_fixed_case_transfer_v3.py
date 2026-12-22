"""Describe six frozen Changsha cases and their original strict controls using final OOF predictions."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.analysis_libs'))

import numpy as np
import pandas as pd

OLD = ROOT / 'outputs/changsha_stage2_stage3_20261111'
BASE = ROOT / 'outputs/changsha_optimization_20261112'
EVAL = BASE / '独立评价'
DIAGNOSTIC = BASE / '诊断'
OUT = BASE / '固定六例峰值诊断_v3'
SOURCE = ROOT / 'outputs/changsha_kmeans_for_advisor_annotated_20261106/长沙全部站点_Kmeans聚类结果.csv'
CORE_META = EVAL / '独立评价计算元数据_v3.json'
KEYS = ['source_excel_row', 'Site', 'Date']
CONTEXT = ['custom_year', 'get_season', 'Regime_code']
TARGETS = {'CPM': 'PM₂.₅', 'CO3': 'O₃'}
MODELS = {'v2_history_XGB': '前版XGBoost', 'main_global': '新全年路线', 'main_season_gate': '新分季节路线'}
EVENT_IDS = ['DUAL-20241231', 'DUAL-20200828', 'HUM-20210610', 'HUM-20230205', 'SUN-20220909', 'SUN-20210909']
CALENDAR_FIELDS = ['CNY_relative_day_unclipped', 'lantern_relative_day', 'CNY_eve', 'CNY_day0',
                   'CNY_week0_6', 'lantern', 'lantern_pm1']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def track(path, fingerprints, expected=None):
    actual = sha(path)
    if expected is not None:
        require(actual == expected, f'Input fingerprint differs: {path}')
    require(fingerprints.get(path, actual) == actual, f'Input changed during diagnostic: {path}')
    fingerprints[path] = actual


def read_json(path, fingerprints):
    track(path, fingerprints)
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path, fingerprints, expected=None, dates=()):
    track(path, fingerprints, expected)
    return pd.read_csv(path, float_precision='round_trip', parse_dates=list(dates) or None)


def load_windows(fingerprints):
    selection = OLD / '第三步个例'
    selection_path = selection / '第三步计算元数据_v2.json'
    selection_meta = read_json(selection_path, fingerprints)
    hashes = selection_meta['output_sha256']
    case_name = '推荐模拟候选.csv'
    control_name = '全部过程_严格匹配对照.csv'
    cases = read_csv(selection / case_name, fingerprints, hashes[case_name], ['start', 'end'])
    controls = read_csv(selection / control_name, fingerprints, hashes[control_name],
                        ['event_start', 'event_end', 'control_start', 'control_end'])
    require(cases.event_id.tolist() == EVENT_IDS and cases.selection_status.eq('recommended').all(),
            'Original six recommendations differ.')
    require(cases.n_controls_strict.eq(2).all(), 'Each recommendation must have its two original strict controls.')
    require(selection_meta['selection_uses_SHAP_or_model_errors'] is False,
            'Original selection must be based on the frozen observational design.')
    diagnostic = OLD / '第三步模型诊断'
    window_name = '全部过程及对照_窗口主表.csv'
    previous_meta = read_json(diagnostic / '个例模型诊断元数据.json', fingerprints)
    require(previous_meta['selection_metadata_sha256'] == fingerprints[selection_path],
            'Previous windows belong to a different selection result.')
    previous = read_csv(diagnostic / window_name, fingerprints, previous_meta['output_sha256'][window_name],
                        ['window_start', 'window_end'])
    previous = previous[previous.event_id.isin(EVENT_IDS)].set_index('window_id')
    require(previous.index.is_unique, 'Duplicate original window ID.')
    windows = []
    for case in cases.itertuples(index=False):
        strict = controls[controls.event_id.eq(case.event_id) & controls.chosen_strict.eq(True)]
        strict = strict.sort_values('match_rank')
        require(strict.match_rank.tolist() == [1, 2] and strict.match_status.eq('matched').all()
                and strict.strict_caliper_pass.eq(True).all(), f'Frozen strict controls differ: {case.event_id}')
        require(strict.event_start.eq(case.start).all() and strict.event_end.eq(case.end).all()
                and strict.event_dominant_regime.eq(case.dominant_regime).all()
                and strict.custom_year.eq(case.custom_year).all() and strict.get_season.eq(case.get_season).all(),
                f'Case/control context differs: {case.event_id}')
        window_defs = [(0, case.start, case.end, case.min_available_sites, np.nan, np.nan, np.nan)]
        window_defs += [(int(row.match_rank), row.control_start, row.control_end, int(row.control_min_sites),
                         row.weather_distance, row.regime_composition_L1, row.matching_distance)
                        for row in strict.itertuples(index=False)]
        for rank, start, end, min_sites, weather_dist, composition_dist, match_dist in window_defs:
            role = 'control' if rank else 'case'
            window_id = f'{case.event_id}__control{rank}' if rank else f'{case.event_id}__case'
            require((end - start).days + 1 == case.days, f'Frozen window length differs: {window_id}')
            old = previous.loc[window_id]
            require((start, end, role, rank) == (old.window_start, old.window_end, old.window_role, old.match_rank),
                    f'Previously published windows differ: {window_id}')
            windows.append({'event_id': case.event_id, 'category': case.category, 'category_label': case.category_label,
                            'custom_year': case.custom_year, 'get_season': case.get_season,
                            'event_dominant_regime': case.dominant_regime, 'window_id': window_id,
                            'window_role': role, 'match_rank': rank, 'start': start, 'end': end,
                            'window_days': case.days, 'frozen_min_sites': min_sites,
                            'case_frozen_records': case.n_core_records if not rank else None,
                            'case_frozen_OOF_records': case.n_core_oof_records if not rank else None,
                            'weather_distance': weather_dist, 'regime_composition_L1': composition_dist,
                            'matching_distance': match_dist})
    require(len(windows) == len(previous) == 18, 'Expected six original cases and 12 original controls.')
    return pd.DataFrame(windows), selection_meta['source_sha256']


def load_calendar(windows, fingerprints):
    meta = read_json(DIAGNOSTIC / '原420窗口_春节元宵核查元数据.json', fingerprints)
    require(meta['status'] == 'complete_calendar_diagnostic' and meta['candidate_or_match_changes'] == 0,
            'Calendar audit is incomplete or used revised windows.')
    track(Path(meta['window_source']), fingerprints, meta['window_source_sha256'])
    track(BASE / '春节日期_2015至2025_官方核对.csv', fingerprints, meta['official_calendar_sha256'])
    track(DIAGNOSTIC / '原150过程与270对照_春节元宵相位核查.md', fingerprints, meta['note_sha256'])
    name = '原420窗口_春节元宵逐日覆盖.csv'
    days = read_csv(DIAGNOSTIC / name, fingerprints, meta['output_sha256'][name], ['Date'])
    selected = days[days.window_id.isin(windows.window_id)].copy()
    require(not selected.duplicated(['window_id', 'Date']).any(), 'Duplicate calendar window date.')
    for window in windows.itertuples(index=False):
        part = selected[selected.window_id.eq(window.window_id)].sort_values('Date')
        require(part.Date.tolist() == pd.date_range(window.start, window.end).tolist()
                and part.event_id.eq(window.event_id).all() and part.match_rank.eq(window.match_rank).all(),
                f'Calendar date range differs: {window.window_id}')
    return selected


def load_source(expected, fingerprints):
    source = read_csv(SOURCE, fingerprints, expected, ['Date'])
    require(len(source) == 35646 and source.Site.nunique() == 10, 'All-station source dimensions differ.')
    require(not source.duplicated(['Site', 'Date']).any() and source.source_excel_row.is_unique,
            'Duplicate source station-day or original row key.')
    require(np.isfinite(source[list(TARGETS)].to_numpy()).all(), 'Missing/nonfinite observed target.')
    return source.sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)


def load_predictions(source, fingerprints):
    meta = read_json(CORE_META, fingerprints)
    require(meta['status'] == 'complete' and meta['completion_counts'] == {'main': 14, 'catboost': 14, 'background': 28}
            and meta['all56_hash_key_chronology_inner_native_model_component_audits_PASS']
            and meta['predictions_clipped'] is False, 'The final independent OOF result is incomplete.')
    name = '已核同键全部预测_v3.csv'
    wide = read_csv(EVAL / name, fingerprints, meta['output_sha256'][name], ['Date'])
    reference = source[source.custom_year.between(2018, 2024)].reset_index(drop=True)
    require(len(wide) == 49948 and len(reference) == meta['OOF_keys_each_target'] == 24974,
            'Common OOF key count differs.')
    require(set(wide.target) == set(TARGETS) and not wide.duplicated(['target', *KEYS]).any(),
            'Wrong or duplicate prediction keys.')
    predictions = {}
    for target in TARGETS:
        part = wide[wide.target.eq(target)].sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
        pd.testing.assert_frame_equal(part[KEYS + CONTEXT], reference[KEYS + CONTEXT], check_dtype=False)
        np.testing.assert_allclose(part[target], reference[target], rtol=1e-10, atol=1e-8)
        require(np.isfinite(part[list(MODELS)].to_numpy()).all(), 'Missing/nonfinite native OOF prediction.')
        predictions[target] = part[KEYS + CONTEXT + [target, *MODELS]]
    return predictions


def source_window(window, source):
    interval = source[source.Date.between(window.start, window.end)]
    sizes = interval.groupby('Date', sort=True).size()
    require(sizes.index.tolist() == pd.date_range(window.start, window.end).tolist()
            and sizes.min() >= window.frozen_min_sites >= 8,
            f'Missing date or lower source coverage than the original window: {window.window_id}')
    require(interval.custom_year.eq(window.custom_year).all() and interval.get_season.eq(window.get_season).all(),
            f'Window year/season differs: {window.window_id}')
    if window.match_rank == 0:
        require(len(interval) == window.case_frozen_records == window.case_frozen_OOF_records,
                f'Case OOF source coverage differs: {window.window_id}')
    return interval, sizes


def describe_window(window, interval, sizes, predictions, calendar):
    per_date = interval.groupby('Date', sort=True)
    days = pd.DataFrame({'Date': sizes.index, 'n_sites': sizes.to_numpy(),
                         'sites_used': per_date.Site.agg('|'.join).to_numpy()})
    day_flags = calendar[calendar.window_id.eq(window.window_id)][['Date', *CALENDAR_FIELDS]]
    days = days.merge(day_flags, on='Date', validate='one_to_one')
    descriptor = {'event_id': window.event_id, 'window_id': window.window_id, 'category': window.category,
                  'window_role': window.window_role, 'match_rank': window.match_rank, 'window_start': window.start,
                  'window_end': window.end, 'window_days': window.window_days, 'get_season': window.get_season,
                  'event_dominant_regime': window.event_dominant_regime}
    rows, day_tables = [], []
    for target, label in TARGETS.items():
        table = predictions[target]
        part = table[table.Date.between(window.start, window.end)].reset_index(drop=True)
        pd.testing.assert_frame_equal(part[KEYS], interval[KEYS].reset_index(drop=True), check_dtype=False)
        require(part.custom_year.eq(window.custom_year).all() and part.get_season.eq(window.get_season).all(),
                f'Window year/season differs: {window.window_id}')
        medians = part.groupby('Date')[[target, *MODELS]].median().rename(columns={target: 'observed'}).reset_index()
        daily = days.merge(medians, on='Date', validate='one_to_one').assign(**descriptor, target=label)
        day_tables.append(daily)
        observed_peak = daily.observed.max()
        observed_dates = daily.loc[daily.observed.eq(observed_peak), 'Date']
        observed_date = observed_dates.iloc[0]
        for model, model_label in MODELS.items():
            error = part[model] - part[target]
            predicted_peak = daily[model].max()
            predicted_dates = daily.loc[daily[model].eq(predicted_peak), 'Date']
            predicted_date = predicted_dates.iloc[0]
            pred_at_obs_peak = daily.loc[daily.Date.eq(observed_date), model].iloc[0]
            rows.append({**descriptor, 'target': label, 'model': model, 'model_label': model_label,
                         'source_station_days': len(interval), 'OOF_station_days': len(part),
                         'OOF_fraction': len(part) / len(interval), 'min_sites': sizes.min(),
                         'max_sites': sizes.max(), 'observed_station_day_mean': part[target].mean(),
                         'predicted_station_day_mean': part[model].mean(), 'RMSE': np.sqrt(np.mean(error ** 2)),
                         'bias_pred_minus_obs': error.mean(), 'observed_daily_median_mean': daily.observed.mean(),
                         'predicted_daily_median_mean': daily[model].mean(), 'observed_peak_date': observed_date,
                         'predicted_peak_date': predicted_date, 'observed_peak_tie_days': len(observed_dates),
                         'predicted_peak_tie_days': len(predicted_dates),
                         'any_tied_peak_dates_match': predicted_dates.isin(observed_dates).any(),
                         'peak_timing_error_days': (predicted_date - observed_date).days,
                         'observed_peak': observed_peak, 'predicted_peak': predicted_peak,
                         'peak_amplitude_error': predicted_peak - observed_peak,
                         'predicted_at_observed_peak': pred_at_obs_peak,
                         'error_at_observed_peak': pred_at_obs_peak - observed_peak})
    return rows, day_tables


def control_contrasts(metrics):
    rows = []
    for (event, target, model), group in metrics.groupby(['event_id', 'target', 'model'], sort=False):
        case = group[group.match_rank.eq(0)].iloc[0]
        controls = group[group.match_rank.gt(0)].set_index('match_rank')
        require(controls.index.tolist() == [1, 2], f'Original comparison controls differ: {event}')
        obs_case = case.observed_daily_median_mean
        pred_case = case.predicted_daily_median_mean
        obs_c = controls.observed_daily_median_mean
        pred_c = controls.predicted_daily_median_mean
        rows.append({'event_id': event, 'target': target, 'model': model, 'model_label': case.model_label,
                     'observed_case_mean': obs_case, 'observed_control1_mean': obs_c.loc[1],
                     'observed_control2_mean': obs_c.loc[2], 'predicted_case_mean': pred_case,
                     'predicted_control1_mean': pred_c.loc[1], 'predicted_control2_mean': pred_c.loc[2],
                     'observed_case_minus_two_controls_mean': obs_case - obs_c.mean(),
                     'predicted_case_minus_two_controls_mean': pred_case - pred_c.mean(),
                     'case_minus_control_contrast_error': (pred_case - pred_c.mean()) - (obs_case - obs_c.mean()),
                     'control1_station_day_bias': controls.loc[1, 'bias_pred_minus_obs'],
                     'control2_station_day_bias': controls.loc[2, 'bias_pred_minus_obs']})
    return pd.DataFrame(rows)


def make_advisor_table(metrics, contrasts):
    rows = []
    for (event, target), group in metrics[metrics.match_rank.eq(0)].groupby(['event_id', 'target'], sort=False):
        case = group.iloc[0]
        row = {'原推荐个例': event, '污染物': target, '核心开始': case.window_start, '核心结束': case.window_end,
               '气象类别': case.event_dominant_regime, '核心站点日': case.OOF_station_days,
               '观测峰日': case.observed_peak_date, '观测峰值': case.observed_peak}
        for m in group.itertuples(index=False):
            p = m.model_label
            contrast = contrasts[contrasts.event_id.eq(event) & contrasts.target.eq(target) & contrasts.model.eq(m.model)].iloc[0]
            row.update({f'{p}_RMSE': m.RMSE, f'{p}_偏差': m.bias_pred_minus_obs,
                        f'{p}_峰日': m.predicted_peak_date, f'{p}_峰值': m.predicted_peak,
                        f'{p}_峰时差_天': m.peak_timing_error_days, f'{p}_峰值差': m.peak_amplitude_error,
                        f'{p}_观测峰日误差': m.error_at_observed_peak,
                        f'{p}_个例减两对照': contrast.predicted_case_minus_two_controls_mean})
            row['观测_个例减两对照'] = contrast.observed_case_minus_two_controls_mean
        rows.append(row)
    return pd.DataFrame(rows)


def summary(advisor, calendar):
    lines = ['# 长沙原推荐六例的峰值再现', '',
             '按原核心日期检查六例与各自的两个严格对照。站点日RMSE和偏差使用全部可用站点。峰日及峰值取逐日站点中位数序列的最大值，各模型与观测每天使用完全相同的站点。并列峰值取首日，完整表保留并列天数。', '',
             '| 个例 | 污染物 | 观测峰日及峰值 | 前版峰值差 | 新全年峰值差 | 新分季节峰值差 | 新分季节峰时差 | 新分季节观测峰日误差 |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for _, row in advisor.iterrows():
        lines.append(f"| {row['原推荐个例']} | {row['污染物']} | {row['观测峰日']:%Y-%m-%d}，{row['观测峰值']:.1f} | "
                     f"{row['前版XGBoost_峰值差']:+.1f} | {row['新全年路线_峰值差']:+.1f} | {row['新分季节路线_峰值差']:+.1f} | "
                     f"{row['新分季节路线_峰时差_天']:+d}天 | {row['新分季节路线_观测峰日误差']:+.1f} |")
    humid = calendar[calendar.event_id.eq('HUM-20230205')]
    lantern_days = humid.loc[humid.match_rank.eq(0) & humid.lantern, 'Date']
    require(lantern_days.tolist() == [pd.Timestamp('2023-02-05')]
            and not humid.loc[humid.match_rank.gt(0), 'lantern_pm1'].any(), 'Frozen lantern context differs.')
    lines += ['', '峰值差为模型窗口最高值减观测窗口最高值，峰时差为模型峰日减观测峰日。观测峰日误差在同一天比较，便于区分峰幅不足与峰值错时。浓度沿用原表尺度。', '',
              '对照差使用每窗逐日中位数的平均值，个例减两个原对照窗口均值。个例和对照各有2至5天，这些数字用于描述具体过程。', '',
              'HUM-20230205 的首日为元宵节，两个天气对照均处于不同节庆相位。此处保留原对照，逐日节庆记录见同目录CSV。', '']
    for target, group in advisor.groupby('污染物', sort=False):
        field = '新分季节路线_观测峰日误差'
        worst = group.loc[group[field].abs().idxmax()]
        lines.append(f"在这六例中，{target} 的新分季节路线在 {worst['原推荐个例']} 的观测峰日绝对误差最大。"
                     f"该日模型与观测之差为 {worst[field]:+.1f}。")
    lines.append('')
    return '\n'.join(lines)


def run(check_only=False):
    fingerprints = {}
    windows, source_hash = load_windows(fingerprints)
    calendar = load_calendar(windows, fingerprints)
    source = load_source(source_hash, fingerprints)
    source_windows = [(window, *source_window(window, source)) for window in windows.itertuples(index=False)]
    if check_only:
        print(json.dumps({'status': 'static_inputs_verified', 'n_source': len(source), 'n_windows': len(windows),
                          'n_window_days': len(calendar), 'core_ready': CORE_META.exists(), 'outputs_written': 0},
                         ensure_ascii=False))
        return
    predictions = load_predictions(source, fingerprints)
    rows, daily = [], []
    for window, interval, sizes in source_windows:
        measures, series = describe_window(window, interval, sizes, predictions, calendar)
        rows.extend(measures)
        daily.extend(series)
    metrics = pd.DataFrame(rows)
    contrasts = control_contrasts(metrics)
    advisor = make_advisor_table(metrics, contrasts)
    require(len(metrics) == 108 and len(contrasts) == 36 and len(advisor) == 12,
            'Window, target or model diagnostics are incomplete.')
    note = summary(advisor, calendar)
    for path, expected in list(fingerprints.items()):
        track(path, fingerprints, expected)
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {'固定18窗_双目标逐站日误差与峰值.csv': metrics, '固定18窗_同日同站集合中位数及节庆相位.csv': pd.concat(daily),
              '个例与两个原严格对照_窗口均值差.csv': contrasts, '固定六例_双目标峰值导师简表.csv': advisor}
    for name, table in tables.items():
        temp = OUT / (name + '.tmp')
        table.to_csv(temp, encoding='utf-8-sig', index=False, float_format='%.12g')
        temp.replace(OUT / name)
    note_path = OUT / '固定六例峰值诊断.md'
    note_path.write_text(note, encoding='utf-8')
    metadata = {'status': 'complete', 'completed_at': datetime.now().astimezone().isoformat(),
                'source_rows': len(source), 'OOF_station_days_each_target': 24974, 'case_windows': 6,
                'strict_control_windows': 12, 'target_window_model_rows': len(metrics),
                'core_coverage_fraction_every_window': 1, 'event_ids': EVENT_IDS, 'models': list(MODELS),
                'peak_summary': 'maximum of daily same-available-station medians; earliest day for ties',
                'OOF_error_scope': 'unaggregated station-day observations and native OOF predictions',
                'case_control_contrast': 'case mean daily median minus equally weighted two control means',
                'training_fits': 0, 'case_or_control_reselections': 0, 'script_sha256': sha(Path(__file__)),
                'input_sha256': {str(path): digest for path, digest in fingerprints.items()},
                'output_sha256': {name: sha(OUT / name) for name in [*tables, note_path.name]}}
    final = OUT / '固定六例峰值诊断元数据.json'
    temp = final.with_suffix('.json.tmp')
    temp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(final)
    print('FIXED_CASE_TRANSFER_V3_COMPLETE', len(windows), len(metrics), OUT, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='Check frozen windows and source without writing outputs.')
    run(parser.parse_args().check_inputs)
