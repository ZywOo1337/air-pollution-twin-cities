"""Independent audit and observation-locked single-day diagnostics.

The original frozen two-consecutive-day primary endpoint is never changed.
Four already-qualified primary city-days are separately catalogued for the
teacher's single-day WRF-Chem candidate list. Predictions are loaded only after
the supplemental observation-only date lock has been written.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, math, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.analysis_libs'), str(ROOT / '.beijing_data_libs')]
import numpy as np
import pandas as pd

OUT = ROOT / 'outputs/beijing_analysis_20261116/cases'
SOURCE = ROOT / 'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
LABELS = ROOT / 'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
FROZEN_SCRIPT = ROOT / 'analysis/beijing_case_screen.py'
PROTOCOL = OUT / '北京静稳强光化学双高_预冻结协议.json'
FLAGS = OUT / '北京全部站点逐日_个例条件与旗标.parquet'
WEATHER = ['ws_median', 'BLH_median', 'T_median', 'RH_median', 'SSR_median']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.17g')


def jsave(value, name):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def independent_audit():
    frozen = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert sha(SOURCE) == frozen['protocol']['source']['sha256']
    assert sha(LABELS) == frozen['protocol']['clustering']['sha256']
    assert sha(FROZEN_SCRIPT) == frozen['protocol']['script_sha256']
    raw = pd.read_parquet(SOURCE)
    raw['Date'] = pd.to_datetime(raw.Date).dt.as_unit('ns')
    raw = raw.sort_values(['Date', 'Site']).reset_index(drop=True)
    saved = pd.read_parquet(FLAGS).sort_values(['Date', 'Site']).reset_index(drop=True)
    labels = pd.read_parquet(LABELS).sort_values(['Date', 'Site']).reset_index(drop=True)
    assert raw[['Date', 'Site']].equals(saved[['Date', 'Site']])
    assert raw[['Date', 'Site']].equals(labels[['Date', 'Site']])
    assert len(raw) == len(saved) == 127225
    assert not raw.duplicated(['Date', 'Site']).any()
    source_fields = [c for c in saved.columns if c in raw.columns]
    for field in source_fields:
        pd.testing.assert_series_equal(raw[field], saved[field], check_names=False)
    assert saved.Regime_code.equals(labels.Regime_code)

    group = raw.groupby(['Site', 'get_season'], observed=True)
    definitions = [('Wind_speed', .25, 'WS_P25'), ('Wind_speed', .35, 'WS_P35'),
                   ('Wind_speed', .50, 'WS_P50'), ('VC_proxy', .50, 'VC_P50'),
                   ('Day_T2m', .75, 'T_P75'), ('Day_SSR', .75, 'SSR_P75'),
                   ('CPM', .75, 'PM_P75'), ('CO3', .75, 'O3_P75_case')]
    threshold_errors = {}
    for field, q, output in definitions:
        # A fresh grouped Series quantile and explicit many-to-one join; no
        # original screening helper is imported or called.
        reference = group[field].quantile(q).rename(output).reset_index()
        recalculated = raw[['Site', 'get_season']].merge(reference, on=['Site', 'get_season'],
                                                       how='left', validate='many_to_one')[output]
        np.testing.assert_allclose(recalculated, saved[output], rtol=0, atol=1e-12, equal_nan=True)
        raw[output] = recalculated
        threshold_errors[output] = float(np.nanmax(np.abs(recalculated.to_numpy() - saved[output].to_numpy())))

    fields = ['Wind_speed', 'VC_proxy', 'Day_T2m', 'Day_SSR', 'Day_RH', 'Day_BLH', 'CPM', 'CO3']
    valid = raw.valid_dual_target & ~raw.source_ozone_extreme_review & np.isfinite(raw[fields]).all(axis=1)
    primary = (valid & raw.Date.dt.month.between(4, 9)
               & (raw.Wind_speed <= raw.WS_P35) & (raw.VC_proxy <= raw.VC_P50)
               & (raw.Day_T2m >= raw.T_P75) & (raw.Day_T2m >= 25)
               & (raw.Day_SSR >= raw.SSR_P75) & (raw.CPM >= raw.PM_P75)
               & (raw.CO3 >= raw.O3_P75_case))
    assert np.array_equal(valid.to_numpy(), saved.valid_case_observation.to_numpy())
    assert np.array_equal(primary.to_numpy(), saved.primary_same_station_qualified.to_numpy())

    independent = pd.DataFrame({'Date': raw.Date, 'valid': valid, 'qualified': primary})
    counts = independent.groupby('Date').agg(n_valid=('valid', 'sum'), qualifying_n=('qualified', 'sum'))
    days = pd.read_csv(OUT / '逐日有效覆盖与primary判定.csv', parse_dates=['Date'])
    check = days[['Date']].merge(counts, on='Date', how='left').fillna({'n_valid': 0, 'qualifying_n': 0})
    required = np.maximum(3, np.ceil(.2 * check.n_valid)).astype(int)
    day_pass = (check.n_valid >= 25) & (check.qualifying_n >= required) & check.Date.dt.month.between(4, 9)
    for name in ['n_valid', 'qualifying_n']:
        assert np.array_equal(check[name].to_numpy(), days[name].to_numpy())
    assert np.array_equal(required.to_numpy(), days.required_qualifying_n.to_numpy())
    assert np.array_equal(day_pass.to_numpy(), days.primary_day_qualified.to_numpy())

    # Runs reconstructed from independently passed dates; source missing days
    # are explicitly part of the 3653-date calendar and break continuity.
    selected = days.loc[day_pass].copy()
    breaks = (selected.Date.diff().dt.days.ne(1) | selected.get_season.ne(selected.get_season.shift())
              | selected.custom_year.ne(selected.custom_year.shift()))
    runs = [r for _, r in selected.groupby(breaks.cumsum())]
    continuous = sum(len(r) >= 2 for r in runs)
    assert continuous == 0

    # Independent full-factorial sensitivity counts. Never replace primary.
    scenario_checks = []
    scenario_table = pd.read_csv(OUT / '预定18情景敏感性_数量.csv')
    for rule in scenario_table.itertuples(index=False):
        wind_col = {.25: 'WS_P25', .35: 'WS_P35', .5: 'WS_P50'}[round(rule.wind_quantile, 2)]
        mask = (valid & raw.Date.dt.month.between(4, 9)
                & raw.Wind_speed.le(raw[wind_col]) & raw.VC_proxy.le(raw.VC_P50)
                & raw.Day_T2m.ge(raw.T_P75) & raw.Day_SSR.ge(raw.SSR_P75)
                & raw.CPM.ge(raw.PM_P75) & raw.CO3.ge(raw.O3_P75_case))
        if rule.T_absolute25:
            mask &= raw.Day_T2m.ge(25)
        nq = mask.groupby(raw.Date).sum()
        dd = days[['Date', 'n_valid', 'custom_year', 'get_season']].copy()
        dd['qualifying_n'] = dd.Date.map(nq).fillna(0).astype(int)
        passed = (dd.n_valid.ge(25) & dd.qualifying_n.ge(np.maximum(3, np.ceil(rule.site_fraction * dd.n_valid)))
                  & dd.Date.dt.month.between(4, 9))
        ss = dd.loc[passed]
        br = ss.Date.diff().dt.days.ne(1) | ss.custom_year.ne(ss.custom_year.shift()) | ss.get_season.ne(ss.get_season.shift())
        evs = [sub for _, sub in ss.groupby(br.cumsum()) if len(sub) >= 2]
        actual = {'qualifying_station_days': int(mask.sum()), 'qualifying_dates': len(ss), 'continuous_events': len(evs),
                  'core_dates': sum(len(x) for x in evs),
                  'events_after_20180301': sum(x.Date.min() >= pd.Timestamp('2018-03-01') for x in evs)}
        for k, v in actual.items():
            assert int(getattr(rule, k)) == v, (rule.scenario, k, v, getattr(rule, k))
        scenario_checks.append({'scenario': rule.scenario, **actual, 'independent_exact_match': True})
    csv(pd.DataFrame(scenario_checks), '预定18情景敏感性_独立复算.csv')
    report = {
        'audited_utc': datetime.now(timezone.utc).isoformat(),
        'independent_implementation': str(Path(__file__)), 'primary_script_imported': False,
        'protocol_sha256': frozen['protocol_sha256'], 'source_sha256': sha(SOURCE),
        'labels_sha256': sha(LABELS), 'frozen_script_sha256': sha(FROZEN_SCRIPT),
        'source_station_days': len(raw), 'unique_source_dates': int(raw.Date.nunique()),
        'calendar_dates': len(days), 'source_missing_calendar_days': int(days.n_source_sites.eq(0).sum()),
        'source_fields_compared_exactly': source_fields, 'source_keys_values_and_cluster_labels_unchanged': True,
        'reference_threshold_max_absolute_error': threshold_errors,
        'valid_dual_before_extreme_review': int(raw.valid_dual_target.sum()),
        'source_extreme_review_excluded_from_case_control_only': int(raw.source_ozone_extreme_review.sum()),
        'valid_paired_case_station_days': int(valid.sum()),
        'primary_qualified_station_days': int(primary.sum()), 'primary_qualified_city_days': len(selected),
        'primary_qualified_dates': selected.Date.dt.strftime('%Y-%m-%d').tolist(),
        'primary_qualifying_site_counts': selected.qualifying_n.tolist(),
        'primary_valid_site_counts': selected.n_valid.tolist(),
        'primary_continuous_at_least2day_episodes': continuous,
        'primary_flags_and_daily_counts_exact_match': True, 'all18_sensitivities_exact_match': True,
        'primary_rules_changed': False, 'model_outputs_used_for_date_selection': False,
        'simulations_performed': False,
    }
    jsave(report, '个例筛选独立核验.json')
    print('INDEPENDENT_AUDIT_OK', json.dumps({k: report[k] for k in ['primary_qualified_dates', 'primary_continuous_at_least2day_episodes', 'all18_sensitivities_exact_match']}, ensure_ascii=False), flush=True)
    return saved, days, report


def lock_single_days(data, daily, audit):
    singles = daily.loc[daily.primary_day_qualified].copy()
    singles = singles.sort_values(['qualifying_fraction', 'qualifying_amplitude_median', 'Date'], ascending=[False, False, True]).reset_index(drop=True)
    singles['observational_rank'] = np.arange(1, len(singles) + 1)
    singles['event_id'] = 'BEIJING-SINGLEDAY-' + singles.Date.dt.strftime('%Y%m%d')
    singles['core_days'] = 1
    singles['selection_role'] = 'same_primary_daily_conditions_single_day_candidate_not_continuous_episode'
    singles['within_predefined_OOF_period'] = singles.Date.between('2018-03-01', '2025-02-28')
    singles['recommended_single_day'] = False
    singles.loc[singles.loc[singles.within_predefined_OOF_period].index[:2], 'recommended_single_day'] = True
    singles['recommended_rank'] = pd.Series(pd.NA, index=singles.index, dtype='Int64')
    singles.loc[singles.recommended_single_day, 'recommended_rank'] = np.arange(1, int(singles.recommended_single_day.sum()) + 1)
    lock = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'original_protocol_sha256': audit['protocol_sha256'],
        'reason_for_separate_catalog': 'Teacher step3 requests stagnant plus photochemical cases without requiring two consecutive days; original primary continuous endpoint remains unchanged.',
        'daily_rules': 'Exactly the original frozen primary daily conjunction and city coverage rules; no threshold changed.',
        'duration': 'one observed city-day; not a continuous pollution episode',
        'ranking': ['qualifying fraction descending', 'core length fixed1day', 'normalized joint amplitude descending', 'date ascending'],
        'recommendation': 'At most2 ranked single-days within the already-defined OOF calendar, without reading predictions, errors or SHAP.',
        'all_single_day_dates_in_observational_rank': singles.Date.dt.strftime('%Y-%m-%d').tolist(),
        'recommended_dates': singles.loc[singles.recommended_single_day, 'Date'].dt.strftime('%Y-%m-%d').tolist(),
        'primary_continuous_at_least2day_episodes': 0,
        'forbidden_selection_inputs_not_used': ['predictions', 'model residuals', 'SHAP'],
        'simulation_performed': False,
    }
    lock_path = OUT / '单日个例补充目录_观测日期锁定.json'
    if lock_path.exists():
        previous = json.loads(lock_path.read_text(encoding='utf-8'))
        assert previous['recommended_dates'] == lock['recommended_dates']
        assert previous['all_single_day_dates_in_observational_rank'] == lock['all_single_day_dates_in_observational_rank']
    else:
        jsave(lock, lock_path.name)
    csv(singles, 'primary合格孤立单日_观测排序与诊断.csv')
    prep_rows = []
    for day in singles.itertuples(index=False):
        start = pd.Timestamp(day.Date).tz_localize('Asia/Shanghai')
        end = start + pd.Timedelta(days=1)
        row = {'event_id': day.event_id, 'core_date': str(day.Date.date()), 'core_days': 1,
               'case_type': '静稳＋强光化学条件下同站双高的单日观测个例', 'continuous_episode': False,
               'regime_code': day.dominant_regime, 'recommended_single_day': day.recommended_single_day,
               'recommended_rank': day.recommended_rank, 'observational_rank': day.observational_rank,
               'valid_paired_sites': day.n_valid, 'qualifying_sites': day.qualifying_n,
               'qualifying_fraction': day.qualifying_fraction, 'pre_core_hours': 48, 'post_core_hours': 24,
               'total_simulation_window_hours': 96, 'simulations_performed': False}
        for name, t in [('simulation_start', start - pd.Timedelta(hours=48)), ('core_start', start),
                        ('core_end_exclusive', end), ('simulation_end', end + pd.Timedelta(hours=24)),
                        ('first_observed_core_hour_end', start + pd.Timedelta(hours=1)), ('last_observed_core_hour_end', end)]:
            row[name + '_BJT'] = t.isoformat()
            row[name + '_UTC'] = t.tz_convert('UTC').isoformat()
        prep_rows.append(row)
    csv(pd.DataFrame(prep_rows), '北京WRF-Chem单日候选日期清单_BJT与UTC.csv')
    selected = data.loc[data.Date.isin(singles.Date)].merge(singles[['Date', 'event_id', 'observational_rank', 'recommended_single_day']], on='Date', validate='many_to_one')
    csv(selected, '4个合格单日_全部站点观测物理阈值与旗标.csv')
    selected.to_parquet(OUT / '4个合格单日_全部站点观测物理阈值与旗标.parquet', index=False)
    csv(selected.loc[selected.primary_same_station_qualified], '4个合格单日_同站全部条件合格记录.csv')
    print('SINGLE_DAY_DATES_LOCKED', lock['recommended_dates'], flush=True)
    return singles


def single_day_controls(daily, singles):
    chosen, distances = [], []
    recommended = singles.loc[singles.recommended_single_day]
    forbidden = set()
    for day in recommended.itertuples(index=False):
        forbidden.update(pd.date_range(day.Date - pd.Timedelta(days=2), day.Date + pd.Timedelta(days=2)))
    for case in recommended.itertuples(index=False):
        season = daily.loc[daily.custom_year.eq(case.custom_year) & daily.get_season.eq(case.get_season)]
        scale = season.loc[season.daily_quality_ok, WEATHER].quantile(.75) - season.loc[season.daily_quality_ok, WEATHER].quantile(.25)
        case_values = pd.Series({k: getattr(case, k) for k in WEATHER})
        pool = []
        for control in season.itertuples(index=False):
            vals = pd.Series({k: getattr(control, k) for k in WEATHER})
            finite = bool(np.isfinite(vals).all() and np.isfinite(scale).all() and scale.gt(0).all())
            l2 = float(np.linalg.norm(((vals - case_values) / scale).to_numpy(float))) if finite else np.nan
            l1 = 0. if control.dominant_regime == case.dominant_regime else 2.
            reasons = []
            if not control.daily_quality_ok: reasons.append('有效双目标站不足25')
            if control.Date in forbidden: reasons.append('与已锁定推荐核心及前后2日重叠')
            if not (np.isfinite(control.PM_percentile_median) and np.isfinite(control.O3_percentile_median)
                    and control.PM_percentile_median <= .5 and control.O3_percentile_median <= .5):
                reasons.append('两个污染物站内季节百分位中位数未同时小于等于0.5')
            if not (np.isfinite(control.paired_dual_high_fraction) and control.paired_dual_high_fraction <= .2):
                reasons.append('双高比例大于0.2或无效')
            if l1 != 0: reasons.append('主导气象类别不同')
            if not finite: reasons.append('天气或同年季节IQR无效')
            if finite and l2 > 2: reasons.append('天气IQR标准化L2大于2')
            if l1 > 1: reasons.append('类别组成L1大于1')
            row = {'event_id': case.event_id, 'case_date': case.Date, 'control_date': control.Date,
                   'case_dominant_regime': case.dominant_regime, 'control_dominant_regime': control.dominant_regime,
                   'n_valid': control.n_valid, 'weather_L2': l2, 'regime_L1': l1, 'matching_distance': l2 + l1,
                   'eligible_strict': not reasons, 'ineligibility_reason': '|'.join(reasons),
                   'PM_percentile_median': control.PM_percentile_median, 'O3_percentile_median': control.O3_percentile_median,
                   'paired_dual_high_fraction': control.paired_dual_high_fraction}
            for k in WEATHER:
                row['case_' + k] = case_values[k]; row['control_' + k] = vals[k]; row['scale_IQR_' + k] = scale[k]
            distances.append(row)
            if not reasons: pool.append(row)
        pool.sort(key=lambda r: (r['matching_distance'], r['control_date']))
        for rank in (1, 2):
            if len(pool) >= rank:
                chosen.append(dict(pool[rank - 1], match_rank=rank, match_status='matched'))
            else:
                chosen.append({'event_id': case.event_id, 'case_date': case.Date, 'match_rank': rank,
                               'match_status': 'no_match', 'eligible_strict_windows': len(pool),
                               'ineligibility_reason': '固定同季同年同类别及天气距离条件下无匹配；未放宽阈值'})
    controls = pd.DataFrame(chosen)
    csv(controls, '推荐单日候选_严格天气对照.csv')
    csv(pd.DataFrame(distances), '推荐单日候选_全部对照距离审计.csv')
    print('SINGLE_DAY_CONTROLS', controls[['event_id', 'match_rank', 'match_status']].to_json(orient='records'), flush=True)
    return controls


def oof_diagnostics(data, singles, controls):
    # Date selection was written and independently locked before this read.
    oof = pd.read_parquet(ROOT / 'outputs/beijing_analysis_20261116/modeling/OOF_all_predictions.parquet')
    oof['Date'] = pd.to_datetime(oof.Date).dt.as_unit('ns')
    assert not oof.duplicated(['Date', 'Site', 'target', 'spec']).any()
    rows, timeline = [], []
    for case in singles.itertuples(index=False):
        date_mask = data.Date.between(case.Date - pd.Timedelta(days=2), case.Date + pd.Timedelta(days=1))
        source = data.loc[date_mask].copy()
        pred = oof.loc[oof.Date.isin(source.Date)].copy()
        source['event_id'] = case.event_id
        source['is_core_day'] = source.Date.eq(case.Date)
        # Each target/spec is kept long to avoid confusing weather-only and
        # O3-conditional models; absent OOF is left missing.
        keep = ['Date', 'Site', 'outer_year', 'target', 'spec', 'pred_xgb_global', 'model_xgb_global',
                'pred_xgb_season_gate', 'model_xgb_season_gate', 'pred_global', 'model_global',
                'pred_season_gate', 'model_season_gate']
        contexts = pd.DataFrame([{'target': 'CPM', 'spec': 'weather'},
                                 {'target': 'CO3', 'spec': 'weather'},
                                 {'target': 'CPM', 'spec': 'conditional_O3'}])
        expanded = source.merge(contexts, how='cross')
        merged = expanded.merge(pred[keep], on=['Date', 'Site', 'target', 'spec'],
                                how='left', validate='one_to_one')
        merged['observed_target'] = np.where(merged.target.eq('CPM'), merged.CPM,
                                            np.where(merged.target.eq('CO3'), merged.CO3, np.nan))
        merged['OOF_available'] = merged.pred_xgb_global.notna()
        rows.append(merged)
        for (date, target, spec), sub in merged.dropna(subset=['target']).groupby(['Date', 'target', 'spec'], sort=True):
            true = sub.observed_target
            rec = {'event_id': case.event_id, 'Date': date, 'is_core_day': date == case.Date,
                   'target': target, 'spec': spec, 'n_source_sites': len(sub), 'n_OOF': int(sub.OOF_available.sum()),
                   'n_observed_target': int(true.notna().sum()),
                   'observed_median': float(true.median()), 'observed_P25': float(true.quantile(.25)),
                   'observed_P75': float(true.quantile(.75)),
                   'observed_median_same_OOF_sites': float(true.loc[sub.OOF_available].median())}
            for strategy in ['xgb_global', 'xgb_season_gate', 'global', 'season_gate']:
                p = sub['pred_' + strategy]
                rec['prediction_median_' + strategy] = float(p.median())
                rec['prediction_P25_' + strategy] = float(p.quantile(.25))
                rec['prediction_P75_' + strategy] = float(p.quantile(.75))
                rec['MAE_' + strategy] = float((p - true).abs().mean())
            timeline.append(rec)
    records = pd.concat(rows, ignore_index=True)
    csv(records, '4个单日窗口_全站观测阈值类别与真实OOF预测.csv')
    records.to_parquet(OUT / '4个单日窗口_全站观测阈值类别与真实OOF预测.parquet', index=False)
    summary = pd.DataFrame(timeline)
    csv(summary, '4个单日窗口_真实OOF逐日诊断作图数据.csv')
    availability = summary.loc[summary.is_core_day, ['event_id', 'Date', 'target', 'spec', 'n_source_sites', 'n_OOF']]
    csv(availability, '4个核心单日_OOF真实可用数量.csv')
    print('OOF_DIAGNOSTICS', availability.to_json(orient='records', date_format='iso'), flush=True)
    return records, summary


def hourly_diagnostics(data, singles):
    hourly = pd.read_parquet(ROOT / 'data/beijing/interim/pollution/beijing_hourly_all_sites.parquet')
    hourly['timestamp_local'] = pd.to_datetime(hourly.timestamp_local).dt.as_unit('ns')
    assert not hourly.duplicated(['timestamp_local', 'station_name']).any()
    # Only selected96h windows are expanded to stations. No interpolation.
    grids = ROOT / 'data/beijing/interim/meteorology/hourly_grid_parquet'
    metadata = data[['station_name', 'Site', 'network_epoch', 'Lon', 'Lat', 'grid_lat', 'grid_lon']].drop_duplicates()
    assert not metadata.duplicated('station_name').any()
    all_long, summaries, station_checks, diurnal = [], [], [], []
    case_hour_quality = []
    weather_fields = ['T2m_C', 'RH_pct', 'WS10_scalar_ms', 'BLH_m', 'SSR_Wm2', 'TP_mm']
    for case in singles.itertuples(index=False):
        core = pd.Timestamp(case.Date)
        start = core - pd.Timedelta(hours=48)
        end = core + pd.Timedelta(hours=48)
        # End-of-hour labels: actual interval(start,end] has96 hourly endpoints.
        clock = pd.date_range(start + pd.Timedelta(hours=1), end, freq='h')
        stations = data.loc[data.Date.eq(core), ['station_name', 'Site', 'network_epoch', 'Lon', 'Lat', 'grid_lat', 'grid_lon']]
        skeleton = pd.MultiIndex.from_product([clock, stations.station_name], names=['timestamp_local', 'station_name']).to_frame(index=False)
        selected = hourly.loc[hourly.timestamp_local.gt(start) & hourly.timestamp_local.le(end)]
        selected = skeleton.merge(selected, on=['timestamp_local', 'station_name'], how='left', validate='one_to_one')
        selected = selected.merge(stations, on='station_name', validate='many_to_one')
        grid_hourly = []
        for grid in stations[['grid_lat', 'grid_lon']].drop_duplicates().itertuples(index=False):
            grid_id = f'N{grid.grid_lat:.2f}_E{grid.grid_lon:.2f}'
            met = pd.read_parquet(grids / (grid_id + '.parquet'))
            met['time_local'] = pd.to_datetime(met.time_local).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None).dt.as_unit('ns')
            met = met.loc[met.time_local.isin(clock)]
            assert len(met) == 96 and not met.time_local.duplicated().any()
            grid_hourly.append(met.rename(columns={'time_local': 'timestamp_local'}))
        met = pd.concat(grid_hourly, ignore_index=True)
        selected = selected.merge(met, on=['timestamp_local', 'grid_lat', 'grid_lon'], how='left', validate='many_to_one')
        assert len(selected) == 96 * 35
        assert selected[weather_fields].notna().all().all()
        selected['Date'] = (selected.timestamp_local - pd.Timedelta(hours=1)).dt.normalize()
        selected['hour_end_local'] = selected.timestamp_local.dt.hour.replace({0: 24})
        selected['time_UTC'] = selected.timestamp_local.dt.tz_localize('Asia/Shanghai').dt.tz_convert('UTC')
        selected['event_id'] = case.event_id
        selected['is_core_hour'] = selected.Date.eq(core)
        selected['offset_hours_from_core_start'] = (selected.timestamp_local - core).dt.total_seconds() / 3600
        day_fields = ['Date', 'Site', 'Regime_code', 'valid_case_observation', 'primary_same_station_qualified',
                      'CPM', 'CO3', 'Wind_speed', 'Wind_from_deg', 'Day_BLH', 'Day_SSR', 'Day_RH',
                      'Day_T2m', 'VC_proxy', 'PM_P75', 'O3_P75_case', 'WS_P35', 'VC_P50', 'T_P75', 'SSR_P75']
        selected = selected.merge(data[day_fields], on=['Date', 'Site'], how='left', validate='many_to_one')
        # Per-site true rolling8h means on a complete endpoint clock. Nothing
        # is reconstructed from daily MDA8; first7h may be missing by design.
        selected = selected.sort_values(['Site', 'timestamp_local']).reset_index(drop=True)
        selected['O3_rolling8h_mean_min6'] = selected.groupby('Site', sort=False)['O3'].transform(lambda s: s.rolling(8, min_periods=6).mean())
        selected['O3_rolling8h_n'] = selected.groupby('Site', sort=False)['O3'].transform(lambda s: s.rolling(8, min_periods=1).count())
        all_long.append(selected)
        csv(selected, f'{case.event_id}_全站逐小时真实观测与ERA5.csv')
        core_rows = selected.loc[selected.is_core_hour]
        for (site, name), sub in core_rows.groupby(['Site', 'station_name'], observed=True):
            endpoints = sub.loc[(sub.hour_end_local >= 8)]
            n8 = int(endpoints.O3_rolling8h_mean_min6.notna().sum())
            pm = float(sub['PM2.5'].mean()) if sub['PM2.5'].count() >= 20 else np.nan
            o3 = float(endpoints.O3_rolling8h_mean_min6.max()) if n8 >= 14 else np.nan
            source = data.loc[data.Date.eq(core) & data.Site.eq(site)].iloc[0]
            np.testing.assert_allclose(pm, source.CPM, rtol=0, atol=1e-10, equal_nan=True)
            np.testing.assert_allclose(o3, source.CO3, rtol=0, atol=1e-10, equal_nan=True)
            met_errors = {}
            for hour_col, day_col in [('T2m_C', 'Day_T2m'), ('RH_pct', 'Day_RH'), ('BLH_m', 'Day_BLH'), ('SSR_Wm2', 'Day_SSR')]:
                actual_mean = float(np.nanmean(sub[hour_col].to_numpy(dtype=np.float64)))
                # Native hourly meteorology and daily groupby reductions can
                # retain float32. Compare within four float32 ulps, recording
                # actual numerical errors rather than claiming bit identity.
                np.testing.assert_allclose(actual_mean, source[day_col], rtol=5e-7, atol=1e-8)
                met_errors[day_col + '_reaggregation_abs_error'] = abs(actual_mean - float(source[day_col]))
            wind_vector = float(np.hypot(sub.U10_ms.to_numpy(dtype=np.float64).mean(), sub.V10_ms.to_numpy(dtype=np.float64).mean()))
            np.testing.assert_allclose(wind_vector, source.Wind_speed, rtol=5e-7, atol=1e-6)
            scalar = float(sub.WS10_scalar_ms.mean())
            station_checks.append({'event_id': case.event_id, 'Date': core, 'Site': site, 'station_name': name,
                                   'qualifying_site': source.primary_same_station_qualified,
                                   'PM25_n_hours': int(sub['PM2.5'].count()), 'O3_n_valid8h_windows': n8,
                                   'PM25_daily_recalculated': pm, 'PM25_daily_source': source.CPM,
                                   'O3_MDA8_recalculated': o3, 'O3_MDA8_source': source.CO3,
                                   'wind_vector_mean_speed': wind_vector, 'hourly_scalar_wind_mean': scalar,
                                   'vector_to_scalar_ratio': wind_vector / scalar if scalar > 0 else np.nan,
                                   'RH_daytime_end9to18_mean': sub.loc[sub.hour_end_local.between(9,18), 'RH_pct'].mean(),
                                   'SSR_daytime_end9to18_mean': sub.loc[sub.hour_end_local.between(9,18), 'SSR_Wm2'].mean(),
                                   'hourly_reaggregation_match_within_source_precision': True,
                                   **met_errors})
        for view, frame in [('all35', selected), ('core_qualifying_sites', selected.loc[selected.Site.isin(core_rows.loc[core_rows.primary_same_station_qualified, 'Site'])])]:
            for timestamp, sub in frame.groupby('timestamp_local', sort=True):
                rec = {'event_id': case.event_id, 'station_group': view, 'timestamp_BJT': timestamp,
                       'timestamp_UTC': timestamp.tz_localize('Asia/Shanghai').tz_convert('UTC'),
                       'offset_hours_from_core_start': (timestamp - core).total_seconds() / 3600,
                       'is_core_hour': bool(((timestamp - pd.Timedelta(hours=1)).normalize() == core)),
                       'n_sites_expected': int(frame.Site.nunique()), 'n_source_rows': len(sub)}
                for field in ['PM2.5', 'O3', 'O3_rolling8h_mean_min6'] + weather_fields:
                    rec[field + '_n'] = int(sub[field].count())
                    rec[field + '_median'] = float(sub[field].median())
                    rec[field + '_P25'] = float(sub[field].quantile(.25))
                    rec[field + '_P75'] = float(sub[field].quantile(.75))
                summaries.append(rec)
                if rec['is_core_hour']:
                    diurnal.append(dict(rec, local_hour_end=24 if timestamp.hour == 0 else timestamp.hour))
        case_hour_quality.append({'event_id': case.event_id, 'core_date': core.strftime('%Y-%m-%d'),
                                  'expected_endpoint_hours': 96, 'expected_sites': 35,
                                  'expected_station_hour_rows': 3360, 'actual_station_hour_rows': len(selected),
                                  'meteorology_rows_complete': True,
                                  'PM25_nonmissing_station_hours': int(selected['PM2.5'].notna().sum()),
                                  'O3_nonmissing_station_hours': int(selected.O3.notna().sum()),
                                  'core_pollutants_reaggregate_to_source': True,
                                  'core_pollutant_comparison_atol': 1e-10,
                                  'core_meteorology_reaggregate_within_float32_precision': True,
                                  'core_meteorology_comparison_rtol': 5e-7,
                                  'site_input_averaging_performed': False})
    pd.concat(all_long, ignore_index=True).to_parquet(OUT / '4个单日窗口_全部站点逐小时真实观测ERA5.parquet', index=False)
    csv(pd.DataFrame(summaries), '4个单日窗口_小时演变中位数四分位数_作图数据.csv')
    csv(pd.DataFrame(diurnal), '4个核心单日_日变化中位数四分位数_作图数据.csv')
    csv(pd.DataFrame(station_checks), '4个核心单日_小时重算日值独立核验与风速抵消诊断.csv')
    jsave(case_hour_quality, '4个单日窗口_逐小时资料质量核验.json')
    print('HOURLY_DIAGNOSTICS_OK', json.dumps(case_hour_quality, ensure_ascii=False), flush=True)
    return pd.DataFrame(station_checks)


def report_results(singles, audit, controls, station_checks):
    sensitivities = pd.read_csv(OUT / '预定18情景敏感性_数量.csv')
    # Unique date ranges, not duplicated across factorial scenarios.
    events = pd.read_csv(OUT / '预定18情景敏感性_全部候选.csv')
    if len(events):
        grouping = ['start', 'end', 'days']
        unique = events.groupby(grouping, dropna=False).agg(scenario_count=('scenario', 'nunique'),
                                                         scenarios=('scenario', lambda x: '|'.join(sorted(set(x))))).reset_index()
        csv(unique, '预定敏感性_唯一连续窗口目录_不替代primary.csv')
    md = [
        '# 北京静稳与强光化学单日个例筛选结果',
        '',
        '本目录对应老师Word第三步北京“静稳＋强光化学”个例清单。所有结果基于真实观测与ERA5资料，已连接原分季K-means类别；尚未运行WRF-Chem。',
        '',
        '## 原冻结主筛结果',
        '',
        f'127225条原站点日全部保留；质量合格双目标站点日{audit["valid_paired_case_station_days"]}条。共有126条站点日在同一站同时满足全部物理与污染物条件，形成4个达到城市覆盖要求的合格单日，但没有相邻两天均达标的连续过程。原冻结“至少2个连续日”主终点为0，未修改任何阈值。',
        '',
        '同站条件：4—9月；日合成风速≤本站本季P35；通风代理量≤P50；日均气温≥P75且≥25 ℃；向下短波辐射日均通量≥P75；PM₂.₅和O₃ MDA8均≥各自本站本季P75。城市日须有至少25个有效双目标站，且合格站数≥max(3, ceil(20%×有效站数))。P75为相对高值，不能等同于法定超标；日均辐射单位为W m⁻²。',
        '',
        '## 老师第三步的单日候选目录',
        '',
        '老师原要求没有规定最少连续天数，故将上述4个真实合格单日另列模拟候选。它们与原主筛使用完全相同的同站条件和城市覆盖条件，仅在独立补充目录中按单日描述，不将其称为连续污染过程。按合格站覆盖比例、固定1日长度、联合幅度及日期排序，并在已有OOF日历内选前2日；日期在读取预测前锁定。',
        '',
        '|日期|季节气象类别|有效站数|同站全部条件合格站|比例|单日目录角色|',
        '|---|---|---:|---:|---:|---|',
    ]
    for case in singles.itertuples(index=False):
        role = f'推荐第{int(case.recommended_rank)}' if case.recommended_single_day else ('OOF期备选' if case.within_predefined_OOF_period else '初始训练期物理候选')
        md.append(f'|{case.Date:%Y-%m-%d}|{case.dominant_regime}|{case.n_valid}|{case.qualifying_n}|{case.qualifying_fraction:.1%}|{role}|')
    md += ['', '核心为本地单日24 h，建议窗口为核心前48 h至核心结束后24 h，合计96 h。BJT和UTC均已列出；所有“simulation”字段表示待模拟窗口，simulations_performed始终为false。',
           '', '## 对照与不确定性', '',
           f'18个预定敏感性情景已全部独立复算，通过逐项完全一致核验。形成连续过程的情景有{int(sensitivities.continuous_events.gt(0).sum())}/18个，其中位于2018-03-01之后的有{int(sensitivities.events_after_20180301.gt(0).sum())}/18个；它们仅列敏感性附表，不替代原主筛。',
           '', '推荐单日对照沿用同年同季、同主导气象类别、两个污染物站内季节百分位中位数均≤0.5、当日双高比例≤0.2、天气IQR标准化L2≤2与类别L1≤1等固定条件。不存在严格匹配的推荐日仍保留；不通过放宽阈值或重新挑选核心日获取对照。',
           '', '## 小时演变与图注', '',
           '每个候选窗口均输出35站×96 h真实小时表、全站及核心合格站两组的逐小时中位数/P25/P75。核心日PM₂.₅日均值、O₃ MDA8及ERA5日均气象值已直接从小时资料独立重算：污染物绝对差≤10⁻¹⁰，气象在原始float32数据精度内逐站一致，实际差值列于审计表。缺测保持缺测，未插值、未将站点合成为模型输入。',
           '', '建议正文图采用2行×3列：每行一个推荐日，左列PM₂.₅/O₃真实小时演变（分别设轴并清楚标单位），中列气温/辐射，右列标量小时风速/边界层高度；用淡灰区间标核心24 h，正文图注说明曲线为站点中位数、阴影为P25—P75、n为当时有效站数。各污染物轴与线颜色一致。OOF预测只能在日尺度单独展示，不能画成小时预测曲线。',
           '', '风速须区分：聚类及主筛使用日平均U/V合成风速；小时诊断使用每小时sqrt(U²+V²)及其日均值。风向转变会造成日矢量抵消，两者均已输出以检验“静稳”描述，不把低合成风速直接解释成全天每小时小风。',
           '', '真实OOF预测按目标/spec保留，天气模型与加入O₃的条件模型分别标识；2015-07-12不在滚动OOF期，预测留空。日期筛选未读取预测误差或SHAP。SHAP由主流程另行合并，当前目录不伪造贡献值。',
           '', '现阶段识别的是有观测支持的气象—污染共同条件，为后续WRF-Chem机制试验提供日期与资料。并未据此证明反应途径，也没有WRF-Chem模拟输出。', '']
    (OUT / '北京个例筛选结果与图注.md').write_text('\n'.join(md), encoding='utf-8')
    # A compact case scalar-vs-vector table useful for interpreting stagnation.
    recs = []
    for event_id, group in station_checks.groupby('event_id'):
        for view, sub in [('all35', group), ('qualifying', group.loc[group.qualifying_site])]:
            recs.append({'event_id': event_id, 'station_group': view, 'n_sites': len(sub),
                         'vector_speed_median': sub.wind_vector_mean_speed.median(),
                         'scalar_speed_mean_median': sub.hourly_scalar_wind_mean.median(),
                         'vector_to_scalar_ratio_median': sub.vector_to_scalar_ratio.median()})
    csv(pd.DataFrame(recs), '4个核心单日_日矢量风速与小时标量风速对照.csv')


def main():
    data, daily, audit = independent_audit()
    singles = lock_single_days(data, daily, audit)
    controls = single_day_controls(daily, singles)
    oof_diagnostics(data, singles, controls)
    station_checks = hourly_diagnostics(data, singles)
    report_results(singles, audit, controls, station_checks)
    jsave({'completed_utc': datetime.now(timezone.utc).isoformat(), 'independent_audit_passed': True,
           'primary_continuous_candidates_unchanged': 0, 'single_day_candidates': 4,
           'single_day_recommended_dates': singles.loc[singles.recommended_single_day, 'Date'].dt.strftime('%Y-%m-%d').tolist(),
           'hours_per_window': 96, 'sites_per_window': 35, 'source_station_hours_exported': 4 * 96 * 35,
           'predictions_loaded_only_after_observational_date_lock': True,
           'simulations_performed': False}, '单日补充诊断完成清单.json')
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
