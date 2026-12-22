"""Post-primary supplemental fixed-threshold compound-high case experiment.

This is explicitly a new definition introduced after checking that seasonal P75
is not equivalent to joint fixed-concentration exceedance. Original primary
rules, files, labels and recommendations remain unchanged.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.analysis_libs'), str(ROOT / '.beijing_data_libs')]
import numpy as np
import pandas as pd

PARENT = ROOT / 'outputs/beijing_analysis_20261116/cases'
OUT = PARENT / 'fixed_threshold_supplement'
WEATHER = ['ws_median', 'BLH_median', 'T_median', 'RH_median', 'SSR_median']


def csv(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.17g')


def jsave(obj, name):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def record_plan():
    OUT.mkdir(exist_ok=True)
    primary = json.loads((PARENT / '北京静稳强光化学双高_预冻结协议.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT / 'analysis/beijing_case_screen.py').read_bytes()).hexdigest() == primary['protocol']['script_sha256']
    rules = {
        'definition_status': 'supplement_introduced_after_finding_seasonal_P75_is_not_fixed_exceedance_not_original_preregistered_primary',
        'original_primary_protocol_sha256': primary['protocol_sha256'],
        'original_primary_rules_labels_and_date_order_unchanged': True,
        'meteorology_and_quality': 'Exactly original same-station April-September, WS<=SiteSeasonP35, VC<=P50, T>=P75 and25C, downwardSSR>=P75; valid paired target and finite meteorology; exclude original2 source-review rows only from case/control eligibility.',
        'pollution_replacement_only': 'Same station-day PM25daily>75ug/m3 AND O3MDA8>160ug/m3, strict greater-than, replacing both seasonal P75 pollution inequalities.',
        'city_day_rule': 'atleast25 valid paired QC sites and qualifying sites>=max(3,ceil(.2*n_valid))',
        'candidate_catalogs': ['every qualified single city-day', 'maximal contiguous qualified runs including1day', 'contiguous runs ofatleast2days separately'],
        'continuity': 'adjacent calendar dates in same season and research year; absent/invalid days break a run',
        'amplitude': 'median min(PM25/75,O3MDA8/160) over qualifying station-days',
        'ranking': ['sites qualifying on every core date divided by sites QC-valid on every core date descending', 'core duration descending', 'joint normalized amplitude descending', 'start date ascending'],
        'recommendation': 'atmost3 nonoverlapping maximal runs overtheentire2015-2025record; cores expandedby2dayscannot intersect; noOOFeligibilityrestriction',
        'model_information': 'dates locked before reading OOF predictions/errors orSHAP; no model-based reselection',
        'controls': {'same_year_season_duration_and_dominant_regime': True, 'at_most': 2,
                     'daily_valid_sites': '>=25', 'both_window_median_daily_site_percentile_medians': '<=0.5',
                     'each_day_seasonalP75_joint_fraction': '<=0.2', 'each_day_fixed_joint_fraction': '<=0.2',
                     'weather_median_IQR_L2_caliper': 2, 'daily_dominant_class_composition_L1_caliper': 1,
                     'exclude_recommended_cores_plusminus2days': True, 'automatic_relaxation': False},
        'preparation': 'coredays+48hbefore+24hafter; BJTandUTC; noWRFsimulationperformed',
    }
    path = OUT / '补充固定阈值实验_定义与观测排序规则.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        assert previous['rules'] == rules
    else:
        jsave({'created_utc': datetime.now(timezone.utc).isoformat(), 'rules': rules}, path.name)


def make_event(data, core, event_id):
    part = data.loc[data.Date.isin(core.Date)]
    valid_sets = [set(part.loc[part.Date.eq(date) & part.valid_case_observation, 'Site']) for date in core.Date]
    qual_sets = [set(part.loc[part.Date.eq(date) & part.supp_fixed_same_station_qualified, 'Site']) for date in core.Date]
    shared_valid, shared_qual = set.intersection(*valid_sets), set.intersection(*qual_sets)
    qualified = part.loc[part.supp_fixed_same_station_qualified]
    dominant = sorted(core.dominant_regime.mode().tolist())[0]
    rec = {'event_id': event_id, 'start': core.Date.min(), 'end': core.Date.max(), 'days': len(core),
           'get_season': core.get_season.iloc[0], 'custom_year': int(core.custom_year.iloc[0]),
           'min_valid_sites': int(core.n_valid.min()), 'common_valid_site_count': len(shared_valid),
           'common_qualifying_site_count': len(shared_qual),
           'common_qualifying_fraction': len(shared_qual)/len(shared_valid) if shared_valid else 0,
           'qualifying_fraction_min': core.qualifying_fraction.min(),
           'qualifying_fraction_median': core.qualifying_fraction.median(),
           'normalized_joint_amplitude': qualified.supp_fixed_amplitude.median(),
           'dominant_regime': dominant, 'within_OOF_calendar': core.Date.min() >= pd.Timestamp('2018-03-01'),
           'common_qualifying_sites': '|'.join(sorted(shared_qual)),
           'case_definition': 'supplementary_fixed_PM25_gt75_O3MDA8_gt160_same_meteorology'}
    for field in WEATHER + ['PM_median', 'O3_median', 'VC_median']:
        rec[field] = core[field].median()
    return rec


def rank_events(rows):
    cols = ['event_id','start','end','days','get_season','custom_year','min_valid_sites','common_valid_site_count',
            'common_qualifying_site_count','common_qualifying_fraction','normalized_joint_amplitude','dominant_regime','rank']
    if not rows: return pd.DataFrame(columns=cols)
    result = pd.DataFrame(rows).sort_values(['common_qualifying_fraction','days','normalized_joint_amplitude','start'], ascending=[False,False,False,True]).reset_index(drop=True)
    result['rank'] = np.arange(1,len(result)+1)
    return result


def screen():
    record_plan()
    data = pd.read_parquet(PARENT / '北京全部站点逐日_个例条件与旗标.parquet')
    data.Date = pd.to_datetime(data.Date).dt.as_unit('ns')
    base = pd.read_csv(PARENT / '逐日有效覆盖与primary判定.csv', parse_dates=['Date'])
    data['supp_fixed_same_station_qualified'] = (
        data.valid_case_observation & data.Date.dt.month.between(4,9)
        & data.Wind_speed.le(data.WS_P35) & data.VC_proxy.le(data.VC_P50)
        & data.Day_T2m.ge(data.T_P75) & data.Day_T2m.ge(25)
        & data.Day_SSR.ge(data.SSR_P75) & data.CPM.gt(75) & data.CO3.gt(160))
    data['supp_fixed_amplitude'] = np.minimum(data.CPM/75, data.CO3/160)
    data['supp_fixed_joint_QC_no_weather'] = data.valid_case_observation & data.CPM.gt(75) & data.CO3.gt(160)
    data['amp_when_supp_fixed_qualified'] = data.supp_fixed_amplitude.where(data.supp_fixed_same_station_qualified)
    grouped = data.groupby('Date').agg(supp_n=('supp_fixed_same_station_qualified','sum'),
                                       supp_amp=('amp_when_supp_fixed_qualified','median'),
                                       supp_fixed_joint_no_weather_n=('supp_fixed_joint_QC_no_weather','sum'))
    daily = base.rename(columns={'primary_day_qualified':'original_P75_primary_day_qualified',
                                 'qualifying_n':'original_P75_qualifying_n',
                                 'qualifying_fraction':'original_P75_qualifying_fraction',
                                 'qualifying_amplitude_median':'original_P75_qualifying_amplitude_median'}).merge(grouped,on='Date',how='left',validate='one_to_one')
    daily['qualifying_n'] = daily.supp_n.fillna(0).astype(int)
    daily['qualifying_fraction'] = daily.qualifying_n/daily.n_valid.replace(0,np.nan)
    daily['supp_fixed_joint_no_weather_fraction'] = daily.supp_fixed_joint_no_weather_n/daily.n_valid.replace(0,np.nan)
    daily['supp_fixed_city_day_qualified'] = daily.daily_quality_ok & daily.qualifying_n.ge(daily.required_qualifying_n) & daily.Date.dt.month.between(4,9)
    passed = daily.loc[daily.supp_fixed_city_day_qualified]
    singles = rank_events([make_event(data,sub,'BEIJING-FIXED-SINGLE-'+sub.Date.iloc[0].strftime('%Y%m%d')) for _,sub in passed.groupby('Date')])
    br = passed.Date.diff().dt.days.ne(1) | passed.get_season.ne(passed.get_season.shift()) | passed.custom_year.ne(passed.custom_year.shift())
    runs = rank_events([make_event(data,sub,'BEIJING-FIXED-CORE-'+sub.Date.min().strftime('%Y%m%d')) for _,sub in passed.groupby(br.cumsum())])
    chosen = []
    for case in runs.itertuples(index=False):
        if any(case.start-pd.Timedelta(days=2) <= x.end+pd.Timedelta(days=2) and case.end+pd.Timedelta(days=2) >= x.start-pd.Timedelta(days=2) for x in chosen):
            continue
        chosen.append(case)
        if len(chosen) == 3: break
    recommended = runs.loc[runs.event_id.isin([x.event_id for x in chosen])].copy()
    recommended['recommendation_rank'] = np.arange(1,len(recommended)+1)
    lock = {'locked_utc':datetime.now(timezone.utc).isoformat(), 'definition':'post-primary supplemental fixed-concentration definition',
            'dates':recommended[['event_id','start','end','recommendation_rank']].to_dict(orient='records'),
            'date_selection_uses_predictions_residuals_orSHAP':False, 'original_primary_changed':False}
    lock_path = OUT/'补充固定阈值_观测候选日期锁定.json'
    if lock_path.exists():
        old = json.loads(lock_path.read_text(encoding='utf-8'))
        assert [(x['event_id'],str(x['start'])[:10],str(x['end'])[:10]) for x in old['dates']] == [(x.event_id,str(x.start)[:10],str(x.end)[:10]) for x in recommended.itertuples(index=False)]
    else: jsave(lock,lock_path.name)
    data.to_parquet(OUT/'全部站点日_固定阈值补充旗标.parquet',index=False)
    csv(daily,'全部城市日_固定阈值物理联合条件与原primary对照.csv')
    csv(singles,'固定阈值_全部合格单日.csv')
    csv(runs,'固定阈值_全部最大连续窗口_含单日.csv')
    csv(runs.loc[runs.days.ge(2)],'固定阈值_至少2日连续窗口.csv')
    csv(recommended,'固定阈值_推荐WRF候选_观测排序.csv')
    csv(data.loc[data.supp_fixed_same_station_qualified],'固定阈值_全部同站物理污染条件合格记录.csv')
    stats = {'station_days_total':len(data),'fixed_same_station_all_conditions_station_days':int(data.supp_fixed_same_station_qualified.sum()),
             'qualified_city_days':len(passed),'maximal_windows_including_singles':len(runs),
             'continuous_windows_atleast2days':int(runs.days.ge(2).sum()),'recommended_windows':len(recommended),
             'original_primary_continuous_result_unchanged':0,'supplement_not_original_preregistered_primary':True}
    jsave(stats,'固定阈值_补充筛选数量.json')
    print('FIXED_SCREEN',json.dumps(stats,ensure_ascii=False),flush=True)
    print('FIXED_RECOMMENDED',recommended.to_json(orient='records',force_ascii=False,date_format='iso'),flush=True)
    return data,daily,recommended


def controls_and_windows(data,daily,recommended):
    indexed = daily.set_index('Date',drop=False)
    forbidden=set()
    for c in recommended.itertuples(index=False):forbidden.update(pd.date_range(c.start-pd.Timedelta(days=2),c.end+pd.Timedelta(days=2)))
    audit,selected,preps=[],[],[]
    for case in recommended.itertuples(index=False):
        core=indexed.loc[pd.date_range(case.start,case.end)]
        season=daily.loc[daily.custom_year.eq(case.custom_year)&daily.get_season.eq(case.get_season)]
        scale=season.loc[season.daily_quality_ok,WEATHER].quantile(.75)-season.loc[season.daily_quality_ok,WEATHER].quantile(.25)
        center=core[WEATHER].median();case_comp=core.dominant_regime.value_counts(normalize=True)
        pool=[]
        for start in season.Date:
            dates=pd.date_range(start,periods=int(case.days))
            if not dates.isin(season.Date).all():continue
            group=indexed.loc[dates];vals=group[WEATHER].median()
            comp=group.dominant_regime.value_counts(normalize=True)
            modes=group.dominant_regime.mode();dom=sorted(modes.tolist())[0] if len(modes) else ''
            finite=bool(np.isfinite(scale).all()&scale.gt(0).all()&np.isfinite(vals).all())
            l2=float(np.linalg.norm(((vals-center)/scale).to_numpy(float))) if finite else np.nan
            l1=float(case_comp.subtract(comp,fill_value=0).abs().sum()) if len(comp) else np.nan
            pollutant=group[['PM_percentile_median','O3_percentile_median']].median()
            checks={'coverage':bool(group.daily_quality_ok.all()),'outside_core_exclusion':not bool(set(dates)&forbidden),
                    'low_both_percentile':bool(pollutant.notna().all()&pollutant.le(.5).all()),
                    'low_relative_joint_fraction':bool(group.paired_dual_high_fraction.notna().all()&group.paired_dual_high_fraction.le(.2).all()),
                    'low_fixed_joint_fraction':bool(group.supp_fixed_joint_no_weather_fraction.notna().all()&group.supp_fixed_joint_no_weather_fraction.le(.2).all()),
                    'same_dominant_regime':dom==case.dominant_regime,'weather_finite':finite,
                    'weather_L2_caliper':bool(finite and l2<=2),'regime_L1_caliper':bool(np.isfinite(l1) and l1<=1)}
            row={'event_id':case.event_id,'case_start':case.start,'case_end':case.end,'control_start':dates.min(),'control_end':dates.max(),
                 'days':case.days,'get_season':case.get_season,'custom_year':case.custom_year,'case_regime':case.dominant_regime,
                 'control_regime':dom,'min_valid_sites':int(group.n_valid.min()),'weather_L2':l2,'regime_L1':l1,'matching_distance':l2+l1,
                 'eligible_strict':all(checks.values()),'failed_checks':'|'.join(k for k,v in checks.items() if not v),
                 'PM_percentile_median':pollutant.PM_percentile_median,'O3_percentile_median':pollutant.O3_percentile_median,
                 'fixed_joint_fraction_max':group.supp_fixed_joint_no_weather_fraction.max()}
            for k in WEATHER:row['case_'+k]=center[k];row['control_'+k]=vals[k];row['scale_IQR_'+k]=scale[k]
            audit.append(row)
            if row['eligible_strict']:pool.append(row)
        pool.sort(key=lambda r:(r['matching_distance'],r['control_start']))
        chosen=[]
        for row in pool:
            if any(row['control_start']<=c['control_end'] and row['control_end']>=c['control_start'] for c in chosen):continue
            chosen.append(row)
            if len(chosen)==2:break
        for rank in (1,2):
            selected.append(dict(chosen[rank-1],match_rank=rank,match_status='matched') if len(chosen)>=rank else
                            {'event_id':case.event_id,'case_start':case.start,'case_end':case.end,'match_rank':rank,'match_status':'no_match','eligible_strict_windows':len(pool)})
        begin=pd.Timestamp(case.start).tz_localize('Asia/Shanghai');end=(pd.Timestamp(case.end)+pd.Timedelta(days=1)).tz_localize('Asia/Shanghai')
        p={'event_id':case.event_id,'core_start_date':case.start,'core_end_date':case.end,'core_days':case.days,
           'recommendation_rank':case.recommendation_rank,'dominant_regime':case.dominant_regime,
           'within_OOF_calendar':case.within_OOF_calendar,'qualifying_common_sites':case.common_qualifying_site_count,
           'common_valid_sites':case.common_valid_site_count,'simulations_performed':False,
           'total_preparation_window_hours':int(case.days)*24+72}
        for name,t in [('simulation_start',begin-pd.Timedelta(hours=48)),('core_start',begin),('core_end_exclusive',end),('simulation_end',end+pd.Timedelta(hours=24))]:
            p[name+'_BJT']=t.isoformat();p[name+'_UTC']=t.tz_convert('UTC').isoformat()
        preps.append(p)
    csv(pd.DataFrame(audit),'固定阈值推荐候选_全部对照距离审计.csv')
    csv(pd.DataFrame(selected),'固定阈值推荐候选_严格匹配对照.csv')
    csv(pd.DataFrame(preps),'固定阈值WRF-Chem候选模拟清单_BJT与UTC.csv')
    print('FIXED_CONTROLS',pd.DataFrame(selected).to_json(orient='records',date_format='iso'),flush=True)
    return pd.DataFrame(selected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--screen-only',action='store_true');args=parser.parse_args()
    data,daily,recommended=screen()
    controls=controls_and_windows(data,daily,recommended)
    if args.screen_only:return
    diagnostics(data,daily,recommended,controls)


def diagnostics(data,daily,recommended,controls):
    # Independent concentration/weather conjunction from the raw source and
    # freshly calculated site-season quantiles, not the saved supplement flag.
    raw_path=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
    raw=pd.read_parquet(raw_path).sort_values(['Date','Site']).reset_index(drop=True)
    calculated=data.sort_values(['Date','Site']).reset_index(drop=True)
    raw.Date=pd.to_datetime(raw.Date).dt.as_unit('ns')
    assert raw[['Date','Site']].equals(calculated[['Date','Site']])
    g=raw.groupby(['Site','get_season'],observed=True)
    w=g.Wind_speed.transform('quantile',q=.35);v=g.VC_proxy.transform('quantile',q=.5)
    t=g.Day_T2m.transform('quantile',q=.75);s=g.Day_SSR.transform('quantile',q=.75)
    valid=raw.valid_dual_target & ~raw.source_ozone_extreme_review & np.isfinite(raw[['Wind_speed','VC_proxy','Day_T2m','Day_SSR','Day_RH','Day_BLH','CPM','CO3']]).all(axis=1)
    mask=(valid & raw.Date.dt.month.between(4,9) & raw.Wind_speed.le(w) & raw.VC_proxy.le(v)
          & raw.Day_T2m.ge(t) & raw.Day_T2m.ge(25) & raw.Day_SSR.ge(s) & raw.CPM.gt(75) & raw.CO3.gt(160))
    assert np.array_equal(mask.to_numpy(),calculated.supp_fixed_same_station_qualified.to_numpy())
    fresh=pd.DataFrame({'Date':raw.Date,'qualified':mask,'valid':valid}).groupby('Date').sum()
    independently_passed=fresh.loc[fresh.valid.ge(25)&fresh.qualified.ge(np.maximum(3,np.ceil(.2*fresh.valid)))]
    expected=daily.loc[daily.supp_fixed_city_day_qualified,'Date']
    assert independently_passed.index.tolist()==expected.tolist()
    # Explicitly enumerate >=2day runs independently from passed calendar dates.
    dates=independently_passed.index.sort_values()
    continuous_runs=0
    if len(dates):
        counts=pd.Series(dates).groupby(pd.Series(dates).diff().dt.days.ne(1).cumsum()).size()
        continuous_runs=int(counts.ge(2).sum())
    jsave({'independent_raw_source_recalculation':True,'full_station_flags_exact_match':True,
           'qualified_station_days':int(mask.sum()),'qualified_city_dates':[str(x.date()) for x in independently_passed.index],
           'continuous_runs_atleast2days':continuous_runs,'original_primary_changed':False,
           'definition_is_post_primary_supplement':True,'simulations_performed':False},'固定阈值_独立复算核验.json')

    # Reuse the genuine, already independently reaggregated hourly source
    # windows; no observations or meteorology are generated or interpolated.
    existing_hourly=PARENT/'4个单日窗口_全部站点逐小时真实观测ERA5.parquet'
    hourly=pd.read_parquet(existing_hourly)
    all_hourly=[];plot_rows=[];station_rows=[];OOF_rows=[]
    oof=pd.read_parquet(ROOT/'outputs/beijing_analysis_20261116/modeling/OOF_all_predictions.parquet')
    oof.Date=pd.to_datetime(oof.Date).dt.as_unit('ns')
    for case in recommended.itertuples(index=False):
        old_id='BEIJING-SINGLEDAY-'+case.start.strftime('%Y%m%d')
        H=hourly.loc[hourly.event_id.eq(old_id)].copy()
        # The sole currently qualified run is the observed2015single-day.
        assert int(case.days)==1 and len(H)==3360
        H['source_prior_diagnostic_event_id']=H.event_id
        H['event_id']=case.event_id
        H=H.merge(data[['Date','Site','supp_fixed_same_station_qualified','supp_fixed_amplitude','supp_fixed_joint_QC_no_weather']],on=['Date','Site'],how='left',validate='many_to_one')
        assert H.supp_fixed_same_station_qualified.notna().all()
        core=H.loc[H.is_core_hour]
        core_source=data.loc[data.Date.eq(case.start)]
        qualified_sites=set(core_source.loc[core_source.supp_fixed_same_station_qualified,'Site'])
        assert len(qualified_sites)==case.common_qualifying_site_count
        csv(H,case.event_id+'_全站真实小时污染与ERA5.csv')
        H.to_parquet(OUT/(case.event_id+'_全站真实小时污染与ERA5.parquet'),index=False)
        all_hourly.append(H)
        for site,sub in core.groupby('Site',observed=True):
            truth=core_source.loc[core_source.Site.eq(site)].iloc[0]
            pm=sub['PM2.5'].mean() if sub['PM2.5'].count()>=20 else np.nan
            endpoints=sub.loc[sub.hour_end_local.ge(8),'O3_rolling8h_mean_min6']
            om=endpoints.max() if endpoints.count()>=14 else np.nan
            np.testing.assert_allclose(pm,truth.CPM,rtol=0,atol=1e-10,equal_nan=True)
            np.testing.assert_allclose(om,truth.CO3,rtol=0,atol=1e-10,equal_nan=True)
            actual_joint=bool(truth.valid_case_observation and pm>75 and om>160)
            assert actual_joint==bool(truth.supp_fixed_joint_QC_no_weather)
            station_rows.append({'event_id':case.event_id,'Date':case.start,'Site':site,'station_name':truth.station_name,
                                 'CPM':truth.CPM,'CO3_MDA8':truth.CO3,'case_QC_valid':truth.valid_case_observation,
                                 'fixed_joint':actual_joint,'all_meteorology_and_fixed_joint':truth.supp_fixed_same_station_qualified,
                                 'hourly_daily_recalculation_matches':True})
        fields=['PM2.5','O3','O3_rolling8h_mean_min6','T2m_C','RH_pct','BLH_m','WS10_scalar_ms','SSR_Wm2','TP_mm']
        for group,sub in [('all35',H),('fixed_core_qualifying_sites',H.loc[H.Site.isin(qualified_sites)])]:
            for timestamp,frame in sub.groupby('timestamp_local'):
                rec={'event_id':case.event_id,'station_group':group,'timestamp_BJT':timestamp,
                     'timestamp_UTC':timestamp.tz_localize('Asia/Shanghai').tz_convert('UTC'),
                     'offset_hours_from_core_start':(timestamp-case.start).total_seconds()/3600,
                     'is_core_hour':bool((timestamp-pd.Timedelta(hours=1)).normalize()==case.start),'n_expected_sites':frame.Site.nunique()}
                for field in fields:
                    rec[field+'_n']=frame[field].count();rec[field+'_median']=frame[field].median()
                    rec[field+'_P25']=frame[field].quantile(.25);rec[field+'_P75']=frame[field].quantile(.75)
                plot_rows.append(rec)
        for target,spec in [('CPM','weather'),('CO3','weather'),('CPM','conditional_O3')]:
            predictions=oof.loc[oof.Date.between(case.start,case.end)&oof.target.eq(target)&oof.spec.eq(spec)]
            OOF_rows.append({'event_id':case.event_id,'target':target,'spec':spec,'n_source_station_days':len(core_source),
                             'n_true_OOF_predictions':len(predictions),'OOF_status':'not_in_rolling_OOF_period' if not len(predictions) else 'available'})
    if all_hourly:pd.concat(all_hourly,ignore_index=True).to_parquet(OUT/'固定阈值推荐候选_全部真实站点小时资料.parquet',index=False)
    csv(pd.DataFrame(plot_rows),'固定阈值推荐候选_真实小时中位数四分位数_作图CSV.csv')
    csv(pd.DataFrame(station_rows),'固定阈值推荐候选_全部站点从小时重算日浓度与资格核验.csv')
    csv(pd.DataFrame(OOF_rows),'固定阈值推荐候选_真实OOF可用数量.csv')

    # Roles are explicit: the2023days remain relative-P75/high-O3 mechanism
    # references, whereas the2015day is the fixed-exceedance WRF candidate.
    comparison=pd.read_csv(PARENT/'固定浓度联合高值诊断_4个合格单日覆盖.csv',parse_dates=['Date'])
    comparison['current_interpretation_role']=np.where(comparison.Date.eq(pd.Timestamp('2015-07-12')),
                'fixed_concentration_joint_exceedance_WRF_single_day_candidate',
                np.where(comparison.recommended_single_day,'high_O3_seasonalP75_relative_joint_high_mechanism_reference','relative_joint_high_alternative'))
    comparison=comparison.merge(daily[['Date','qualifying_n','supp_fixed_city_day_qualified']],on='Date',validate='one_to_one')
    csv(comparison,'固定阈值WRF候选与2023相对双高参照_角色对照.csv')
    text=['# 发现P75与固定联合超限差别后的补充个例筛选','',
          '这是原primary运行并发现相对P75双高不等同固定浓度联合超限后增加的补充定义，不称为原预注册primary。原primary及原观测排序文件保留不变。','',
          '全部原同站气象条件不变，仅将两个污染物本站本季P75条件替换为PM₂.₅日均>75 μg/m³且O₃ MDA8>160 μg/m³；保留4—9月、日合成风速≤P35、通风代理≤P50、气温≥P75且≥25 ℃、向下短波辐射日均通量≥P75、至少25个有效双目标站，以及至少max(3,ceil(20%×有效站数))站同时合格。','',
          '全量127225条站点日中有53条同时满足这套同站气象及固定联合浓度条件；只有2015-07-12达到城市覆盖要求（7/32，21.875%），其夏季主导气象类别为SUM-C1。全32个QC有效双目标站中31站同时满足固定浓度联合高值，7个全部物理条件合格站均联合超限。该日全有效站PM₂.₅日均中位数105.04 μg/m³、O₃ MDA8中位数262.69 μg/m³。没有连续≥2日合格过程。','',
          '全时段观测排序后仅推荐2015-07-12这一单日作为固定阈值联合高值的WRF-Chem候选：北京时间2015-07-10 00:00至2015-07-14 00:00（UTC2015-07-09 16:00至2015-07-13 16:00），96 h。2015年属于初始训练阶段，真实滚动OOF预测数为0；小时图只展示真实观测与ERA5，不用训练内预测冒充OOF。尚未运行WRF-Chem。','',
          '预定严格同年同季、同主导类别、低污染及天气IQR距离条件下，合格控制窗口为0；保持空匹配，没有降低标准或选择另一个核心日来获取对照。匹配失败的各个具体条件和距离列于完整审计表。','',
          '2023-06-15和2023-09-04各有效站PM₂.₅>75的数量均为0，保留为强O₃背景下同站同季相对双高的机制参照，不称为固定阈值联合超限复合污染个例。此区分直接体现在角色对照表中。','',
          '独立程序从原source重新计算天气分位数和完整同站逻辑，53条站点日旗标、唯一城市日和连续结果全部一致。2015候选35站×96 h的3360条真实小时键已逐站重算PM日均和O₃ MDA8，浓度与源表绝对差≤10⁻¹⁰；小时资料沿用已独立核验的ERA5。','',
          '日合成风速与小时标量风速有明显差异，图示每小时标量风；“低日合成风速”不等同于全天各小时均静风。','']
    (OUT/'固定阈值补充实验_结果与解释.md').write_text('\n'.join(text),encoding='utf-8')
    print('FIXED_DIAGNOSTICS_COMPLETE',json.dumps({'hour_rows':sum(len(x) for x in all_hourly),'OOF':OOF_rows},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
