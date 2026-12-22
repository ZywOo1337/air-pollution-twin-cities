"""Prefrozen, observation-only Beijing stagnation/photochemistry/dual-high cases.

No SHAP, prediction, residual, or model score is read or used for date selection.
All actual source station-days are retained and linked to the frozen K-means labels.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,itertools,json,math,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_libs'))
sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
import numpy as np
import pandas as pd

SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
CLUSTERS=ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
OUT=ROOT/'outputs/beijing_analysis_20261116/cases'
PROTOCOL=OUT/'北京静稳强光化学双高_预冻结协议.json'
SEASON_MAP={3:'春季',4:'春季',5:'春季',6:'夏季',7:'夏季',8:'夏季',9:'秋季',10:'秋季',11:'秋季',12:'冬季',1:'冬季',2:'冬季'}
WEATHER=['ws_median','BLH_median','T_median','RH_median','SSR_median']
SOURCE_FIELDS=['Date','Site','station_name','network_epoch','custom_year','get_season','Lon','Lat','grid_lat','grid_lon',
    'Wind_speed','Wind_from_deg','Day_BLH','VC_proxy','Day_T2m','Day_SSR','Day_RH','Day_TP',
    'CPM','CO3','valid_PM25_target','valid_O3_target','valid_dual_target','source_ozone_extreme_review']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')
def save_json(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def save_csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g',date_format='%Y-%m-%d')


def protocol_payload():
    return {
        'version':'beijing-observation-first-stagnant-photochemical-dual-high-v1',
        'purpose':'Teacher step3 Beijing candidate case list, conditioned on the observed meteorology and pollutants; no WRF-Chem execution',
        'source':{'file':str(SOURCE),'sha256':sha(SOURCE),'expected_actual_station_days':127225},
        'clustering':{'file':str(CLUSTERS),'sha256':sha(CLUSTERS),'join':['Date','Site'],'labels_recomputed':False},
        'script_sha256':sha(__file__),
        'reference':{'group':['Site','get_season'],'period':'2015-03-01 through2025-02-28',
            'site_version':'source original-name versions remain independent',
            'weather':'all finite actual source station-days within Site x season',
            'pollutants':'each target independently valid within Site x season; keep source high-value records in the reference distribution',
            'extreme_flag':'source_ozone_extreme_review excluded from case/control eligibility only; no training data are changed'},
        'primary':{'months':[4,5,6,7,8,9],'wind_speed_low_quantile':.35,'ventilation_low_quantile':.50,
            'temperature_high_quantile':.75,'temperature_absolute_min_degC':25.,
            'downward_shortwave_high_quantile':.75,'PM25_high_quantile':.75,'O3_MDA8_high_quantile':.75,
            'same_station_all_conditions':True,'min_valid_paired_sites':25,
            'qualifying_site_fraction':.20,'minimum_qualifying_site_count':3,
            'required_site_count':'max(3,ceil(fraction * n_valid_paired_QC_sites))',
            'minimum_consecutive_days':2,'continuity':'consecutive calendar dates within one research year and season; missing/invalid dates break runs'},
        'amplitude':'median over qualifying station-days of min(PM25/SiteSeasonP75, O3MDA8/SiteSeasonP75)',
        'ranking':['common qualifying site fraction descending','consecutive days descending','normalized joint amplitude descending','start date ascending'],
        'common_site_fraction':'number of sites qualifying on every core date / number of paired-QC-valid sites present on every core date',
        'event_regime_summary':'mode of daily dominant all-source-site classes, with lexical tie break; aggregate station-day composition is retained separately',
        'recommendation':{'date_start':'2018-03-01','date_end':'2025-02-28','at_most':3,
            'separation':'recommended cores extended by2calendar days on both sides may not intersect',
            'case_dates_are_chosen_before_controls':True,'require_a_match_to_remain_recommended':False,
            'OOF_prediction_availability':'root verifies after date lock; no model outputs are read here'},
        'sensitivity':{'wind_speed_quantiles':[.25,.35,.50],'daily_fractions':[.10,.20,.30],
            'absolute_temperature_cutoff':[True,False],'full_factorial_scenarios':18,
            'all_other_primary_rules_fixed':True,'not_used_to_replace_primary_cases':True},
        'controls':{'at_most_per_case':2,'same_research_year_season_duration':True,
            'min_daily_valid_paired_QC_sites':25,'same_window_dominant_regime':True,
            'pollutants':'window median of daily site-percentile medians <=0.5 for BOTH targets; daily paired-site dual-high fraction <=0.2',
            'weather_fields':WEATHER,'weather_aggregation':'median of daily medians, no input station averaging',
            'scale':'IQR across all daily-quality-valid dates within the same research year and season',
            'distance':'IQR-scaled weather L2 plus1.0 x daily-dominant-regime composition L1',
            'strict_calipers':{'weather_L2_max':2.,'regime_L1_max':1.},
            'exclusion':'all recommended case cores expanded by2days; chosen control cores for a case cannot overlap each other',
            'no_automatic_relaxation':True,'unmatched_cases_are_retained':True},
        'preparation_window':{'before_core_hours':48,'after_core_hours':24,
            'core_interval':'BJT core start00:00 inclusive through day-after-core-end00:00 exclusive',
            'observed_endpoint_labels':'first BJT corestart01:00, last BJT dayaftercoreend00:00',
            'time_zones':['Asia/Shanghai','UTC'],'simulation_performed':False},
        'forbidden_selection_inputs':['SHAP','model predictions','prediction residuals','model R2/RMSE','post-hoc relaxed threshold search'],
    }


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    payload=protocol_payload()
    if PROTOCOL.exists():
        old=json.loads(PROTOCOL.read_text(encoding='utf-8'))
        assert old['protocol']==payload,'Existing frozen protocol differs; do not silently replace it'
        return old
    record={'frozen_utc':datetime.now(timezone.utc).isoformat(),'protocol':payload,
            'protocol_sha256':hashlib.sha256(canonical(payload)).hexdigest()}
    save_json(PROTOCOL,record)
    print('PROTOCOL_FROZEN',record['protocol_sha256'],flush=True)
    return record


def verify_protocol():
    if not PROTOCOL.exists():raise RuntimeError('First run --protocol-only before any candidate screening')
    saved=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert saved['protocol']==protocol_payload(),'Frozen protocol, source, labels or implementation changed'
    assert saved['protocol_sha256']==hashlib.sha256(canonical(saved['protocol'])).hexdigest()
    return saved


def read_source():
    data=pd.read_parquet(SOURCE,columns=SOURCE_FIELDS)
    data['Date']=pd.to_datetime(data.Date).dt.as_unit('ns')
    labels=pd.read_parquet(CLUSTERS,columns=['Date','Site','Regime_code','Kmeans_cluster','PM25_P75','O3_P75'])
    labels['Date']=pd.to_datetime(labels.Date).dt.as_unit('ns')
    assert len(data)==len(labels)==127225
    assert not data.duplicated(['Date','Site']).any() and not labels.duplicated(['Date','Site']).any()
    merged=data.merge(labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert len(merged)==127225 and merged.Regime_code.notna().all()
    merged['source_station_day_id']=np.arange(1,len(merged)+1)
    return merged.sort_values(['Date','Site']).reset_index(drop=True)


def references(data):
    result=data.copy();g=result.groupby(['Site','get_season'],sort=False,observed=True)
    thresholds=[]
    definitions=[('Wind_speed',.25,'WS_P25'),('Wind_speed',.35,'WS_P35'),('Wind_speed',.50,'WS_P50'),
        ('VC_proxy',.50,'VC_P50'),('Day_T2m',.75,'T_P75'),('Day_SSR',.75,'SSR_P75'),
        ('CPM',.75,'PM_P75'),('CO3',.75,'O3_P75_case')]
    for field,q,name in definitions:
        result[name]=g[field].transform('quantile',q=q)
        table=g[field].quantile(q).rename('threshold').reset_index()
        table['field']=field;table['quantile']=q;table['threshold_name']=name
        table['n_reference']=g[field].count().to_numpy()
        thresholds.append(table)
    np.testing.assert_allclose(result.PM_P75,result.PM25_P75,rtol=1e-12,atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(result.O3_P75_case,result.O3_P75,rtol=1e-12,atol=1e-12,equal_nan=True)
    result['PM_percentile']=g.CPM.rank(method='average',pct=True)
    result['O3_percentile']=g.CO3.rank(method='average',pct=True)
    finite=np.isfinite(result[['Wind_speed','VC_proxy','Day_T2m','Day_SSR','Day_RH','Day_BLH','CPM','CO3']].to_numpy(float)).all(axis=1)
    result['valid_case_observation']=result.valid_dual_target&~result.source_ozone_extreme_review&finite
    result['warm_month']=result.Date.dt.month.between(4,9)
    result['flag_PM_high']=result.CPM.ge(result.PM_P75)
    result['flag_O3_high']=result.CO3.ge(result.O3_P75_case)
    result['flag_low_VC']=result.VC_proxy.le(result.VC_P50)
    result['flag_high_SSR']=result.Day_SSR.ge(result.SSR_P75)
    result['flag_T_seasonal']=result.Day_T2m.ge(result.T_P75)
    result['flag_T_absolute25']=result.Day_T2m.ge(25)
    result['flag_low_WS_primary']=result.Wind_speed.le(result.WS_P35)
    result['paired_relative_dual_high']=result.valid_case_observation&result.flag_PM_high&result.flag_O3_high
    result['normalized_joint_amplitude']=np.minimum(result.CPM/result.PM_P75,result.CO3/result.O3_P75_case)
    return result,pd.concat(thresholds,ignore_index=True)


def primary_flag(data,wsq=.35,absolute=True):
    col={.25:'WS_P25',.35:'WS_P35',.5:'WS_P50'}[wsq]
    flag=(data.valid_case_observation&data.warm_month&data.Wind_speed.le(data[col])&data.flag_low_VC&
        data.flag_T_seasonal&data.flag_high_SSR&data.flag_PM_high&data.flag_O3_high)
    if absolute:flag&=data.flag_T_absolute25
    return flag


def daily_base(data):
    calendar=pd.DataFrame({'Date':pd.date_range('2015-03-01','2025-02-28')})
    calendar['get_season']=calendar.Date.dt.month.map(SEASON_MAP)
    calendar['custom_year']=calendar.Date.dt.year-calendar.Date.dt.month.le(2).astype(int)
    grouped=data.groupby('Date',sort=True)
    counts=grouped.agg(n_source_sites=('Site','size'),n_valid=('valid_case_observation','sum'),
        source_extreme_review_n=('source_ozone_extreme_review','sum'),dual_high_n=('paired_relative_dual_high','sum'))
    good=data.loc[data.valid_case_observation]
    g=good.groupby('Date',sort=True)
    numeric={}
    for field,short in [('Wind_speed','ws'),('Day_BLH','BLH'),('VC_proxy','VC'),('Day_T2m','T'),
        ('Day_SSR','SSR'),('Day_RH','RH'),('Day_TP','TP'),('CPM','PM'),('CO3','O3')]:
        numeric[short+'_median']=g[field].median()
        numeric[short+'_P25']=g[field].quantile(.25)
        numeric[short+'_P75']=g[field].quantile(.75)
    for var in ['PM','O3']:numeric[var+'_percentile_median']=g[var+'_percentile'].median()
    summary=counts.join(pd.DataFrame(numeric))
    regime=data.groupby(['Date','Regime_code'],observed=True).size().rename('n').reset_index()
    dominant=regime.sort_values(['Date','n','Regime_code'],ascending=[True,False,True]).drop_duplicates('Date').set_index('Date')
    summary['dominant_regime']=dominant.Regime_code
    summary['dominant_regime_fraction']=dominant.n/summary.n_source_sites
    result=calendar.merge(summary,on='Date',how='left',validate='one_to_one')
    for c in ['n_source_sites','n_valid','source_extreme_review_n','dual_high_n']:result[c]=result[c].fillna(0).astype(int)
    result['paired_dual_high_fraction']=result.dual_high_n.div(result.n_valid.where(result.n_valid.gt(0)))
    result['daily_quality_ok']=result.n_valid.ge(25)
    result['source_date_present']=result.n_source_sites.gt(0)
    return result


def scenario_daily(data,base,flags,fraction=.20):
    slim=pd.DataFrame({'Date':data.Date,'qualifying':flags,'amplitude':data.normalized_joint_amplitude.where(flags)})
    sums=slim.groupby('Date').agg(qualifying_n=('qualifying','sum'),qualifying_amplitude_median=('amplitude','median'))
    daily=base.merge(sums,on='Date',how='left',validate='one_to_one')
    daily['qualifying_n']=daily.qualifying_n.fillna(0).astype(int)
    daily['required_qualifying_n']=np.maximum(3,np.ceil(fraction*daily.n_valid)).astype(int)
    daily['qualifying_fraction']=daily.qualifying_n.div(daily.n_valid.where(daily.n_valid.gt(0)))
    daily['primary_day_qualified']=daily.daily_quality_ok&daily.qualifying_n.ge(daily.required_qualifying_n)&daily.Date.dt.month.between(4,9)
    return daily


EVENT_FIELDS=['event_id','start','end','days','get_season','custom_year','min_valid_sites','common_valid_site_count',
    'common_qualifying_site_count','common_qualifying_fraction','qualifying_fraction_min','qualifying_fraction_median',
    'normalized_joint_amplitude','peak_date','dominant_regime','dominant_regime_fraction','rank']


def events(data,daily,flags,scenario='PRIMARY'):
    selected=daily.loc[daily.primary_day_qualified].copy()
    if selected.empty:return pd.DataFrame(columns=EVENT_FIELDS)
    breaks=selected.Date.diff().dt.days.ne(1)|selected.get_season.ne(selected.get_season.shift())|selected.custom_year.ne(selected.custom_year.shift())
    rows=[]
    for _,core in selected.groupby(breaks.cumsum(),sort=False):
        if len(core)<2:continue
        dates=core.Date
        part=data.loc[data.Date.isin(dates)]
        qualified=part.loc[flags.loc[part.index]]
        validsets=[set(part.loc[part.Date.eq(day)&part.valid_case_observation,'Site']) for day in dates]
        qualsets=[set(qualified.loc[qualified.Date.eq(day),'Site']) for day in dates]
        common_valid=set.intersection(*validsets);common_qual=set.intersection(*qualsets)
        all_regime=part.Regime_code.value_counts(normalize=True)
        aggregate_dominant=all_regime.index[np.flatnonzero(all_regime.to_numpy()==all_regime.max())]
        aggregate_dominant=sorted(aggregate_dominant)[0]
        dominant=sorted(core.dominant_regime.mode().tolist())[0]
        peak=core.sort_values(['qualifying_fraction','qualifying_amplitude_median','Date'],ascending=[False,False,True]).iloc[0]
        row={'event_id':f'{scenario}-{dates.min():%Y%m%d}','start':dates.min(),'end':dates.max(),'days':len(core),
            'get_season':core.get_season.iloc[0],'custom_year':int(core.custom_year.iloc[0]),
            'min_valid_sites':int(core.n_valid.min()),'common_valid_site_count':len(common_valid),
            'common_qualifying_site_count':len(common_qual),'common_qualifying_fraction':len(common_qual)/len(common_valid) if common_valid else 0.,
            'qualifying_fraction_min':float(core.qualifying_fraction.min()),'qualifying_fraction_median':float(core.qualifying_fraction.median()),
            'normalized_joint_amplitude':float(qualified.normalized_joint_amplitude.median()),'peak_date':peak.Date,
            'dominant_regime':dominant,'dominant_regime_fraction':float(core.dominant_regime.eq(dominant).mean()),
            'dominant_regime_all_station_days':aggregate_dominant,
            'dominant_regime_all_station_days_fraction':float(all_regime[aggregate_dominant]),
            'common_qualifying_sites':'|'.join(sorted(common_qual)),
            'regime_composition':json.dumps(all_regime.sort_index().to_dict(),sort_keys=True)}
        for field in ['ws_median','BLH_median','VC_median','T_median','SSR_median','RH_median','PM_median','O3_median']:
            row[field]=float(core[field].median())
        rows.append(row)
    if not rows:return pd.DataFrame(columns=EVENT_FIELDS)
    result=pd.DataFrame(rows).sort_values(['common_qualifying_fraction','days','normalized_joint_amplitude','start'],ascending=[False,False,False,True]).reset_index(drop=True)
    result['rank']=np.arange(1,len(result)+1)
    return result


def recommend(all_events):
    eligible=all_events.loc[all_events.start.ge(pd.Timestamp('2018-03-01'))].copy()
    chosen=[]
    for row in eligible.itertuples(index=False):
        if any(row.start-pd.Timedelta(days=2)<=old.end+pd.Timedelta(days=2) and row.end+pd.Timedelta(days=2)>=old.start-pd.Timedelta(days=2) for old in chosen):continue
        chosen.append(row)
        if len(chosen)==3:break
    if not chosen:return pd.DataFrame(columns=all_events.columns)
    result=pd.DataFrame([x._asdict() for x in chosen])
    result['recommendation_rank']=np.arange(1,len(result)+1)
    return result


def window_composition(frame):
    return frame.dominant_regime.value_counts(normalize=True).sort_index()


def match_controls(daily,recommended):
    full=daily.set_index('Date',drop=False);chosen_rows=[];all_windows=[]
    forbidden=set()
    for case in recommended.itertuples(index=False):forbidden.update(pd.date_range(case.start-pd.Timedelta(days=2),case.end+pd.Timedelta(days=2)))
    for case in recommended.itertuples(index=False):
        core=full.loc[pd.date_range(case.start,case.end)]
        season=daily.loc[daily.custom_year.eq(case.custom_year)&daily.get_season.eq(case.get_season)].copy()
        valid=season.loc[season.daily_quality_ok]
        scale=valid[WEATHER].quantile(.75)-valid[WEATHER].quantile(.25)
        case_values=core[WEATHER].median();case_comp=window_composition(core)
        # Match by the window mode of daily dominant classes, exactly as Changsha.
        case_dom=sorted(core.dominant_regime.mode().tolist())[0]
        candidates=[]
        for start in season.Date:
            dates=pd.date_range(start,periods=int(case.days))
            if not dates.isin(season.Date).all():continue
            group=full.loc[dates]
            quality=bool(group.daily_quality_ok.all())
            overlap=bool(set(dates)&forbidden)
            targets=group[['PM_percentile_median','O3_percentile_median']].median()
            low_targets=bool(targets.notna().all()&targets.le(.5).all())
            low_dual=bool(group.paired_dual_high_fraction.notna().all()&group.paired_dual_high_fraction.le(.2).all())
            modes=group.dominant_regime.mode();control_dom=sorted(modes.tolist())[0] if len(modes) else ''
            same_regime=control_dom==case_dom
            values=group[WEATHER].median();control_comp=window_composition(group)
            finite=bool(np.isfinite(scale).all()&scale.gt(0).all()&np.isfinite(values).all())
            distance=float(np.linalg.norm(((values-case_values)/scale).to_numpy(float))) if finite else np.nan
            regime_l1=float(case_comp.subtract(control_comp,fill_value=0).abs().sum()) if len(control_comp) else np.nan
            eligible=quality and not overlap and low_targets and low_dual and same_regime and finite and distance<=2 and regime_l1<=1
            reasons=[]
            if not quality:reasons.append('日有效双目标站不足25')
            if overlap:reasons.append('与核心及前后2日排除窗重叠')
            if not low_targets:reasons.append('目标百分位中位数未同时<=0.5')
            if not low_dual:reasons.append('并非每天双高比例<=0.2')
            if not same_regime:reasons.append('主导类别不同')
            if not finite:reasons.append('天气或IQR无效')
            if finite and distance>2:reasons.append('天气L2距离>2')
            if np.isfinite(regime_l1) and regime_l1>1:reasons.append('类别组成L1>1')
            row={'event_id':case.event_id,'case_start':case.start,'case_end':case.end,'control_start':dates[0],'control_end':dates[-1],
                'days':int(case.days),'get_season':case.get_season,'custom_year':int(case.custom_year),'case_dominant_regime':case_dom,
                'control_dominant_regime':control_dom,'min_valid_sites':int(group.n_valid.min()),'weather_L2':distance,
                'regime_L1':regime_l1,'matching_distance':distance+regime_l1,'eligible_strict':eligible,
                'PM_percentile_window_median':targets.PM_percentile_median,'O3_percentile_window_median':targets.O3_percentile_median,
                'dual_high_fraction_max':group.paired_dual_high_fraction.max(),'ineligibility_reason':'|'.join(reasons)}
            for field in WEATHER:
                row['case_'+field]=case_values[field];row['control_'+field]=values[field]
                row['delta_'+field]=values[field]-case_values[field]
                row['scale_IQR_'+field]=scale[field]
            candidates.append(row);all_windows.append(row)
        pool=sorted([x for x in candidates if x['eligible_strict']],key=lambda x:(x['matching_distance'],x['control_start']))
        selected=[]
        for row in pool:
            if any(row['control_start']<=old['control_end'] and row['control_end']>=old['control_start'] for old in selected):continue
            selected.append(row)
            if len(selected)==2:break
        for rank in [1,2]:
            if rank<=len(selected):chosen_rows.append(dict(selected[rank-1],match_rank=rank,match_status='matched'))
            else:chosen_rows.append({'event_id':case.event_id,'case_start':case.start,'case_end':case.end,'match_rank':rank,
                'match_status':'no_match','eligible_strict_windows':len(pool),'ineligibility_reason':'固定条件下没有独立非重叠对照；未放宽规则'})
    chosen=pd.DataFrame(chosen_rows) if chosen_rows else pd.DataFrame(columns=['event_id','case_start','case_end','match_rank','match_status','ineligibility_reason'])
    distances=pd.DataFrame(all_windows) if all_windows else pd.DataFrame(columns=['event_id','case_start','case_end','control_start','control_end','days','weather_L2','regime_L1','matching_distance','eligible_strict','ineligibility_reason'])
    return chosen,distances


def prep_windows(recommended):
    rows=[]
    for case in recommended.itertuples(index=False):
        core_start=pd.Timestamp(case.start).tz_localize('Asia/Shanghai')
        core_end=(pd.Timestamp(case.end)+pd.Timedelta(days=1)).tz_localize('Asia/Shanghai')
        before=core_start-pd.Timedelta(hours=48);after=core_end+pd.Timedelta(hours=24)
        row={'event_id':case.event_id,'core_start_date':case.start,'core_end_date':case.end,'core_days':case.days,
             'case_type':'静稳＋强光化学气象条件＋同站观测双高','dominant_regime':case.dominant_regime,
             'recommended_rank':case.recommendation_rank,'simulations_performed':False}
        for name,t in [('simulation_start',before),('core_interval_start',core_start),('core_interval_end_exclusive',core_end),
            ('simulation_end',after),('first_observed_endpoint',core_start+pd.Timedelta(hours=1)),('last_observed_endpoint',core_end)]:
            row[name+'_BJT']=t.isoformat();row[name+'_UTC']=t.tz_convert('UTC').isoformat()
        rows.append(row)
    columns=['event_id','core_start_date','core_end_date','core_days','case_type','dominant_regime','recommended_rank','simulations_performed']
    for name in ['simulation_start','core_interval_start','core_interval_end_exclusive','simulation_end','first_observed_endpoint','last_observed_endpoint']:
        columns.extend([name+'_BJT',name+'_UTC'])
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)


def run():
    frozen=verify_protocol();data=read_source();data,thresholds=references(data)
    flags=primary_flag(data);data['primary_same_station_qualified']=flags
    base=daily_base(data);daily=scenario_daily(data,base,flags)
    candidates=events(data,daily,flags)
    selected=recommend(candidates)
    # Persist the date lock before loading, computing or assigning controls.
    lock={'protocol_sha256':frozen['protocol_sha256'],'recommended_dates':selected[['event_id','start','end']].to_dict('records'),
          'ranking_uses_model_outputs':False,'locked_utc':datetime.now(timezone.utc).isoformat()}
    save_json(OUT/'推荐核心日期锁定.json',lock)
    first={'protocol_sha256':frozen['protocol_sha256'],'source_station_days':len(data),'primary_qualified_station_days':int(flags.sum()),
        'primary_qualified_dates':int(daily.primary_day_qualified.sum()),'primary_continuous_candidates':len(candidates),
        'primary_candidates_after_20180301':int(candidates.start.ge(pd.Timestamp('2018-03-01')).sum()) if len(candidates) else 0,
        'recommended_windows':len(selected),'paired_QC_valid_station_days':int(data.valid_case_observation.sum()),
        'days_with_at_least25_valid_sites':int(daily.daily_quality_ok.sum()),
        'daily_qualified_site_count_min':int(daily.loc[daily.primary_day_qualified,'qualifying_n'].min()) if daily.primary_day_qualified.any() else 0}
    save_json(OUT/'primary筛选首报.json',first);print('PRIMARY_RESULT',json.dumps(first,ensure_ascii=True),flush=True)
    data.to_parquet(OUT/'北京全部站点逐日_个例条件与旗标.parquet',index=False)
    save_csv(data,OUT/'北京全部站点逐日_个例条件与旗标.csv')
    save_csv(thresholds,OUT/'同站同季预定参考阈值.csv')
    save_csv(daily,OUT/'逐日有效覆盖与primary判定.csv')
    save_csv(candidates,OUT/'全部primary连续候选.csv');save_csv(selected,OUT/'推荐核心候选_仅观测气象排序.csv')
    sensitivities=[];all_sensitivity=[];overlaps=[]
    for wsq,fraction,absolute in itertools.product([.25,.35,.50],[.10,.20,.30],[True,False]):
        ident=f'WS{int(wsq*100):02d}_F{int(fraction*100):02d}_TABS{int(absolute)}'
        f=primary_flag(data,wsq,absolute);d=scenario_daily(data,base,f,fraction);e=events(data,d,f,ident)
        sensitivities.append({'scenario':ident,'wind_quantile':wsq,'site_fraction':fraction,'T_absolute25':absolute,
            'qualifying_station_days':int(f.sum()),'qualifying_dates':int(d.primary_day_qualified.sum()),
            'continuous_events':len(e),'core_dates':int(e.days.sum()) if len(e) else 0,
            'events_after_20180301':int(e.start.ge(pd.Timestamp('2018-03-01')).sum()) if len(e) else 0})
        if len(e):all_sensitivity.append(e.assign(scenario=ident))
        for row in candidates.itertuples(index=False):
            coverage=max((max(0,(min(row.end,x.end)-max(row.start,x.start)).days+1)/row.days for x in e.itertuples(index=False)),default=0.)
            overlaps.append({'event_id':row.event_id,'scenario':ident,'primary_core_fraction_retained':coverage})
    save_csv(pd.DataFrame(sensitivities),OUT/'预定18情景敏感性_数量.csv')
    save_csv(pd.concat(all_sensitivity,ignore_index=True) if all_sensitivity else pd.DataFrame(columns=['event_id','scenario']),OUT/'预定18情景敏感性_全部候选.csv')
    save_csv(pd.DataFrame(overlaps,columns=['event_id','scenario','primary_core_fraction_retained']),OUT/'预定18情景敏感性_primary重叠.csv')
    controls,distances=match_controls(daily,selected)
    save_csv(controls,OUT/'推荐候选的严格天气对照.csv')
    save_csv(distances,OUT/'推荐候选的全部控制窗口距离.csv')
    windows=prep_windows(selected);save_csv(windows,OUT/'北京WRF-Chem候选模拟日期清单_BJT与UTC.csv')
    all_core_dates=set()
    for row in selected.itertuples(index=False):all_core_dates.update(pd.date_range(row.start,row.end))
    save_csv(data.loc[data.Date.isin(all_core_dates)],OUT/'推荐核心全部站点记录.csv')
    class_counts=data.groupby(['get_season','Regime_code'],observed=True).agg(source_station_days=('Site','size'),
        valid_case_observations=('valid_case_observation','sum'),primary_qualified_station_days=('primary_same_station_qualified','sum')).reset_index()
    save_csv(class_counts,OUT/'各季聚类类别与静稳强光化学双高条件.csv')
    first['strict_control_matches']=int(controls.match_status.eq('matched').sum()) if len(controls) else 0
    first['data_keys_unchanged']=True;first['predictions_or_SHAP_read']=False;first['simulations_performed']=False
    first['source_sha256']=sha(SOURCE);first['labels_sha256']=sha(CLUSTERS)
    save_json(OUT/'个例筛选计算结果.json',first)
    print('COMPLETE',json.dumps(first,ensure_ascii=True),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol-only',action='store_true')
    args=parser.parse_args()
    if args.protocol_only:freeze()
    else:run()
