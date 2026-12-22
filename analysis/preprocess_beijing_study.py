"""Join real Beijing station observations and ERA5, preserving source/QC fields."""
from __future__ import annotations
import json
import hashlib
import shutil
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_libs'))
sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
import numpy as np
import pandas as pd

DATA = ROOT/'data/beijing/interim'
OUT = ROOT/'outputs/beijing_preprocessing_20261116'
START, END = pd.Timestamp('2015-03-01'), pd.Timestamp('2025-02-28')
CNY = ROOT/'outputs/changsha_optimization_20261112/春节日期_2015至2025_官方核对.csv'


def csv(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.12g')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frame(stem):
    for suffix in ('.parquet','.csv','.csv.gz'):
        path=Path(str(stem)+suffix)
        if path.exists():
            data=pd.read_parquet(path) if suffix=='.parquet' else pd.read_csv(path)
            return data,path
    raise FileNotFoundError(stem)


def wind(u,v):
    speed=np.hypot(u,v)
    defined=speed>1e-9
    direction=np.mod(np.degrees(np.arctan2(-u,-v)),360)
    denominator=speed.where(defined)
    sine=(-u/denominator).where(defined,0).where(speed.notna())
    cosine=(-v/denominator).where(defined,0).where(speed.notna())
    return speed,direction.where(defined),sine,cosine


def make_features(weather):
    weather=weather.copy().sort_values(['grid_lat','grid_lon','Date'])
    assert not weather.duplicated(['Date','grid_lat','grid_lon']).any()
    ws,wd,sine,cosine=wind(weather.Day_U10,weather.Day_V10)
    weather['Wind_speed']=weather['ws10']=ws
    weather['Wind_from_deg']=wd
    weather['Wind_direction_defined']=wd.notna()
    weather['wd10_sin'],weather['wd10_cos']=sine,cosine
    ws,wd,sine,cosine=wind(weather.Day_U500,weather.Day_V500)
    weather['ws500']=ws
    weather['Wind_from500_deg']=wd
    weather['wd500_sin'],weather['wd500_cos']=sine,cosine
    weather['VC_proxy']=weather.ws10*weather.Day_BLH
    t=weather.Day_T2m
    weather['VPD_proxy']=.6108*np.exp(17.27*t/(t+237.3))*(1-weather.Day_RH.clip(0,100)/100)
    histories=[]
    for (lat,lon),group in weather.groupby(['grid_lat','grid_lon'],sort=False):
        group=group.set_index('Date')
        full=group.reindex(pd.date_range(group.index.min(),group.index.max(),freq='D'))
        for field in ['Day_RH','Day_BLH','Day_T2m','Day_SSR']:
            prior=full[field].shift(1)
            full['hist_'+field+'_lag1']=prior
            full['hist_'+field+'_mean_prev3']=prior.rolling(3,min_periods=3).mean()
        for field,width,op,name in [
            ('Day_TP',3,'sum','hist_Day_TP_sum_prev3'),
            ('VC_proxy',3,'mean','hist_VC_proxy_mean_prev3'),
            ('ws10',3,'mean','hist_ws10_mean_prev3'),
            ('Day_TP',7,'sum','hist_Day_TP_sum_prev7'),
            ('Day_SSR',7,'mean','hist_Day_SSR_mean_prev7')]:
            rolling=full[field].shift(1).rolling(width,min_periods=width)
            full[name]=getattr(rolling,op)()
        histories.append(full.loc[group.index].reset_index(names='Date'))
    weather=pd.concat(histories,ignore_index=True)
    phase=2*np.pi*(weather.Date.dt.dayofyear-1)/365.25
    weather['doy_sin'],weather['doy_cos']=np.sin(phase),np.cos(phase)
    weather['doy2_sin'],weather['doy2_cos']=np.sin(2*phase),np.cos(2*phase)
    weather['elapsed_years']=(weather.Date-START).dt.days/365.25
    holidays=pd.read_csv(CNY,parse_dates=['CNY_date']).set_index('calendar_year').CNY_date
    cny=weather.Date.dt.year.map(holidays)
    offset=(weather.Date-cny).dt.days
    weather['cny_relative_day']=offset.where(offset.between(-21,21),32)
    weather['cny_eve']=offset.eq(-1).astype(int)
    weather['cny_day0']=offset.eq(0).astype(int)
    weather['cny_week0_6']=offset.between(0,6).astype(int)
    week=2*np.pi*weather.Date.dt.dayofweek/7
    weather['weekday_sin'],weather['weekday_cos']=np.sin(week),np.cos(week)
    return weather


def dictionary(frame):
    units={'CPM':'µg/m³','CO3':'µg/m³','CCO':'mg/m³','CCO_ugm3':'µg/m³',
        'CNO2':'µg/m³','CSO2':'µg/m³','Day_T2m':'°C','Day_Td2m':'°C',
        'Day_BLH':'m','Day_RH':'%','Day_U10':'m/s','Day_V10':'m/s',
        'Day_U500':'m/s','Day_V500':'m/s','Day_SLP':'hPa',
        'Day_SSR':'W/m²','Day_TP':'mm/day','Day_TCC':'0–1',
        'Wind_speed':'m/s','ws10':'m/s','ws500':'m/s','Wind_from_deg':'degree',
        'Wind_from500_deg':'degree','Lon':'degree_E','Lat':'degree_N',
        'grid_lon':'degree_E','grid_lat':'degree_N','VC_proxy':'m²/s','VPD_proxy':'kPa',
        'elapsed_years':'year','date_ordinal':'day','unix_seconds_utc':'s'}
    defs={'CPM':'PM2.5_mean_HJ663；至少20个有效小时',
        'CO3':'O3 MDA8；8–24时结束的17个滑动窗中至少14个有效窗，每窗至少6个小时',
        'CCO':'CO日均，保留来源mg/m³单位','CCO_ugm3':'CCO × 1000',
        'CNO2':'NO2日均','CSO2':'SO2日均',
        'Day_SSR':'下行短波辐射的日平均通量，ERA5 ssrd；非净短波辐射',
        'Day_TP':'逐小时降水量日累计，毫米',
        'Wind_speed':'hypot(Day_U10,Day_V10)，日平均矢量的模；逐小时风速日均另存',
        'Wind_from_deg':'mod(degrees(atan2(-u,-v)),360)；北=0，东=90；零矢量来向留空',
        'wd10_sin':'-Day_U10/ws10；零矢量编码为0',
        'wd10_cos':'-Day_V10/ws10；零矢量编码为0',
        'VC_proxy':'ws10 × Day_BLH','VPD_proxy':'0.6108 exp(17.27T/(T+237.3)) × (1-RH/100)',
        'custom_year':'当年3月至次年2月；1—2月归上一研究年',
        'Site':'本数据集稳定站点版本标识；原站名及网络版本同时保留',
        'date_ordinal':'Python date.toordinal，区别于Unix秒数',
        'unix_seconds_utc':'北京时间日期00:00对应的UTC Unix秒数',
        'valid_cluster_physical':'U10、V10、BLH有效且BLH>0；未以污染物高低筛选',
        'valid_weather_features39':'39项非站点特征均有限值；站点编码在训练时生成',
        'valid_dual_target':'PM2.5日均与臭氧MDA8均通过有效性要求',
        'valid_both_models_complete39':'两个观测目标有效且39项气象特征完整',
        'source_ozone_extreme_review':'臭氧MDA8≥400µg/m³，保留原值并作源数据复核标记；不自动剔除',
        'Date':'北京时间日标签，主日统计取当日01时至次日00时',
        'station_name':'原归档监测站名',
        'network_epoch':'站网版本，保留2021年前后原名',
        'coordinate_profile':'公开原始站点坐标配置版本',
        'coordinate_source':'坐标来源链接',
        'measurement_state_policy_period':'2018—2019监测状态转换政策分期；保留当时报送值，不作推测性浓度转换',
        'City':'所属城市，北京','Lon':'监测站经度','Lat':'监测站纬度',
        'grid_lat':'匹配ERA5网格纬度','grid_lon':'匹配ERA5网格经度',
        'nearest_grid_Lon':'按0.25°网格选择的最近网格经度',
        'nearest_grid_Lat':'按0.25°网格选择的最近网格纬度',
        'get_season':'春3—5月，夏6—8月，秋9—11月，冬12—次年2月',
        'Month':'日历月份，1—12','DOY':'日历年内日序，1—365/366',
        'Day_T2m':'2m气温的日平均值','Day_Td2m':'2m露点气温的日平均值',
        'Day_BLH':'边界层高度的日平均值',
        'Day_RH':'逐小时气温与露点计算相对湿度后取日均；小时物理校正和原值另存',
        'Day_SLP':'海平面气压日平均，原始Pa除以100换算hPa',
        'Day_TCC':'总云量日均，取值0—1',
        'Day_U10':'10m东西风分量日均，正值向东、负值向西',
        'Day_V10':'10m南北风分量日均，正值向北、负值向南',
        'Day_U500':'500hPa东西风分量日均，正值向东',
        'Day_V500':'500hPa南北风分量日均，正值向北',
        'O3_MDA8_available_HJ663':'有效8小时窗中的最大值，尚未施加每日14窗门槛',
        'O3_MDA8_HJ663':'通过每日至少14个有效8小时窗门槛的日最大8小时均值',
        'O3_valid_8h_windows_HJ663':'日内17个候选8小时窗中满足至少6小时观测的窗口数',
        'O3_MDA8_lowcoverage_exceeds160':'有效窗少于14但可用最大8小时均值大于160；仅作数值诊断',
        'PM25_valid':'PM2.5日均至少有20个有效小时',
        'O3_MDA8_valid':'臭氧MDA8满足至少14个有效窗口',
        'paired_PM25_O3_valid':'PM2.5日均和臭氧MDA8共同有效',
        'station_type':'原始元数据中的站点类型',
        'official_station_number':'官方站点配置内编号，早期科研元数据未给该编号时留空',
        'alternate_Lon':'同一官方站点另一历史配置中的经度，供坐标敏感性核对',
        'alternate_Lat':'同一官方站点另一历史配置中的纬度，供坐标敏感性核对',
        'alternate_025_grid_changes':'备用历史坐标是否改变最近0.25°格点',
        'station_full_name':'来源元数据中的站点全称',
        'Day_SSR_Wm2':'下行短波日平均通量，与Day_SSR同值',
        'Day_TCC_pct':'总云量日均百分数，Day_TCC乘以100',
        'Day_SSR_Jm2_sum':'逐小时下行短波能量相加得到日累计辐射能量',
        'Day_SSR_MJm2_sum':'日累计下行短波辐射能量，J/m²除以一百万',
        'Day_SSR_mean_hour_energy_Jm2':'日内每小时下行短波能量的平均，等于平均通量乘以3600',
        'Day_SLP_Pa':'海平面气压日均，保留Pa单位',
        'Day_WS10_vector':'日平均U/V矢量的模，与Wind_speed相同',
        'Day_WS10_scalar':'逐小时风速的日均，区别于日平均矢量的模',
        'Day_WD10_from_deg':'日平均风矢量的气象来向',
        'Day_wind_calm_vector_lt_0p2ms':'日平均风矢量的模小于0.2m/s',
        'Day_VC':'日合成风速乘边界层日均高度，与VC_proxy相同',
        'Day_n_hours':'日统计实际包含的小时数',
        'Day_all_core_24h_valid':'地面核心气象变量全部具有24小时有效值',
        'Day_SSR_net_Wm2':'地表净短波辐射的日平均通量，保留用于辐射口径核对',
        'Day_SSR_net_Jm2_sum':'地表净短波辐射的日累计能量',
        'Day_RH_clipped_hours':'该网格该日相对湿度超出0—100后物理校正的小时数',
        'Day_TP_negative_clipped_hours':'该网格该日负降水小时物理校正次数，原始量另存',
        'Day_SSR_negative_clipped_hours':'该网格该日微负下行短波小时物理校正次数，原始量另存',
        'grid_id':'ERA5网格标识','meteorology_model':'气象资料模型，ERA5',
        'era5_snapshot_id':'公开云端数据固定快照版本',
        'daily_window_primary':'主气象统计的本地小时范围',
        'n_U500':'500hPa U分量日均的有效小时数',
        'n_V500':'500hPa V分量日均的有效小时数',
        'Upper_wind_source':'500hPa风场来源及固定快照',
        'ws10':'日合成10m风速，与Wind_speed相同',
        'Wind_direction_defined':'日平均风矢量非零，气象来向可定义',
        'ws500':'500hPa日平均风矢量的模',
        'Wind_from500_deg':'500hPa日平均风矢量气象来向，北=0、东=90',
        'wd500_sin':'500hPa气象来向正弦分量；零矢量编码0',
        'wd500_cos':'500hPa气象来向余弦分量；零矢量编码0',
        'doy_sin':'年内周期正弦，周期365.25天',
        'doy_cos':'年内周期余弦，周期365.25天',
        'doy2_sin':'年内周期二阶正弦','doy2_cos':'年内周期二阶余弦',
        'elapsed_years':'距2015-03-01的天数除以365.25',
        'cny_relative_day':'距当年春节日的天数，±21天内保留，其他日为32',
        'cny_eve':'春节前一天标记','cny_day0':'春节当天标记',
        'cny_week0_6':'春节当天至第6天标记',
        'weekday_sin':'周内正弦周期，周一为0日','weekday_cos':'周内余弦周期，周一为0日',
        'valid_PM25_target':'PM2.5日均满足有效小时数要求',
        'valid_O3_target':'臭氧MDA8满足有效滑动窗口数要求'}
    rows=[]
    for field in frame.columns:
        source=('气象日表与时序派生' if field.startswith(('Day_','Cal00_','hist_','ws','wd','Wind_')) else
                '逐小时污染物聚合' if field.startswith(('PM','O3','NO2','SO2','CO_','CCO','CPM','CO3','CNO2','CSO2')) else
                '站点元数据与日期派生')
        unit=units.get(field,'')
        if field.endswith(('_n_hours','_n_hour_HJ663','_n_hour_calendar')):unit='count'
        if field.startswith('n_U500') or field.startswith('n_V500') or 'valid_8h_windows' in field:unit='count'
        if field.startswith(('PM25_','PM10_','O3_','SO2_','NO2_')) and not unit:unit='µg/m³'
        if field.startswith('CO_') and not unit:unit='mg/m³'
        if str(frame[field].dtype)=='bool':unit='boolean'
        if field in ['Day_SSR_Wm2','Day_SSR_net_Wm2']:unit='W/m²'
        if field in ['Day_WS10_scalar','Day_WS10_vector']:unit='m/s'
        if field=='Day_WD10_from_deg':unit='degree'
        if field=='Day_SLP_Pa':unit='Pa'
        if field=='Day_TCC_pct':unit='%'
        if field=='Day_VC':unit='m²/s'
        if field=='Day_n_hours' or field.endswith('_clipped_hours'):unit='count'
        if 'Jm2' in field:unit='MJ/m²/day' if 'MJm2' in field else 'J/m²'
        if field.startswith('hist_'):
            unit=next((units[k] for k in ['Day_RH','Day_BLH','Day_T2m','Day_SSR','Day_TP','VC_proxy','ws10'] if k in field),'')
            if 'Day_TP' in field and '_sum_' in field:unit='mm'
        definition=defs.get(field,'')
        if field.endswith('_available_hour_mean_HJ663'):definition='可用有效小时的算术均值，未施加每日20小时门槛'
        elif field.endswith('_mean_HJ663'):definition='至少20个有效小时的日平均浓度'
        elif field.endswith('_n_hour_HJ663'):definition='主端点日内有效小时浓度的数量'
        elif field.endswith('_n_hours'):definition='对应日平均或日累计所包含的有效小时数'
        if field.startswith('hist_'):
            definition='逐网格先补齐日历，shift(1)后作完整3/7日窗口统计；不含当日或未来值'
        if field.startswith('Cal00_'):definition='北京时间00:00—23:00日界线对照值'
        if field.endswith('_calendar') or 'calendar_' in field:definition='00—23时归档日期口径对照统计'
        if not definition:definition='原始来源或处理过程保留的同名字段，供溯源核对'
        rows.append({'field':field,'unit':unit,'definition':definition,'source_group':source,
                     'dtype':str(frame[field].dtype),'nonmissing':int(frame[field].notna().sum()),
                     'missing':int(frame[field].isna().sum())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pollution,poll_path=load_frame(DATA/'pollution/beijing_station_day_all_sites')
    weather,met_path=load_frame(DATA/'meteorology/beijing_era5_daily_by_grid')
    upper,upper_path=load_frame(DATA/'upper_wind/beijing_upper_wind_daily')
    station_path=DATA/'metadata/beijing_station_metadata.csv'
    stations=pd.read_csv(station_path)
    pollution['Date']=pd.to_datetime(pollution.pop('date')).dt.as_unit('ns')
    weather['Date']=pd.to_datetime(weather.Date).dt.as_unit('ns')
    upper['Date']=pd.to_datetime(upper.Date).dt.as_unit('ns')
    upper=upper.rename(columns={'nearest_grid_Lat':'grid_lat','nearest_grid_Lon':'grid_lon'})
    assert not pollution.duplicated(['Date','station_name']).any()
    assert not upper.duplicated(['Date','grid_lat','grid_lon']).any()
    keys=['Date','grid_lat','grid_lon']
    weather=weather.drop(columns=[c for c in upper if c in weather and c not in keys])
    weather=weather.merge(upper,how='left',on=keys,validate='one_to_one')
    # Canonical radiation uses explicitly named flux units, not an inferred legacy unit.
    weather['Day_SSR']=weather['Day_SSR_Wm2']
    features=make_features(weather)
    source_rows=len(pollution)
    merged=pollution.merge(stations,on='station_name',how='left',validate='many_to_one')
    assert merged.Site.notna().all(), 'A source station requires explicit metadata'
    merged=merged.merge(features,how='left',left_on=['Date','nearest_grid_Lat','nearest_grid_Lon'],
        right_on=['Date','grid_lat','grid_lon'],validate='many_to_one',indicator='_weather_join')
    assert len(merged)==source_rows
    assert merged['_weather_join'].eq('both').all(), 'Some real source station-days lack a matched weather grid'
    merged=merged.drop(columns='_weather_join')
    aliases={'CPM':'PM25_mean_HJ663','CO3':'O3_MDA8_HJ663','CCO':'CO_mean_HJ663',
             'CNO2':'NO2_mean_HJ663','CSO2':'SO2_mean_HJ663'}
    for name,original in aliases.items():merged[name]=merged[original]
    merged['CCO_ugm3']=merged.CCO*1000
    merged['City']='北京'
    merged['Month']=merged.Date.dt.month
    merged['DOY']=merged.Date.dt.dayofyear
    merged['date_ordinal']=merged.Date.map(lambda x:x.to_pydatetime().date().toordinal())
    merged['unix_seconds_utc']=merged.Date.dt.as_unit('ns').dt.tz_localize('Asia/Shanghai').astype('int64')//10**9
    merged['source_ozone_extreme_review']=merged.CO3.ge(400)
    protocol_path=ROOT/'analysis/beijing_preprocessing_protocol.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    model_fields=protocol['non_site_weather_predictors']
    assert len(model_fields)==39
    merged['valid_weather_features39']=np.isfinite(merged[model_fields].to_numpy(dtype=float)).all(axis=1)
    merged['valid_cluster_physical']=np.isfinite(merged[['Day_U10','Day_V10','Day_BLH']].to_numpy(dtype=float)).all(axis=1)&merged.Day_BLH.gt(0)
    merged['valid_PM25_target']=merged.CPM.notna()
    merged['valid_O3_target']=merged.CO3.notna()
    merged['valid_dual_target']=merged.valid_PM25_target&merged.valid_O3_target
    merged['valid_both_models_complete39']=merged.valid_dual_target&merged.valid_weather_features39
    merged=merged.loc[merged.Date.between(START,END)].sort_values(['Date','Site']).reset_index(drop=True)
    assert len(merged)==source_rows and not merged.duplicated(['Date','Site']).any()
    assert merged.loc[merged.Date.eq(START),'unix_seconds_utc'].eq(1425139200).all()
    assert merged.Day_RH.dropna().between(0,100).all()
    assert merged.Day_TCC.dropna().between(0,1).all()
    assert merged.Day_BLH.dropna().gt(0).all()
    assert merged.Day_TP.dropna().ge(0).all()
    leading=['Date','Site','station_name','network_epoch','City','Lon','Lat','grid_lat','grid_lon',
             'custom_year','get_season','Month','DOY','CPM','CO3','CCO','CCO_ugm3','CNO2','CSO2',
             'Day_T2m','Day_BLH','Day_RH','Day_SLP','Day_SSR','Day_TCC','Day_U10','Day_V10','Day_U500','Day_V500','Day_TP',
             'Wind_speed','Wind_from_deg','valid_cluster_physical','valid_dual_target','valid_weather_features39']
    merged=merged[leading+[c for c in merged if c not in leading]]
    full=OUT/'北京逐站逐日_污染与气象_全量'
    merged.to_parquet(str(full)+'.parquet',index=False)
    csv(merged,Path(str(full)+'.csv'))
    cluster_columns=['Date','Site','station_name','network_epoch','get_season','custom_year','Lon','Lat','grid_lat','grid_lon',
        'Day_U10','Day_V10','Wind_speed','Wind_from_deg','Wind_direction_defined','wd10_sin','wd10_cos','Day_BLH','valid_cluster_physical']
    csv(merged[cluster_columns],OUT/'北京分季聚类输入_全部站点.csv')
    model_columns=['Date','Site','station_name','custom_year','get_season','CPM','CO3','valid_PM25_target','valid_O3_target',
                   'valid_dual_target','valid_weather_features39',*model_fields]
    model=merged[model_columns]
    model.to_parquet(OUT/'北京双目标建模特征_未标准化.parquet',index=False)
    csv(model,OUT/'北京双目标建模特征_未标准化.csv')
    csv(dictionary(merged),OUT/'字段字典与单位.csv')
    csv(stations,OUT/'站点与气象网格匹配.csv')
    coverage=merged.groupby(['custom_year','get_season'],sort=False).agg(
        station_days=('Site','size'),stations=('Site','nunique'),dates=('Date','nunique'),
        valid_PM25=('valid_PM25_target','sum'),valid_MDA8=('valid_O3_target','sum'),
        valid_pair=('valid_dual_target','sum'),valid_cluster=('valid_cluster_physical','sum'),
        complete_features39=('valid_weather_features39','sum'))
    for col in ['valid_PM25','valid_MDA8','valid_pair','valid_cluster','complete_features39']:
        coverage[col+'_fraction']=coverage[col]/coverage.station_days
    csv(coverage.reset_index(),OUT/'研究年季节样本与有效性.csv')
    site_coverage=merged.groupby(['Site','station_name','network_epoch'],sort=False).agg(
        first_date=('Date','min'),last_date=('Date','max'),station_days=('Date','size'),
        valid_PM25=('valid_PM25_target','sum'),valid_MDA8=('valid_O3_target','sum'),
        valid_pair=('valid_dual_target','sum'),valid_cluster=('valid_cluster_physical','sum'))
    csv(site_coverage.reset_index(),OUT/'逐站数据覆盖.csv')
    days=pd.DataFrame({'Date':pd.date_range(START,END)})
    counts=merged.groupby('Date').agg(stations_in_source=('Site','nunique'),
        valid_PM25=('valid_PM25_target','sum'),valid_MDA8=('valid_O3_target','sum'),valid_pair=('valid_dual_target','sum'))
    csv(days.merge(counts,on='Date',how='left').fillna(0),OUT/'逐日站点覆盖.csv')
    stats={'study_start':str(START.date()),'study_end':str(END.date()),'calendar_days':len(days),
        'source_station_days':len(merged),'observed_dates':int(merged.Date.nunique()),
        'unique_station_versions':int(merged.Site.nunique()),'era5_grid_cells':int(merged[['grid_lat','grid_lon']].drop_duplicates().shape[0]),
        'pm25_valid':int(merged.valid_PM25_target.sum()),'o3_mda8_valid':int(merged.valid_O3_target.sum()),
        'paired_valid':int(merged.valid_dual_target.sum()),'cluster_valid':int(merged.valid_cluster_physical.sum()),
        'weather_features39_complete':int(merged.valid_weather_features39.sum()),
        'paired_complete39':int(merged.valid_both_models_complete39.sum()),
        'duplicates_site_day':0,'station_averaging':False,'target_imputation':False,
        'meteorology_day':'Beijing local D01 through next-day00; calendar00–23 retained separately',
        'main_predictor_definition':'39 non-site columns; site encoding to be fitted during model training',
        'generated_utc':datetime.now(timezone.utc).isoformat(),
        'inputs':[{'path':str(p.relative_to(ROOT)),'sha256':digest(p)} for p in [poll_path,met_path,upper_path,station_path,CNY,protocol_path]]}
    (OUT/'预处理核验结果.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=[
        '# 北京逐站污染物与ERA5预处理数据',
        f'研究时段：{START:%Y-%m-%d}至{END:%Y-%m-%d}，{len(days):,}个日历日。保留{len(merged):,}条来源站点日、{stats["unique_station_versions"]}个站点版本，全部逐站匹配，未计算全市均值。',
        '## 可直接使用的数据',
        '- 北京逐站逐日_污染与气象_全量.csv / .parquet：主数据表，保留污染物原始支持计数、两种日界线统计、气象日统计及质控标记。',
        '- 北京分季聚类输入_全部站点.csv：四季、10米风速/气象来向、边界层高度及有效性标记。',
        '- 北京双目标建模特征_未标准化.csv / .parquet：39项非站点变量与站点标识、两个观测目标。标准化、缺值处理和站点编码在后续训练折内完成。',
        '- 字段字典与单位.csv、站点与气象网格匹配.csv、研究年季节样本与有效性.csv及逐站/逐日覆盖表用于核查。',
        '## 污染物来源及统计',
        '北京市监测中心发布的逐小时观测，通过王晓磊公开历史归档取得：[归档说明](https://quotsoft.net/air/)。原CSV按原字节保存，逐文件登记来源、SHA256、获取状态。PM2.5、PM10、SO2、NO2、O3单位为µg/m³，CO原单位mg/m³并另附µg/m³换算。',
        '日界线采用研究时段适用的HJ663—2013端点定义：D日01:00至次日00:00构成D日24小时；每日均值至少20个有效小时。臭氧MDA8取D日08:00至次日00:00结束的17个8小时滑动窗的最大值，每窗至少6小时、每日严格要求至少14个有效窗；同时保留00—23归档日期对照。',
        '少于14窗时主MDA8列保持空值；可用最大值及超过160的数值标记另存。负值置为缺失并留日志；冲突小时键置为缺失并留日志；真实正高值保留，不以分位数截尾。',
        '另设source_ozone_extreme_review标记保留的臭氧MDA8≥400记录，支持后续源异常敏感性分析。保留[2018—2019监测状态转换政策](https://www.mee.gov.cn/xxgk2018/xxgk/xxgk15/201808/t20180815_630438_wh.html)分期，不对历史气体或颗粒物擅自作统一比例换算。',
        '统计依据：[HJ663—2013](https://www.mee.gov.cn/ywgz/fgbz/bz/bzwb/jcffbz/201309/W020250407408679440652.pdf)、[GB3095—2012](https://www.mee.gov.cn/ywgz/fgbz/bz/bzwb/dqhjbh/dqhjzlbz/201203/W020250407403788086276.pdf)。',
        '## 气象匹配与单位',
        'ERA5逐小时数据从[AWS公开Earthmover Icechunk ERA5](https://registry.opendata.aws/earthmover-era5/)取得，按站点最近0.25°网格提取，保留实际网格经纬度、原始单位和小时序列。地面与500hPa U/V均为同一ERA5数据体系，未混入天气预报或ERA5-Land；主气象统计使用与污染物相同的本地端点日。公开Google ARCO ERA5、NCAR及固定models=era5的[Open-Meteo历史接口](https://open-meteo.com/en/docs/historical-weather-api)用于独立数值交叉核查。ERA5来源DOI：10.24381/cds.adbb2d47、10.24381/cds.bd0915c6；公开云端副本按CC BY 4.0引用。',
        '气温°C、相对湿度%、边界层高度m、风分量m/s、海平面气压hPa、云量0–1。Day_SSR明确为下行短波平均通量W/m²；日累计辐射J/m²及MJ/m²另存。Day_TP为逐小时降水量的日累计mm。',
        '合成风速=hypot(日U,日V)，气象来向为atan2(-U,-V)换算0–360°。另存逐小时风速的日均以区分矢量抵消。零矢量的方位留空，圆周分量编码0并设置标记。',
        '## 站点版本与特征',
        '早期35站坐标及类型来自[Cambridge公开科研元数据](https://doi.org/10.17863/CAM.85111)；调整后35站坐标来自[北京市监测中心公开站点配置](https://zx.bjmemc.com.cn/js/public_controller.js)中与原始观测表头逐名相符的历史配置。各版本单独保留标识，未按列序号拼接站点，未用地名中心替代监测站坐标。',
        '春3—5月、夏6—8月、秋9—11月、冬12—次年2月，研究年自3月起算。滞后先逐网格补齐真实日历，shift(1)后计算完整3/7日窗口，再匹配站点；不跨缺日、不使用未来值。主气象特征不含同日或历史污染物及聚类标签。',
        f'有效样本：PM2.5日均{stats["pm25_valid"]:,}条，臭氧MDA8 {stats["o3_mda8_valid"]:,}条，两者同时有效{stats["paired_valid"]:,}条；聚类气象输入有效{stats["cluster_valid"]:,}条。有效性筛选标记保存在全量表中，未删除不完整记录。',
        '## 复现位置',
        '工作目录下analysis/beijing_download_pollution.py、beijing_download_meteorology.py、beijing_station_metadata.py、beijing_download_upper_wind.py及preprocess_beijing_study.py；原始文件与分阶段清单位于data/beijing/raw和data/beijing/interim。',
    ]
    (OUT/'数据来源与预处理说明.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    manifest=[]
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name!='交付文件校验.csv':
            manifest.append({'file':path.name,'bytes':path.stat().st_size,'sha256':digest(path)})
    csv(pd.DataFrame(manifest),OUT/'交付文件校验.csv')
    print(json.dumps(stats,ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
