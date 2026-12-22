"""Eight observed-ERA5 physical refinements on every existing Beijing source key.

No target variables, cluster labels, model fits or new downloads are used.
The native hourly files and the source table remain unchanged.
"""
from __future__ import annotations
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
for folder in ['.analysis_libs','.beijing_data_libs']:
    sys.path.insert(0,str(ROOT/folder))
import numpy as np
import pandas as pd

SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
HOURLY=ROOT/'data/beijing/interim/meteorology/hourly_grid_parquet'
OUT=ROOT/'outputs/beijing_optimization_20261117/physics_features'
START,END=pd.Timestamp('2015-03-01'),pd.Timestamp('2025-02-28')
FEATURES={
    'phys_ws10_scalar_mean':{
        'label':'逐小时标量风速的日均','units':'m/s',
        'definition':'mean(hypot(hourly U10,hourly V10)); float64 aggregation',
        'existing_comparator':'Day_WS10_scalar','proposed_group':'近地面风速'},
    'phys_wind_vector_scalar_ratio':{
        'label':'日风矢量一致性','units':'1',
        'definition':'hypot(mean(hourly U10),mean(hourly V10))/mean(hypot(hourly U10,hourly V10)); 0 if all hourly winds are exactly zero',
        'proposed_group':'风矢量一致性'},
    'phys_blh_night_mean':{
        'label':'21至06时边界层高度均值','units':'m',
        'definition':'mean hourly BLH on fixed local clock-hour endpoints21,22,23,00,01,02,03,04,05,06 within the main endpoint day',
        'proposed_group':'边界层高度'},
    'phys_blh_p25':{
        'label':'全天边界层高度第25百分位','units':'m',
        'definition':'linear sample quantile0.25 of24 hourly BLH values',
        'proposed_group':'边界层高度'},
    'phys_ventilation_hourly_mean':{
        'label':'逐小时通风系数的日均','units':'m2/s',
        'definition':'mean(hypot(hourly U10,hourly V10)*hourly BLH); not product of daily vector wind and meanBLH',
        'proposed_group':'通风耦合代理'},
    'phys_rh_night_mean':{
        'label':'21至06时相对湿度均值','units':'%',
        'definition':'mean hourly RH on the same10 fixed local endpoint hours, canonical clipped0..100 hourly Magnus RH',
        'proposed_group':'相对湿度'},
    'phys_t2m_max':{
        'label':'日最高2米气温','units':'degC',
        'definition':'max of24 hourly(native_t2mK-273.15)',
        'proposed_group':'气温'},
    'phys_td2m_mean':{
        'label':'日平均2米露点','units':'degC',
        'definition':'mean of24 hourly(native_d2mK-273.15); not inverseRH of daily means',
        'existing_comparator':'Day_Td2m','proposed_group':'露点温度'},
}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jsave(p,v):
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def csv(f,p):
    f.to_csv(p,index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.12g')

def aggregate_one(path):
    columns=['time_local','grid_id','U10_ms','V10_ms','BLH_m','RH_pct','T2m_C','Td2m_C']
    h=pd.read_parquet(path,columns=columns)
    assert h.time_local.is_unique
    numeric=columns[2:]
    assert np.isfinite(h[numeric].to_numpy(dtype=float)).all()
    # Explicit float64 prevents float32 mean/hypot roundoff accumulating into
    # an apparent Jensen-inequality violation in the wind-consistency ratio.
    h[numeric]=h[numeric].astype(np.float64)
    h['Date']=(h.time_local-pd.Timedelta(hours=1)).dt.tz_localize(None).dt.normalize()
    h['scalar']=np.hypot(h.U10_ms,h.V10_ms)
    h['hourly_vc']=h.scalar*h.BLH_m
    h['night']=h.time_local.dt.hour.isin([21,22,23,0,1,2,3,4,5,6])
    g=h.groupby('Date',sort=True)
    daily=pd.DataFrame(index=g.size().index)
    daily['phys_ws10_scalar_mean']=g.scalar.mean()
    vector=np.hypot(g.U10_ms.mean(),g.V10_ms.mean())
    ratio=np.divide(vector,daily.phys_ws10_scalar_mean,
        out=np.zeros(len(vector),dtype=float),where=daily.phys_ws10_scalar_mean.gt(0))
    assert np.max(ratio)<=1+1e-12
    daily['phys_wind_vector_scalar_ratio']=np.minimum(ratio,1)
    night=h.loc[h.night].groupby('Date',sort=True)
    daily['phys_blh_night_mean']=night.BLH_m.mean()
    daily['phys_blh_p25']=g.BLH_m.quantile(.25,interpolation='linear')
    daily['phys_ventilation_hourly_mean']=g.hourly_vc.mean()
    daily['phys_rh_night_mean']=night.RH_pct.mean()
    daily['phys_t2m_max']=g.T2m_C.max()
    daily['phys_td2m_mean']=g.Td2m_C.mean()
    daily['n_hours']=g.size();daily['n_night_hours']=night.size()
    daily=daily.loc[(daily.index>=START)&(daily.index<=END)].copy()
    assert len(daily)==3653
    assert daily.n_hours.eq(24).all() and daily.n_night_hours.eq(10).all()
    assert np.isfinite(daily[list(FEATURES)].to_numpy()).all()
    daily['grid_id']=path.stem
    return daily.reset_index()

def independent_native_check(grid_daily):
    """Separate native-only NumPy recomputation with a distinct UTC-day route."""
    dates=['2015-03-01','2018-07-31','2021-03-01','2023-06-15',
           '2023-09-04','2023-12-15','2025-02-28']
    check=[];utc_windows=[]
    indexed=grid_daily.set_index(['grid_id','Date'])
    for path in sorted(HOURLY.glob('*.parquet')):
        h=pd.read_parquet(path,columns=['time_utc','native_t2m','native_d2m','native_u10','native_v10','native_blh'])
        utc=h.time_utc.dt.tz_convert('UTC').dt.tz_localize(None).to_numpy(dtype='datetime64[ns]')
        local=utc+np.timedelta64(8,'h')
        endpoint_day=(local-np.timedelta64(1,'h')).astype('datetime64[D]')
        local_hours=local.astype('datetime64[h]').astype(np.int64)%24
        raw=h[['native_t2m','native_d2m','native_u10','native_v10','native_blh']].to_numpy(dtype=np.float64)
        for date in dates:
            mask=endpoint_day==np.datetime64(date)
            a=raw[mask];hours=local_hours[mask]
            assert len(a)==24 and set(hours)==set(range(24))
            night=np.isin(hours,[21,22,23,0,1,2,3,4,5,6]);assert night.sum()==10
            temperature=a[:,0]-273.15;dewpoint=a[:,1]-273.15
            u,v,blh=a[:,2],a[:,3],a[:,4];speed=np.sqrt(u*u+v*v)
            rh=np.clip(100*np.exp(17.625*dewpoint/(243.04+dewpoint)-17.625*temperature/(243.04+temperature)),0,100)
            expected=dict(zip(FEATURES,[speed.mean(),np.sqrt(u.mean()**2+v.mean()**2)/speed.mean() if speed.mean()>0 else 0,
                np.mean(blh[night]),np.quantile(blh,.25,method='linear'),np.mean(speed*blh),
                np.mean(rh[night]),np.max(temperature),np.mean(dewpoint)]))
            actual=indexed.loc[(path.stem,pd.Timestamp(date))]
            for feature,value in expected.items():
                error=abs(float(actual[feature])-float(value))
                tolerance=1e-9 if feature=='phys_ventilation_hourly_mean' else 1e-10
                check.append({'grid_id':path.stem,'Date':date,'feature':feature,
                    'production':actual[feature],'native_independent':value,'abs_error':error,
                    'tolerance':tolerance,'passed':error<=tolerance})
            selected_utc=utc[mask]
            utc_windows.append({'grid_id':path.stem,'Date':date,'n_hours':24,'n_night':10,
                'first_UTC':str(selected_utc.min()),'last_UTC':str(selected_utc.max()),
                'first_BJT':str(local[mask].min()),'last_BJT':str(local[mask].max())})
    result=pd.DataFrame(check)
    assert result.passed.all(),result.loc[~result.passed]
    csv(result,OUT/'真实原生小时独立复算_逐值.csv')
    csv(pd.DataFrame(utc_windows),OUT/'独立复算_端点日与夜间时数.csv')
    return {'n_grid_days':len(utc_windows),'n_value_checks':len(result),
        'max_absolute_error':float(result.abs_error.max()),
        'all_passed':bool(result.passed.all()),'native_only':True,
        'clock_independence':'UTC naive+8h, NumPy subtract1h date and epoch-hour modulo24; production uses tz-aware local pandas'}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source_hash=sha(SOURCE)
    source=pd.read_parquet(SOURCE,columns=['Date','Site','grid_id','custom_year','get_season',
        'Day_WS10_scalar','Day_Td2m','Day_BLH','Day_RH','Day_T2m','Wind_speed','VC_proxy'])
    source=source.sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    source.Date=pd.to_datetime(source.Date).dt.as_unit('ns')
    source.insert(0,'source_row',np.arange(len(source),dtype=np.int64))
    assert len(source)==127225 and not source.duplicated(['Date','Site']).any()
    paths=sorted(HOURLY.glob('*.parquet'));assert len(paths)==19
    assert set(p.stem for p in paths)==set(source.grid_id)
    parts=[]
    for i,path in enumerate(paths,1):
        parts.append(aggregate_one(path))
        print('PHYSICS_GRID_DONE',i,len(paths),path.stem,flush=True)
    daily=pd.concat(parts,ignore_index=True).sort_values(['grid_id','Date']).reset_index(drop=True)
    assert len(daily)==3653*19 and not daily.duplicated(['grid_id','Date']).any()
    daily.to_parquet(OUT/'北京新增物理特征_逐网格逐日_连续日历.parquet',index=False)
    merged=source.merge(daily,on=['Date','grid_id'],how='left',validate='many_to_one',sort=False)
    assert len(merged)==127225 and merged.source_row.eq(source.source_row).all()
    assert np.isfinite(merged[list(FEATURES)].to_numpy()).all()
    keys=['source_row','Date','Site','grid_id']
    result=merged[[*keys,*FEATURES,'n_hours','n_night_hours']]
    result.to_parquet(OUT/'北京物理增强特征_全站完整键.parquet',index=False)
    csv(result,OUT/'北京物理增强特征_全站完整键.csv')
    independent=independent_native_check(daily)
    reuse=[]
    for feature,existing,tolerance in [('phys_ws10_scalar_mean','Day_WS10_scalar',2e-6),
        ('phys_td2m_mean','Day_Td2m',1e-10)]:
        error=np.abs(merged[feature]-merged[existing]);assert error.max()<=tolerance
        reuse.append({'new_feature':feature,'existing_field':existing,'max_abs_difference':error.max(),
            'mean_abs_difference':error.mean(),'tolerance':tolerance,'same_physical_definition':True,
            'note':'new wind mean usesfloat64 instead of canonical float32 hypot/mean; differences only numerical precision' if feature.startswith('phys_ws') else 'native hourly dewpoint mean identical'})
    csv(pd.DataFrame(reuse),OUT/'已有字段同物理定义核验.csv')
    distribution=[]
    for feature in FEATURES:
        values=merged[feature]
        distribution.append({'feature':feature,'label':FEATURES[feature]['label'],
            'n':len(values),'missing':values.isna().sum(),'min':values.min(),
            'q01':values.quantile(.01),'q25':values.quantile(.25),'median':values.median(),
            'q75':values.quantile(.75),'q99':values.quantile(.99),'max':values.max()})
    csv(pd.DataFrame(distribution),OUT/'八项特征分布与完整性.csv')
    correlations=[]
    for new,existing in [('phys_ws10_scalar_mean','Wind_speed'),('phys_blh_night_mean','Day_BLH'),
        ('phys_blh_p25','Day_BLH'),('phys_ventilation_hourly_mean','VC_proxy'),
        ('phys_rh_night_mean','Day_RH'),('phys_t2m_max','Day_T2m'),('phys_td2m_mean','Day_RH')]:
        a,b=merged[new],merged[existing]
        correlations.append({'new_feature':new,'old_feature':existing,'pearson_r':a.corr(b),
            'spearman_r':a.corr(b,method='spearman')})
    csv(pd.DataFrame(correlations),OUT/'新增特征与原相近变量相关性.csv')
    differences=[]
    for season,part in [('全部',merged),*list(merged.groupby('get_season'))]:
        low=part.Wind_speed.lt(1)
        differences.append({'season':season,'n':len(part),
            'vector_wind_median':part.Wind_speed.median(),
            'hourly_scalar_mean_median':part.phys_ws10_scalar_mean.median(),
            'vector_scalar_ratio_median':part.phys_wind_vector_scalar_ratio.median(),
            'daily_BLH_median':part.Day_BLH.median(),
            'night_BLH_median':part.phys_blh_night_mean.median(),
            'BLH_q25_median':part.phys_blh_p25.median(),
            'daily_vector_VC_median':part.VC_proxy.median(),
            'hourly_mean_VC_median':part.phys_ventilation_hourly_mean.median(),
            'n_vector_lt1':int(low.sum()),
            'n_vector_lt1_scalar_ge2':int((low&part.phys_ws10_scalar_mean.ge(2)).sum())})
    csv(pd.DataFrame(differences),OUT/'原气象日均与小时增强定义差异.csv')
    cs_path=ROOT/'outputs/changsha_kmeans_for_advisor_annotated_20261106/长沙全部站点_Kmeans聚类结果.csv'
    cs_fields=pd.read_csv(cs_path,nrows=0).columns.tolist()
    comparison={'changsha_source_path':str(cs_path),'changsha_source_sha256':sha(cs_path),
        'changsha_source_fields':cs_fields,'all8_exactly_recoverable_from_existing_Changsha_daily_table':False,
        'reason':'Only daily means ofT,RH,BLH,U,V exist; no hourly data, hourly scalar wind, dewpoint or daily maxima/quantiles. Inverse Magnus ofdaily meanT/RH is not mean hourly dewpoint.',
        'recommendation':'Treat eight additions as a Beijing physical-information enhancement; retain original39-feature results for same-information two-city comparison until Changsha hourly fields are independently acquired and harmonized.'}
    jsave(OUT/'双城可比性与长沙字段核对.json',comparison)
    protocol={'version':'beijing-physics-refinement-eight-20261117','source_sha256':source_hash,
        'n_source_rows':127225,'n_grid_days':len(daily),'n_grids':19,'n_predictors':8,
        'predictor_fields':list(FEATURES),'features':FEATURES,
        'main_day':'Asia/Shanghai D01:00 throughD+1_00:00, endpoint day',
        'fixed_clock_night':'21,22,23,00,01,02,03,04,05,06 endpoints within main day;10h, not solar sunrise/sunset',
        'targets_used':False,'cluster_labels_used':False,'downloaded_new_data':False,
        'full_calendar':{'start':str(START.date()),'end':str(END.date()),'days_per_grid':3653},
        'all_station_days_preserved':True,'hourly_files_sha256':{p.name:sha(p) for p in paths},
        'source_same_after_processing':sha(SOURCE)==source_hash,'independent_native_QA':independent}
    assert protocol['source_same_after_processing']
    jsave(OUT/'protocol_and_independent_QA.json',protocol)
    text='''# 北京八项物理增强气象特征

原全量表127225条Date+Site键全部保留；只增加8项真实ERA5气象变量，不使用污染物、聚类标签或模型结果，没有新下载，没有改源数据。

主日为北京时间D日01时至次日00时。固定夜间时段为该端点日内21、22、23、00、01至06时，共10小时；这是固定钟点定义，不声称等同每日天文日落日出。

八项为逐小时标量风速日均、日风矢量一致性、21至06时边界层高度均值、全天BLH第25百分位、逐小时标量风速乘BLH的日均、21至06时RH均值、日最高2米气温、日平均2米露点。风一致性接近0表示一日内风矢量相互抵消，接近1表示同向程度较高。逐小时通风系数先逐小时相乘再日均，区别于原日合成风速乘日均BLH。

表内Day_WS10_scalar和Day_Td2m已有同定义字段；新增量统一以float64从小时值聚合，前者与原float32聚合只有微小数值精度差。19个网格3653日完整时序另存，所有日24小时完整、固定夜间10小时完整。

独立程序另从原生K单位T/Td、U/V、BLH及UTC时间重算133个网格日、1064个变量值，使用独立UTC加8小时和NumPy端点日逻辑，不调用生产聚合函数。

长沙现有日表缺小时资料、标量风、日露点、日最高温及分位数，这8项不能从已有日均字段精确恢复。因此本候选集用于北京物理信息增强实验，与原39非站点特征路线分列；原39项路线继续用于双城同信息归因对照。由日均T/RH反算露点只是另一种近似量，不能标作日均真实露点。
'''
    (OUT/'方法与可比性说明.md').write_text(text,encoding='utf-8')
    print(json.dumps({'status':'passed','n_rows':len(result),'n_predictors':8,'n_grid_days':len(daily),
        'independent_checks':independent},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
