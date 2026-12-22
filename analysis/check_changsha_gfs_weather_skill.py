"""Verify archived GFS against same-grid, same-clock ERA5 hourly summaries."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path

from audit_changsha_hourly_daily_rh_alignment import hourly_points, statistics
from model_changsha_pm25_ozone import ROOT, json, np, pd, write_csv
from train_changsha_archived_gfs_joint import verify_daily


DATA=ROOT/'outputs/changsha_manuscript_review/day_ahead'
SOLAR=DATA/'rh_diurnal/solar_alignment'
GRID=(28.25,113.)


def reference():
    p,receipt=hourly_points()
    p=p[p.latitude.eq(GRID[0])&p.longitude.eq(GRID[1])].copy()
    p['Date']=p.local.dt.normalize()
    p['hour']=p.local.dt.hour
    s=p[p.hour.isin(np.arange(2,24,3))]
    matched=s.groupby('Date').filter(lambda group:len(group)==8)
    w=matched.groupby('Date').agg(gfs_t2m_mean_c=('TC','mean'),gfs_t2m_max_c=('TC','max'),
                                 gfs_rh_mean_pct=('hourly_RH','mean'),gfs_rh_min_pct=('hourly_RH','min'),
                                 gfs_u_mean_ms=('u10','mean'),gfs_v_mean_ms=('v10','mean'))
    w['gfs_ws_vector_ms']=np.hypot(w.gfs_u_mean_ms,w.gfs_v_mean_ms)
    native=SOLAR/'ERA5小时原生值.csv.gz'
    expected=json.loads((SOLAR/'ERA5小时原生值来源.json').read_text('utf-8'))
    radiation_hash=hashlib.sha256(native.read_bytes()).hexdigest()
    assert radiation_hash==expected['sha256']
    a=pd.read_csv(native)
    assert len(a)==expected['rows']
    a=a[a.latitude.eq(GRID[0])&a.longitude.eq(GRID[1])].copy()
    time=pd.to_datetime(a.valid_time,utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    a['Date']=(time-pd.Timedelta(minutes=1)).dt.normalize()
    a['hour']=time.dt.hour
    solar=a[a.hour.between(9,20)].groupby('Date').ssrd.agg(['size','sum'])
    rain=a.groupby('Date').tp.agg(['size','sum'])
    w['gfs_solar_08_20_mj_m2']=solar.loc[solar['size'].eq(12),'sum']/1e6
    w['gfs_precip_mm']=1000.*rain.loc[rain['size'].eq(24),'sum']
    checks=dict(grid=GRID,instant_archive=receipt['sha256'],hourly_radiation_archive_sha256=radiation_hash,
                solar_snapshot=expected.get('snapshot_id',expected.get('snapshot')),
                local_time='Asia/Shanghai',instant_hours=[2,5,8,11,14,17,20,23],
                solar_interval='Downward 08:00–20:00 BJT. ERA5 end times 09–20.',
                precipitation='Local midnight 24h total. Era5 accumulations end 01:00–next 00:00.')
    return w,checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actual_forecasts',type=Path)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    frozen_input=args.actual_forecasts.read_bytes()
    archive, fields=verify_daily(pd.read_csv(BytesIO(frozen_input)))
    if not args.pilot and archive.Date.max()<pd.Timestamp(2025,2,28):
        raise ValueError('Archive incomplete; include --pilot for a separate partial diagnosis.')
    natural,receipt=reference()
    joined=archive.merge(natural,on='Date',how='left',validate='one_to_one',suffixes=('','_era5'))
    assert joined.notna().all().all()
    samples=joined.Date.dt.year-(joined.Date.dt.month<3).astype(int)
    rows=[]
    subset=joined[samples.ge(2023)]
    for period,t in [('全部档案日期',joined),('2023与2024研究年',subset),*joined.groupby(samples)]:
        if t.empty:
            continue
        for field in fields:
            rows.append(dict(period=period,field=field,**statistics(t[field+'_era5'],t[field])))
    out=DATA/'weather_archive'/('gfs_weather_check_pilot' if args.pilot else 'gfs_weather_check')
    out.mkdir(parents=True,exist_ok=True)
    score=pd.DataFrame(rows)
    write_csv(score,out/'GFS与ERA5_同格点同时间误差.csv')
    write_csv(joined,out/'GFS与ERA5_逐日逐变量.csv')
    receipt.update(gfs_source=str(args.actual_forecasts),gfs_sha256=hashlib.sha256(frozen_input).hexdigest(),
                   interpretation='ERA5 reanalysis is a meteorological benchmark with its own uncertainty; no observed temperature was put into GFS classification.')
    (out/'protocol.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(score[score.period.eq('2023与2024研究年')].round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
