"""Verify and extract a small set of original day-ahead Changsha GFS cycles."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time, timedelta, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from threading import Event
from time import monotonic, sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from model_changsha_pm25_ozone import ROOT, SOURCE, np, pd, write_csv
from scipy.interpolate import RegularGridInterpolator
from scipy.io import netcdf_file


OUT = ROOT/'outputs/changsha_manuscript_review/day_ahead/weather_archive'
NCSS = 'https://thredds.rda.ucar.edu/thredds/ncss/grid/files/g/d084001'
AWS = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
CHINA = timezone(timedelta(hours=8))
DAYS = ['2015-03-01','2018-07-01','2020-01-02','2021-03-01','2024-01-02','2025-02-28']
LEADS = tuple(range(12,34,3))
FIELDS = {
    'gfs_t2m_kelvin': ('Temperature_height_above_ground', 2.0, 'TMP','2 m above ground'),
    'gfs_rh2m_pct': ('Relative_humidity_height_above_ground', 2.0, 'RH','2 m above ground'),
    'gfs_u10_ms': ('u-component_of_wind_height_above_ground', 10.0, 'UGRD','10 m above ground'),
    'gfs_v10_ms': ('v-component_of_wind_height_above_ground', 10.0, 'VGRD','10 m above ground'),
    'gfs_blh_m': ('Planetary_Boundary_Layer_Height_surface', None, 'HPBL','surface'),
}
SUN = 'Downward_Short-Wave_Radiation_Flux_surface'
SUN_FIELD = 'gfs_shortwave_interval_avg_wm2'
THROTTLED = Event()


def gfs_cycle(day):
    return datetime.combine(day-timedelta(days=1),time(hour=6),timezone.utc)


def encoded_time(nc, coordinate):
    units = nc.variables[coordinate].units.decode()
    prefix = ('Hour since ', 'hours since ')
    assert units.startswith(prefix), units
    origin = datetime.fromisoformat(units.split(' since ',1)[1].replace('Z','+00:00'))
    if origin.tzinfo is None:
        origin = origin.replace(tzinfo=timezone.utc)
    return origin


def values_at(nc, key, height, points, lead, issue):
    var = nc.variables[key]
    dims = var.dimensions
    assert dims[-2:] == ('latitude','longitude'), (key,dims)
    assert encoded_time(nc,dims[0])==issue, (key,encoded_time(nc,dims[0]),issue)
    bounds = getattr(nc.variables[dims[0]], 'bounds', b'').decode()
    if bounds:
        lower, upper = nc.variables[bounds][:][0].tolist()
        assert upper==lead and lower<upper
        period = [lower,upper]
    else:
        assert nc.variables[dims[0]][0]==lead
        period = [lead,lead]
    if height is None:
        plane = var[0].astype(float)
    else:
        levels = nc.variables[dims[1]][:]
        [position] = np.flatnonzero(levels==height)
        plane = var[0,position].astype(float)
    interpolator = RegularGridInterpolator(
        (nc.variables['latitude'][:].astype(float), nc.variables['longitude'][:].astype(float)),plane)
    result = interpolator(points)
    assert np.isfinite(result).all(), key
    return result,period


def curl(url, allow_local_proxy):
    flags = ['curl.exe','--silent','--show-error','--max-time','24',
             '--max-filesize','1048576','--write-out','%{response_code}']
    if allow_local_proxy:
        flags.append('--insecure')
    for retry in range(3):
        if THROTTLED.is_set():
            raise ValueError('GDEX reported HTTP 429; further public requests stopped')
        cmd = subprocess.run(flags+[url],capture_output=True)
        status = cmd.stdout[-3:]
        if status==b'429':
            THROTTLED.set()
            raise ValueError('GDEX reported HTTP 429; further public requests stopped')
        if cmd.returncode==0 and status==b'200':
            return cmd.stdout[:-3]
        if retry<2 and status in (b'404',b'408',b'500',b'502',b'503',b'504'):
            sleep(1.5*(retry+1))
            continue
        raise ValueError(f'GDEX curl {cmd.returncode}, HTTP {status!r}: {cmd.stderr[:220]!r} {cmd.stdout[:250]!r}')


def acquire(day,lead,stations,box,allow_local_proxy):
    begin = monotonic()
    issue = gfs_cycle(day)
    local = (issue+timedelta(hours=lead)).astimezone(CHINA)
    assert local.date()==day and local.hour in range(2,24,3)
    file = f'gfs.0p25.{issue:%Y%m%d%H}.f{lead:03}.grib2'
    base = f'{NCSS}/{issue:%Y}/{issue:%Y%m%d}/{file}'
    folder = OUT/'raw_subsets'
    payload_path = folder/f'{file}.nc'
    sun_hours = 3 if lead%6 else 6
    arg = dict(**box, accept='netcdf', addLatLon='true')
    variable = f'{SUN}_{sun_hours}_Hour_Average'
    url = base+'?'+urlencode(dict(var=[item[0] for item in FIELDS.values()]+[variable],**arg),doseq=True)
    cached = payload_path.exists()
    if not cached:
        received = curl(url,allow_local_proxy)
        assert received.startswith(b'CDF'), (url,received[:32])
        payload_path.write_bytes(received)
    payload = payload_path.read_bytes()
    with netcdf_file(BytesIO(payload),mmap=False) as nc:
        assert encoded_time(nc,'reftime')==issue
        assert np.isclose(nc.variables['reftime'].data.item(),0.)
        points = stations[['Lat','Lon']].to_numpy()
        data = {key:values_at(nc,name,height,points,lead,issue)[0]
                for key,(name,height,_,_) in FIELDS.items()}
        data[SUN_FIELD], interval = values_at(nc,variable,None,points,lead,issue)
        grid = pd.DataFrame(dict(Site=['grid_crosscheck'],Lat=[28.25],Lon=[113.0]))
        extract = {key:values_at(nc,name,height,grid[['Lat','Lon']].to_numpy(),lead,issue)[0].item()
                   for key,(name,height,_,_) in FIELDS.items()}
        extract[SUN_FIELD] = values_at(nc,variable,None,grid[['Lat','Lon']].to_numpy(),lead,issue)[0].item()
    part = stations.assign(Date=day.isoformat(), init_utc=issue.isoformat(),
                           valid_utc=(issue+timedelta(hours=lead)).isoformat(), valid_beijing=local.isoformat(),
                           lead_h=lead, shortwave_start_h=interval[0],shortwave_end_h=interval[1],**data)
    meta = dict(date=day.isoformat(),init_utc=issue.isoformat(),lead_h=lead,
                valid_beijing=local.isoformat(),raw_subset_file=payload_path.name,size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),source_url=url,cache_hit=cached,
                processing_seconds=monotonic()-begin)
    return part,meta,extract


def authenticated_aws_check(day,lead,reference):
    # Cross-check the GDEX point values against the NOAA-hosted GRIB byte ranges over verified TLS.
    import sys
    sys.path.insert(0,str(ROOT/'tmp/changsha_gfs_libs'))
    import rasterio
    from rasterio.io import MemoryFile

    issue = gfs_cycle(day)
    url = f'{AWS}/gfs.{issue:%Y%m%d}/06/atmos/gfs.t06z.pgrb2.0p25.f{lead:03}'
    with urlopen(url+'.idx',timeout=25) as response:
        index = [line.split(':') for line in response.read().decode().splitlines()]
    checks = []
    for key,(_,_,field,level) in {**FIELDS,SUN_FIELD:(None,None,'DSWRF','surface')}.items():
        [position] = [i for i,entry in enumerate(index) if entry[3:5]==[field,level]]
        info = index[position]
        assert info[2]==f'd={issue:%Y%m%d%H}'
        assert re.match(rf'^{lead} hour fcst|^\d+-{lead} hour ave fcst',info[5]), info
        start,end = int(info[1]),int(index[position+1][1])-1
        request = Request(url,headers={'Range':f'bytes={start}-{end}'})
        with urlopen(request,timeout=25) as response:
            assert response.status==206 and response.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
            binary = response.read(end-start+2)
        assert len(binary)==end-start+1 and binary.startswith(b'GRIB') and binary.endswith(b'7777')
        with rasterio.Env(GRIB_NORMALIZE_UNITS='NO'), MemoryFile(binary) as f, f.open() as grid:
            [array] = grid.sample([(113.0,28.25)],masked=True)
            assert not np.ma.getmaskarray(array)[0]
            value = float(array[0])
            tags = grid.tags(1)
            assert int(tags['GRIB_REF_TIME'])==int(issue.timestamp())
            assert int(tags['GRIB_VALID_TIME'])==int(issue.timestamp())+lead*3600
        assert np.isclose(reference[key],value,atol=.015), (field,reference[key],value)
        checks.append(dict(Date=day.isoformat(),lead_h=lead,variable=key,point_lat=28.25,point_lon=113.0,
                           gfs_gdex=reference[key],gfs_noaa_aws=value,absolute_error=abs(reference[key]-value),
                           range_bytes=f'{start}-{end}',idx_forecast=info[5],grib_sha256=hashlib.sha256(binary).hexdigest(),
                           source_url=url))
    return checks


def main():
    global OUT
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--allow-local-proxy',action='store_true',help='GDEX public data only; no credentials; cross-check retained')
    args.add_argument('--date',action='append',help='Additional ISO dates instead of the built-in six-date pilot')
    args.add_argument('--start',type=date.fromisoformat)
    args.add_argument('--days',type=int,default=20,choices=range(1,31))
    args.add_argument('--out',type=Path,default=OUT)
    args.add_argument('--workers',default=4,type=int,choices=range(1,5))
    args = args.parse_args()
    begin = monotonic()
    OUT = args.out.resolve()
    (OUT/'raw_subsets').mkdir(parents=True,exist_ok=True)
    stations = pd.read_csv(SOURCE,usecols=['Site','Lat','Lon']).drop_duplicates().sort_values('Site')
    assert len(stations)==10 and stations.Site.nunique()==10
    box = dict(north=float(np.ceil(max(stations.Lat.max(),28.25)*4)/4),
               south=float(np.floor(min(stations.Lat.min(),28.25)*4)/4),
               east=float(np.ceil(max(stations.Lon.max(),113.0)*4)/4),
               west=float(np.floor(min(stations.Lon.min(),113.0)*4)/4))
    days = ([args.start+timedelta(days=i) for i in range(args.days)] if args.start
            else [date.fromisoformat(d) for d in args.date or DAYS])
    assert len(days)==len(set(days))
    forecasts, manifest, lookups, failures = [], [], {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(acquire,d,lead,stations,box,args.allow_local_proxy):(d,lead)
                for d in days for lead in LEADS}
        for future in as_completed(jobs):
            key = jobs[future]
            try:
                frame,row,lookup = future.result()
            except (ValueError, KeyError, IndexError, AssertionError, subprocess.CalledProcessError) as exc:
                failures.append(dict(date=key[0].isoformat(),lead_h=key[1],reason=str(exc),
                                     message=getattr(exc,'stderr',b'').decode(errors='replace')))
                print('failed',key,str(exc),flush=True)
                continue
            forecasts.append(frame)
            manifest.append(row)
            lookups[key] = lookup
            print('verified GDEX',key,flush=True)
    write_csv(pd.DataFrame(failures,columns=['date','lead_h','reason','message']),OUT/'errors.csv')
    if not forecasts:
        raise RuntimeError('No verified forecast records')
    complete = pd.concat(forecasts).sort_values(['Date','lead_h','Site'])
    assert not complete.duplicated(['Date','lead_h','Site']).any()
    write_csv(complete,OUT/'长沙GFS存档_逐站点预报时次.csv')
    write_csv(pd.DataFrame(manifest).sort_values(['date','lead_h']),OUT/'GDEX预报来源与哈希.csv')
    check_key = (date(2024,1,2),24)
    aws_error = None
    try:
        aws_check = authenticated_aws_check(*check_key,lookups[check_key]) if check_key in lookups else []
    except Exception as exc:
        print('AWS crosscheck error:',repr(exc),flush=True)
        aws_error, aws_check = repr(exc), []
    if aws_check:
        write_csv(pd.DataFrame(aws_check),OUT/'NOAA_AWS与GDEX网格交叉核验.csv')
    extra = dict(provider='NOAA NCEP operational GFS archived by NSF NCAR GDEX',doi='10.5065/D65D8PWK',
                 landing_page='https://gdex.ucar.edu/datasets/d084001/',resolution_deg=.25,
                 station_coords=str(SOURCE.relative_to(ROOT)),location_box=box,
                 days=[d.isoformat() for d in days],lead_hours=list(LEADS),local_valid_hours=list(range(2,24,3)),
                 init='D-1 at 06 UTC (14 Beijing)',issue='initialization, not public receipt time',
                 interpolation='bilinear at station coordinate on each 0.25 degree grid; neighbouring stations share cells',
                 instantaneous=['temperature at 2m','RH at 2m','U and V at 10m','PBL height'],
                 shortwave='original 3/6-hour period mean; periods can overlap; no implicit daily aggregation',
                 records=len(complete),verified_files=len(manifest),failed_files=len(failures),aws_cross_checks=len(aws_check),
                 aws_error=aws_error, wall_seconds=monotonic()-begin, workers=args.workers,
                 local_proxy_no_CA_opt_in=args.allow_local_proxy,aggregation='none')
    (OUT/'protocol.json').write_text(json.dumps(extra,ensure_ascii=False,indent=2),encoding='utf-8')
    print(extra,flush=True)


if __name__ == '__main__':
    main()
