"""Retrieve one original NOAA GFS cycle per Changsha day through the Dynamical point archive."""
import argparse
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
from random import uniform
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from changsha_gfs_daily_aggregation import GFS_POINT as LOCATION, GFS_VARIABLES as VARIABLES
from changsha_gfs_daily_aggregation import as_utc, gfs_cycle, summarize_day
from model_changsha_pm25_ozone import ROOT, np, pd, write_csv


OUT = ROOT/'outputs/changsha_manuscript_review/day_ahead/weather_archive/dynamical'
API = 'https://api.dynamical.org/v1/forecasts'


def query(day):
    init = gfs_cycle(day)
    return dict(queryId=day.isoformat(),dataProductId='noaa-gfs-forecast',location=LOCATION,variables=VARIABLES,
                initTime=as_utc(init),validTimeStart=as_utc(init+timedelta(hours=10)),
                validTimeEnd=as_utc(init+timedelta(hours=35)),maxLeadTimeHours=34)


def request(batch):
    headers = {'Content-Type':'application/json','Accept':'application/json'}
    req = Request(API,data=json.dumps({'queries':batch}).encode(),headers=headers)
    for attempt in range(3):
        wait_seconds = 2**(attempt+1)
        try:
            with urlopen(req,timeout=45) as response:
                binary = response.read(1_000_001)
                if len(binary)>1_000_000:
                    raise ValueError('Unexpectedly large forecast response')
                return binary,response.headers.get('X-Dynamical-Work-Units','')
        except HTTPError as exc:
            message=exc.read(600).decode(errors='replace')
            if exc.code in (429,403):
                raise RuntimeError(f'Remote HTTP {exc.code}. Stopped; Retry-After={exc.headers.get("Retry-After")} {message}') from exc
            if exc.code == 503:
                retry_after = exc.headers.get('Retry-After')
                if retry_after:
                    try:
                        hint = float(retry_after)
                    except ValueError:
                        try:
                            when = parsedate_to_datetime(retry_after)
                            if not when.tzinfo:
                                when = when.replace(tzinfo=timezone.utc)
                            hint = (when-datetime.now(timezone.utc)).total_seconds()
                        except (TypeError, ValueError, OverflowError):
                            hint = 0
                    wait_seconds = max(wait_seconds,hint)
                if attempt==2 or wait_seconds>60:
                    raise RuntimeError(f'Remote HTTP 503. Stopped; Retry-After={retry_after} {message}') from exc
            if attempt==2 or exc.code not in (408,500,502,503,504):
                raise ValueError(f'HTTP {exc.code} {message}') from exc
        except (URLError,TimeoutError,ConnectionError,HTTPException) as exc:
            if attempt==2:
                raise ValueError(f'Transport failure {exc}') from exc
            print(f'Transport interruption; will retry after backoff: {exc}',flush=True)
        sleep(wait_seconds+uniform(0,1))


def decode(item,expected):
    day = date.fromisoformat(expected['queryId'])
    assert item['queryId']==expected['queryId']
    assert {k:item['point']['selected'][k] for k in LOCATION}==LOCATION
    [forecast] = item['forecasts']
    init = gfs_cycle(day)
    assert forecast['initTime']==expected['initTime']
    leads = np.asarray(forecast['leadTimeHours'])
    assert np.array_equal(leads,np.arange(10,35)), (day,leads)
    assert forecast['validTimes']==[as_utc(init+timedelta(hours=int(h))) for h in leads]
    data = {name:np.asarray(forecast['data'][name],float) for name in VARIABLES}
    for name,values in data.items():
        assert values.shape==(25,), (day,name,values.shape)
        missing=leads[~np.isfinite(values)]
        assert not len(missing), (day,name,'missing lead hours',missing.tolist())
    projected = summarize_day(day,init,leads,data)
    assert item['snapshotId'] and forecast['links']['canonical']
    return projected, dict(Date=day.isoformat(),init_utc=expected['initTime'],
                           dataset_version=item['dataProduct']['version'],snapshot_id=item['snapshotId'],
                           canonical='https://api.dynamical.org'+forecast['links']['canonical'])


def cached_batches(directory):
    ranges={}
    for path in directory.glob('*_to_*.json'):
        start,end=(date.fromisoformat(token) for token in path.stem.split('_to_'))
        if start in ranges:
            raise ValueError(f'Overlapping batch starts: {path} and {ranges[start][1]}')
        ranges[start]=(end,path)
    ordered=sorted(ranges)
    for earlier,later in zip(ordered,ordered[1:]):
        if ranges[earlier][0]>=later:
            raise ValueError(f'Overlapping cached raw batches: {ranges[earlier][1]} and {ranges[later][1]}')
    return ranges


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument('--start',type=date.fromisoformat,default=date(2023,3,1))
    options.add_argument('--end',type=date.fromisoformat,default=date(2023,3,15))
    options.add_argument('--out',type=Path,default=OUT)
    options.add_argument('--batch',default=5,type=int,choices=range(1,11))
    args=options.parse_args()
    start=monotonic()
    output=args.out
    (output/'raw').mkdir(parents=True,exist_ok=True)
    dates=[i.date() for i in pd.date_range(args.start,args.end)]
    assert dates
    days, times, manifests, failed = [], [], [], []
    stop_reason=None
    cache_ranges=cached_batches(output/'raw')
    offset=0
    while offset<len(dates):
        begin=monotonic()
        batch_start=dates[offset]
        if batch_start in cache_ranges:
            cached_end,path=cache_ranges[batch_start]
            size=(cached_end-batch_start).days+1
            if offset+size>len(dates):
                raise ValueError(f'Cached batch extends beyond requested end date: {path}')
        else:
            size=min(args.batch,len(dates)-offset)
            for k in range(1,size):
                if dates[offset+k] in cache_ranges:
                    size=k
                    break
            path=output/'raw'/f'{batch_start}_to_{dates[offset+size-1]}.json'
        chunk=dates[offset:offset+size]
        offset+=size
        queries=[query(d) for d in chunk]
        cache=batch_start in cache_ranges
        units=''
        try:
            if cache:
                data=path.read_bytes()
            else:
                data,units=request(queries)
                # Save only complete JSON response objects to avoid caching transport errors.
                assert len(json.loads(data)['results'])==len(chunk)
                temporary=path.with_suffix('.partial')
                temporary.write_bytes(data)
                temporary.replace(path)
            values=json.loads(data)['results']
            assert len(values)==len(queries)
            sha256=hashlib.sha256(data).hexdigest()
            for forecast,selected in zip(values,queries,strict=True):
                try:
                    (day, rows), meta = decode(forecast,selected)
                except (AssertionError,KeyError,TypeError,ValueError) as exc:
                    failed.append(dict(date=selected['queryId'],error=repr(exc)))
                    print(f'Date {selected["queryId"]} missing: {exc!r}',flush=True)
                    continue
                days.append(day)
                times.append(rows)
                manifests.append(dict(**meta,raw_batch=path.name,sha256=sha256,
                                      batch_secs=monotonic()-begin,cache=cache,work_units=units))
        except ValueError as exc:
            failed.extend(dict(date=d,error=str(exc)) for d in chunk)
            print(f'{chunk[0]}–{chunk[-1]} transport or archive error: {exc}',flush=True)
            continue
        except RuntimeError as exc:
            stop_reason=str(exc)
            print(stop_reason,flush=True)
            break
        if not cache:
            live=output/'长沙中心格点_GFS逐日预报特征.csv'
            temporary=live.with_suffix('.partial')
            write_csv(pd.DataFrame(days).sort_values('Date'),temporary)
            temporary.replace(live)
            print(f'Dynamical {chunk[0]}–{chunk[-1]} retained {len(days)}/{len(dates)} in {monotonic()-begin:.2f}s',
                  flush=True)
            sleep(.5)
    if not days:
        raise ValueError(f'No original forecast dates retained, errors {failed[:4]}')
    daily=pd.DataFrame(days).sort_values('Date')
    assert daily.Date.is_unique
    write_csv(daily,output/'长沙中心格点_GFS逐日预报特征.csv')
    write_csv(pd.concat(times).sort_values(['Date','lead_h']),output/'长沙中心格点_GFS逐小时预报.csv')
    write_csv(pd.DataFrame(manifests).sort_values('Date'),output/'年月日循环_原始JSON来源与哈希.csv')
    write_csv(pd.DataFrame(failed,columns=['date','error']),output/'errors.csv')
    meta=dict(
        data_product='Actual NOAA GFS forecasts archived by dynamical.org',api=API,
        source='https://dynamical.org/catalog/noaa-gfs-forecast/', location=LOCATION, expected_days=len(dates),
        retained_days=len(daily), failed_days=len(failed), stop_reason=stop_reason, init='D-1 06 UTC exactly (14:00 Beijing)',
        instantaneous_day_aggregation='02,05,...,23 Beijing valid times of original forecasts',
        solar='08:00–20:00 Beijing 12h total from two original non-overlapping 6h means (+18..24 and +24..30)',
        precip='target local date 00:00–24:00 integration of hourly mean precip rate; +34 valid endpoint is next midnight and represents only previous hour',
        data_precision='provider archives reformat NOAA values with binary floating point rounding',
        no_boundary_layer_height=True, wall_seconds=monotonic()-start)
    (output/'protocol.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(meta,flush=True)


if __name__=='__main__':
    main()
