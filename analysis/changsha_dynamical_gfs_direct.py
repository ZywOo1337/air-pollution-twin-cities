"""Read fixed original NOAA GFS cycles from the public Icechunk object store."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

import icechunk
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from changsha_gfs_daily_aggregation import GFS_POINT, GFS_VARIABLES, as_utc, gfs_cycle, summarize_day


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'outputs/changsha_manuscript_review/day_ahead/weather_archive'
STAC = 'https://stac.dynamical.org/noaa-gfs-forecast/collection.json'
DAILY = '长沙中心格点_GFS逐日预报特征.csv'
HOURLY = '长沙中心格点_GFS逐小时预报.csv'
LEADS = np.arange(10,35)


def write_csv(frame,path):
    tmp = path.with_suffix('.partial')
    frame.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.10g')
    tmp.replace(path)


def open_archive(snapshot):
    with urlopen(STAC,timeout=15) as response:
        catalog=json.load(response)
    entry=catalog['assets']['icechunk']
    uri=entry['href']
    bucket,prefix=uri.removeprefix('s3://').split('/',1)
    region=entry['xarray:storage_options']['client_kwargs']['region_name']
    storage=icechunk.s3_storage(bucket=bucket,prefix=prefix,region=region,anonymous=True)
    repo=icechunk.Repository.open(storage,config=icechunk.RepositoryConfig(max_concurrent_requests=8))
    session=repo.readonly_session(snapshot_id=snapshot) if snapshot else repo.readonly_session('main')
    source=xr.open_zarr(session.store,chunks=None,consolidated=False,decode_timedelta=True)
    point=source[GFS_VARIABLES].sel(**GFS_POINT,lead_time=LEADS.astype('timedelta64[h]'))
    return point,uri,session.snapshot_id,catalog


def get_batch(point,dates,raw,uri,snapshot):
    expected=np.array([as_utc(gfs_cycle(d)).removesuffix('Z') for d in dates],dtype='datetime64[h]')
    cache=raw.exists()
    if not cache:
        with zarr.config.set({'async.concurrency':6}):
            batch=point.sel(init_time=expected).load()
        np.testing.assert_array_equal(batch.init_time.values,expected)
        np.testing.assert_array_equal(batch.lead_time.values.astype('timedelta64[h]').astype(int),LEADS)
        assert {k:float(batch[k]) for k in GFS_POINT}==GFS_POINT
        variables={n:batch[n].transpose('init_time','lead_time').values for n in GFS_VARIABLES}
        tmp=raw.with_suffix('.partial')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,init=expected,lead_h=LEADS,uri=uri,snapshot=snapshot,**GFS_POINT,**variables)
        tmp.replace(raw)
    with np.load(raw,allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['init'],expected)
        np.testing.assert_array_equal(stored['lead_h'],LEADS)
        assert str(stored['uri'])==uri
        assert {k:float(stored[k]) for k in GFS_POINT}==GFS_POINT
        variables={n:stored[n] for n in GFS_VARIABLES}
        snapshot=str(stored['snapshot'])
    return variables,snapshot,cache


def summarize_batch(dates,columns):
    daily,hourly,missing=[],[],[]
    for i,day in enumerate(dates):
        checks=[]
        item={name:values[i].astype(float) for name,values in columns.items()}
        for name,values in item.items():
            nonfinite=LEADS[~np.isfinite(values)]
            if len(nonfinite):
                checks.append(f'{name} missing forecast hours {nonfinite.tolist()}')
        if checks:
            missing.append(dict(Date=day.isoformat(),problem=' | '.join(checks)))
            continue
        summary,rows=summarize_day(day,gfs_cycle(day),LEADS,item)
        daily.append(summary)
        hourly.append(rows)
    return daily,hourly,missing


def verify_against_api(hourly,reference):
    if reference is None:
        return 0
    merged=hourly.merge(reference,on=['Date','lead_h'],suffixes=('_direct','_api'),validate='one_to_one')
    for name in GFS_VARIABLES:
        np.testing.assert_allclose(merged[f'{name}_direct'],merged[f'{name}_api'],rtol=5e-9,atol=1e-9)
    return merged.Date.nunique()


def batch_plan(dates,size,raw_dir):
    index={d:i for i,d in enumerate(dates)}
    saved={}
    for raw in raw_dir.glob('*_to_*.npz'):
        start,end=(date.fromisoformat(piece) for piece in raw.stem.split('_to_'))
        first,last=index[start],index[end]
        assert first<=last and first not in saved, raw
        saved[first]=last+1
    offsets=sorted(saved)
    for first,following in zip(offsets,offsets[1:]):
        assert saved[first]<=following, 'Saved raw batches overlap.'
    offset=0
    while offset<len(dates):
        if offset in saved:
            end=saved[offset]
        else:
            next_saved=next((i for i in offsets if i>offset),len(dates))
            end=min(offset+size,next_saved)
        yield dates[offset:end]
        offset=end


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',type=date.fromisoformat,required=True)
    parser.add_argument('--end',type=date.fromisoformat,required=True)
    parser.add_argument('--out',type=Path,default=ARCHIVE/'dynamical_bulk')
    parser.add_argument('--batch',type=int,default=10,choices=range(1,22))
    parser.add_argument('--snapshot')
    parser.add_argument('--merge-api',type=Path)
    options=parser.parse_args()
    open_timer=monotonic()
    point,uri,snapshot,catalog=open_archive(options.snapshot)
    print(f'Opened {uri}, snapshot {snapshot}, in {monotonic()-open_timer:.2f}s',flush=True)
    out=options.out
    (out/'raw_npz').mkdir(parents=True,exist_ok=True)
    (out/'stac_catalog.json').write_text(json.dumps(catalog,indent=2),encoding='utf-8')
    reference=pd.read_csv(ARCHIVE/'dynamical'/HOURLY)
    if options.merge_api:
        first=pd.read_csv(options.merge_api/DAILY)
        assert first.Date.is_unique and first.Date.max()<options.start.isoformat()
        base_hourly=pd.read_csv(options.merge_api/HOURLY)
        base_dates=pd.read_csv(options.merge_api/'年月日循环_原始JSON来源与哈希.csv').Date
        assert set(first.Date)==set(base_dates)==set(base_hourly.Date)
        day_tables=[first]
        hour_tables=[base_hourly]
    else:
        day_tables,hour_tables=[],[]
    dates=[d.date() for d in pd.date_range(options.start,options.end)]
    if not dates:
        raise ValueError('The start date must be on or before the end date.')
    mistakes,provenance=[],[]
    tested=0
    for chunk in batch_plan(dates,options.batch,out/'raw_npz'):
        begin=monotonic()
        raw=out/'raw_npz'/f'{chunk[0]}_to_{chunk[-1]}.npz'
        values,snapshot_of_batch,cache=get_batch(point,chunk,raw,uri,snapshot)
        summaries,hourly,missed=summarize_batch(chunk,values)
        mistakes.extend(missed)
        if hourly:
            hours=pd.concat(hourly,ignore_index=True)
            tested+=verify_against_api(hours,reference)
            hour_tables.append(hours)
            day_tables.append(pd.DataFrame(summaries))
            daily=pd.concat(day_tables,ignore_index=True)
            assert daily.Date.is_unique and daily.Date.is_monotonic_increasing
            if not cache:
                write_csv(daily,out/DAILY)
        digest=hashlib.sha256(raw.read_bytes()).hexdigest()
        duration=monotonic()-begin
        for row in summaries:
            provenance.append(dict(Date=row['Date'],init_utc=row['init_utc'],snapshot_id=snapshot_of_batch,
                                   raw_batch=raw.name,sha256=digest,source=uri,batch_seconds=duration))
        count=sum(len(frame) for frame in day_tables)
        print(f'{chunk[0]}–{chunk[-1]}: {len(summaries)}/{len(chunk)} accepted, {count} total, '
              f'{duration:.2f}s, cache={cache}, missing={missed}',flush=True)
    daily=pd.concat(day_tables,ignore_index=True)
    write_csv(daily,out/DAILY)
    write_csv(pd.concat(hour_tables,ignore_index=True),out/HOURLY)
    write_csv(pd.DataFrame(provenance),out/'direct_source_manifest.csv')
    write_csv(pd.DataFrame(mistakes,columns=['Date','problem']),out/'errors.csv')
    meta=dict(source=uri,stac=STAC,snapshot=snapshot,grid=GFS_POINT,start=str(options.start),
              end=str(options.end),accepted_direct_days=len(provenance),accepted_total_days=len(daily),
              missing_direct_days=len(mistakes),api_equality_checked_days=tested,
              prior_api=str(options.merge_api) if options.merge_api else None,
              forecast_init='D-1 06 UTC',forecast_leads_hours=LEADS.tolist(),
              wall_seconds=monotonic()-open_timer,icechunk=icechunk.__version__,zarr=zarr.__version__)
    (out/'protocol.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(meta,flush=True)


if __name__=='__main__':
    main()
