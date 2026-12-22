"""Download and preprocess all Beijing monitoring-site observations, without site averaging.

Archive: quotsoft.net/air, which identifies Beijing Environmental Monitoring Center
as its observation source. Raw CSVs are retained byte-for-byte and SHA256 logged.
Hourly timestamps are retained; daily conventions are explicitly named.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.analysis_libs'))
sys.path.insert(0, str(ROOT / '.beijing_data_libs'))
import numpy as np
import pandas as pd

RAW = ROOT / 'data/beijing/raw/pollution'
OUT = ROOT / 'data/beijing/interim/pollution'
BASE = 'https://quotsoft.net/air/data/'
START, END = date(2015, 3, 1), date(2025, 2, 28)
FETCH_START, FETCH_END = date(2015, 2, 15), date(2025, 3, 1)
POLLUTANTS = ['PM2.5', 'PM10', 'SO2', 'NO2', 'O3', 'CO']


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def dates(start, end):
    for i in range((end-start).days+1):
        yield start+timedelta(days=i)


def download_one(task):
    day, kind = task
    name = f'beijing_{kind}_{day:%Y%m%d}.csv'
    path = RAW / f'{day:%Y}' / name
    url = BASE+name
    if path.exists():
        data = path.read_bytes()
        if data.startswith(b'date,hour,type,'):
            return dict(file=str(path.relative_to(ROOT)), url=url, status=200,
                        bytes=len(data), sha256=sha256(data).hexdigest(),
                        fetched_utc='', cached=True, attempts=0, usable_csv=True)
    err = ''
    code = None
    invalid_data = None
    invalid_path = None
    for attempt in range(1,5):
        try:
            req=urllib.request.Request(url, headers={'User-Agent':'Research-data-preparation/1.0'})
            with urllib.request.urlopen(req, timeout=40) as response:
                data = response.read()
                code = response.status
            if not data.startswith(b'date,hour,type,'):
                invalid_data=data
                invalid_path=RAW/'http_invalid'/name
                invalid_path.parent.mkdir(parents=True,exist_ok=True)
                invalid_path.write_bytes(data)
                err='HTTP response is empty or is not the expected observation CSV'
                break
            # Verify date and minimal schema, without changing raw bytes.
            first = data.decode('utf-8-sig').splitlines()
            if len(first)<2 or len(first[0].split(','))<4:
                raise ValueError('Empty or malformed CSV')
            path.parent.mkdir(parents=True, exist_ok=True)
            temp=path.with_suffix('.part')
            temp.write_bytes(data)
            temp.replace(path)
            return dict(file=str(path.relative_to(ROOT)),url=url,status=code,
                        bytes=len(data),sha256=sha256(data).hexdigest(),
                        fetched_utc=utcnow(),cached=False,attempts=attempt,usable_csv=True)
        except urllib.error.HTTPError as exc:
            code=exc.code;err=str(exc)
            if code==404:
                break
        except Exception as exc:
            err=f'{type(exc).__name__}: {exc}'
        if attempt<4:
            time.sleep(min(10,2**attempt)+random.random())
    return dict(file=str(path.relative_to(ROOT)),url=url,status=code,
                bytes=len(invalid_data) if invalid_data is not None else 0,
                sha256=sha256(invalid_data).hexdigest() if invalid_data is not None else '',
                fetched_utc=utcnow(),cached=False,attempts=attempt,error=err,
                usable_csv=False,
                invalid_response_file=str(invalid_path.relative_to(ROOT)) if invalid_path else '')


def download(workers=8):
    RAW.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    # The provenance page is retained alongside byte-exact observations.
    try:
        with urllib.request.urlopen('https://quotsoft.net/air/',timeout=40) as r:
            (RAW/'source_description.html').write_bytes(r.read())
    except Exception as e:
        print('Description page:',type(e).__name__,flush=True)
    tasks=[(d,k) for d in dates(FETCH_START,FETCH_END) for k in ('all','extra')]
    started=time.monotonic(); records=[]
    journal=OUT/'download_journal.jsonl'
    with journal.open('a',encoding='utf-8') as log,ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(download_one,t):t for t in tasks}
        for future in as_completed(futures):
            record=future.result();records.append(record)
            log.write(json.dumps(record,ensure_ascii=False)+'\n');log.flush()
            n=len(records)
            if n%200==0 or n==len(tasks):
                ok=sum(x.get('usable_csv',False) for x in records)
                print(f'Download {n}/{len(tasks)}; usable={ok}; elapsed={time.monotonic()-started:.1f}s',flush=True)
                progress=dict(completed=n,total=len(tasks),usable=ok,elapsed_seconds=time.monotonic()-started,updated_utc=utcnow())
                (OUT/'download_progress.json').write_text(json.dumps(progress,indent=2),encoding='utf-8')
    manifest=pd.DataFrame(records).sort_values('file')
    manifest.to_csv(OUT/'download_manifest.csv',index=False,encoding='utf-8-sig')
    summarize_source_gaps(manifest)
    print('Download finished',json.dumps({'usable_csv':int(manifest['usable_csv'].sum()),'http_status_counts':manifest['status'].value_counts(dropna=False).to_dict()}),flush=True)


def summarize_source_gaps(manifest):
    bad=manifest.loc[~manifest['usable_csv']].copy()
    bad['date']=pd.to_datetime(bad['url'].str.extract(r'_(\d{8})\.csv$',expand=False),format='%Y%m%d')
    bad['stream']=bad['url'].str.extract(r'beijing_(all|extra)_',expand=False)
    bad['within_target_period']=bad['date'].between(pd.Timestamp(START),pd.Timestamp(END))
    bad.to_csv(OUT/'invalid_or_missing_source_files.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d')
    daily=bad.groupby('date').agg(missing_streams=('stream',lambda x:'|'.join(sorted(x))),response_statuses=('status',lambda x:'|'.join(map(str,sorted(set(x))))),within_target_period=('within_target_period','first'),source_urls=('url',lambda x:json.dumps(list(x))))
    daily.to_csv(OUT/'missing_source_days.csv',encoding='utf-8-sig',date_format='%Y-%m-%d')


def read_hourly():
    all_frames=[]; schemas=[];issues=[]; duplicate_flags=[]; negative_flags=[]
    for year in range(FETCH_START.year,FETCH_END.year+1):
        year_frames=[]
        file_dates=sorted({p.stem.rsplit('_',1)[-1] for p in (RAW/str(year)).glob('beijing_*.csv')})
        for day in file_dates:
            pieces=[]
            for kind in ('all','extra'):
                path=RAW/str(year)/f'beijing_{kind}_{day}.csv'
                if not path.exists():continue
                try:
                    frame=pd.read_csv(path,encoding='utf-8-sig')
                    sites=[c for c in frame.columns if c not in ('date','hour','type')]
                    schemas.append({'file':path.name,'date':str(frame['date'].iloc[0]),'station_count':len(sites),'station_names_json':json.dumps(sites,ensure_ascii=False),'schema_hash':sha256('|'.join(sites).encode()).hexdigest()})
                    frame=frame.loc[frame['type'].isin(POLLUTANTS)].copy()
                    frame['timestamp_local']=pd.to_datetime(frame['date'].astype(str),format='%Y%m%d')+pd.to_timedelta(frame['hour'],unit='h')
                    melted=frame.melt(id_vars=['date','hour','type','timestamp_local'],value_vars=sites,var_name='station_name',value_name='value')
                    melted['value']=pd.to_numeric(melted['value'],errors='coerce')
                    duplicates=melted.duplicated(['timestamp_local','station_name','type'],keep=False)
                    if duplicates.any():
                        flagged=melted.loc[duplicates].copy();flagged['source_file']=path.name;duplicate_flags.append(flagged)
                        # Keep an unambiguous observed value if duplicated by missing;
                        # conflicting nonmissing values become missing, never averaged.
                        keys=['timestamp_local','station_name','type']
                        differences=melted.groupby(keys,observed=True)['value'].nunique()
                        resolved=melted.groupby(keys,observed=True)['value'].first()
                        conflicting=differences>1
                        if conflicting.any():
                            resolved.loc[conflicting]=np.nan
                            issues.append({'file':str(path),'issue':f'{int(conflicting.sum())} conflicting hourly station/pollutant keys set missing'})
                        melted=resolved.reset_index()
                    negative=melted['value']<0
                    if negative.any():
                        flagged=melted.loc[negative].copy();flagged['source_file']=path.name;negative_flags.append(flagged)
                        melted.loc[negative,'value']=np.nan
                    wide=melted.pivot(index=['timestamp_local','station_name'],columns='type',values='value').reset_index()
                    pieces.append(wide)
                except Exception as exc:
                    issues.append({'file':str(path),'issue':f'{type(exc).__name__}:{exc}'})
            if pieces:
                combined=pieces[0]
                for piece in pieces[1:]:
                    combined=combined.merge(piece,on=['timestamp_local','station_name'],how='outer',validate='one_to_one')
                year_frames.append(combined)
        if year_frames:
            year_frame=pd.concat(year_frames,ignore_index=True)
            year_frame['station_name']=year_frame['station_name'].astype('category')
            all_frames.append(year_frame)
        print(f'Parsed raw year {year}; days={len(year_frames)}',flush=True)
    pd.DataFrame(schemas).to_csv(OUT/'raw_station_header_history.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(issues,columns=['file','issue']).to_csv(OUT/'parse_issues.csv',index=False,encoding='utf-8-sig')
    for flags,name in [(duplicate_flags,'duplicate_hourly_keys.csv'),(negative_flags,'negative_observation_flags.csv')]:
        (pd.concat(flags,ignore_index=True) if flags else pd.DataFrame(columns=['timestamp_local','station_name','type','value','source_file'])).to_csv(OUT/name,index=False,encoding='utf-8-sig')
    # Keep a wide table: avoids materialising ~18million object-valued long rows.
    wide=pd.concat(all_frames,ignore_index=True)
    wide['station_name']=wide['station_name'].astype('category')
    assert not wide.duplicated(['timestamp_local','station_name']).any()
    for pollutant in POLLUTANTS:
        if pollutant not in wide:wide[pollutant]=np.nan
    return wide


def write_parquet(frame,path):
    try:frame.to_parquet(path,index=False)
    except ImportError:
        print('Parquet engine unavailable; CSV is retained:',path.name,flush=True)


def aggregate():
    OUT.mkdir(parents=True,exist_ok=True)
    hourly=read_hourly()
    write_parquet(hourly,OUT/'beijing_hourly_all_sites.parquet')
    rows=[]
    for site,df in hourly.groupby('station_name',sort=True):
        df=df.set_index('timestamp_local').sort_index()
        full=pd.date_range(pd.Timestamp(FETCH_START),pd.Timestamp(FETCH_END)+pd.Timedelta(hours=23),freq='h')
        df=df.reindex(full)
        # Archive clock retained. End-hour mapping follows HJ663 1--24 daily windows:
        # day D = archive D01:00 through D+1 00:00; O3 endpoints D08:00--D+1 00:00.
        end_day=(df.index-pd.Timedelta(hours=1)).normalize()
        daily=pd.DataFrame(index=pd.date_range(pd.Timestamp(START),pd.Timestamp(END),freq='D'))
        for pollutant in POLLUTANTS:
            vals=df[pollutant]
            mean=vals.groupby(end_day).mean()
            count=vals.groupby(end_day).count()
            label=pollutant.replace('.','').replace('PM25','PM25')
            daily[f'{label}_available_hour_mean_HJ663']=mean
            daily[f'{label}_mean_HJ663']=mean.where(count>=20)
            daily[f'{label}_n_hour_HJ663']=count.reindex(daily.index,fill_value=0)
            # Explicit calendar-date alternative for sensitivity to endpoint convention.
            cmean=vals.resample('D').mean(); ccount=vals.resample('D').count()
            daily[f'{label}_available_hour_mean_calendar']=cmean
            daily[f'{label}_mean_calendar']=cmean.where(ccount>=20)
            daily[f'{label}_n_hour_calendar']=ccount.reindex(daily.index,fill_value=0)
        roll=df['O3'].rolling(8,min_periods=6).mean()
        endpoints=(df.index.hour>=8)|(df.index.hour==0)
        standard=roll.loc[endpoints]
        rolling_days=(standard.index-pd.Timedelta(hours=1)).normalize()
        omax=standard.groupby(rolling_days).max()
        ocount=standard.groupby(rolling_days).count()
        # A day qualifies at >=14 of17 valid 8h averages; no exceedance exception is assumed.
        daily['O3_MDA8_available_HJ663']=omax
        daily['O3_MDA8_HJ663']=omax.where(ocount>=14)
        daily['O3_valid_8h_windows_HJ663']=ocount.reindex(daily.index,fill_value=0)
        daily['O3_MDA8_lowcoverage_exceeds160']=((ocount<14)&(omax>160)).reindex(daily.index,fill_value=False)
        calendar=roll.loc[df.index.hour>=7]
        cc=calendar.resample('D').count()
        daily['O3_MDA8_calendar_end7to23']=calendar.resample('D').max().where(cc>=14)
        daily['O3_valid_8h_windows_calendar']=cc.reindex(daily.index,fill_value=0)
        ca=roll.resample('D').count()
        # All24-endpoint diagnostic is not the official17-window daily metric;
        # retain its available maximum with an explicit count, no invented cutoff.
        daily['O3_max_rolling8h_all24_calendar']=roll.resample('D').max()
        daily['O3_valid_rolling8h_windows_all24_calendar']=ca.reindex(daily.index,fill_value=0)
        daily['station_name']=site;daily.index.name='date'
        rows.append(daily.reset_index())
        print('Daily site processed',site.encode('unicode_escape').decode(),flush=True)
    result=pd.concat(rows,ignore_index=True).sort_values(['date','station_name'])
    # Keep all observed-header station-day combinations rather than invent inactive sites.
    history=pd.read_csv(OUT/'raw_station_header_history.csv')
    active=[]
    for day,group in history.groupby('date'):
        names=set()
        for x in group['station_names_json']:names.update(json.loads(x))
        active.extend((pd.Timestamp(str(day)),name) for name in names)
    active_index=pd.MultiIndex.from_tuples(active,names=['date','station_name']).unique()
    idx=pd.MultiIndex.from_frame(result[['date','station_name']])
    result=result.loc[idx.isin(active_index)].copy()
    result['get_season']=result['date'].dt.month.map({3:'春季',4:'春季',5:'春季',6:'夏季',7:'夏季',8:'夏季',9:'秋季',10:'秋季',11:'秋季',12:'冬季',1:'冬季',2:'冬季'})
    result['custom_year']=result['date'].dt.year-(result['date'].dt.month<=2).astype(int)
    result['measurement_state_policy_period']=np.select(
        [result['date']<pd.Timestamp('2018-09-01'),result['date']<pd.Timestamp('2019-01-01')],
        ['before_2018_state_revision','national_local_transition_2018Q4'],
        default='after_local_2019_state_revision')
    result['PM25_valid']=result['PM25_mean_HJ663'].notna()
    result['O3_MDA8_valid']=result['O3_MDA8_HJ663'].notna()
    result['paired_PM25_O3_valid']=result['PM25_valid']&result['O3_MDA8_valid']
    result.to_csv(OUT/'beijing_station_day_all_sites.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d')
    write_parquet(result,OUT/'beijing_station_day_all_sites.parquet')
    yearly=result.groupby(result['date'].dt.year).agg(station_days=('station_name','size'),stations=('station_name','nunique'),pm25_valid=('PM25_valid','sum'),o3_mda8_valid=('O3_MDA8_valid','sum'),paired_valid=('paired_PM25_O3_valid','sum'))
    yearly.to_csv(OUT/'yearly_pollution_coverage.csv',encoding='utf-8-sig')
    sites=result.groupby('station_name').agg(first_date=('date','min'),last_date=('date','max'),station_days=('date','size'),pm25_valid=('PM25_valid','sum'),o3_mda8_valid=('O3_MDA8_valid','sum'),paired_valid=('paired_PM25_O3_valid','sum'))
    sites.to_csv(OUT/'site_pollution_coverage.csv',encoding='utf-8-sig')
    metadata=dict(start=START.isoformat(),end=END.isoformat(),archive='https://quotsoft.net/air/',archive_identified_observation_source='Beijing Environmental Monitoring Center',download_window=[FETCH_START.isoformat(),FETCH_END.isoformat()],raw_clock='archive date+hour 0..23, Beijing local clock; no UTC conversion',primary_daily_clock='HJ663 endpoint interpretation: archive D01..D+1 00; MDA8 endpoints D08..D+1 00',daily_valid_hours=20,rolling8h_min_hours=6,mda8_min_windows=14,mda8_candidate_windows=17,site_averaging=False,negative_handling='set negative hourly values missing and log; do not clip positive highs',pm_units='microgram/m3',co_units='mg/m3',rows=len(result),distinct_station_names=result.station_name.nunique(),paired_valid=int(result.paired_PM25_O3_valid.sum()),generated_utc=utcnow())
    (OUT/'pollution_preprocessing_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Aggregation complete',json.dumps(metadata,ensure_ascii=True),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['download','aggregate','all'],default='all');parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.mode in ('download','all'):download(args.workers)
    if args.mode in ('aggregate','all'):aggregate()
