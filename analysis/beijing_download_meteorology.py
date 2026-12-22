"""Acquire real hourly ERA5 via Open-Meteo and preserve explicit local-day windows.

No spatial averaging or imputation is performed. Raw provider responses are immutable
gzip JSON, each with an URL and SHA256 manifest. Station sampling is nearest 0.25deg
ERA5 grid cell with statistical elevation correction disabled. Run is resumable.
"""
from __future__ import annotations

import argparse
import calendar
import concurrent.futures
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.beijing_data_libs'))
sys.path.insert(0, str(ROOT / 'data/beijing/.dependencies'))
import numpy as np
import pandas as pd

RAW = ROOT / 'data/beijing/raw/meteorology'
OUT = ROOT / 'data/beijing/interim/meteorology'
API = 'https://archive-api.open-meteo.com/v1/archive'
VARS = ('temperature_2m', 'dew_point_2m', 'relative_humidity_2m',
        'wind_u_component_10m', 'wind_v_component_10m', 'boundary_layer_height',
        'pressure_msl', 'shortwave_radiation', 'cloud_cover', 'precipitation')
RENAME = dict(zip(VARS, ('T2m_C', 'Td2m_C', 'RH_pct', 'U10_ms', 'V10_ms',
                       'BLH_m', 'SLP_hPa', 'SSR_Wm2', 'TCC_pct', 'TP_mm')))
TIMEZONE = 'Asia/Shanghai'
LOCK = threading.Lock()
NEXT_START = 0.0


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def year_slices(start, end):
    start, end = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    for year in range(start.year, end.year + 1):
        yield max(start, dt.date(year, 1, 1)).isoformat(), min(end, dt.date(year, 12, 31)).isoformat()


def grid_name(lat, lon):
    return f'N{lat:.2f}_E{lon:.2f}'


def request_url(lat, lon, start, end):
    return API + '?' + urllib.parse.urlencode({
        'latitude': f'{lat:.2f}', 'longitude': f'{lon:.2f}',
        'start_date': start, 'end_date': end, 'hourly': ','.join(VARS),
        'models': 'era5', 'timezone': TIMEZONE, 'timeformat': 'unixtime',
        'wind_speed_unit': 'ms', 'temperature_unit': 'celsius',
        'precipitation_unit': 'mm', 'elevation': 'nan', 'cell_selection': 'nearest',
    })


def validate_response(d, lat, lon, start, end):
    assert d.get('utc_offset_seconds') == 28800, 'Unexpected timezone offset'
    assert abs(d['latitude'] - lat) < 1e-4 and abs(d['longitude'] - lon) < 1e-4, 'Grid mismatch'
    times = np.asarray(d['hourly']['time'], dtype=np.int64)
    expected = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days * 24 + 24
    assert len(times) == expected and np.all(np.diff(times) == 3600), 'Hourly coverage mismatch'
    for var in VARS:
        assert len(d['hourly'][var]) == expected, f'Variable length mismatch: {var}'
        assert d['hourly_units'][var] != 'undefined', f'Unsupported variable: {var}'
        assert any(x is not None for x in d['hourly'][var]), f'All null: {var}'


def download_one(task):
    global NEXT_START
    lat, lon, start, end = task
    ident = grid_name(lat, lon)
    path = RAW / 'openmeteo_era5' / ident / f'{start}_{end}.json.gz'
    meta_path = path.with_suffix('.manifest.json')
    url = request_url(*task)
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() == meta['sha256_gzip']:
            d = json.loads(gzip.decompress(blob))
            validate_response(d, *task)
            return meta | {'cache_used': True}
    last = None
    for attempt in range(7):
        with LOCK:
            wait = max(0, NEXT_START - time.monotonic())
            if wait:
                time.sleep(wait)
            # ~26 weighted calls per year / >=4s, below 600 weighted/minute.
            NEXT_START = time.monotonic() + 4.0
        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': 'Beijing-Changsha-research-data-preparation/1.0',
                'Accept-Encoding': 'gzip',
            })
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
                if r.headers.get('Content-Encoding') == 'gzip':
                    raw = gzip.decompress(raw)
                response_headers = dict(r.headers)
            d = json.loads(raw)
            validate_response(d, *task)
            packed = gzip.compress(raw, compresslevel=6, mtime=0)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.part')
            tmp.write_bytes(packed)
            tmp.replace(path)
            meta = {'grid_id': ident, 'grid_lat': lat, 'grid_lon': lon,
                    'start_local': start, 'end_local': end, 'provider': 'Open-Meteo',
                    'underlying_dataset': 'ERA5 hourly single levels', 'model': 'era5',
                    'url': url, 'retrieved_at_utc': stamp(), 'file': str(path.relative_to(ROOT)),
                    'sha256_gzip': hashlib.sha256(packed).hexdigest(),
                    'sha256_response': hashlib.sha256(raw).hexdigest(),
                    'bytes_gzip': len(packed), 'bytes_response': len(raw),
                    'n_hours': len(d['hourly']['time']), 'hourly_units': d['hourly_units'],
                    'returned_latitude': d['latitude'], 'returned_longitude': d['longitude'],
                    'returned_elevation': d.get('elevation'), 'utc_offset_seconds': 28800,
                    'timezone': TIMEZONE, 'elevation_correction': False,
                    'cell_selection': 'nearest', 'response_headers': response_headers,
                    'cache_used': False}
            save_json(meta_path, meta)
            return meta
        except urllib.error.HTTPError as e:
            detail = e.read().decode('utf-8', errors='replace')
            last = f'HTTP {e.code} {detail[:500]}'
            if e.code == 429:
                delay = min(3600, 65 * (attempt + 1))
            elif 400 <= e.code < 500:
                break
            else:
                delay = 4 * 2**attempt
        except Exception as e:
            last = f'{type(e).__name__}: {e}'
            delay = 4 * 2**attempt
        time.sleep(delay)
    return {'grid_id': ident, 'grid_lat': lat, 'grid_lon': lon,
            'start_local': start, 'end_local': end, 'url': url, 'error': last,
            'retrieved_at_utc': stamp()}


def load_grid(lat, lon, start, end):
    frames = []
    for a, b in year_slices(start, end):
        path = RAW / 'openmeteo_era5' / grid_name(lat, lon) / f'{a}_{b}.json.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            d = json.load(f)
        frame = pd.DataFrame(d['hourly'])
        frame['time_utc'] = pd.to_datetime(frame.pop('time'), unit='s', utc=True)
        frame.rename(columns=RENAME, inplace=True)
        for c in RENAME.values():
            frame[c] = pd.to_numeric(frame[c], errors='coerce').astype('float32')
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True).sort_values('time_utc')
    assert not frame.time_utc.duplicated().any()
    frame['time_local'] = frame.time_utc.dt.tz_convert(TIMEZONE)
    frame['grid_id'] = grid_name(lat, lon)
    frame['grid_lat'] = lat
    frame['grid_lon'] = lon
    frame['WS10_scalar_ms'] = np.hypot(frame.U10_ms, frame.V10_ms)
    frame['WD10_from_deg'] = np.mod(np.degrees(np.arctan2(-frame.U10_ms, -frame.V10_ms)), 360)
    frame.loc[frame.WS10_scalar_ms == 0, 'WD10_from_deg'] = np.nan
    return frame


def daily_aggregate(hourly, shift_hours, prefix):
    h = hourly.copy()
    h['Date'] = (h.time_local - pd.Timedelta(hours=shift_hours)).dt.strftime('%Y-%m-%d')
    groups = h.groupby('Date', sort=True)
    mapping = {'T2m_C': 'T2m', 'Td2m_C': 'Td2m', 'RH_pct': 'RH',
               'U10_ms': 'U10', 'V10_ms': 'V10', 'BLH_m': 'BLH',
               'SLP_hPa': 'SLP', 'SSR_Wm2': 'SSR_Wm2', 'TCC_pct': 'TCC_pct'}
    result = groups[list(mapping)].mean()
    result.columns = [prefix + mapping[c] for c in result.columns]
    counts = groups[list(mapping)].count()
    for old, new in mapping.items():
        result[prefix + new + '_n_hours'] = counts[old]
        result.loc[counts[old] < 24, prefix + new] = np.nan
    total = groups.TP_mm.sum(min_count=24)
    result[prefix + 'TP'] = total
    result[prefix + 'TP_n_hours'] = groups.TP_mm.count()
    result[prefix + 'SSR_Jm2_sum'] = groups.SSR_Wm2.sum(min_count=24) * 3600.0
    result[prefix + 'SSR_MJm2_sum'] = result[prefix + 'SSR_Jm2_sum'] / 1e6
    # Canonical flux and separately labelled hourly energy; do not infer the
    # undocumented original Changsha SSR accumulation convention from its range.
    result[prefix + 'SSR'] = result[prefix + 'SSR_Wm2']
    result[prefix + 'SSR_mean_hour_energy_Jm2'] = result[prefix + 'SSR_Wm2'] * 3600.0
    result[prefix + 'TCC'] = result[prefix + 'TCC_pct'] / 100.0
    result[prefix + 'SLP_Pa'] = result[prefix + 'SLP'] * 100.0
    u, v = result[prefix + 'U10'], result[prefix + 'V10']
    result[prefix + 'WS10_vector'] = np.hypot(u, v)
    result[prefix + 'WS10_scalar'] = groups.WS10_scalar_ms.mean()
    result[prefix + 'WD10_from_deg'] = np.mod(np.degrees(np.arctan2(-u, -v)), 360)
    result.loc[result[prefix + 'WS10_vector'] == 0, prefix + 'WD10_from_deg'] = np.nan
    result[prefix + 'wind_calm_vector_lt_0p2ms'] = result[prefix + 'WS10_vector'] < 0.2
    result[prefix + 'VC'] = result[prefix + 'WS10_vector'] * result[prefix + 'BLH']
    result[prefix + 'n_hours'] = groups.size()
    result[prefix + 'all_core_24h_valid'] = (counts == 24).all(axis=1) & (groups.TP_mm.count() == 24)
    return result


def preprocess(grids, args):
    frames, quality = [], []
    hourly_dir = OUT / 'hourly_grid_parquet'
    hourly_dir.mkdir(parents=True, exist_ok=True)
    for row in grids.itertuples(index=False):
        h = load_grid(row.grid_lat, row.grid_lon, args.start, args.end)
        h.to_parquet(hourly_dir / f'{row.grid_id}.parquet', index=False, compression='zstd')
        primary = daily_aggregate(h, 1, 'Day_')
        calendar_day = daily_aggregate(h, 0, 'Cal00_')
        daily = primary.join(calendar_day, how='outer').reset_index()
        daily = daily[daily.Date.between(args.study_start, args.study_end)].copy()
        daily['grid_id'], daily['grid_lat'], daily['grid_lon'] = row.grid_id, row.grid_lat, row.grid_lon
        daily['meteorology_model'] = 'ERA5 via Open-Meteo'
        daily['daily_window_primary'] = 'Asia/Shanghai hourly timestamps D01:00 through D+1_00:00'
        frames.append(daily)
        quality.append({'grid_id': row.grid_id, 'n_hourly_rows': len(h), 'n_daily_rows': len(daily),
                        'start_utc': str(h.time_utc.min()), 'end_utc': str(h.time_utc.max()),
                        'daily_24h_valid': int(daily.Day_all_core_24h_valid.sum()),
                        **{f'null_{c}': int(h[c].isna().sum()) for c in RENAME.values()}})
    all_daily = pd.concat(frames, ignore_index=True).sort_values(['grid_id', 'Date'])
    assert not all_daily[['grid_id', 'Date']].duplicated().any()
    expected = len(pd.date_range(args.study_start, args.study_end))
    assert (all_daily.groupby('grid_id').size() == expected).all()
    all_daily.to_parquet(OUT / 'beijing_era5_daily_by_grid.parquet', index=False, compression='zstd')
    all_daily.to_csv(OUT / 'beijing_era5_daily_by_grid.csv.gz', index=False, encoding='utf-8-sig', compression='gzip')
    pd.DataFrame(quality).to_csv(OUT / 'meteorology_quality_by_grid.csv', index=False, encoding='utf-8-sig')
    variables = [
        ('Day_T2m', 'degC', '24 hourly temperature mean'),
        ('Day_Td2m', 'degC', '24 hourly dew-point mean'),
        ('Day_RH', '%', 'mean of hourly relative humidity supplied by provider'),
        ('Day_U10', 'm s-1', 'mean eastward 10m component'),
        ('Day_V10', 'm s-1', 'mean northward 10m component'),
        ('Day_BLH', 'm', 'mean ERA5 boundary-layer height; provider storage precision5m'),
        ('Day_SLP', 'hPa', 'mean sea-level pressure'),
        ('Day_SSR_Wm2', 'W m-2', 'mean of 24 preceding-hour radiation flux values'),
        ('Day_SSR', 'W m-2', 'canonical alias of Day_SSR_Wm2; downward surface shortwave/ERA5ssrd via Open-Meteo'),
        ('Day_SSR_mean_hour_energy_Jm2', 'J m-2', 'mean hourly downward shortwave energy = Day_SSR_Wm2*3600, not daily total'),
        ('Day_SSR_Jm2_sum', 'J m-2 day-1', '24 preceding-hour energy sum'),
        ('Day_TCC', '0-1 fraction', 'mean provider total cloud percentage /100'),
        ('Day_TP', 'mm day-1', 'sum of 24 preceding-hour precipitation amounts'),
        ('Day_WS10_vector', 'm s-1', 'hypot(Day_U10,Day_V10)'),
        ('Day_WS10_scalar', 'm s-1', 'mean of hourly hypot(u10,v10); differs from vector-mean speed'),
        ('Day_WD10_from_deg', 'degree', 'meteorological wind-from atan2(-U10,-V10), 0N90E180S270W'),
        ('Day_VC', 'm2 s-1', 'Day_WS10_vector * Day_BLH')]
    pd.DataFrame(variables, columns=['field','unit','definition']).to_csv(OUT / 'meteorology_data_dictionary.csv', index=False, encoding='utf-8-sig')
    report = {'completed_at_utc': stamp(), 'study_start': args.study_start, 'study_end': args.study_end,
              'raw_start_local': args.start, 'raw_end_local': args.end,
              'n_unique_grid_cells': len(grids), 'n_days_per_grid': expected,
              'n_grid_days': len(all_daily), 'n_primary_core_complete': int(all_daily.Day_all_core_24h_valid.sum()),
              'primary_window': 'local date D hourly timestamps 01:00 through nextdate00:00; no DST in studyperiod',
              'secondary_window': 'Cal00_* local date D timestamps00:00 through23:00',
              'station_averaging': False, 'imputation': False, 'elevation_downscaling': False,
              'grid': 'nearest0.25degree; multiple stations in samecell sharemeteorology',
              'source_urls': ['https://open-meteo.com/en/docs/historical-weather-api',
                              'https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Era5/Era5Variables.swift',
                              'https://doi.org/10.24381/cds.adbb2d47',
                              'https://doi.org/10.5281/zenodo.7970649'],
              'pressure_level_500hPa': 'Not part of this surface API extraction; separate acquisition ifavailable',
              'rounding': 'Provider stores BLH at5m; windcomponents have providerstorage/exportrounding(ERA5reader scale50 =>0.02m/s storage). RawJSONandindependent9pointnativeERA5checkkept.',
              'radiation_note': 'Day_SSR is downward surface shortwave mean flux W/m2 (Open-Meteo shortwave_radiation/ERA5ssrd). Dailytotal andmean-hourlyenergy are separatelylabelled. OriginalChangsha SSRnet/down andaccumulationconventions are notinferred.'}
    save_json(OUT / 'meteorology_preprocessing_report.json', report)
    print(json.dumps(report, ensure_ascii=True), flush=True)


def read_grids(path):
    d = pd.read_csv(path)
    lat = next(c for c in ('Latitude','latitude','lat','Lat','station_lat') if c in d.columns)
    lon = next(c for c in ('Longitude','longitude','lon','Lon','station_lon') if c in d.columns)
    d = d.dropna(subset=[lat,lon]).copy()
    d['grid_lat'] = np.floor(pd.to_numeric(d[lat])*4+0.5)/4
    d['grid_lon'] = np.floor(pd.to_numeric(d[lon])*4+0.5)/4
    d['grid_id'] = [grid_name(a,b) for a,b in zip(d.grid_lat,d.grid_lon)]
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'station_to_era5_grid.csv', index=False, encoding='utf-8-sig')
    grids = d[['grid_id','grid_lat','grid_lon']].drop_duplicates().sort_values('grid_id')
    grids.to_csv(OUT / 'era5_grid_cells.csv', index=False, encoding='utf-8-sig')
    return grids


def crossvalidate_arco():
    """Independent native ERA5 spot checks, not synthetic quality tests.

    Small full global chunks are retained only for three variables/timestamps.
    This validates that the efficient point provider returns the intended ERA5
    grid/time/parameter within its documented quantisation tolerances.
    """
    import numcodecs
    base = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
    folder = RAW / 'arco_independent_validation'
    folder.mkdir(parents=True, exist_ok=True)
    metadata = []

    def get(relative):
        path = folder / relative.replace('/', '__')
        if not path.exists():
            with urllib.request.urlopen(base + '/' + relative, timeout=180) as r:
                raw = r.read()
            path.write_bytes(raw)
        raw = path.read_bytes()
        metadata.append({'url': base + '/' + relative, 'file': str(path.relative_to(ROOT)),
                         'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
        return raw

    arrays = {}
    for name in ('latitude', 'longitude'):
        config = json.loads(get(name + '/.zarray'))
        raw = get(name + '/0')
        decoded = numcodecs.get_codec(config['compressor']).decode(raw) if config['compressor'] else raw
        arrays[name] = np.frombuffer(decoded, dtype=config['dtype'])[:config['shape'][0]]
    tattrs = json.loads(get('time/.zattrs'))
    assert tattrs['units'] == 'hours since 1900-01-01 00:00:00'
    lat, lon = 40.0, 116.5
    ilat = int(np.flatnonzero(arrays['latitude'] == lat)[0])
    ilon = int(np.flatnonzero(arrays['longitude'] == lon)[0])
    varmap = {'boundary_layer_height': ('boundary_layer_height', 2.6),
              '10m_u_component_of_wind': ('wind_u_component_10m', 0.11),
              '10m_v_component_of_wind': ('wind_v_component_10m', 0.11)}
    dates = ('2015-03-01T00:00:00Z', '2020-06-15T06:00:00Z', '2025-02-28T12:00:00Z')
    configs = {name: json.loads(get(name + '/.zarray')) for name in varmap}
    rows = []
    for timestamp in dates:
        utc = pd.Timestamp(timestamp)
        local = utc.tz_convert(TIMEZONE)
        day = local.strftime('%Y-%m-%d')
        provider_path = folder / f'openmeteo_{day}_N40_E116p5.json'
        url = request_url(lat, lon, day, day)
        if not provider_path.exists():
            with urllib.request.urlopen(url, timeout=90) as r:
                provider_path.write_bytes(r.read())
        provider = json.loads(provider_path.read_bytes())
        itime = provider['hourly']['time'].index(int(utc.timestamp()))
        hour = int((utc - pd.Timestamp('1900-01-01T00:00:00Z')).total_seconds() // 3600)
        for name, (api_name, tolerance) in varmap.items():
            raw = get(f'{name}/{hour}.0.0')
            cfg = configs[name]
            decoded = numcodecs.get_codec(cfg['compressor']).decode(raw)
            field = np.frombuffer(decoded, dtype=cfg['dtype']).reshape(tuple(cfg['chunks']))
            native = float(field[0, ilat, ilon])
            point = provider['hourly'][api_name][itime]
            difference = point - native
            rows.append({'time_utc': timestamp, 'time_local': local.isoformat(),
                         'grid_lat': lat, 'grid_lon': lon, 'variable': name,
                         'arco_era5_native': native, 'openmeteo_era5': point,
                         'difference': difference, 'absolute_tolerance': tolerance,
                         'within_documented_precision': abs(difference) <= tolerance,
                         'provider_url': url})
        print(f'Independent ERA5 check {timestamp} complete', flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'independent_arco_era5_crosscheck.csv', index=False, encoding='utf-8-sig')
    save_json(folder / 'manifest.json', metadata)
    save_json(OUT / 'independent_arco_era5_crosscheck.json', {
        'n_checks': len(result), 'all_within_tolerance': bool(result.within_documented_precision.all()),
        'reference': 'Google Research ARCO ERA5 v3 native0.25degree regridded ERA5',
        'reference_url': 'https://github.com/google-research/arco-era5',
        'point_provider': 'Open-Meteo models=era5; elevation=nan;cell_selection=nearest',
        'tolerances': 'BLH2.6m vs documented5mquantization, winds0.11m/s vs0.1m/sresponseprecision',
        'checks': rows, 'completed_at_utc': stamp()})
    assert result.within_documented_precision.all(), result.to_dict('records')


def earthmover_native(args):
    """Full precision ERA5, public AWS Icechunk temporal mirror, fixed snapshot."""
    sys.path.insert(0, str(ROOT / 'tmp/beijing_upper_wind_libs'))
    import icechunk
    import xarray as xr
    folder = RAW / 'earthmover_era5_single'
    folder.mkdir(parents=True, exist_ok=True)
    grids = read_grids(args.stations).reset_index(drop=True)
    storage = icechunk.s3_storage(bucket='earthmover-icechunk-era5', prefix='icechunkV2',
                                 region='us-east-1', anonymous=True)
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session(snapshot_id=args.snapshot_id)
    snapshot = session.snapshot_id
    dataset = xr.open_zarr(session.store, group='single/temporal', consolidated=False, chunks=None)
    latitudes = xr.DataArray(grids.grid_lat.to_numpy(), dims='grid')
    longitudes = xr.DataArray(grids.grid_lon.to_numpy(), dims='grid')
    utc_start = pd.Timestamp(args.start, tz=TIMEZONE).tz_convert('UTC').tz_localize(None)
    # Include next local midnight to complete the last hourly-endpoint day.
    utc_end = (pd.Timestamp(args.end, tz=TIMEZONE) + pd.Timedelta(days=1)).tz_convert('UTC').tz_localize(None)
    variables = ('t2m','d2m','u10','v10','blh','msl','ssrd','ssr','tcc','tp')
    metadata = {'snapshot_id': snapshot, 'branch': 'main', 'retrieved_at_utc':stamp(),
                'bucket':'earthmover-icechunk-era5','prefix':'icechunkV2','region':'us-east-1',
                'anonymous':True,'group':'single/temporal','source_attributes':dict(dataset.attrs),
                'dataset_url':'https://registry.opendata.aws/earthmover-era5/',
                'utc_start':str(utc_start),'utc_end':str(utc_end),
                'study_start':args.study_start,'study_end':args.study_end,
                'grid_id_order':grids.grid_id.tolist(),
                'variables': {v:{'attrs':dict(dataset[v].attrs),
                                 'encoding':{k:str(x) for k,x in dataset[v].encoding.items()}}
                              for v in variables},
                'spatial_sampling':'exact selected nearest 0.25deg ERA5 cells, vectorised index; no averaging',
                'temporal_sampling':'all hourly values; UTC source retained',
                'precision':'native float32 ERA5 export via lossless PCodec temporalstore; no added rounding'}
    save_json(folder/'metadata.json',metadata)
    selection = dict(valid_time=slice(str(utc_start),str(utc_end)),latitude=latitudes,longitude=longitudes)
    expected_time = pd.date_range(utc_start,utc_end,freq='h').to_numpy(dtype='datetime64[ns]')

    def acquire(variable):
        target = folder / f'{variable}.npz'
        manifest_path = folder / f'{variable}.manifest.json'
        if target.exists() and manifest_path.exists():
            m=json.loads(manifest_path.read_text(encoding='utf-8'))
            raw=target.read_bytes()
            if m.get('snapshot_id')==snapshot and hashlib.sha256(raw).hexdigest()==m['sha256']:
                with np.load(target) as saved:
                    if saved['values'].shape==(len(expected_time),len(grids)):
                        print(f'Native {variable}: cache verified',flush=True)
                        return m
        begun=time.monotonic()
        data=dataset[variable].sel(**selection).load()
        assert data.dims==('valid_time','grid'),data.dims
        times=data.valid_time.to_numpy().astype('datetime64[ns]')
        assert np.array_equal(times,expected_time),f'{variable} time selection mismatch'
        values=data.to_numpy().astype('float32',copy=False)
        assert values.shape==(len(expected_time),len(grids))
        assert np.isfinite(values).all(),f'{variable} has missing values'
        with open(target.with_suffix('.npz.part'),'wb') as f:
            np.savez_compressed(f,values=values,time_utc=times,
                                grid_lat=grids.grid_lat.to_numpy(),grid_lon=grids.grid_lon.to_numpy())
        target.with_suffix('.npz.part').replace(target)
        blob=target.read_bytes()
        manifest={'variable':variable,'snapshot_id':snapshot,'group':'single/temporal',
                  'source_uri':'s3://earthmover-icechunk-era5/icechunkV2',
                  'file':str(target.relative_to(ROOT)),'sha256':hashlib.sha256(blob).hexdigest(),
                  'bytes':len(blob),'shape':list(values.shape),'dtype':str(values.dtype),
                  'time_start_utc':str(times[0]),'time_end_utc':str(times[-1]),
                  'native_unit':dataset[variable].attrs.get('units'),
                  'n_missing':int(np.isnan(values).sum()),'elapsed_seconds':time.monotonic()-begun,
                  'grid_id_order':grids.grid_id.tolist(),'completed_at_utc':stamp()}
        save_json(manifest_path,manifest)
        print(f'Native {variable}: {values.shape}, {len(blob)/1e6:.2f} MB cached, {manifest["elapsed_seconds"]:.1f}s',flush=True)
        return manifest

    print(f'Native ERA5 snapshot {snapshot}: {len(grids)} cells x {len(expected_time)} hours x {len(variables)} variables',flush=True)
    manifests=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers,3)) as pool:
        for result in pool.map(acquire,variables):
            manifests.append(result)
            save_json(folder/'download_manifest.json',manifests)
    arrays={}
    for name in variables:
        with np.load(folder/f'{name}.npz') as archive:
            arrays[name]=archive['values'].copy()
    hourly_dir=OUT/'hourly_grid_parquet'
    hourly_dir.mkdir(parents=True,exist_ok=True)
    daily_frames=[]
    qualities=[]
    clock=pd.to_datetime(expected_time,utc=True)
    for i,row in enumerate(grids.itertuples(index=False)):
        h=pd.DataFrame({'time_utc':clock})
        h['time_local']=h.time_utc.dt.tz_convert(TIMEZONE)
        for name in variables:
            h['native_'+name]=arrays[name][:,i]
        h['T2m_C']=h.native_t2m.astype('float64')-273.15
        h['Td2m_C']=h.native_d2m.astype('float64')-273.15
        # Magnus water-surface saturation-vapour-pressure relation, evaluated
        # hourly before aggregation. Raw supersaturation is retained separately.
        h['RH_raw_pct']=100*np.exp(17.625*h.Td2m_C/(243.04+h.Td2m_C)-17.625*h.T2m_C/(243.04+h.T2m_C))
        h['RH_pct']=h.RH_raw_pct.clip(0,100)
        h['RH_clipped_flag']=h.RH_raw_pct.ne(h.RH_pct)
        h['U10_ms']=h.native_u10
        h['V10_ms']=h.native_v10
        h['BLH_m']=h.native_blh
        h['SLP_hPa']=h.native_msl.astype('float64')/100
        h['SSR_raw_Wm2']=h.native_ssrd.astype('float64')/3600
        h['SSR_negative_clipped_flag']=h.SSR_raw_Wm2.lt(0)
        h['SSR_Wm2']=h.SSR_raw_Wm2.clip(lower=0)
        h['SSR_net_Wm2']=h.native_ssr.astype('float64')/3600
        h['TCC_pct']=h.native_tcc.astype('float64')*100
        h['TP_raw_mm']=h.native_tp.astype('float64')*1000
        h['TP_negative_clipped_flag']=h.TP_raw_mm.lt(0)
        h['TP_mm']=h.TP_raw_mm.clip(lower=0)
        h['grid_id']=row.grid_id
        h['grid_lat']=row.grid_lat
        h['grid_lon']=row.grid_lon
        h['WS10_scalar_ms']=np.hypot(h.U10_ms,h.V10_ms)
        h['WD10_from_deg']=np.mod(np.degrees(np.arctan2(-h.U10_ms,-h.V10_ms)),360)
        h.loc[h.WS10_scalar_ms==0,'WD10_from_deg']=np.nan
        h.to_parquet(hourly_dir/f'{row.grid_id}.parquet',index=False,compression='zstd')
        primary=daily_aggregate(h,1,'Day_')
        secondary=daily_aggregate(h,0,'Cal00_')
        for shift,prefix,target in ((1,'Day_',primary),(0,'Cal00_',secondary)):
            g=h.assign(Date=(h.time_local-pd.Timedelta(hours=shift)).dt.strftime('%Y-%m-%d')).groupby('Date')
            target[prefix+'SSR_net_Wm2']=g.SSR_net_Wm2.mean()
            target[prefix+'SSR_net_Jm2_sum']=g.native_ssr.sum(min_count=24)
            target[prefix+'RH_clipped_hours']=g.RH_clipped_flag.sum()
            target[prefix+'TP_negative_clipped_hours']=g.TP_negative_clipped_flag.sum()
            target[prefix+'SSR_negative_clipped_hours']=g.SSR_negative_clipped_flag.sum()
        daily=primary.join(secondary,how='outer').reset_index()
        daily=daily[daily.Date.between(args.start,args.end)].copy()
        daily['grid_id'],daily['grid_lat'],daily['grid_lon']=row.grid_id,row.grid_lat,row.grid_lon
        daily['meteorology_model']='ERA5 native via Earthmover AWS'
        daily['era5_snapshot_id']=snapshot
        daily['daily_window_primary']='Asia/Shanghai hourly timestamps D01:00 through D+1_00:00'
        daily_frames.append(daily)
        study=daily[daily.Date.between(args.study_start,args.study_end)]
        qualities.append({'grid_id':row.grid_id,'n_hourly_rows':len(h),'n_daily_rows':len(daily),
                          'n_study_days':len(study),
                          'n_complete_24h_study_days':int(study.Day_all_core_24h_valid.sum()),
                          'rh_supersaturation_clipped_hours':int(h.RH_clipped_flag.sum()),
                          'tp_negative_clipped_hours':int(h.TP_negative_clipped_flag.sum()),
                          'ssrd_negative_clipped_hours':int(h.SSR_negative_clipped_flag.sum()),
                          'raw_tp_min_mm':float(h.TP_raw_mm.min()),
                          'raw_ssrd_min_Jm2':float(h.native_ssrd.min()),
                          'raw_rh_max_pct':float(h.RH_raw_pct.max()),
                          **{f'{v}_null':int(h[v].isna().sum()) for v in RENAME.values()}})
        print(f'Native hourly/daily processed: {row.grid_id}',flush=True)
    daily=pd.concat(daily_frames,ignore_index=True).sort_values(['grid_id','Date'])
    expected_days=len(pd.date_range(args.start,args.end))
    assert not daily[['grid_id','Date']].duplicated().any()
    assert (daily.groupby('grid_id').size()==expected_days).all()
    assert daily.Day_all_core_24h_valid.all()
    daily.to_parquet(OUT/'beijing_era5_daily_by_grid.parquet',index=False,compression='zstd')
    daily.to_csv(OUT/'beijing_era5_daily_by_grid.csv.gz',index=False,encoding='utf-8-sig',compression='gzip')
    pd.DataFrame(qualities).to_csv(OUT/'meteorology_quality_by_grid.csv',index=False,encoding='utf-8-sig')
    dictionary=[
        ('Day_T2m','degC','mean(native_t2m K -273.15)'),
        ('Day_Td2m','degC','mean(native_d2m K -273.15)'),
        ('Day_RH','%','mean hourly Magnus RH=100exp(17.625Td/(243.04+Td)-17.625T/(243.04+T)); clipped0..100 withrawpreserved'),
        ('Day_U10','m s-1','mean native eastward component'),
        ('Day_V10','m s-1','mean native northward component'),
        ('Day_BLH','m','mean native boundary layer height'),
        ('Day_SLP','hPa','mean native msl Pa /100'),
        ('Day_SSR','W m-2','aliasof Day_SSR_Wm2; mean downwards shortwave ssrd J/m2 /3600'),
        ('Day_SSR_Wm2','W m-2','mean native ssrd preceding1h energy /3600; physicalnegativeflux clipped0withraw+flagretained'),
        ('Day_SSR_mean_hour_energy_Jm2','J m-2','mean preceding-hour downward shortwave energy; notdaily total'),
        ('Day_SSR_Jm2_sum','J m-2 day-1','sum24h native ssrd; eachvalue1h accumulation endingatvalid_time'),
        ('Day_SSR_MJm2_sum','MJ m-2 day-1','Day_SSR_Jm2_sum /1e6'),
        ('Day_SSR_net_Wm2','W m-2','mean native net shortwave ssr J/m2 /3600;distinctfromssrd'),
        ('Day_SSR_net_Jm2_sum','J m-2 day-1','sum24h native net shortwave ssr'),
        ('Day_TCC','0-1 fraction','mean native tcc'),
        ('Day_TP','mm day-1','sum24h native tp inmetres *1000; eachvalue1haccumulation;negatives clippedwithflag+rawretained'),
        ('Day_WS10_vector','m s-1','hypot(mean(u10),mean(v10))'),
        ('Day_WS10_scalar','m s-1','mean(hypot(hourlyu10,hourlyv10))'),
        ('Day_WD10_from_deg','degree','mod(degrees(atan2(-meanU,-meanV)),360);windFROM0N90E180S270W'),
        ('Day_VC','m2 s-1','Day_WS10_vector *Day_BLH')]
    pd.DataFrame(dictionary,columns=['field','unit','definition']).to_csv(OUT/'meteorology_data_dictionary.csv',index=False,encoding='utf-8-sig')
    report={'completed_at_utc':stamp(),'provider':'Earthmover public AWS native ERA5 temporal mirror',
            'source_uri':'s3://earthmover-icechunk-era5/icechunkV2','snapshot_id':snapshot,
            'source_group':'single/temporal','source_metadata_file':str((folder/'metadata.json').relative_to(ROOT)),
            'source_manifest_file':str((folder/'download_manifest.json').relative_to(ROOT)),
            'n_unique_grid_cells':len(grids),'n_hourly_rows_per_grid':len(expected_time),
            'n_raw_hourly_grid_rows':len(expected_time)*len(grids),'n_days_per_grid':expected_days,
            'n_grid_days':len(daily),'n_primary_core_complete':int(daily.Day_all_core_24h_valid.sum()),
            'n_study_days_per_grid':len(pd.date_range(args.study_start,args.study_end)),
            'n_study_grid_days':int(daily.Date.between(args.study_start,args.study_end).sum()),
            'study_start':args.study_start,'study_end':args.study_end,
            'raw_time_start_utc':str(expected_time[0]),'raw_time_end_utc':str(expected_time[-1]),
            'primary_window':'Asia/Shanghai D01:00..D+1_00:00 inclusive24hourendpoints',
            'secondary_window':'Cal00_* localD00:00..D23:00 inclusive24hours',
            'precision':'native float32 ERA5 fields; lossless PCodec mirror; no provider rounding',
            'station_averaging':False,'imputation':False,'elevation_downscaling':False,
            'accumulations':'Native ssrd,ssr,tp explicitly documented as1hourendingatvalid_time; summedonce into24hday',
            'rh_derivation':'hourly Magnus overwater usingT/Td degC; clip0..100; RH_raw_pct retained',
            'precipitation_qc':'negative hourlyvalues clipped0; native_tp andTP_raw_mm retained; countflagsavailable',
            'shortwave_qc':'negative hourlydownwardsradiationpackingnoise clipped0; native_ssrd andSSR_raw_Wm2 retained; countflagsavailable',
            'source_urls':['https://registry.opendata.aws/earthmover-era5/','https://doi.org/10.24381/cds.adbb2d47'],
            'openmeteo_backup':'partialgrid-yearrawJSONbackups retained onlyasindependentpointprovidercomparison,notcanonical',
            'pressure_500hPa':'separately acquired by upper_wind worker'}
    save_json(OUT/'meteorology_preprocessing_report.json',report)
    print(json.dumps(report,ensure_ascii=True),flush=True)
    return report


def native_provider_24h_check():
    """Compare two complete real days incl. Beijing's wet July2023 episode."""
    source=RAW/'earthmover_era5_single'
    meta=json.loads((source/'metadata.json').read_text(encoding='utf-8'))
    igrid=meta['grid_id_order'].index('N40.00_E116.50')
    names=('t2m','d2m','u10','v10','blh','msl','ssrd','tcc','tp')
    arrays={}
    times=None
    for name in names:
        with np.load(source/f'{name}.npz') as data:
            arrays[name]=data['values'][:,igrid].copy()
            times=data['time_utc'].copy()
    utc_index=pd.DatetimeIndex(times).tz_localize('UTC')
    folder=RAW/'native_provider_24h_check'
    folder.mkdir(parents=True,exist_ok=True)
    mapping={
        't2m':('temperature_2m',0.15,lambda x:x-273.15),
        'd2m':('dew_point_2m',0.15,lambda x:x-273.15),
        'u10':('wind_u_component_10m',0.11,lambda x:x),
        'v10':('wind_v_component_10m',0.11,lambda x:x),
        'blh':('boundary_layer_height',3.5,lambda x:x),
        'msl':('pressure_msl',0.15,lambda x:x/100),
        'ssrd':('shortwave_radiation',1.5,lambda x:max(x,0)/3600),
        'tcc':('cloud_cover',1.1,lambda x:x*100),
        'tp':('precipitation',0.11,lambda x:max(x,0)*1000)}
    rows=[]
    manifests=[]
    for day in ('2020-06-15','2023-07-31'):
        url=request_url(40.,116.5,day,day)
        file=folder/f'openmeteo_{day}.json'
        if not file.exists():
            with urllib.request.urlopen(url,timeout=90) as r: file.write_bytes(r.read())
        raw=file.read_bytes();other=json.loads(raw)
        assert len(other['hourly']['time'])==24
        manifests.append({'url':url,'file':str(file.relative_to(ROOT)),
                          'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
        for k,epoch in enumerate(other['hourly']['time']):
            timestamp=pd.Timestamp(epoch,unit='s',tz='UTC')
            j=utc_index.get_indexer([timestamp])[0]
            assert j>=0
            for var,(external,tol,transform) in mapping.items():
                native=float(transform(float(arrays[var][j])))
                point=other['hourly'][external][k]
                rows.append({'local_day':day,'time_utc':timestamp.isoformat(),'native_parameter':var,
                             'provider_parameter':external,'native_converted':native,'point_provider_value':point,
                             'difference':point-native,'tolerance':tol,
                             'within_tolerance':abs(point-native)<=tol})
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'independent_native_openmeteo_24h_values.csv',index=False,encoding='utf-8-sig')
    summary=results.groupby(['local_day','native_parameter']).agg(
        n_hours=('time_utc','size'),native_sum=('native_converted','sum'),provider_sum=('point_provider_value','sum'),
        max_absolute_difference=('difference',lambda x:float(x.abs().max())),
        within_tolerance=('within_tolerance','all')).reset_index()
    summary.to_csv(OUT/'independent_native_openmeteo_24h_summary.csv',index=False,encoding='utf-8-sig')
    report={'n_hourly_checks':len(results),'n_full_days':2,
            'all_within_tolerance':bool(results.within_tolerance.all()),
            'native_snapshot_id':meta['snapshot_id'],'grid_lat':40.,'grid_lon':116.5,
            'time_alignment':'exact common UTC timestamps; complete24hour providerlocaldays',
            'accumulations_test':'Native tp*m1000 and ssrd/3600 match each hourly provider amount/meanflux; no deaccumulation needed',
            'details_file':'independent_native_openmeteo_24h_values.csv','summary':summary.to_dict('records'),
            'completed_at_utc':stamp()}
    save_json(OUT/'independent_native_openmeteo_24h_check.json',report)
    save_json(folder/'manifest.json',manifests)
    print(json.dumps(report,ensure_ascii=True),flush=True)
    assert results.within_tolerance.all(), 'Inspect retainedrealpointproviderdifferences.'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stations', type=Path, default=ROOT / 'data/beijing/interim/metadata/beijing_station_metadata.csv')
    parser.add_argument('--start', default='2015-02-01')
    parser.add_argument('--end', default='2025-03-01')
    parser.add_argument('--study-start', default='2015-03-01')
    parser.add_argument('--study-end', default='2025-02-28')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--preprocess-only', action='store_true')
    parser.add_argument('--cross-validate-only', action='store_true')
    parser.add_argument('--earthmover-native', action='store_true')
    parser.add_argument('--source', choices=('earthmover','openmeteo'), default='earthmover')
    parser.add_argument('--snapshot-id', default='VKGPX45BPEQJMVZZXZEG')
    parser.add_argument('--native-provider-validation-only',action='store_true')
    args = parser.parse_args()
    for folder in (RAW,OUT): folder.mkdir(parents=True, exist_ok=True)
    if args.native_provider_validation_only:
        native_provider_24h_check()
        return
    if args.earthmover_native or args.source == 'earthmover':
        earthmover_native(args)
        return
    if args.cross_validate_only:
        crossvalidate_arco()
        return
    grids = read_grids(args.stations)
    tasks = [(r.grid_lat,r.grid_lon,a,b) for r in grids.itertuples(index=False) for a,b in year_slices(args.start,args.end)]
    results=[]
    if not args.preprocess_only:
        print(f'Starting {len(tasks)} grid-year requests for {len(grids)} unique ERA5cells.',flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i,result in enumerate(pool.map(download_one,tasks),1):
                results.append(result)
                if i%5==0 or 'error' in result:
                    save_json(RAW / 'download_progress.json', {'updated_at_utc':stamp(),'total':len(tasks),'completed':i,'errors':sum('error'in x for x in results),'last':result})
                    print(f'{i}/{len(tasks)} completed; errors={sum("error"in x for x in results)}; grid={result["grid_id"]}',flush=True)
        save_json(RAW / 'download_manifest.json', results)
        if any('error' in x for x in results):
            raise RuntimeError('Some requests failed; manifest retained and rerun resumes successfuldownloads.')
    if not args.download_only:
        preprocess(grids,args)


if __name__ == '__main__':
    main()
