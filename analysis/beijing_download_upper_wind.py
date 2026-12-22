"""Retrieve real hourly ERA5 500 hPa u/v and derive Beijing station-grid days.

The public Earthmover Icechunk edition uses lossless temporal chunks of the
NCAR/CDS ERA5 archive. The original float32 cells are retained in yearly NPZ
checkpoints; no temporal interpolation or substitute reanalysis is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _directory in [ROOT / '.beijing_data_libs', ROOT / 'tmp/beijing_upper_wind_libs']:
    sys.path.insert(0, str(_directory))

import icechunk
import numpy as np
import pandas as pd
import xarray as xr


RAW = ROOT / 'data/beijing/raw/upper_wind'
OUT = ROOT / 'data/beijing/interim/upper_wind'
METADATA = ROOT / 'data/beijing/interim/metadata/beijing_station_metadata.csv'
DATASET_URL = 'https://registry.opendata.aws/earthmover-era5/'
GROUP = 'pressure/temporal'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grids():
    stations = pd.read_csv(METADATA)
    return stations[['nearest_grid_Lon', 'nearest_grid_Lat']].drop_duplicates().sort_values(
        ['nearest_grid_Lat', 'nearest_grid_Lon'], ascending=[False, True]).reset_index(drop=True)


def validate_checkpoint(path, expected, grid):
    try:
        with np.load(path, allow_pickle=False) as stored:
            assert np.array_equal(stored['time_utc'], expected)
            np.testing.assert_array_equal(stored['longitude'], grid.nearest_grid_Lon.to_numpy())
            np.testing.assert_array_equal(stored['latitude'], grid.nearest_grid_Lat.to_numpy())
            for name in ['u', 'v']:
                assert stored[name].shape == (len(expected), len(grid))
                assert stored[name].dtype == np.dtype('float32')
                assert np.isfinite(stored[name]).all()
        return True
    except (OSError, KeyError, ValueError, AssertionError):
        return False


def retrieve(start, end, grid):
    protocol_path = OUT / 'upper_wind_download_protocol.json'
    storage = icechunk.s3_storage(bucket='earthmover-icechunk-era5', prefix='icechunkV2',
                                  region='us-east-1', anonymous=True)
    repo = icechunk.Repository.open(storage)
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        assert protocol['first_analysis_day'] == str(start.date())
        assert protocol['last_analysis_day'] == str(end.date())
        assert protocol['grids'] == grid.to_dict(orient='records')
        session = repo.readonly_session(snapshot_id=protocol['snapshot_id'])
    else:
        session = repo.readonly_session('main')
        protocol = {
            'source': DATASET_URL, 'bucket': 'earthmover-icechunk-era5', 'prefix': 'icechunkV2',
            'region': 'us-east-1', 'anonymous': True, 'group': GROUP,
            'snapshot_id': str(session.snapshot_id), 'pressure_level_hPa': 500,
            'source_variables': ['u', 'v'], 'source_units': 'm s-1',
            'first_analysis_day': str(start.date()), 'last_analysis_day': str(end.date()),
            'grids': grid.to_dict(orient='records'), 'station_metadata_sha256': digest(METADATA),
            'primary_day': 'Asia/Shanghai instantaneous hourly analyses D01:00 through D+1 00:00, 24 samples',
            'secondary_day': 'Asia/Shanghai D00:00 through D23:00, 24 samples',
            'quality_rule': 'Daily component means require all24 native hourly analyses, no interpolation.',
            'compression': 'Source PCodec is lossless; yearly NPZ preserves decoded native float32 values.',
            'libraries': {'icechunk': icechunk.__version__, 'xarray': xr.__version__,
                          'numpy': np.__version__, 'pandas': pd.__version__},
        }
        dump(protocol_path, protocol)
    ds = xr.open_zarr(session.store, group=GROUP, consolidated=False, chunks=None)
    assert ds.u.attrs.get('units') in ['m s**-1', 'm s-1', 'm s^-1', 'm/s'], ds.u.attrs
    assert float(ds.pressure_level.sel(pressure_level=500)) == 500.
    selected = ds[['u', 'v']].sel(pressure_level=500)
    first_utc = start.tz_localize('Asia/Shanghai').tz_convert('UTC').tz_localize(None)
    last_utc = (end + pd.Timedelta(days=1)).tz_localize('Asia/Shanghai').tz_convert('UTC').tz_localize(None)
    latitudes = sorted(grid.nearest_grid_Lat.unique().tolist(), reverse=True)
    longitudes = sorted(grid.nearest_grid_Lon.unique().tolist())
    selected = selected.sel(latitude=latitudes, longitude=longitudes)
    source_summary = {'attrs': dict(ds.attrs), 'u': dict(ds.u.attrs), 'v': dict(ds.v.attrs),
                      'chunks': ds.u.encoding.get('chunks'), 'dimensions': dict(ds.sizes),
                      'first_time': str(ds.valid_time.values[0]), 'last_time': str(ds.valid_time.values[-1])}
    dump(OUT / 'upper_wind_source_metadata.json', source_summary)
    files, manifest = [], []
    for year in range(first_utc.year, last_utc.year + 1):
        begin = max(first_utc, pd.Timestamp(year, 1, 1))
        stop = min(last_utc, pd.Timestamp(year + 1, 1, 1) - pd.Timedelta(hours=1))
        expected = pd.date_range(begin, stop, freq='h').to_numpy(dtype='datetime64[ns]')
        path = RAW / f'era5_500hPa_uv_{year}_cells.npz'
        tick = time.monotonic()
        if path.exists() and validate_checkpoint(path, expected, grid):
            status = 'reused_verified_checkpoint'
        else:
            block = selected.sel(valid_time=slice(begin, stop))
            np.testing.assert_array_equal(block.valid_time.values, expected)
            values = {}
            for name in ['u', 'v']:
                last_error = None
                for attempt in range(1, 5):
                    try:
                        array = block[name].load()
                        local = np.column_stack([array.sel(latitude=row.nearest_grid_Lat,
                                                          longitude=row.nearest_grid_Lon).values
                                                 for row in grid.itertuples(index=False)])
                        assert local.shape == (len(expected), len(grid))
                        assert local.dtype == np.dtype('float32') and np.isfinite(local).all()
                        values[name] = local
                        print('ERA5_500_LOADED', year, name, local.shape,
                              round(time.monotonic() - tick, 2), flush=True)
                        break
                    except Exception as error:
                        last_error = error
                        print('ERA5_500_RETRY', year, name, attempt, repr(error), flush=True)
                        time.sleep(min(attempt * 3, 12))
                else:
                    raise RuntimeError(f'Could not retrieve real ERA5{year}/{name}') from last_error
            temporary = path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, time_utc=expected,
                                longitude=grid.nearest_grid_Lon.to_numpy(),
                                latitude=grid.nearest_grid_Lat.to_numpy(), **values)
            temporary.replace(path)
            assert validate_checkpoint(path, expected, grid)
            status = 'downloaded_verified'
        files.append(path)
        manifest.append({'year': year, 'file': str(path.relative_to(ROOT)),
                         'first_UTC': str(expected[0]), 'last_UTC': str(expected[-1]),
                         'hourly_times': len(expected), 'grids': len(grid),
                         'status': status, 'bytes': path.stat().st_size, 'sha256': digest(path),
                         'seconds': round(time.monotonic() - tick, 3),
                         'snapshot_id': str(session.snapshot_id)})
        pd.DataFrame(manifest).to_csv(OUT / 'upper_wind_download_manifest.csv', index=False, encoding='utf-8-sig')
        dump(OUT / 'upper_wind_progress.json', {'completed_years': len(files),
             'total_years': last_utc.year - first_utc.year + 1, 'last_year': year,
             'snapshot_id': str(session.snapshot_id), 'status': 'running'})
        print('ERA5_500_YEAR', year, status, path.stat().st_size, flush=True)
    return files, protocol


def aggregate(files, grid, start, end):
    times, u, v = [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as stored:
            times.append(stored['time_utc']); u.append(stored['u']); v.append(stored['v'])
    times = np.concatenate(times)
    u, v = np.concatenate(u), np.concatenate(v)
    assert not pd.DatetimeIndex(times).duplicated().any()
    np.testing.assert_array_equal(np.diff(times), np.repeat(np.timedelta64(1, 'h'), len(times) - 1))
    local = pd.DatetimeIndex(times).tz_localize('UTC').tz_convert('Asia/Shanghai').tz_localize(None)
    day_end = (local - pd.Timedelta(nanoseconds=1)).normalize()
    day_calendar = local.normalize()
    output, hourly = [], []
    for i, row in enumerate(grid.itertuples(index=False)):
        frame = pd.DataFrame({'Date': day_end, 'u': u[:, i].astype(float), 'v': v[:, i].astype(float)})
        daily = frame.groupby('Date').agg(Day_U500=('u', 'mean'), Day_V500=('v', 'mean'),
                                         n_U500=('u', 'count'), n_V500=('v', 'count'))
        frame['Date'] = day_calendar
        calendar = frame.groupby('Date').agg(Day_U500_calendar=('u', 'mean'), Day_V500_calendar=('v', 'mean'),
                                            n_U500_calendar=('u', 'count'), n_V500_calendar=('v', 'count'))
        daily = daily.join(calendar).reset_index()
        daily = daily[daily.Date.between(start, end)].copy()
        assert len(daily) == len(pd.date_range(start, end))
        assert daily[['n_U500', 'n_V500', 'n_U500_calendar', 'n_V500_calendar']].eq(24).all().all()
        daily['nearest_grid_Lon'], daily['nearest_grid_Lat'] = row.nearest_grid_Lon, row.nearest_grid_Lat
        output.append(daily)
        hourly.append(pd.DataFrame({'time_UTC': times, 'time_Asia_Shanghai': local,
                                   'nearest_grid_Lon': row.nearest_grid_Lon,
                                   'nearest_grid_Lat': row.nearest_grid_Lat,
                                   'U500': u[:, i], 'V500': v[:, i]}))
    daily = pd.concat(output, ignore_index=True).sort_values(['Date', 'nearest_grid_Lat', 'nearest_grid_Lon'])
    daily['Upper_wind_source'] = 'ERA5_Earthmover_Icechunk_pressure_temporal'
    daily.to_csv(OUT / 'beijing_upper_wind_daily.csv', index=False, encoding='utf-8-sig', float_format='%.12g')
    daily.to_parquet(OUT / 'beijing_upper_wind_daily.parquet', index=False)
    pd.concat(hourly, ignore_index=True).to_parquet(OUT / 'beijing_upper_wind_hourly.parquet', index=False)
    return daily, len(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='2015-02-15')
    parser.add_argument('--end', default='2025-03-01')
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    RAW.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    grid = grids()
    assert len(grid) == 19
    tick = time.monotonic()
    files, protocol = retrieve(start, end, grid)
    daily, hours = aggregate(files, grid, start, end)
    report = {'status': 'complete', 'daily_grid_rows': len(daily), 'grids': len(grid),
              'analysis_dates': daily.Date.nunique(), 'hourly_times_per_grid': hours,
              'first_date': str(daily.Date.min().date()), 'last_date': str(daily.Date.max().date()),
              'missing_daily_U500': int(daily.Day_U500.isna().sum()),
              'missing_daily_V500': int(daily.Day_V500.isna().sum()),
              'snapshot_id': protocol['snapshot_id'], 'elapsed_seconds': time.monotonic() - tick,
              'daily_csv_sha256': digest(OUT / 'beijing_upper_wind_daily.csv'),
              'daily_parquet_sha256': digest(OUT / 'beijing_upper_wind_daily.parquet')}
    dump(OUT / 'upper_wind_progress.json', report)
    print('ERA5_500_COMPLETE', json.dumps(report, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
