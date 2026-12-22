"""Retrieve the public pinned ERA5 archive for Changsha study grid points."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tmp/beijing_upper_wind_libs'), str(ROOT / '.analysis_libs')]

import icechunk
import numpy as np
import pandas as pd
import xarray as xr

SNAPSHOT = 'VKGPX45BPEQJMVZZXZEG'
BUCKET = 'earthmover-icechunk-era5'
PREFIX = 'icechunkV2'
OUT = ROOT / 'outputs/changsha_xgb_optimization_fixed_holdout/tenth_round'
FIELDS = ('blh', 'u10', 'v10', 't2m', 'd2m', 'msl')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source, = (ROOT / 'outputs/changsha_kmeans_for_advisor_annotated_20261106').glob('长沙全部站点*csv')
    raw = pd.read_csv(source, usecols=['Date', 'Lat', 'Lon'], parse_dates=['Date'])
    grids = (raw[['Lat', 'Lon']].mul(4).round().div(4).drop_duplicates()
             .sort_values(['Lat', 'Lon']).reset_index(drop=True))
    first = raw.Date.min() - pd.Timedelta(hours=32)
    last = raw.Date.max() + pd.Timedelta(hours=40)
    expected = pd.date_range(first, last, freq='h')
    print('ERA5 requested', grids.to_numpy().tolist(), first, last, len(expected), flush=True)
    storage = icechunk.s3_storage(bucket=BUCKET, prefix=PREFIX, region='us-east-1', anonymous=True)
    repository = icechunk.Repository.open(storage)
    session = repository.readonly_session(snapshot_id=SNAPSHOT)
    ds = xr.open_zarr(session.store, group='single/temporal', consolidated=False, chunks=None)
    query = dict(valid_time=slice(first, last),
                 latitude=xr.DataArray(grids.Lat.to_numpy(), dims='grid'),
                 longitude=xr.DataArray(grids.Lon.to_numpy(), dims='grid'))

    def fetch(name):
        field = ds[name].sel(**query).load().transpose('valid_time', 'grid')
        np.testing.assert_array_equal(field.valid_time.to_numpy().astype('datetime64[ns]'),
                                      expected.to_numpy(dtype='datetime64[ns]'))
        assert field.shape == (len(expected), len(grids)) and np.isfinite(field.to_numpy()).all()
        print('ERA5 validated', name, field.shape, field.attrs.get('units'), flush=True)
        return name, field

    with ThreadPoolExecutor(max_workers=3) as pool:
        selection = dict(pool.map(fetch, FIELDS))
    result = xr.Dataset(selection).to_dataframe().reset_index().drop(columns='grid')
    assert len(result) == len(expected) * len(grids)
    path = OUT / 'hourly_era5_native.csv'
    temporary = path.with_suffix('.tmp')
    result.to_csv(temporary, index=False)
    temporary.replace(path)
    metadata = dict(
        provider='Copernicus ERA5, Earthmover public Icechunk mirror on AWS',
        documentation='https://registry.opendata.aws/earthmover-era5/',
        storage=f's3://{BUCKET}/{PREFIX}', snapshot_id=SNAPSHOT, group='single/temporal',
        retrieved_utc=datetime.now(timezone.utc).isoformat(), first_hour_utc=str(first),
        last_hour_utc=str(last), grid=grids.to_dict('records'), rows=len(result),
        units={name: f.attrs.get('units') for name, f in selection.items()},
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (OUT / 'hourly_era5_native_source.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                     encoding='utf-8')


if __name__ == '__main__':
    main()
