"""Pinned, full-period ERA5 transport features; no model fitting or target selection.

Raw station observations are read only. New fields are joined to every original
source key; daily upstream indices average fixed meteorological sample nodes.
"""
from __future__ import annotations

import os
for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS', 'TOKIO_WORKER_THREADS']:
    os.environ[_name] = '2'
from pathlib import Path
import sys, json, hashlib, time, argparse, traceback
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
for _folder in [ROOT / '.beijing_data_libs', ROOT / 'tmp/beijing_upper_wind_libs']:
    sys.path.insert(0, str(_folder))
import icechunk
import numpy as np
import pandas as pd
import xarray as xr

SOURCE = ROOT / 'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
OUT = ROOT / 'outputs/beijing_refinement_20261118/transport_features'
SNAPSHOT = 'VKGPX45BPEQJMVZZXZEG'
SOURCE_SHA = '598bb3d9d97cac4771ebe57829f64eb20289417adac550f0a26c8897da8389a5'
UTC = pd.date_range('2015-02-21 17:00', '2025-02-28 16:00', freq='h')
DATES = pd.date_range('2015-03-01', '2025-02-28', freq='D')
NODES = np.array([(lat, lon) for lat in [40., 44., 48.] for lon in [100., 106., 110.]], dtype='float64')
FEATURES = ['tr_u850_day_mean', 'tr_v850_day_mean', 'tr_omega850_day_mean',
            'tr_src_windcube_prev48', 'tr_src_t_td_prev48', 'tr_src_tp7_mm',
            'tr_src_u700_to_bj_prev48', 'tr_src_upomega700_prev48']
SPECS = [
    ('local_u850', 'pressure', 'u', 850, 'local', 'm s**-1'),
    ('local_v850', 'pressure', 'v', 850, 'local', 'm s**-1'),
    ('local_omega850', 'pressure', 'w', 850, 'local', 'Pa s**-1'),
    ('local_sp', 'single', 'sp', None, 'local', 'Pa'),
    ('source_u700', 'pressure', 'u', 700, 'source', 'm s**-1'),
    ('source_v700', 'pressure', 'v', 700, 'source', 'm s**-1'),
    ('source_omega700', 'pressure', 'w', 700, 'source', 'Pa s**-1'),
    ('source_sp', 'single', 'sp', None, 'source', 'Pa'),
    ('source_u10', 'single', 'u10', None, 'source', 'm s**-1'),
    ('source_v10', 'single', 'v10', None, 'source', 'm s**-1'),
    ('source_t2m', 'single', 't2m', None, 'source', 'K'),
    ('source_d2m', 'single', 'd2m', None, 'source', 'K'),
    ('source_tp', 'single', 'tp', None, 'source', 'm'),
]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def finite(values):
    return np.isfinite(values) & (np.abs(values) < 1e30)


def stats(values):
    ok = finite(values)
    return {'shape': list(values.shape), 'dtype': str(values.dtype),
            'raw_array_sha256': array_sha(values), 'n_total': int(values.size),
            'n_finite_nonsentinel': int(ok.sum()), 'n_invalid': int(values.size-ok.sum()),
            'min': float(values[ok].min()) if ok.any() else None,
            'max': float(values[ok].max()) if ok.any() else None}


def log(message):
    print(now(), message, flush=True)


def load_keys():
    assert sha(SOURCE) == SOURCE_SHA, 'Original source hash changed'
    keys = pd.read_parquet(SOURCE, columns=['Date', 'Site', 'grid_lat', 'grid_lon'])
    keys = keys.sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
    keys['Date'] = pd.to_datetime(keys.Date).dt.as_unit('ns')
    keys.insert(0, 'source_row', np.arange(len(keys), dtype='int64'))
    assert len(keys) == 127225 and not keys.duplicated(['Date', 'Site']).any()
    grids = keys[['grid_lat', 'grid_lon']].drop_duplicates().sort_values(['grid_lat', 'grid_lon']).to_numpy(dtype='float64')
    assert grids.shape == (19, 2) and len(UTC) == 87840 and len(DATES) == 3653
    assert keys.Date.min() == DATES[0] and keys.Date.max() == DATES[-1]
    return keys, grids


def freeze(keys, grids):
    protocol = {
        'protocol_version': 'beijing_transport_v4_frozen_20261118',
        'source_path': str(SOURCE), 'source_sha256': SOURCE_SHA,
        'source_n_rows': len(keys), 'key_definition': 'stable Date,Site sort then 0-based source_row',
        'source_key_sha256': hashlib.sha256(keys[['source_row', 'Date', 'Site']].to_json(date_format='iso', orient='records').encode()).hexdigest(),
        'study_calendar': [str(DATES[0]), str(DATES[-1])],
        'utc_hourly_bounds_inclusive': [str(UTC[0]), str(UTC[-1])],
        'local_hourly_bounds_inclusive': [str(UTC[0]+pd.Timedelta(hours=8)), str(UTC[-1]+pd.Timedelta(hours=8))],
        'n_hourly_steps': len(UTC), 'local_timezone': 'UTC+08:00 fixed',
        'daily_window': 'D local 01:00 through D+1 local 00:00, inclusive 24 hourly endpoints',
        'upstream_window': 'Previous 48/168 hourly endpoints, ending D local 00:00; no current-day hourly values',
        'snapshot_id': SNAPSHOT, 'source_uri': 's3://earthmover-icechunk-era5/icechunkV2',
        'source_registry': 'https://registry.opendata.aws/earthmover-era5/',
        'groups': ['pressure/temporal', 'single/temporal'],
        'local_grids_lat_lon': grids.tolist(), 'fixed_upstream_sample_nodes_lat_lon': NODES.tolist(),
        'upstream_label': 'Nine fixed upstream sample nodes; not a gridded area mean or observed dust concentration',
        'projection_target_lat_lon': [40., 116.5],
        'projection': 'dx=cos(mean(source_lat,target_lat))*delta_lon_rad; dy=delta_lat_rad; normalize dx,dy; u*dx_unit+v*dy_unit; positive toward Beijing',
        'local_pressure_mask': 'hourly finite nonsentinel sp strictly > 85000 Pa at the same grid; each local component also finite nonsentinel; require >=18/24 valid hours',
        'source_pressure_mask': 'hourly finite nonsentinel sp strictly >70000 Pa at same upstream node; projection additionally requires finite u,v and upward omega finite w; mean over valid point-hours; require >=324/432 valid point-hours',
        'source_surface_mask': 'No pressure mask. For windcube and T-Td require all 432 previous-48h point-hours finite; for TP require all 1512 previous-168h point-hours finite',
        'precipitation': 'Native hourly accumulated tp in metres; derived max(tp*1000,0) mm; sum previous 168h per node then average nine nodes; raw negatives retained and counted',
        'omega': 'Native pressure velocity Pa/s; positive subsidence. Source upward index=max(-omega700,0), retaining zero subsidence samples',
        'raw_missing': 'Native float32 arrays retained unchanged; nonfinite or abs(value)>=1e30 are excluded in derived computation only',
        'numeric_aggregation': 'float64',
        'features': [
            {'name': FEATURES[0], 'unit': 'm/s', 'definition': 'same-day local masked u850 mean'},
            {'name': FEATURES[1], 'unit': 'm/s', 'definition': 'same-day local masked v850 mean'},
            {'name': FEATURES[2], 'unit': 'Pa/s', 'definition': 'same-day local masked omega850 mean'},
            {'name': FEATURES[3], 'unit': '(m/s)^3', 'definition': 'previous48h nine-node mean hypot(u10,v10)^3'},
            {'name': FEATURES[4], 'unit': 'K difference', 'definition': 'previous48h nine-node mean t2m-d2m'},
            {'name': FEATURES[5], 'unit': 'mm', 'definition': 'previous7day precipitation accumulation averaged across nine nodes'},
            {'name': FEATURES[6], 'unit': 'm/s', 'definition': 'previous48h masked nine-node mean wind700 projection toward Beijing'},
            {'name': FEATURES[7], 'unit': 'Pa/s', 'definition': 'previous48h masked nine-node mean max(-omega700,0)'},
        ],
        'feature_columns': FEATURES, 'native_specs': SPECS,
        'observation_policy': 'All original source rows retained one-to-one; no station averaging, target selection, target-based dust flag, interpolation, target access or model fitting',
        'coverage_policy': 'Coverage/mask counts are metadata, not additional model inputs',
        'resources': {'download_workers': 2, 'numeric_threads': 2, 'requested_ram_GiB_max': 2},
    }
    signature = hashlib.sha256(canonical(protocol).encode()).hexdigest()
    path = OUT / 'protocol.json'
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        assert existing['protocol_sha256'] == signature, 'Frozen scientific protocol mismatch'
    else:
        dump(path, {'protocol_sha256': signature, 'frozen_utc': now(),
                    'producer_sha256_at_freeze': sha(__file__), **protocol})
    dump(OUT/'run_status.json', {'status': 'protocol_frozen', 'updated_utc': now(), 'protocol_sha256': signature, 'producer_sha256': sha(__file__)})
    log(f'FROZEN {signature}, {len(keys)} source rows, {len(UTC)} hours')
    return signature


def open_source():
    storage = icechunk.s3_storage(bucket='earthmover-icechunk-era5', prefix='icechunkV2', region='us-east-1', anonymous=True)
    repository = icechunk.Repository.open(storage)
    session = repository.readonly_session(snapshot_id=SNAPSHOT)
    datasets = {group: xr.open_zarr(session.store, group=group+'/temporal', consolidated=False, chunks=None) for group in ['pressure', 'single']}
    assert str(session.snapshot_id) == SNAPSHOT
    metadata = {'retrieved_utc': now(), 'snapshot_id': SNAPSHOT, 'variables': {}}
    for key, group, variable, level, kind, unit in SPECS:
        data = datasets[group][variable]
        assert data.attrs.get('units') == unit, (key, data.attrs)
        if level is not None:
            assert level in datasets[group].pressure_level.values
        metadata['variables'][key] = {'source_variable': variable, 'group': group+'/temporal',
            'pressure_level_hPa': level, 'units': unit, 'dtype': str(data.dtype), 'dims': list(data.dims),
            'source_chunks': data.encoding.get('chunks'), 'attrs': dict(data.attrs),
            'available_utc_bounds': [str(data.valid_time.values[0]), str(data.valid_time.values[-1])]}
    dump(OUT/'source_metadata.json', metadata)
    return datasets


def download_variable(spec, year, hours, grids, datasets, signature):
    key, group, variable, level, kind, unit = spec
    directory = OUT/'cache/year_variable'/str(year)
    directory.mkdir(parents=True, exist_ok=True)
    file = directory/(key+'.npz')
    manifest = file.with_suffix('.json')
    if file.exists() and manifest.exists():
        info = json.loads(manifest.read_text(encoding='utf-8'))
        assert info['protocol_sha256'] == signature and info['file_sha256'] == sha(file), ('cache mismatch', file)
        with np.load(file, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['time_utc'], hours.to_numpy(dtype='datetime64[ns]'))
            assert saved['values'].shape == (len(hours), 19 if kind == 'local' else 9)
        return info
    assert not file.exists() and not manifest.exists(), ('Incomplete checkpoint requires inspection', file)
    points = grids if kind == 'local' else NODES
    select = dict(latitude=xr.DataArray(points[:, 0], dims='point'),
                  longitude=xr.DataArray(points[:, 1], dims='point'),
                  valid_time=slice(hours[0], hours[-1]))
    if level is not None:
        select['pressure_level'] = level
    begun = time.perf_counter()
    for attempt in range(5):
        try:
            data = datasets[group][variable].sel(**select).load()
            assert data.dims == ('valid_time', 'point'), data.dims
            np.testing.assert_array_equal(data.valid_time.to_numpy().astype('datetime64[ns]'), hours.to_numpy(dtype='datetime64[ns]'))
            np.testing.assert_array_equal(data.latitude.values, points[:, 0])
            np.testing.assert_array_equal(data.longitude.values, points[:, 1])
            values = data.to_numpy()
            assert values.dtype == np.float32 and values.shape == (len(hours), len(points))
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**(attempt+1))
    temp = file.with_suffix('.part.npz')
    np.savez_compressed(temp, time_utc=hours.to_numpy(dtype='datetime64[ns]'), values=values,
                        latitude=points[:, 0], longitude=points[:, 1])
    temp.replace(file)
    info = {'protocol_sha256': signature, 'snapshot_id': SNAPSHOT, 'year_utc': year, 'variable_key': key,
            'group': group+'/temporal', 'source_variable': variable, 'pressure_level_hPa': level, 'native_units': unit,
            'time_utc_inclusive': [str(hours[0]), str(hours[-1])], 'n_hours': len(hours),
            'points_lat_lon': points.tolist(), 'created_utc': now(), 'file_sha256': sha(file),
            'file_bytes': file.stat().st_size, 'elapsed_seconds': time.perf_counter()-begun, **stats(values)}
    dump(manifest, info)
    log(f'DOWNLOADED {year} {key}, {values.shape}, {info["elapsed_seconds"]:.1f}s')
    return info


def make_month_cache(year, hours, grids, signature):
    values = {}
    inputs = {}
    for spec in SPECS:
        key = spec[0]
        path = OUT/'cache/year_variable'/str(year)/(key+'.npz')
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['time_utc'], hours.to_numpy(dtype='datetime64[ns]'))
            values[key] = data['values']
        inputs[key] = sha(path)
    for month in sorted(set(hours.month)):
        keep = hours.month == month
        selected = hours[keep]
        base = OUT/'cache/monthly'/f'{year:04d}_{month:02d}'
        file, manifest = base.with_suffix('.npz'), base.with_suffix('.json')
        arrays = {key: value[keep] for key, value in values.items()}
        if file.exists() and manifest.exists():
            info = json.loads(manifest.read_text(encoding='utf-8'))
            assert info['protocol_sha256'] == signature and info['file_sha256'] == sha(file)
            assert info['year_variable_input_file_sha256'] == inputs
            continue
        assert not file.exists() and not manifest.exists(), ('Incomplete monthly checkpoint', file)
        file.parent.mkdir(parents=True, exist_ok=True)
        temp = file.with_suffix('.part.npz')
        np.savez_compressed(temp, time_utc=selected.to_numpy(dtype='datetime64[ns]'), local_lat_lon=grids,
                            source_lat_lon=NODES, **arrays)
        temp.replace(file)
        local_mask = finite(arrays['local_sp']) & (arrays['local_sp'] > 85000)
        source_mask = finite(arrays['source_sp']) & (arrays['source_sp'] > 70000)
        info = {'protocol_sha256': signature, 'snapshot_id': SNAPSHOT, 'utc_year': year, 'utc_month': int(month),
                'time_utc_inclusive': [str(selected[0]), str(selected[-1])], 'n_hours': len(selected),
                'local_grids_lat_lon': grids.tolist(), 'fixed_upstream_nodes_lat_lon': NODES.tolist(),
                'native_units': {s[0]: s[-1] for s in SPECS}, 'raw_arrays': {k: stats(v) for k, v in arrays.items()},
                'mask_counts': {'local850_aboveground_point_hours': int(local_mask.sum()), 'local850_total_point_hours': int(local_mask.size),
                                'source700_aboveground_point_hours': int(source_mask.sum()), 'source700_total_point_hours': int(source_mask.size),
                                'raw_tp_negative_point_hours': int((finite(arrays['source_tp']) & (arrays['source_tp'] < 0)).sum())},
                'year_variable_input_file_sha256': inputs, 'file_sha256': sha(file), 'file_bytes': file.stat().st_size,
                'created_utc': now()}
        dump(manifest, info)
    log(f'MONTH_CACHE_COMPLETE {year}')


def download_all(grids, signature):
    datasets = open_source()
    all_info = []
    for year in sorted(set(UTC.year)):
        hours = UTC[UTC.year == year]
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(download_variable, spec, year, hours, grids, datasets, signature) for spec in SPECS]
            for future in as_completed(futures):
                all_info.append(future.result())
        make_month_cache(year, hours, grids, signature)
        dump(OUT/'run_status.json', {'status': 'downloading', 'completed_through_utc_year': int(year),
             'n_year_variable_files': len(all_info), 'updated_utc': now(), 'protocol_sha256': signature})
    dump(OUT/'cache/download_inventory.json', {'protocol_sha256': signature, 'records': all_info,
         'n_year_variable_files': len(all_info), 'selected_raw_array_bytes': len(UTC)*(19*4+9*9)*4})


def load_all_months(grids, signature):
    parts = {spec[0]: [] for spec in SPECS}
    hour_parts = []
    reports = []
    for file in sorted((OUT/'cache/monthly').glob('*.npz')):
        info = json.loads(file.with_suffix('.json').read_text(encoding='utf-8'))
        assert info['protocol_sha256'] == signature and sha(file) == info['file_sha256']
        with np.load(file, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['local_lat_lon'], grids)
            np.testing.assert_array_equal(data['source_lat_lon'], NODES)
            hour_parts.append(data['time_utc'])
            for key in parts:
                values = data[key]
                assert array_sha(values) == info['raw_arrays'][key]['raw_array_sha256']
                parts[key].append(values)
        reports.append(info)
    np.testing.assert_array_equal(np.concatenate(hour_parts), UTC.to_numpy(dtype='datetime64[ns]'))
    assert len(reports) == 121
    raw = {key: np.concatenate(value, axis=0) for key, value in parts.items()}
    return raw, reports


def rolling_node_mean(values, valid, width, min_count, target_indices, accumulation=False):
    # Window endpoints are strictly before the current day start.
    hourly_sum = np.where(valid, values, 0.).sum(axis=1, dtype='float64')
    hourly_count = valid.sum(axis=1, dtype='int64')
    summed = np.r_[0., np.cumsum(hourly_sum, dtype='float64')]
    counted = np.r_[0, np.cumsum(hourly_count, dtype='int64')]
    sums = summed[target_indices]-summed[target_indices-width]
    counts = counted[target_indices]-counted[target_indices-width]
    result = np.divide(sums, 9 if accumulation else counts,
                       out=np.full(len(counts), np.nan, dtype='float64'), where=counts >= min_count)
    return result, counts


def aggregate(keys, grids, raw, month_reports, signature):
    day_labels = (UTC+pd.Timedelta(hours=7)).normalize()
    calendar = day_labels.unique()
    assert len(calendar) == 3660 and (pd.Series(day_labels).value_counts() == 24).all()
    np.testing.assert_array_equal(calendar[7:].to_numpy(), DATES.to_numpy())
    local_sp = raw['local_sp'].astype('float64')
    local_above = finite(local_sp) & (local_sp > 85000)
    local = pd.DataFrame({'Date': np.repeat(DATES.to_numpy(), len(grids)),
                          'grid_lat': np.tile(grids[:, 0], len(DATES)),
                          'grid_lon': np.tile(grids[:, 1], len(DATES))})
    local_quality = local.copy()
    for raw_name, feature in zip(['local_u850', 'local_v850', 'local_omega850'], FEATURES[:3]):
        value = raw[raw_name].astype('float64')
        valid = local_above & finite(value)
        counts = valid.reshape(3660, 24, 19).sum(axis=1)[7:]
        sums = np.where(valid, value, 0.).reshape(3660, 24, 19).sum(axis=1, dtype='float64')[7:]
        result = np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts >= 18)
        local[feature] = result.ravel()
        local_quality[feature+'_valid_hours'] = counts.ravel()
    local_quality['sp_above850_hours'] = local_above.reshape(3660, 24, 19).sum(axis=1)[7:].ravel()
    upstream = pd.DataFrame({'Date': DATES})
    upstream_quality = upstream.copy()
    starts = np.arange(7, 3660, dtype='int64')*24
    u10, v10 = raw['source_u10'].astype('float64'), raw['source_v10'].astype('float64')
    values = np.hypot(u10, v10)**3
    valid = finite(u10) & finite(v10) & finite(values)
    upstream[FEATURES[3]], upstream_quality[FEATURES[3]+'_valid_point_hours'] = rolling_node_mean(values, valid, 48, 432, starts)
    t2m, d2m = raw['source_t2m'].astype('float64'), raw['source_d2m'].astype('float64')
    upstream[FEATURES[4]], upstream_quality[FEATURES[4]+'_valid_point_hours'] = rolling_node_mean(t2m-d2m, finite(t2m) & finite(d2m), 48, 432, starts)
    tp = raw['source_tp'].astype('float64')
    upstream[FEATURES[5]], upstream_quality[FEATURES[5]+'_valid_point_hours'] = rolling_node_mean(np.maximum(tp*1000., 0.), finite(tp), 168, 1512, starts, accumulation=True)
    radians = np.pi/180.
    dx = np.cos((NODES[:, 0]+40.)/2*radians)*(116.5-NODES[:, 1])*radians
    dy = (40.-NODES[:, 0])*radians
    length = np.hypot(dx, dy)
    east, north = dx/length, dy/length
    source_sp = raw['source_sp'].astype('float64')
    source_above = finite(source_sp) & (source_sp > 70000)
    u700, v700 = raw['source_u700'].astype('float64'), raw['source_v700'].astype('float64')
    projection = u700*east[None, :]+v700*north[None, :]
    upstream[FEATURES[6]], upstream_quality[FEATURES[6]+'_valid_point_hours'] = rolling_node_mean(projection, source_above & finite(u700) & finite(v700), 48, 324, starts)
    omega = raw['source_omega700'].astype('float64')
    upstream[FEATURES[7]], upstream_quality[FEATURES[7]+'_valid_point_hours'] = rolling_node_mean(np.maximum(-omega, 0.), source_above & finite(omega), 48, 324, starts)
    for feature in FEATURES[3:]:
        denominator = 1512 if feature == FEATURES[5] else 432
        upstream_quality[feature+'_coverage_fraction'] = upstream_quality[feature+'_valid_point_hours']/denominator
    merged = keys.merge(local, on=['Date', 'grid_lat', 'grid_lon'], how='left', validate='many_to_one', sort=False)
    merged = merged.merge(upstream, on='Date', how='left', validate='many_to_one', sort=False)
    result = merged[['source_row', 'Date', 'Site']+FEATURES].copy()
    pd.testing.assert_frame_equal(result[['source_row', 'Date', 'Site']], keys[['source_row', 'Date', 'Site']])
    assert len(result) == 127225 and not result.duplicated('source_row').any()
    for feature in FEATURES:
        assert not np.isinf(result[feature].to_numpy()).any()
    local.to_parquet(OUT/'transport_daily_local19.parquet', index=False)
    upstream.to_parquet(OUT/'transport_daily_upstream9.parquet', index=False)
    local_quality.to_parquet(OUT/'coverage_daily_local19.parquet', index=False)
    upstream_quality.to_parquet(OUT/'coverage_daily_upstream9.parquet', index=False)
    result.to_parquet(OUT/'transport_features_all_source_rows.parquet', index=False)
    records = []
    study_year = result.Date.dt.year-(result.Date.dt.month <= 2).astype(int)
    for year in sorted(study_year.unique()):
        subset = result.loc[study_year == year]
        for feature in FEATURES:
            ok = subset[feature].notna()
            records.append({'study_year_March_to_February': int(year), 'feature': feature,
                            'n_source_rows': len(subset), 'n_source_dates': int(subset.Date.nunique()),
                            'n_valid_rows': int(ok.sum()), 'n_missing_rows': int((~ok).sum()),
                            'fraction_valid_rows': float(ok.mean()),
                            'n_dates_with_any_valid_row': int(subset.loc[ok, 'Date'].nunique()),
                            'min_valid': float(subset.loc[ok, feature].min()) if ok.any() else None,
                            'max_valid': float(subset.loc[ok, feature].max()) if ok.any() else None})
    coverage = pd.DataFrame(records)
    coverage.to_csv(OUT/'year_feature_coverage.csv', index=False, encoding='utf-8-sig')
    raw_years = []
    for year in sorted(set(UTC.year)):
        keep = UTC.year == year
        entry = {'year_utc': int(year), 'n_hours': int(keep.sum()),
                 'utc_bounds_inclusive': [str(UTC[keep][0]), str(UTC[keep][-1])],
                 'variables': {name: stats(values[keep]) for name, values in raw.items()},
                 'local850_aboveground_point_hours': int(local_above[keep].sum()),
                 'local850_total_point_hours': int(local_above[keep].size),
                 'source700_aboveground_point_hours': int(source_above[keep].sum()),
                 'source700_total_point_hours': int(source_above[keep].size)}
        raw_years.append(entry)
    dump(OUT/'raw_year_coverage.json', {'protocol_sha256': signature, 'records': raw_years})
    summary = {
        'status': 'complete_all_real_hours_all_original_rows', 'completed_utc': now(),
        'protocol_sha256': signature, 'producer_sha256': sha(__file__), 'source_sha256': sha(SOURCE),
        'n_hourly_steps': len(UTC), 'n_month_cache_files': len(month_reports), 'n_original_source_rows': len(keys),
        'n_output_rows': len(result), 'n_original_dates': int(keys.Date.nunique()), 'n_calendar_dates': len(DATES),
        'n_local_grid_points': len(grids), 'n_upstream_fixed_nodes': len(NODES), 'feature_columns': FEATURES,
        'projection_nodes': [{'lat': float(lat), 'lon': float(lon), 'toward_Beijing_east_unit': float(e),
                              'toward_Beijing_north_unit': float(n)} for (lat, lon), e, n in zip(NODES, east, north)],
        'feature_statistics': {name: stats(result[name].to_numpy()) for name in FEATURES},
        'raw_counts': {'local850_below_or_at_surface_or_invalid_sp_point_hours': int((~local_above).sum()),
                       'source700_below_or_at_surface_or_invalid_sp_point_hours': int((~source_above).sum()),
                       'source_tp_negative_clipped_only_in_derived_point_hours': int((finite(tp) & (tp < 0)).sum()),
                       'source_t_td_negative_point_hours_retained': int((finite(t2m) & finite(d2m) & (t2m < d2m)).sum())},
        'producer_checks': {'all_raw_hours_exactly_match': True, 'all_raw_array_SHA_verified': True,
                            'all_original_keys_one_to_one': True, 'original_source_SHA_unchanged': sha(SOURCE) == SOURCE_SHA,
                            'no_target_values_read': True, 'model_training_performed': False,
                            'independent_QA': 'not performed by producer; monthly raw arrays and protocol provided for separate audit'},
        'files': {},
    }
    for name in ['protocol.json', 'source_metadata.json', 'transport_features_all_source_rows.parquet',
                 'transport_daily_local19.parquet', 'transport_daily_upstream9.parquet',
                 'coverage_daily_local19.parquet', 'coverage_daily_upstream9.parquet',
                 'year_feature_coverage.csv', 'raw_year_coverage.json', 'cache/download_inventory.json']:
        path = OUT/name
        summary['files'][name] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    dump(OUT/'complete.json', summary)
    dump(OUT/'run_status.json', {'status': summary['status'], 'updated_utc': now(), 'protocol_sha256': signature,
                                'n_output_rows': len(result), 'n_hourly_steps': len(UTC)})
    log('COMPLETE '+str({name: int(result[name].notna().sum()) for name in FEATURES}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--register-only', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    keys, grids = load_keys()
    signature = freeze(keys, grids)
    if args.register_only:
        return
    if not args.aggregate_only:
        download_all(grids, signature)
    raw, reports = load_all_months(grids, signature)
    aggregate(keys, grids, raw, reports, signature)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        OUT.mkdir(parents=True, exist_ok=True)
        dump(OUT/'last_error.json', {'time_utc': now(), 'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc(), 'producer_sha256': sha(__file__)})
        raise
