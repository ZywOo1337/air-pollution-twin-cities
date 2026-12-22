"""Small real ERA5 access probe only; no complete extraction or model fitting."""
from pathlib import Path
import sys,json,hashlib,time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
for folder in [ROOT/'.beijing_data_libs',ROOT/'tmp/beijing_upper_wind_libs']:
    sys.path.insert(0,str(folder))
import icechunk
import numpy as np
import pandas as pd
import xarray as xr

OUT=ROOT/'outputs/beijing_transport_probe_20261118'
SNAPSHOT='VKGPX45BPEQJMVZZXZEG'
TIME=pd.date_range('2016-02-10T00:00:00','2016-02-10T23:00:00',freq='h')
POINTS=[('Beijing_probe',40.0,116.5),('source_probe',44.0,106.0)]

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    store=icechunk.s3_storage(bucket='earthmover-icechunk-era5',prefix='icechunkV2',region='us-east-1',anonymous=True)
    repo=icechunk.Repository.open(store);session=repo.readonly_session(snapshot_id=SNAPSHOT)
    pressure=xr.open_zarr(session.store,group='pressure/temporal',consolidated=False,chunks=None)
    single=xr.open_zarr(session.store,group='single/temporal',consolidated=False,chunks=None)
    report={'status':'metadata_loaded_small_probe_running','retrieved_utc':datetime.now(timezone.utc).isoformat(),
      'snapshot_id':str(session.snapshot_id),'source':'s3://earthmover-icechunk-era5/icechunkV2',
      'dataset_url':'https://registry.opendata.aws/earthmover-era5/','no_model_fitting':True,
      'no_full_period_extraction':True,'selected_time_utc':[str(TIME[0]),str(TIME[-1])],
      'selected_points':POINTS,'pressure_variables_available':sorted(pressure.data_vars),
      'single_variables_available':sorted(single.data_vars),
      'pressure_levels_hPa':pressure.pressure_level.values.tolist(),
      'time_bounds_pressure':[str(pressure.valid_time.values[0]),str(pressure.valid_time.values[-1])],
      'time_bounds_single':[str(single.valid_time.values[0]),str(single.valid_time.values[-1])],
      'requested_source_region_nodes':[(lat,lon) for lat in [40.,44.,48.] for lon in [100.,106.,110.]],
      'field_access_checks':[]}
    dump(OUT/'probe.json',report)
    arrays={};units={}
    for code,lat,lon in POINTS:
        for name in ['sp','t2m','d2m','u10','v10','tp']:
            assert name in single,('missing_single',name)
            data=single[name].sel(latitude=lat,longitude=lon,valid_time=slice(TIME[0],TIME[-1])).load()
            values=data.to_numpy()
            assert values.shape==(24,) and np.isfinite(values).all()
            np.testing.assert_array_equal(data.valid_time.to_numpy().astype('datetime64[ns]'),TIME.to_numpy(dtype='datetime64[ns]'))
            key=f'{code}_{name}';arrays[key]=values;units[key]=data.attrs.get('units')
            report['field_access_checks'].append({'point':code,'group':'single/temporal','variable':name,
              'units':units[key],'dtype':str(values.dtype),'shape':list(values.shape),
              'min':float(values.min()),'max':float(values.max()),'source_attrs':dict(data.attrs),
              'source_chunks':single[name].encoding.get('chunks')})
            dump(OUT/'probe.json',report);print('SINGLE_PROBE',key,values.shape,units[key],flush=True)
        level=850 if code=='Beijing_probe' else 700
        for name in ['u','v','w']:
            assert name in pressure,('missing_pressure',name)
            data=pressure[name].sel(pressure_level=level,latitude=lat,longitude=lon,
              valid_time=slice(TIME[0],TIME[-1])).load()
            values=data.to_numpy()
            assert values.shape==(24,) and np.isfinite(values).all()
            key=f'{code}_{name}{level}';arrays[key]=values;units[key]=data.attrs.get('units')
            np.testing.assert_array_equal(data.valid_time.to_numpy().astype('datetime64[ns]'),TIME.to_numpy(dtype='datetime64[ns]'))
            report['field_access_checks'].append({'point':code,'group':'pressure/temporal','level_hPa':level,
              'variable':name,'units':units[key],'dtype':str(values.dtype),'shape':list(values.shape),
              'min':float(values.min()),'max':float(values.max()),'source_attrs':dict(data.attrs),
              'source_chunks':pressure[name].encoding.get('chunks')})
            dump(OUT/'probe.json',report);print('PRESSURE_PROBE',key,values.shape,units[key],flush=True)
        valid=arrays[f'{code}_sp']>level*100
        report[code+'_above_ground_hours']=int(valid.sum())
        report[code+'_pressure_level_hPa']=level
    output=OUT/'small_real_24h_arrays.npz'
    np.savez_compressed(output,time_utc=TIME.to_numpy(dtype='datetime64[ns]'),**arrays)
    report.update(status='passed_real_fields_and_time_slice',sample_npz_sha256=sha(output),
      sample_npz_bytes=output.stat().st_size,elapsed_seconds=time.perf_counter()-start,
      producer_sha256=sha(__file__),n_field_point_checks=len(report['field_access_checks']),
      omega_convention='native w is pressure vertical velocity Pa/s: positive means subsidence; it is not m/s',
      precipitation_convention='native tp is metres of hourly accumulation; convert to mm before rolling sum',
      proposed_pressure_mask='sp > pressure_level_hPa*100. Below-ground pressure-level samples are masked, not treated as valid wind/omega.',
      source_aggregation_label='fixed nine upstream sample nodes, not a full-area mean or measured dust concentration')
    dump(OUT/'probe.json',report)
    print('SMALL_REAL_ERA5_PROBE_PASSED',len(report['field_access_checks']),round(report['elapsed_seconds'],2),flush=True)

if __name__=='__main__':main()
