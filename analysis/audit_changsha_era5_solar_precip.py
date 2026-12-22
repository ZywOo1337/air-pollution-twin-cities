"""Audit raw daily solar/precipitation against a pinned native hourly ERA5 snapshot."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from time import perf_counter

from download_changsha_tenth_hourly import BUCKET, PREFIX, ROOT, SNAPSHOT, icechunk, np, pd, xr


SOURCE = ROOT / 'outputs/changsha_kmeans_for_advisor_annotated_20261106/长沙全部站点_Kmeans聚类结果.csv'
OUT = ROOT / 'outputs/changsha_manuscript_review/day_ahead/rh_diurnal/solar_alignment'
FIELD_UNITS = {'ssr': ('J m**-2', 176), 'ssrd': ('J m**-2', 169), 'tp': ('m', 228)}
GRIDS = ['latitude', 'longitude']
WINDOWS = {'clock_00_labels': 0, 'calendar_00_to_00': 1, 'clock_07_labels': 7, 'window_07_to_07': 8}
ERA5_DOC = 'https://confluence.ecmwf.int/pages/viewpage.action?pageId=155343959#ERA5:datadocumentation-Meanrates/fluxesandaccumulations'


def write_csv(frame, filename):
    frame.to_csv(OUT / filename, index=False, encoding='utf-8-sig', float_format='%.12g')


def read_source():
    columns = ['source_excel_row', 'Site', 'Date', 'Lat', 'Lon', 'get_season', 'Day_SSR', 'Day_TP']
    source = pd.read_csv(SOURCE, usecols=columns, parse_dates=['Date'], float_precision='round_trip')
    assert len(source) == 35646 and source.Site.nunique() == 10 and not source.duplicated(['Site','Date']).any()
    return source.assign(latitude=source.Lat.mul(4).round().div(4), longitude=source.Lon.mul(4).round().div(4))


def native_hours(start, end, grids):
    path = OUT / 'ERA5小时原生值.csv.gz'
    manifest = OUT / 'ERA5小时原生值来源.json'
    first_utc = start - pd.Timedelta(hours=8)
    last_utc = end + pd.Timedelta(hours=23)
    dates = pd.date_range(first_utc, last_utc, freq='h')
    if path.exists() and manifest.exists():
        info = json.loads(manifest.read_text(encoding='utf-8'))
        assert info['snapshot'] == SNAPSHOT and info['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert info['first_hour_utc'] == str(first_utc) and info['last_hour_utc'] == str(last_utc)
        return pd.read_csv(path, parse_dates=['valid_time'], float_precision='round_trip'), info

    started = perf_counter()
    storage = icechunk.s3_storage(bucket=BUCKET, prefix=PREFIX, region='us-east-1', anonymous=True)
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session(snapshot_id=SNAPSHOT)
    assert str(session.snapshot_id) == SNAPSHOT
    ds = xr.open_zarr(session.store, group='single/temporal', consolidated=False, chunks=None)
    query = dict(valid_time=slice(first_utc,last_utc),
                 latitude=xr.DataArray(grids.latitude.to_numpy(),dims='grid'),
                 longitude=xr.DataArray(grids.longitude.to_numpy(),dims='grid'))

    def retrieve(name):
        field = ds[name].sel(**query).load().transpose('valid_time','grid')
        np.testing.assert_array_equal(field.valid_time.to_numpy().astype('datetime64[ns]'),dates.to_numpy(dtype='datetime64[ns]'))
        assert field.shape == (len(dates), len(grids)) and np.isfinite(field.to_numpy()).all()
        attrs = dict(field.attrs)
        assert (attrs['units'],attrs['GRIB_paramId']) == FIELD_UNITS[name] and attrs['GRIB_stepType'] == 'accum'
        assert 'over 1 hour ending at `valid_time`' in attrs['accumulation_comment']
        print(name, field.shape, attrs['units'], round(perf_counter()-started,1), 's', flush=True)
        return name, field

    with ThreadPoolExecutor(max_workers=3) as pool:
        fields = dict(pool.map(retrieve,FIELD_UNITS))
    hourly = xr.Dataset(fields).to_dataframe().reset_index().drop(columns='grid')
    # 17 significands round-trip stored float64 and exactly represent source float32 values after widening.
    temporary = path.with_name(path.name+'.tmp')
    hourly.to_csv(temporary, index=False, compression='gzip', float_format='%.17g')
    replay = pd.read_csv(temporary, compression='gzip', parse_dates=['valid_time'], float_precision='round_trip')
    for col in FIELD_UNITS:
        np.testing.assert_array_equal(replay[col].to_numpy(),hourly[col].to_numpy(dtype=float))
    temporary.replace(path)
    info = dict(snapshot=SNAPSHOT, source=f's3://{BUCKET}/{PREFIX}', group='single/temporal',
                aws_registry='https://registry.opendata.aws/earthmover-era5/', ecmwf_accumulation=ERA5_DOC,
                download_utc=datetime.now(timezone.utc).isoformat(), first_hour_utc=str(first_utc), last_hour_utc=str(last_utc),
                rows=len(hourly), grid=grids.to_dict('records'), variable_attrs={key:dict(v.attrs) for key,v in fields.items()},
                native_dtype={key:str(v.dtype) for key,v in fields.items()}, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                elapsed_seconds=perf_counter()-started)
    manifest.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    return replay, info


def daily_totals(hours,start,end,grid_count):
    local = pd.to_datetime(hours.valid_time, utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    h = hours.assign(local=local).sort_values([*GRIDS,'local'])
    assert h.groupby(GRIDS).local.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert not h.duplicated([*GRIDS,'local']).any()
    h = h.astype({col:float for col in FIELD_UNITS})
    summaries = []
    for window, offset in WINDOWS.items():
        date = (h.local-pd.Timedelta(hours=offset)).dt.normalize()
        valid = date.between(start,end)
        grouping = h.loc[valid].assign(Date=date[valid]).groupby(['Date',*GRIDS])
        assert grouping.size().eq(24).all() and len(grouping) == len(pd.date_range(start,end))*grid_count
        totals = grouping[list(FIELD_UNITS)].sum().add_suffix('_24h_total')
        summaries.append(totals.reset_index().assign(window=window, n_hour_endpoints=24))
    return pd.concat(summaries,ignore_index=True)


def compare(source, totals):
    join_keys = ['Date',*GRIDS]
    variants = []
    detail = []
    specs = {'Day_SSR':{f'{name}_{unit}':(name,ratio) for name in ('ssr','ssrd') for unit,ratio in
                        [('sum_Jm2',1.), ('hour_mean_Jm2',1/24), ('mean_Wm2',1/86400), ('sum_MJm2',1/1e6)]},
             'Day_TP':{'tp_sum_m':('tp',1.), 'tp_sum_mm':('tp',1000), 'tp_hour_mean_m':('tp',1/24),
                       'tp_hour_mean_mm':('tp',1000/24)}}
    for window, subset in totals.groupby('window',sort=False):
        combined = source.merge(subset.drop(columns='window'),on=join_keys,validate='m:1',how='left')
        assert len(combined)==len(source) and combined.n_hour_endpoints.eq(24).all()
        detail.append(combined.assign(window=window))
        for field,options in specs.items():
            for season, part in [('全时段', combined), *combined.groupby('get_season')]:
                target = part[field].to_numpy(float)
                for label,(derived,factor) in options.items():
                    predicted = part[derived+'_24h_total'].to_numpy(float)*factor
                    error = predicted-target
                    scale = np.dot(predicted,target)/np.dot(predicted,predicted)
                    scaled = predicted*scale
                    variants.append(dict(window=window, season=season, raw_field=field, variant=label,
                                         n=len(target), included_dates=part.Date.nunique(),
                                         correlation=np.corrcoef(target,predicted)[0,1], bias=error.mean(),
                                         MAE=abs(error).mean(), RMSE=np.sqrt((error**2).mean()),
                                         candidate_mean=predicted.mean(), raw_mean=target.mean(),
                                         through_origin_scale=scale,
                                         RMSE_after_fitted_scale=np.sqrt(np.mean((scaled-target)**2)),
                                         raw_zero_rows=np.equal(target,0).sum(), candidate_zero_rows=np.equal(predicted,0).sum()))
    return pd.DataFrame(variants),pd.concat(detail,ignore_index=True)


def original_stamp_recovery(source, hourly):
    stamps = hourly.loc[hourly.valid_time.dt.hour.mod(3).eq(0)].copy()
    stamps['Date'] = stamps.valid_time.dt.normalize()
    stamps = stamps.loc[stamps.Date.between(source.Date.min(),source.Date.max())]
    stamps = stamps.astype({col:float for col in FIELD_UNITS})
    keys = ['Date',*GRIDS]
    groups = stamps.groupby(keys,sort=True)
    assert groups.size().eq(8).all()
    assert len(groups) == len(pd.date_range(source.Date.min(),source.Date.max()))*2
    daily = groups.agg(ssr_eight_Jm2_mean=('ssr','mean'), ssrd_eight_Jm2_mean=('ssrd','mean'),
                       tp_eight_mm_sum=('tp',lambda time:time.sum()*1000)).reset_index()
    aligned = source.merge(daily,on=keys,validate='m:1',how='left')
    assert len(aligned) == len(source) and aligned.tp_eight_mm_sum.notna().all()
    assert aligned.Day_SSR.eq(aligned.ssr_eight_Jm2_mean).all()
    records = []
    for field, era in [('Day_SSR','ssr_eight_Jm2_mean'), ('Day_TP','tp_eight_mm_sum')]:
        target, pred = aligned[field], aligned[era]
        diff = pred-target
        records.append(dict(field=field, native_eight_column=era, records=len(aligned), dates=aligned.Date.nunique(),
                            correlation=target.corr(pred), raw_mean=target.mean(), era5_mean=pred.mean(),
                            bias=diff.mean(), mae=diff.abs().mean(), rmse=np.sqrt(diff.pow(2).mean()),
                            maximum_absolute_difference=diff.abs().max(), exact_n=diff.eq(0).sum(),
                            raw_zero_n=target.eq(0).sum(), derived_zero_n=pred.eq(0).sum()))
    return daily, aligned, pd.DataFrame(records)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source = read_source()
    grid = source[GRIDS].drop_duplicates().sort_values(GRIDS).reset_index(drop=True)
    assert grid.to_numpy().tolist() == [[28.,113.],[28.25,113.]]
    start, end = source.Date.min(), source.Date.max()
    hourly, provenance = native_hours(start,end,grid)
    assert len(hourly) == provenance['rows']
    daily = daily_totals(hourly,start,end,len(grid))
    summary, detail = compare(source,daily)
    stamps, replay, stamp_summary = original_stamp_recovery(source,hourly)
    write_csv(daily,'ERA5逐格点日累计.csv')
    write_csv(detail,'逐站点日原表与ERA5对照.csv')
    write_csv(summary,'辐射降水时间窗与单位对照.csv')
    write_csv(stamps,'ERA5逐格点日八时刻复原.csv')
    write_csv(replay,'逐站点日原表八时刻复原.csv')
    write_csv(stamp_summary,'原表八时刻复原精度.csv')
    rain_delta = replay.tp_eight_mm_sum - replay.Day_TP
    increment = 1000 * 2.**-23
    steps = rain_delta.div(increment).round().astype(int)
    remainder = (rain_delta - steps * increment).abs().max()
    rain_precision = steps.groupby(steps).size().rename('n').rename_axis('increments').reset_index()
    rain_precision['reconstructed_minus_original_mm'] = rain_precision.increments * increment
    write_csv(rain_precision,'降水复原残差分布.csv')
    notes = dict(windows=WINDOWS, timezone='Asia/Shanghai', time_label='each value is energy or depth integrated over preceding one hour',
                 negative_native_hours={f:int(hourly[f].lt(0).sum()) for f in FIELD_UNITS},
                 source_station_rows=len(source), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                 archive_eight_hour_endpoints_utc=list(range(0,24,3)),
                 archive_eight_match={'Day_SSR':'average of 8 ssr hour accumulations, J m^-2',
                                      'Day_TP':'sum of 8 tp hour accumulations, converted to mm'},
                 precipitation_residual_quantization_mm=increment, maximum_off_quantization_mm=float(remainder),
                 note='Measured matching diagnostics only. Native values unaltered; hourly means and unit conversions are arithmetic transformations.')
    (OUT/'protocol.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2),encoding='utf-8')
    cols = ['raw_field','window','variant','correlation','MAE','RMSE','through_origin_scale','RMSE_after_fitted_scale']
    for _, data in summary[summary.season.eq('全时段')].groupby('raw_field'):
        print(data[cols].sort_values('RMSE').head(12).to_string(index=False),flush=True)
    print(stamp_summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
