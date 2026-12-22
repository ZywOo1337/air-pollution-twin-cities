"""Cross-check new hourly ERA5 against the existing daily weather columns by site and date."""
import hashlib

from compare_changsha_intraday_residual import RAW, REPORT, json, np, pd


def main():
    path = RAW / 'hourly_era5_native.csv'
    metadata = json.loads((RAW / 'hourly_era5_native_source.json').read_text('utf-8'))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['sha256']
    rawdir = RAW.parents[1] / 'changsha_kmeans_for_advisor_annotated_20261106'
    station_file, = rawdir.glob('长沙全部站点*csv')
    mapping = {'blh': 'Day_BLH', 'u10': 'Day_U10', 'v10': 'Day_V10'}
    station = pd.read_csv(station_file, parse_dates=['Date'], usecols=['Date', 'Lat', 'Lon', *mapping.values()])
    station['lat'] = station.Lat.mul(4).round().div(4)
    station['lon'] = station.Lon.mul(4).round().div(4)
    archive = pd.read_csv(path, usecols=['valid_time', 'latitude', 'longitude', *mapping], parse_dates=['valid_time'])
    assert len(archive) == metadata['rows'] and archive[list(mapping)].notna().all().all()
    china_time = pd.to_datetime(archive.valid_time, utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    table = []
    for label, offset in [('北京时间00—23时', 0), ('北京当日08—次日07时', -8), ('北京前日08—当日07时', 16)]:
        hours = archive.assign(Date=(china_time + pd.Timedelta(hours=offset)).dt.normalize())
        groups = hours.groupby(['Date', 'latitude', 'longitude'])
        means = groups[list(mapping)].mean().loc[groups.size().eq(24)]
        paired = station.join(means, on=['Date', 'lat', 'lon'], validate='m:1')
        for new, original in mapping.items():
            both = paired[[new, original]].dropna()
            error = both[new] - both[original]
            table.append(dict(window=label, variable=original, station_days=len(both),
                              pearson=both[new].corr(both[original]), mean_error=error.mean(),
                              rmse=np.sqrt(np.square(error).mean())))
    summary = pd.DataFrame(table)
    summary.to_csv(REPORT / '第十轮_ERA5小时数据_日界线对照.csv', index=False, encoding='utf-8-sig')
    print(summary.round(5).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
