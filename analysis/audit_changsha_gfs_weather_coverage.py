"""Check fixed-cycle date alignment against the historical local meteorological table."""
import argparse
from datetime import date, timedelta
import hashlib
from io import BytesIO
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT, SOURCE, np, pd, write_csv
from changsha_gfs_daily_aggregation import GFS_VARIABLES, gfs_cycle, summarize_day


ARCHIVE = ROOT/'outputs/changsha_manuscript_review/day_ahead/weather_archive'
MATCHES = {
    'gfs_t2m_mean_c': 'Day_T2m',
    'gfs_rh_mean_pct': 'Day_RH',
    'gfs_u_mean_ms': 'Day_U10',
    'gfs_v_mean_ms': 'Day_V10',
    'gfs_ws_vector_ms': 'Wind_speed',
}


def audit(forecast_csv):
    forecast = pd.read_csv(BytesIO(forecast_csv.read_bytes()), parse_dates=['Date','init_utc'])
    days = pd.DatetimeIndex(forecast.Date)
    assert len(days) and days.is_monotonic_increasing and days.is_unique
    expected = days.tz_localize('UTC')-pd.Timedelta(hours=18)
    assert np.array_equal(forecast['init_utc'].array, expected.array)
    assert forecast.forecasts_3h.eq(8).all()
    missing = pd.date_range(days.min(),days.max()).difference(days)
    print(f'{forecast_csv.parent.name}: {len(days)} dates {days.min().date()}..{days.max().date()}, '
          f'{len(missing)} internal gaps ({list(missing.strftime("%Y-%m-%d"))})')

    fields = list(MATCHES.values())
    local = pd.read_csv(SOURCE, usecols=['Site','Date',*fields], parse_dates=['Date'])
    local['Day_RH'] = local.Day_RH.where(local.Day_RH.between(0,100))
    station_day_match = local.merge(forecast, on='Date', how='inner', validate='many_to_one')
    print(f'Matches historical table at {station_day_match.Date.nunique()} dates '
          f'and {len(station_day_match)} station-day rows; '
          f'{station_day_match.Site.nunique()} sites')
    local_by_date = station_day_match.groupby('Date')[fields].median()
    metrics = []
    for gfs, reference in MATCHES.items():
        forecast_by_date = forecast.set_index('Date')[gfs]
        for lag in (-1,0,1):
            values = local_by_date[reference].copy()
            values.index = values.index+pd.Timedelta(days=lag)
            paired = pd.concat([forecast_by_date,values],axis=1,join='inner').dropna()
            if len(paired)<4:
                continue
            x,y = paired[gfs],paired[reference]
            metrics.append(dict(forecast=gfs,reference=reference,reference_index_shift_days=lag,
                                dates=len(paired),r=x.corr(y),mean_abs_difference=(x-y).abs().mean(),
                                mean_difference=(x-y).mean()))
    return pd.DataFrame(metrics)


def audit_provenance(forecast_csv):
    folder=forecast_csv.parent
    forecast=pd.read_csv(forecast_csv)
    hourly=pd.read_csv(folder/'长沙中心格点_GFS逐小时预报.csv')
    direct=folder/'direct_source_manifest.csv'
    if direct.exists():
        manifest=pd.read_csv(direct)
        checks=[(manifest,folder/'raw_npz')]
        if folder.name=='dynamical_bulk':
            before=ARCHIVE/'dynamical_full'
            prior=pd.read_csv(before/'年月日循环_原始JSON来源与哈希.csv')
            checks.append((prior,before/'raw'))
    else:
        manifest=pd.read_csv(folder/'年月日循环_原始JSON来源与哈希.csv')
        checks=[(manifest,folder/'raw')]
    dates=pd.concat([table[['Date','init_utc']] for table,_ in checks],ignore_index=True)
    assert dates.Date.is_unique and set(dates.Date)==set(forecast.Date)
    np.testing.assert_array_equal(dates.sort_values('Date')['init_utc'],forecast.init_utc)
    assert set(hourly.Date)==set(forecast.Date) and not hourly.duplicated(['Date','lead_h']).any()
    by_day={day:rows.sort_values('lead_h') for day,rows in hourly.groupby('Date',sort=True)}
    file_count=0
    for table,source_dir in checks:
        assert table.snapshot_id.notna().all()
        for filename,rows in table.groupby('raw_batch'):
            [sha256]=rows.sha256.unique()
            raw=source_dir/filename
            assert hashlib.sha256(raw.read_bytes()).hexdigest()==sha256,raw
            if raw.suffix=='.npz':
                with np.load(raw,allow_pickle=False) as values:
                    dates_in_file=[str(date.fromisoformat(str(v)[:10])+timedelta(days=1)) for v in values['init']]
                    for day in rows.Date:
                        x=by_day[day][GFS_VARIABLES]
                        i=dates_in_file.index(day)
                        y=np.column_stack([values[name][i] for name in GFS_VARIABLES])
                        np.testing.assert_allclose(x,y,rtol=5e-9,atol=1e-9)
            else:
                raw_results={r['queryId']:r['forecasts'][0] for r in json.loads(raw.read_bytes())['results']}
                for day in rows.Date:
                    x=by_day[day][GFS_VARIABLES]
                    y=pd.DataFrame(raw_results[day]['data'])[GFS_VARIABLES]
                    np.testing.assert_allclose(x,y,rtol=5e-9,atol=1e-9)
            file_count+=1
    leads=np.arange(10,35)
    recovered=[]
    for day,rows in by_day.items():
        np.testing.assert_array_equal(rows.lead_h,leads)
        day=date.fromisoformat(day)
        fields={name:rows[name].to_numpy() for name in GFS_VARIABLES}
        reconstructed,_=summarize_day(day,gfs_cycle(day),leads,fields)
        recovered.append(reconstructed)
    duplicate=pd.DataFrame(recovered)
    np.testing.assert_array_equal(duplicate.Date,forecast.Date)
    numeric=forecast.select_dtypes(include='number').columns
    np.testing.assert_allclose(duplicate[numeric],forecast[numeric],rtol=1e-8,atol=1e-8)
    print(f'Rebuilt {len(duplicate)} daily bundles and matched {len(hourly)} hourly records to original files. '
          f'All {file_count} referenced file hashes match.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='dynamical',
                        choices=('dynamical','dynamical_full','dynamical_direct_pilot','dynamical_bulk'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--verify-final-manifests',action='store_true')
    options = parser.parse_args()
    source = ARCHIVE/options.dataset/'长沙中心格点_GFS逐日预报特征.csv'
    results = audit(source)
    print(results.round(4).to_string(index=False))
    if options.verify_final_manifests:
        audit_provenance(source)
    if options.out:
        write_csv(results,options.out)


if __name__=='__main__':
    main()
