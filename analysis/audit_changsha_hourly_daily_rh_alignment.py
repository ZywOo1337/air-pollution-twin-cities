"""Check whether local-date conventions or humidity aggregation explain source differences."""
import hashlib

from model_changsha_pm25_ozone import ROOT, SOURCE, TEST_START, json, load_records, np, pd, write_csv


ARCHIVE = ROOT/'outputs/changsha_xgb_optimization_fixed_holdout/tenth_round'
OUT = ROOT/'outputs/changsha_manuscript_review/day_ahead/rh_diurnal/alignment'
GRID = ['latitude','longitude']
ORDINARY = {'北京时间自然日':0, 'UTC自然日':8}


def saturation(t):
    return 6.112 * np.exp(17.67*t/(t+243.5))


def hourly_points():
    path=ARCHIVE/'hourly_era5_native.csv'
    receipt=json.loads((ARCHIVE/'hourly_era5_native_source.json').read_text('utf-8'))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['sha256']
    hours=pd.read_csv(path,usecols=['valid_time',*GRID,'t2m','d2m','blh','u10','v10','msl'])
    assert len(hours)==receipt['rows']
    hours['local']=pd.to_datetime(hours.valid_time,utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    assert not hours.duplicated([*GRID,'local']).any()
    hours=hours.sort_values([*GRID,'local']).reset_index(drop=True)
    assert hours.groupby(GRID).local.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    hours['TC']=hours.t2m-273.15
    hours['TdC']=hours.d2m-273.15
    hours['hourly_RH']=100*saturation(hours.TdC)/saturation(hours.TC)
    assert hours.hourly_RH.between(0,100.5).all()
    hours['SLP']=hours.msl/100.
    return hours,receipt


PHYSICAL=['TC','TdC','hourly_RH','blh','u10','v10','SLP']
PAIRS=[('Day_RH','hourly_RH'),('Day_RH','from_daily_means'),('Day_T2m','TC'),
       ('Day_BLH','blh'),('Day_U10','u10'),('Day_V10','v10'),('Day_SLP','SLP')]


def source_data():
    hours,receipt=hourly_points()
    physical=PHYSICAL
    average=hours.groupby(GRID,sort=False)[physical].rolling(24,min_periods=24).mean().reset_index(level=GRID,drop=True)
    average['from_daily_means']=100*saturation(average.TdC)/saturation(average.TC)
    average[[*GRID,'local']]=hours[[*GRID,'local']]
    return average,receipt


def statistics(original, alternative):
    finite=np.isfinite(original)&np.isfinite(alternative)
    obs,model=original[finite],alternative[finite]
    delta=model-obs
    return dict(n=len(delta),bias=delta.mean(),MAE=np.abs(delta).mean(),
                RMSE=np.sqrt(np.square(delta).mean()),r=np.corrcoef(obs,model)[0,1],
                max_abs=np.abs(delta).max())


def eight_stamps(data):
    point,_=hourly_points()
    stamp=pd.to_datetime(point.valid_time,utc=True)
    use=stamp.dt.hour.isin(range(0,24,3))
    sliced=point[use].assign(Date=stamp[use].dt.tz_convert(None).dt.normalize())
    selected=sliced[sliced.Date.between(data.Date.min(),data.Date.max())]
    link=selected.groupby(['Date',*GRID])[PHYSICAL].mean().reset_index()
    assert selected.groupby(['Date',*GRID]).size().eq(8).all()
    assert len(link)==len(pd.date_range(data.Date.min(),data.Date.max()))*len(data[GRID].drop_duplicates())
    link['from_daily_means']=100*saturation(link.TdC)/saturation(link.TC)
    combined=data[['Date',*GRID]].merge(link,on=['Date',*GRID],how='left',validate='many_to_one')
    assert combined.Date.equals(data.Date) and combined[PHYSICAL].notna().all().all()
    summary=[]
    for component,mask in [('全期',np.ones(len(data),bool)),('留出期',data.Date.ge(TEST_START))]:
        for original,replay in PAIRS:
            summary.append(dict(scope=component,field=original,recipe=replay,
                                **statistics(data.loc[mask,original],combined.loc[mask,replay])))
    return pd.DataFrame(summary),combined


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    hour,receipt=source_data()
    data=load_records(SOURCE)
    data['latitude']=data.Lat.mul(4).round().div(4)
    data['longitude']=data.Lon.mul(4).round().div(4)
    early=data.Date.lt(TEST_START).to_numpy()
    rows=[]
    features={}
    for shift in range(-12,13):
        # A 24-hour window starting at local midnight + shift ends at hour 23 + shift.
        matching=data[['Date',*GRID]].assign(local=data.Date+pd.Timedelta(hours=23+shift))
        joined=matching.merge(hour,on=[*GRID,'local'],how='left',validate='many_to_one',sort=False)
        columns=['hourly_RH','from_daily_means','TC','blh','u10','v10','SLP']
        assert joined[columns].notna().all().all()
        features[shift]=joined
        phases=[('训练期',early),('留出期',~early),
                *((str(year),data.custom_year.eq(year).to_numpy()) for year in data.custom_year.unique())]
        for scope, mask in phases:
            for original,alternate in PAIRS:
                stats=statistics(data.loc[mask,original].to_numpy(),joined.loc[mask,alternate].to_numpy())
                rows.append(dict(phase=scope, original=original, aggregate=alternate,local_start_hour=shift,**stats))
    result=pd.DataFrame(rows)
    best=result[result.phase.eq('训练期')].sort_values('MAE').drop_duplicates(['original','aggregate'])
    compare=[]
    for original,alternate,shift in best[['original','aggregate','local_start_hour']].itertuples(index=False,name=None):
        part=result[result.original.eq(original)&result['aggregate'].eq(alternate)]
        for label, hour in [('训练期最小MAE',shift),*ORDINARY.items()]:
            compare.append(part[part.local_start_hour.eq(hour)].assign(window=label))
    comparison=pd.concat(compare,ignore_index=True)
    write_csv(result,OUT/'湿度日界线与聚合口径_全方案.csv')
    write_csv(comparison,OUT/'湿度日界线与聚合口径_训练选择及留出核验.csv')
    mismatch=data.loc[~early,['source_excel_row','Date','Site','Day_RH','Day_T2m','Day_BLH']].reset_index(drop=True)
    for label, shift in {**ORDINARY,'原表近似日界线07时':7}.items():
        for field in ['hourly_RH','from_daily_means','TC','blh','u10','v10','SLP']:
            mismatch[f'{label}_{field}']=features[shift].loc[~early,field].to_numpy()
    write_csv(mismatch,OUT/'湿度日界线_留出期逐站点日.csv')
    native,match=eight_stamps(data)
    write_csv(native,OUT/'原表8个UTC时次_逐变量数值核验.csv')
    station=data[['source_excel_row','Date','Site',*[c for c in dict(PAIRS)]]].join(match.drop(columns=['Date',*GRID]))
    write_csv(station,OUT/'原表8个UTC时次_逐站点日重算.csv')
    details=dict(source_snapshot=receipt['snapshot_id'],source_hash=receipt['sha256'],
                 dates='Window starts at local 00:00 plus integer hours from -12 to +12, in 24 hourly slots.',
                 best_origin='Selected separately per variable and aggregation by training period MAE; checked in holdout.',
                 discrete_sampling='Original inputs are also tested against the eight archived UTC timestamps 00,03,...,21. These equal Beijing D08,11,14,17,20,23 and D+1 02,05.',
                 reference='Fixed station grid, liquid-water Bolton-form saturation pressure. Difference is reconstructed minus original.',
                 interpretation='An empirical match can only suggest consistent aggregation. Raw workbook preprocessing metadata is unavailable.')
    (OUT/'protocol.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    print(comparison[comparison.phase.eq('留出期')].round(4).to_string(index=False),flush=True)
    print(native.round(7).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
