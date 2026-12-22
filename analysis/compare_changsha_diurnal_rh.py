"""Compare fixed XGBoost specifications using daily and day/night ERA5 humidity."""

from concurrent.futures import ThreadPoolExecutor
import hashlib

from model_changsha_pm25_ozone import (
    OUT as ORIGINAL, ROOT, SEASONS, SEED, SOURCE, TEST_START, design_matrix,
    error_metrics, grouped_shap, json, load_records, matrix, np, pd, write_csv, xgb,
)


OUT = ROOT / 'outputs/changsha_manuscript_review/day_ahead/rh_diurnal'
HOURLY = ROOT / 'outputs/changsha_xgb_optimization_fixed_holdout/tenth_round'
THRESHOLD = ROOT / 'outputs/changsha_four_states_threshold_20261130'
MATCHES = OUT.parent / 'threshold_independent' / '跨湿度区间_无放回配对清单.csv'
KEYS = ['source_excel_row', 'Site', 'Date']
GRID = ['latitude', 'longitude']
RH_FEATURES = {'recorded_daily': ['Day_RH'], 'era5_daily': ['RH_ERA5_24h'],
               'era5_day_night': ['RH_ERA5_day', 'RH_ERA5_night']}
THERMO_DOC = 'https://confluence.ecmwf.int/pages/viewpage.action?pageId=155343959'
THERMO_COEFFICIENTS = 'https://www.ecmwf.int/sites/default/files/2023-06/Part-IV-Physical-Processes.pdf#page=134'


def humidity_from_hourly(source):
    path = HOURLY / 'hourly_era5_native.csv'
    upstream = json.loads((HOURLY / 'hourly_era5_native_source.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == upstream['sha256']
    hours = pd.read_csv(path, usecols=['valid_time', *GRID, 't2m', 'd2m'], parse_dates=['valid_time'])
    assert len(hours) == upstream['rows'] and np.isfinite(hours[[*GRID, 't2m', 'd2m']]).all().all()
    assert set(hours[GRID].itertuples(index=False, name=None)) == {(x['Lat'], x['Lon']) for x in upstream['grid']}
    assert len(upstream['grid']) == 2 and upstream['units']['t2m'] == upstream['units']['d2m'] == 'K'
    assert hours.valid_time.min() == pd.Timestamp(upstream['first_hour_utc'])
    assert hours.valid_time.max() == pd.Timestamp(upstream['last_hour_utc'])
    local = pd.to_datetime(hours.valid_time, utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    hours = hours.assign(local=local, Date=local.dt.normalize(), hour=local.dt.hour).sort_values([*GRID, 'local'])
    assert not hours.duplicated([*GRID, 'local']).any()
    assert hours.groupby(GRID).local.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert hours[['t2m', 'd2m']].gt(200).all().all() and hours[['t2m', 'd2m']].lt(350).all().all()
    expected_dates = pd.date_range(source.Date.min(), source.Date.max())
    nonobserved_dates = expected_dates.difference(source.Date)
    hours = hours.loc[hours.Date.isin(source.Date)].copy()

    # The saturation-vapor pressure prefactor cancels in the ratio at air and dew-point temperatures.
    air = 17.502 * (hours.t2m - 273.16) / (hours.t2m - 32.19)
    dew = 17.502 * (hours.d2m - 273.16) / (hours.d2m - 32.19)
    raw_rh = 100 * np.exp(dew - air)
    hours['rh'] = raw_rh.clip(upper=100)
    index = ['Date', *GRID]
    day = hours.hour.between(8, 19)
    night = hours.hour.lt(8) | hours.hour.ge(20)
    assert day.ne(night).all()
    full_groups, day_groups, night_groups = [x.groupby(index, sort=True) for x in (hours, hours[day], hours[night])]
    assert full_groups.hour.nunique().eq(24).all()
    assert day_groups.hour.nunique().eq(12).all() and night_groups.hour.nunique().eq(12).all()
    daily = pd.concat([full_groups.rh.mean().rename('RH_ERA5_24h'), day_groups.rh.mean().rename('RH_ERA5_day'),
                       night_groups.rh.mean().rename('RH_ERA5_night')], axis=1)
    assert len(daily) == source.Date.nunique() * len(upstream['grid'])
    np.testing.assert_allclose(daily.RH_ERA5_24h, (daily.RH_ERA5_day + daily.RH_ERA5_night) / 2,
                               rtol=0, atol=5e-14)
    aligned = source[['Date','Lat','Lon']].assign(latitude=source.Lat.mul(4).round().div(4),
                                               longitude=source.Lon.mul(4).round().div(4))
    assigned = aligned.join(daily, on=index, validate='m:1')
    assert assigned.index.equals(source.index) and not assigned.isna().any().any()
    sites = source[['Site','Lat','Lon']].join(assigned[GRID]).drop_duplicates().sort_values('Site')
    assert sites.Site.is_unique and set(sites[GRID].itertuples(index=False, name=None)) == set(daily.reset_index()[GRID].itertuples(index=False, name=None))
    report = dict(source=str(path), archive_sha256=digest, snapshot=upstream['snapshot_id'],
                  archive_rows=upstream['rows'],
                  analyzed_hourly_rows=len(hours), calendar_grid_days=len(daily), calendar_days=source.Date.nunique(),
                  calendar_dates_without_any_pollutant_station=[str(date.date()) for date in nonobserved_dates],
                  grid_to_station=sites.to_dict('records'), timezone='Asia/Shanghai', first_date=str(hours.Date.min().date()),
                  last_date=str(hours.Date.max().date()), daytime_clock_hours='08:00–19:00 inclusive',
                  nighttime_hours='00:00–07:00 and 20:00–23:00 inclusive, same local date',
                  raw_hours_over_100=int(raw_rh.gt(100).sum()), raw_max_rh=float(raw_rh.max()),
                  raw_min_rh=float(raw_rh.min()), hourly_weather_reference=THERMO_DOC,
                  formula_coefficients_reference=THERMO_COEFFICIENTS)
    return assigned[GRID + daily.columns.tolist()], report


def fit(name, data, x, old_spec):
    columns = [feature for old in old_spec['features'] for feature in (RH_FEATURES[name] if old == 'Day_RH' else [old])]
    params = old_spec['parameters']
    mask = data.Date.ge(TEST_START)
    train = matrix(x, data.CPM, ~mask, columns, params['nthread'])
    test = matrix(x, data.CPM, mask, columns, params['nthread'])
    model = xgb.train(params, train, num_boost_round=old_spec['selection']['rounds'])
    model_path = OUT / (name + '.ubj')
    model.save_model(model_path)
    model_reloaded = xgb.Booster(params={'nthread': params['nthread']}, model_file=model_path)
    fitted = model.predict(test)
    np.testing.assert_array_equal(model_reloaded.predict(test), fitted)
    attribution_vars = ['Day_SSR', 'CO3', *RH_FEATURES[name]]
    groups = {field: [field] for field in attribution_vars}
    groups['other'] = [field for field in columns if field not in attribution_vars]
    attributions, additivity_error = grouped_shap(model, test, fitted, columns, groups)
    attributions['RH_total'] = attributions[RH_FEATURES[name]].sum(axis=1)
    print(name, error_metrics(data.CPM[mask].to_numpy(float), fitted), flush=True)
    return name, fitted, attributions, dict(features=columns, additivity_error=additivity_error)


def season_blocks(frame):
    month = frame.get_season.map(dict(zip(SEASONS, [3, 6, 9, 12])))
    assert month.notna().all()
    start = pd.to_datetime({'year': frame.custom_year, 'month': month, 'day': 1})
    return frame[['custom_year', 'get_season']].assign(block=(frame.Date-start).dt.days//14)


def paired_error(frame, repeats=4000):
    groups = season_blocks(frame).assign(n=1)
    for name in RH_FEATURES:
        residual = frame[name] - frame.CPM
        groups[name+'_abs'] = residual.abs()
        groups[name+'_sq'] = residual.pow(2)
    blocks = groups.groupby(groups.columns[:3].tolist(), as_index=False, sort=True).sum()
    values = blocks.columns[3:].tolist()
    rng = np.random.default_rng(SEED + 14)
    result = []
    for season in ['全部', *SEASONS]:
        selection = blocks if season == '全部' else blocks[blocks.get_season.eq(season)]
        draws = np.zeros((repeats, len(values)))
        for _, stratum in selection.groupby(['custom_year', 'get_season'], sort=True):
            v = stratum[values].to_numpy(float)
            idx = rng.integers(0, len(v), size=(repeats, len(v)))
            draws += v[idx].sum(axis=1)
        totals = pd.DataFrame(np.vstack([selection[values].sum().to_numpy(), draws]), columns=values)
        for baseline, candidate in [('recorded_daily','era5_daily'), ('era5_daily','era5_day_night'),
                                    ('recorded_daily','era5_day_night')]:
            for metric, suffix in [('MAE','_abs'), ('RMSE','_sq')]:
                before = totals[baseline+suffix].div(totals.n)
                after = totals[candidate+suffix].div(totals.n)
                if metric == 'RMSE':
                    before, after = np.sqrt(before), np.sqrt(after)
                gain = before - after
                lo, hi = gain.iloc[1:].quantile([.025,.975])
                result.append(dict(season=season, baseline=baseline, candidate=candidate, metric=metric,
                                   baseline_error=before.iloc[0], candidate_error=after.iloc[0], gain=gain.iloc[0],
                                   lo95=lo, hi95=hi, blocks=len(selection), n=int(totals.n.iloc[0])))
    return pd.DataFrame(result)


def attribution_windows(test, attributions):
    w = pd.read_csv(THRESHOLD / 'followup/season_site/湿度过零点_固定窗口定义.csv').iloc[0]
    windows = {'fixed_lower': (w.left_rh_low, w.left_rh_high), 'fixed_higher': (w.right_rh_low, 100.)}
    rows = []
    for category in ['all', 1, 2, 3, 4]:
        population = test if category == 'all' else test[test.state.eq(category)]
        for window, (lo, hi) in windows.items():
            subset = population[population.Day_RH.between(lo, hi)]
            for model, shap in attributions.items():
                selected = shap.loc[subset.index]
                for name in [*RH_FEATURES[model], 'RH_total', 'Day_SSR', 'CO3']:
                    rows.append(dict(scenario=category, window=window, rh_low=lo, rh_high=hi,
                                     model=model, feature=name, n=len(selected), dates=subset.Date.nunique(),
                                     signed_mean=selected[name].mean(),
                                     equal_date_signed_mean=selected[name].groupby(subset.Date).mean().mean(),
                                     mean_abs=selected[name].abs().mean(),
                                     share_negative=selected[name].lt(0).mean()))
    return pd.DataFrame(rows)


def matched_attribution_windows(test, attributions):
    pairs = pd.read_csv(MATCHES, dtype={'scenario': str}, parse_dates=['high_date', 'mid_date'])
    selected = pairs.loc[pairs.period.eq('holdout_2023_2024') & pairs.comparison.eq('signed_windows')
                         & pairs.scenario.eq('2') & pairs.method.eq('matched_core_and_rain')]
    assert len(selected) == 72
    index = test.set_index('source_excel_row')
    assert index.index.is_unique
    row_labels = pd.Series(test.index,index=index.index)
    comparison = {}
    for side in ['mid', 'high']:
        key = selected[side+'_source_excel_row']
        original = index.loc[key]
        assert key.is_unique and original.state.eq(2).all()
        np.testing.assert_array_equal(original.Date.to_numpy(),selected[side+'_date'].to_numpy())
        np.testing.assert_array_equal(original.Site.to_numpy(),selected.Site.to_numpy())
        comparison[side] = row_labels.loc[key].to_numpy()
    rows = []
    for model, shap in attributions.items():
        fields = [*RH_FEATURES[model], 'RH_total', 'Day_SSR', 'CO3']
        low = shap.loc[comparison['mid'],fields].reset_index(drop=True)
        high = shap.loc[comparison['high'],fields].reset_index(drop=True)
        for name in fields:
            rows.append(dict(model=model, feature=name, pairs=len(selected), dates_low=selected.mid_date.nunique(),
                             dates_high=selected.high_date.nunique(), lower_mean=low[name].mean(),
                             higher_mean=high[name].mean(), mean_difference=(high[name]-low[name]).mean()))
    return pd.DataFrame(rows)


def humidity_descriptive(data):
    cols = ['Day_RH', 'RH_ERA5_24h', 'RH_ERA5_day', 'RH_ERA5_night']
    rows = []
    for period, frame in [('train', data[data.Date.lt(TEST_START)]), ('holdout', data[data.Date.ge(TEST_START)])]:
        for season in ['全部', *SEASONS]:
            part = frame if season == '全部' else frame[frame.get_season.eq(season)]
            error = part.RH_ERA5_24h - part.Day_RH
            rows.append(dict(period=period, season=season, n=len(part), dates=part.Date.nunique(),
                             **part[cols].mean().to_dict(), original_rh_outside_0_to_100=(~part.Day_RH.between(0,100)).sum(),
                             night_minus_day_mean=(part.RH_ERA5_night-part.RH_ERA5_day).mean(),
                             source_rh_vs_era5_24h_r=part.Day_RH.corr(part.RH_ERA5_24h),
                             day_rh_vs_night_rh_r=part.RH_ERA5_day.corr(part.RH_ERA5_night),
                             era5_daily_minus_source_rh_bias=error.mean(), era5_daily_minus_source_rh_mae=error.abs().mean()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    metadata = json.loads((ORIGINAL / '建模元数据.json').read_text(encoding='utf-8'))
    assert metadata['source_sha256'] == source_digest
    data = load_records(SOURCE)
    hourly_rh, provenance = humidity_from_hourly(data)
    data = data.join(hourly_rh)
    x, original_columns, _ = design_matrix(data)
    original_spec = metadata['models']['weather_o3']
    assert original_columns['weather_o3'] == original_spec['features']
    x = x.join(hourly_rh.drop(columns=GRID).astype(np.float32))
    with ThreadPoolExecutor(max_workers=len(RH_FEATURES)) as pool:
        fits = list(pool.map(lambda name: fit(name, data, x, original_spec), RH_FEATURES))

    test = data.loc[data.Date.ge(TEST_START), KEYS + ['custom_year', 'get_season', 'CPM', 'CO3', 'Day_SSR', 'Day_RH',
                    *hourly_rh.columns]].reset_index(drop=True)
    archived = pd.read_csv(ORIGINAL / '测试集逐站逐日预测.csv', parse_dates=['Date'])
    states = pd.read_csv(THRESHOLD / '四情景_逐站点日分组.csv', parse_dates=['Date'])
    pd.testing.assert_frame_equal(test[KEYS], archived[KEYS])
    assert len(test) == 7304 and test.Site.nunique() == 10 and test.Date.nunique() == 731
    test = test.merge(states[KEYS+['state']], on=KEYS, validate='1:1', how='left')
    assert test.state.value_counts().to_dict() == {2:3097, 4:2112, 3:1353, 1:742}
    contributions, result, audit = {}, [], {}
    for name, fitted, attribution, info in fits:
        test[name] = fitted
        contributions[name] = attribution
        audit[name] = info
        for season in ['全部', *SEASONS]:
            mask = np.ones(len(test), dtype=bool) if season == '全部' else test.get_season.eq(season).to_numpy()
            result.append(dict(model=name, season=season, **error_metrics(test.CPM[mask].to_numpy(float), fitted[mask])))
    original_difference = np.abs(test.recorded_daily - archived.pred_weather_o3).max()
    np.testing.assert_allclose(test.recorded_daily, archived.pred_weather_o3, rtol=0, atol=2e-4)
    write_csv(test, OUT / '留出期同样本预测.csv')
    attribution_table = pd.concat([test[KEYS+['state']], *(v.add_prefix(name+'_') for name,v in contributions.items())],axis=1)
    write_csv(attribution_table, OUT / '留出期逐站点日归因.csv')
    write_csv(pd.DataFrame(result), OUT / '昼夜湿度同样本指标.csv')
    write_csv(paired_error(test), OUT / '昼夜湿度预测误差_配对14天块区间.csv')
    write_csv(attribution_windows(test, contributions), OUT / '固定湿度窗口_昼夜有符号SHAP.csv')
    write_csv(matched_attribution_windows(test, contributions), OUT / '固定湿度窗口_72站点日配对归因.csv')
    write_csv(humidity_descriptive(data), OUT / '原表与ERA5小时重算湿度对照.csv')
    protocol = dict(raw_data_sha256=source_digest, hourly=provenance, objective='same-day PM2.5 estimation',
                    features='frozen joint meteorology and concurrent O3, varying only humidity representation',
                    n_train=len(data)-len(test), n_holdout=len(test), original_prediction_max_abs_diff=float(original_difference),
                    first_holdout=str(TEST_START.date()), last_holdout=str(test.Date.max().date()),
                    parameters=original_spec['parameters'], rounds=original_spec['selection']['rounds'],
                    xgboost_version=xgb.__version__, specs=audit, block_days=14, bootstrap_repeats=4000)
    (OUT / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
