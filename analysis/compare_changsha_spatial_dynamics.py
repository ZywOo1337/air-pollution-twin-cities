"""Expanding-year tests for distance and wind-enhanced neighboring pollution inputs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import math

from compare_changsha_catboost_dynamics import (
    FOURTH_ROUNDS, GASES, KEYS, OUTPUT as FIFTH, RECIPES, TEST_START, YEARS,
    CatBoostRegressor, bootstrap_scores, cat_predict, evaluate_arrays, fit_catboost,
    fit_trial, input_design, json, np, pd, prepare, replay_ridge, states_at_cutoff,
)

OUTPUT = FIFTH.parent/'sixth_round_spatial'
BASELINE = 'fifth_regional_catboost'
FIFTH_ROUNDS = 1850
FIFTH_SHARE = .70
CHECKPOINTS = (520, 850, 1150)
MIXES = (.35, .70, 1.)
STRATEGIES = ('distance', 'distance_and_wind')
RADIUS_KM = 6371.009
DISTANCE_RANGE_KM = 5.


def geometry(data):
    coordinates = data[['Site', 'Lon', 'Lat']].drop_duplicates().sort_values('Site')
    assert len(coordinates) == data.Site.nunique() == 10
    assert np.isfinite(coordinates[['Lon', 'Lat']].to_numpy(dtype=float)).all()
    lon = np.deg2rad(coordinates.Lon.to_numpy(dtype=float))
    lat = np.deg2rad(coordinates.Lat.to_numpy(dtype=float))
    dlon = lon[None, :]-lon[:, None]
    dlat = lat[None, :]-lat[:, None]
    haversine = np.sin(dlat/2.)**2 + np.cos(lat[:, None])*np.cos(lat[None, :])*np.sin(dlon/2.)**2
    distance = 2.*RADIUS_KM*np.arcsin(np.sqrt(np.clip(haversine, 0., 1.)))
    north = np.cos(lat[:, None])*np.sin(lat[None, :])-np.sin(lat[:, None])*np.cos(lat[None, :])*np.cos(dlon)
    east = np.sin(dlon)*np.cos(lat[None, :])
    bearing = np.arctan2(east, north)
    distance_weights = np.reciprocal(1.+distance/DISTANCE_RANGE_KM)**2
    np.fill_diagonal(distance_weights, 0.)
    return coordinates.set_index('Site'), distance, bearing, distance_weights


def available_average(values, weights):
    available = np.isfinite(values)
    numerator = np.sum(np.where(available, values, 0.)*weights, axis=1)
    denominator = np.sum(available*weights, axis=1)
    return np.divide(numerator, denominator, out=np.full(len(values), np.nan), where=denominator > 0.)


def spatial_features(data):
    coordinates, _, bearing, distance_matrix = geometry(data)
    receivers = coordinates.index.get_indexer(data.Site)
    assert np.all(receivers >= 0)
    date = data.Date
    speed = data.Wind_speed.to_numpy(dtype=float)
    radians = np.deg2rad(data.Wind_from_deg.to_numpy(dtype=float))
    wind_from_vector = np.arctan2(-data.Day_U10.to_numpy(dtype=float), -data.Day_V10.to_numpy(dtype=float))
    discrepancy = np.angle(np.exp(1j*(radians-wind_from_vector)))
    assert np.max(np.abs(discrepancy[speed > 0.])) < 1e-6

    base = distance_matrix[receivers]
    alignment = np.maximum(np.cos(bearing[receivers]-radians[:, None]), 0.)
    directional = speed[:, None]/(speed[:, None]+1.)
    upwind = base*((1.-directional)+directional*(.2+.8*alignment**2))
    rows = np.arange(len(data))
    assert np.all(base[rows, receivers] == 0.) and np.all(upwind[rows, receivers] == 0.)

    distances = {}
    winds = {}
    for name, lags in (('CPM', (1, 2)), *((gas, (0, 1)) for gas in GASES)):
        grid = data.pivot(index='Date', columns='Site', values=name).reindex(columns=coordinates.index)
        for lag in lags:
            if name == 'CPM':
                assert lag >= 1
            values = grid.reindex(date-pd.Timedelta(days=lag)).to_numpy(dtype=float)
            tag = 'pm25' if name == 'CPM' else name
            distances[f'spatial_{tag}_t{lag}_distance'] = available_average(values, base)
            winds[f'spatial_{tag}_t{lag}_upwind'] = available_average(values, upwind)
    for gas in GASES:
        distances[f'spatial_{gas}_change_distance'] = (
            distances[f'spatial_{gas}_t0_distance']-distances[f'spatial_{gas}_t1_distance']
        )
        winds[f'spatial_{gas}_change_upwind'] = winds[f'spatial_{gas}_t0_upwind']-winds[f'spatial_{gas}_t1_upwind']
    distances['spatial_pm25_change_distance'] = distances['spatial_pm25_t1_distance']-distances['spatial_pm25_t2_distance']
    winds['spatial_pm25_change_upwind'] = winds['spatial_pm25_t1_upwind']-winds['spatial_pm25_t2_upwind']
    return (
        pd.DataFrame(distances, index=data.index).astype(np.float32),
        pd.DataFrame(winds, index=data.index).astype(np.float32),
    )


def independent_check(data, distance_features, wind_features):
    date = pd.Timestamp('2022-12-15')
    altered = data.copy()
    altered.loc[altered.Date.eq(date), 'CPM'] += 1000
    altered.loc[altered.Date.eq(date+pd.Timedelta(days=1)), [*GASES, 'CPM']] += 1000
    altered_distance, altered_wind = spatial_features(altered)
    through = data.Date.le(date)
    pd.testing.assert_frame_equal(distance_features.loc[through], altered_distance.loc[through], check_exact=True)
    pd.testing.assert_frame_equal(wind_features.loc[through], altered_wind.loc[through], check_exact=True)
    previous = data.loc[data.Date.eq(date-pd.Timedelta(days=1))].set_index('Site')
    current = data.loc[data.Date.eq(date)]
    for row in current.itertuples():
        numerator = base_denominator = wind_numerator = wind_denominator = 0.
        for site, donor in previous.iterrows():
            if site == row.Site:
                continue
            phi, lam = math.radians(row.Lat), math.radians(row.Lon)
            donor_phi, donor_lam = math.radians(donor.Lat), math.radians(donor.Lon)
            diff = donor_lam-lam
            angular = math.sin((donor_phi-phi)/2)**2 + math.cos(phi)*math.cos(donor_phi)*math.sin(diff/2)**2
            km = 2*RADIUS_KM*math.asin(math.sqrt(angular))
            weight = (1.+km/DISTANCE_RANGE_KM)**-2
            angle = math.atan2(math.sin(diff)*math.cos(donor_phi),
                               math.cos(phi)*math.sin(donor_phi)-math.sin(phi)*math.cos(donor_phi)*math.cos(diff))
            alignment = max(math.cos(angle-math.radians(row.Wind_from_deg)), 0.)
            direction = row.Wind_speed/(row.Wind_speed+1.)
            w_wind = weight*(1.-direction+direction*(.2+.8*alignment**2))
            numerator += donor.CPM*weight
            base_denominator += weight
            wind_numerator += donor.CPM*w_wind
            wind_denominator += w_wind
        np.testing.assert_allclose(distance_features.at[row.Index, 'spatial_pm25_t1_distance'],
                                   numerator/base_denominator, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(wind_features.at[row.Index, 'spatial_pm25_t1_upwind'],
                                   wind_numerator/wind_denominator, rtol=1e-7, atol=1e-7)
    return dict(rows_through_date=int(through.sum()), independently_recalculated_stations=len(current),
                perturbation_date=str(date.date()), checked='same-day PM and future data leave earlier predictors intact')


def fifth_predictions(data, fourth, fourth_ridge, fifth, fifth_ridge, train, valid):
    older_tree, older_offset, _ = fit_catboost(data, fourth, fourth_ridge, train, 'power065', FOURTH_ROUNDS)
    older = cat_predict(older_tree, older_offset, fourth, valid, 'power065', FOURTH_ROUNDS)
    newer_tree, newer_offset, _ = fit_trial(
        data, fifth, fifth_ridge, train, RECIPES['regional_dynamics'], FIFTH_ROUNDS,
    )
    newer = cat_predict(newer_tree, newer_offset, fifth, valid, 'power065', FIFTH_ROUNDS)
    return older + FIFTH_SHARE*(newer-older)


def earlier_fold(data, fourth, fourth_ridge, fifth, fifth_ridge, candidates, year):
    date = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(date).to_numpy()
    valid = (data.Date.ge(date) & data.Date.lt(pd.Timestamp(year+1, 3, 1))).to_numpy()
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    threshold = float(data.CPM[train].quantile(.90))
    truth = data.CPM.to_numpy(dtype=float)[valid]
    states = states_at_cutoff(data, train)[valid]
    baseline = fifth_predictions(data, fourth, fourth_ridge, fifth, fifth_ridge, train, valid)
    rows = [dict(year=year, recipe=BASELINE, rounds=FIFTH_ROUNDS, blend=0.,
                 **evaluate_arrays(truth, baseline, states, threshold))]
    for strategy in STRATEGIES:
        design, ridge = candidates[strategy]
        model, offset, _ = fit_trial(
            data, design, ridge, train, RECIPES['regional_dynamics'], max(CHECKPOINTS),
        )
        for rounds in CHECKPOINTS:
            estimate = cat_predict(model, offset, design, valid, 'power065', rounds)
            for weight in MIXES:
                prediction = baseline + weight*(estimate-baseline)
                rows.append(dict(year=year, recipe=strategy, rounds=rounds, blend=weight,
                                 **evaluate_arrays(truth, prediction, states, threshold)))
    return rows


def select(rows):
    keys = ['recipe', 'rounds', 'blend']
    annual = pd.DataFrame(rows).sort_values([*keys, 'year'])
    grouped = annual.groupby(keys, as_index=False)
    assert grouped.size()['size'].eq(len(YEARS)).all()
    means = grouped.mean(numeric_only=True).drop(columns='year')
    baseline = means.loc[means.recipe.eq(BASELINE)].iloc[0]
    known = pd.read_csv(FIFTH/'extended'/'frozen_candidates.csv').set_index('model').loc['best_new_overall']
    np.testing.assert_allclose(baseline[['RMSE', 'peak_RMSE']].to_numpy(float),
                               known[['RMSE', 'peak_RMSE']].to_numpy(float), atol=1e-8, rtol=0)
    trials = means[means.recipe.ne(BASELINE)]
    overall = trials.sort_values(['RMSE', 'peak_RMSE']).iloc[0]
    admissible = trials[
        trials.RMSE.le(baseline.RMSE*1.005) & trials.peak_RMSE.lt(baseline.peak_RMSE)
        & trials.bias_2.abs().le(abs(baseline.bias_2)+.5)
        & trials.bias_4.abs().le(abs(baseline.bias_4)+.5)
    ]
    picked = {'best_new_overall': overall}
    if len(admissible):
        picked['best_new_peak_guard'] = admissible.sort_values(['peak_RMSE', 'RMSE']).iloc[0]
    return annual, means, picked


def report_fixed_period(data, candidates, picked):
    archive = pd.read_csv(FIFTH/'extended'/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    assert len(archive) == int(valid.sum()) == 7304
    pd.testing.assert_frame_equal(archive[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(states_at_cutoff(data, train)[valid], archive.state)
    output = archive[[*KEYS, 'state', 'custom_year', 'get_season']].copy()
    output[BASELINE] = archive.best_new_overall
    base = output[BASELINE].to_numpy(dtype=float)
    cached = {}
    checked = {}
    for name, row in picked.items():
        key = (row.recipe, int(row.rounds))
        if key not in cached:
            strategy, rounds = key
            design, ridge = candidates[strategy]
            model, offset, anchor = fit_trial(
                data, design, ridge, train, RECIPES['regional_dynamics'], rounds,
            )
            model_path = OUTPUT/f'{strategy}_{rounds}.cbm'
            ridge_path = OUTPUT/f'{strategy}_{rounds}_ridge.json'
            model.save_model(str(model_path))
            ridge_path.write_text(json.dumps(dict(columns=design.columns.tolist(), ridge=anchor), indent=2), encoding='utf-8')
            live = cat_predict(model, offset, design, valid, 'power065', rounds)
            restored = CatBoostRegressor()
            restored.load_model(str(model_path))
            retained = json.loads(ridge_path.read_text('utf-8'))
            sample = design.loc[valid, retained['columns']]
            linear = replay_ridge(sample, retained['ridge'])
            copied = np.power(np.maximum(linear+restored.predict(sample, thread_count=3), 1.),1./.65)-1.
            np.testing.assert_allclose(copied, live, rtol=0, atol=1e-10)
            cached[key] = (live, copied)
        estimate, replay = cached[key]
        output[name] = base + row.blend*(estimate-base)
        replay = base + row.blend*(replay-base)
        checked[name] = dict(records=len(output), max_absolute_difference=float(np.max(np.abs(replay-output[name]))))
    threshold = float(data.CPM[train].quantile(.90))
    names = [BASELINE, *picked]
    scores = bootstrap_scores(output, names, threshold)
    yearly = []
    for year, sample in output.groupby('custom_year'):
        for name in names:
            yearly.append(dict(year=year, model=name, **evaluate_arrays(
                sample.CPM.to_numpy(dtype=float), sample[name].to_numpy(dtype=float),
                sample.state.to_numpy(), threshold,
            )))
    output.to_csv(OUTPUT/'predictions.csv', index=False, encoding='utf-8-sig')
    scores.to_csv(OUTPUT/'scores.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(yearly).to_csv(OUTPUT/'yearly_scores.csv', index=False, encoding='utf-8-sig')
    (OUTPUT/'replay_verification.json').write_text(json.dumps(checked, indent=2), encoding='utf-8')
    print(scores.round(4).to_string(index=False), flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    fourth, fourth_ridge, designs = input_design(data, weather)
    fifth, fifth_ridge = designs[True]
    distance, wind = spatial_features(data)
    timing = independent_check(data, distance, wind)
    distance_ridge = [*fifth_ridge, 'spatial_pm25_t1_distance', 'spatial_CCO_t0_distance',
                      'spatial_CNO2_t0_distance']
    wind_ridge = [*distance_ridge, 'spatial_pm25_t1_upwind', 'spatial_CCO_change_upwind']
    with_distance = fifth.join(distance)
    candidates = {'distance': (with_distance, distance_ridge),
                  'distance_and_wind': (with_distance.join(wind), wind_ridge)}
    protocol = dict(
        tuning_years=YEARS, checkpoint_rounds=CHECKPOINTS, mixes=MIXES,
        final_period_start=str(TEST_START.date()), baseline=f'{FIFTH_SHARE:.2f} fifth CatBoost at {FIFTH_ROUNDS} rounds',
        geometry='The target receptor points toward every donor by initial spherical bearing. Distances are haversine km.',
        distance_weights='(1+distance/5km)^(-2) and explicitly zero for the target site.',
        wind_weights='Distance weights multiplied by (1-c)+c*(.2+.8*max(cos(angle),0)^2), c=speed/(speed+1).',
        scope='Same-day gas and wind only. Every PM donor value is dated one or two calendar days earlier.',
        candidate_columns={key: cfg[0].columns.tolist() for key,cfg in candidates.items()},
        peak_screen='Improved historical P90 RMSE, pooled RMSE within 0.5%, and both lower-state bias within 0.5.',
    )
    (OUTPUT/'spatial_timing_verification.json').write_text(json.dumps(timing, indent=2), encoding='utf-8')
    (OUTPUT/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(timing, flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks = [executor.submit(earlier_fold, data, fourth, fourth_ridge, fifth, fifth_ridge, candidates, year)
                 for year in YEARS]
        for done, future in enumerate(as_completed(tasks), 1):
            rows.extend(future.result())
            print(f'Earlier annual fold complete {done}/{len(YEARS)}', flush=True)
    annual, averages, picked = select(rows)
    annual.to_csv(OUTPUT/'historical_yearly_scores.csv', index=False, encoding='utf-8-sig')
    averages.to_csv(OUTPUT/'candidate_cv.csv', index=False, encoding='utf-8-sig')
    frozen = pd.DataFrame([dict(model=name, **row.to_dict()) for name,row in picked.items()])
    frozen.to_csv(OUTPUT/'frozen_candidates.csv', index=False, encoding='utf-8-sig')
    print(frozen.round(4).to_string(index=False), flush=True)
    report_fixed_period(data, candidates, picked)


if __name__ == '__main__':
    main()
