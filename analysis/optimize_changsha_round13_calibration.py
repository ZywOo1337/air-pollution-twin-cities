"""Calibrate the frozen round-12 Changsha model with strictly earlier residuals."""
from concurrent.futures import ThreadPoolExecutor

import blend_changsha_hourly_and_risk as protected
import compare_changsha_hourly_sequences as hourly
import compare_changsha_intraday_residual as weather_coverage
from compare_changsha_site_correction import joblib

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_changsha_hourly_sequences import (
    BASE, CITY, DEST, KEYS, ORIGINAL, RECIPES, TEST_START, YEARS, bootstrap_scores, case_stats,
    choices_for, dates_in_year, earlier_reference, estimate, fit, historical_risk, input_design,
    json, np, pd, prepare, route_features, scores, threadpool_limits,
)


OUT = DEST.parent / 'changsha_four_states_threshold_20261130' / 'round13'
REFERENCE = protected.MODEL
MODEL = 'bounded_calibration'
GUARD_METRICS = ('MAE', 'P90_RMSE', 'ordinary_P90_RMSE', 'rise_date_MAE', 'fall_date_MAE')
LEARNERS = ('ridge', 'boosted')
WEIGHTS = (.35, .70, 1.)


def rebuild_fold(data, design, layouts, hourly_config, city_config, rule, round8, risk, year):
    cutoff = pd.Timestamp(year, 3, 1)
    train, valid = data.Date.lt(cutoff).to_numpy(), dates_in_year(data, year)
    assert data.Date[train].max() < data.Date[valid].min()
    p70, p90 = np.quantile(data.CPM[train], [.7, .9])
    event_risk = risk[valid].to_numpy()
    city = route_features(round8[valid].to_numpy(), event_risk, p90, city_config.floor,
                          city_config.amount, city_config['mode'])
    recipe, rounds = RECIPES[hourly_config.recipe], int(hourly_config.step)
    x, cols = layouts[recipe.hourly]
    estimator, anchor, _ = fit(data, x, cols, train, recipe, rounds)
    local = city + hourly_config.share * (estimate(estimator, anchor, x, valid, recipe, rounds) - city)
    lag = design.hist_CPM_lag1[valid].to_numpy()
    dates = data.Date[valid]
    pred = protected.blend(city, local, event_risk, lag, p90, p70, dates, rule)
    fold = pd.DataFrame({'base': pred, 'city': city, 'risk': event_risk, 'p70': p70, 'p90': p90},
                        index=data.index[valid])
    print(f'Replayed round 12 calendar fold for {year}: {len(fold)} station-days', flush=True)
    return year, fold


def rebuild_reference(data, design, ridge):
    # Keep feature-source checks in this experiment's own artifact folder.
    original_hourly, original_coverage = hourly.OUT, weather_coverage.RAW
    hourly.OUT = weather_coverage.RAW = OUT
    try:
        local = hourly.daily_hypothesis(data)
        city_config = pd.read_csv(ORIGINAL / 'locked_candidate.csv').iloc[0]
        lag = design.hist_CPM_lag1.to_numpy()
        risk, _, _ = historical_risk(data, design, lag, city_config)
    finally:
        hourly.OUT, weather_coverage.RAW = original_hourly, original_coverage
    layouts = choices_for(design, local, ridge)
    hourly_config = pd.read_csv(hourly.OUT / 'frozen_candidates.csv').set_index('model').loc['hourly_sequence']
    config = json.loads((protected.OUT / 'protocol.json').read_text('utf-8'))
    rule = config['rule']
    round8 = earlier_reference(data, design)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(rebuild_fold, data, design, layouts, hourly_config, city_config, rule,
                            round8, risk, year) for year in range(2017, 2023)]
        folds = dict(job.result() for job in jobs)
    expected = pd.read_csv(hourly.REPORT/'第十二轮_分情景加权_逐年验证.csv').set_index(['year', 'rule'])
    for year in YEARS:
        fold = folds[year]
        report = scores(data, design, dates_in_year(data, year), data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy(),
                        fold.base.to_numpy(), fold.p90.iloc[0])
        for label in ('RMSE', *GUARD_METRICS):
            np.testing.assert_allclose(report[label], expected.at[(year, rule), label], rtol=0, atol=1e-10)
    valid = data.Date.ge(TEST_START).to_numpy()
    archive = pd.read_csv(protected.OUT/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    pd.testing.assert_frame_equal(archive[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    assert valid.sum() == len(archive) == 7304
    future = pd.DataFrame({'base': archive[REFERENCE].to_numpy(), 'city': archive[CITY].to_numpy(),
                           'risk': archive.jump_probability.to_numpy(), 'p70': config['p70'], 'p90': config['p90']},
                          index=data.index[valid])
    return pd.concat([*folds.values(), future]).reindex(data.index), local, archive


def causal_residuals(data, residual):
    calendar = pd.date_range(data.Date.min(), data.Date.max(), freq='D')
    registered = data.assign(error=residual)
    panel = registered.pivot(index='Date', columns='Site', values='error').reindex(calendar)
    mean = panel.mean(axis=1)
    local = panel.sub(mean, axis=0)
    lag1 = data.Date - pd.Timedelta(days=1)
    lag3 = local.shift().rolling(3, min_periods=2).mean()
    day_site = pd.MultiIndex.from_arrays([data.Date, data.Site])
    x = pd.DataFrame(index=data.index)
    x['past_city_mismatch'] = data.Date.map(mean.shift(1))
    x['past_city_mean_3_days'] = data.Date.map(mean.shift(1).rolling(3, min_periods=2).mean())
    x['past_station_deviation'] = local.stack().reindex(pd.MultiIndex.from_arrays([lag1, data.Site])).to_numpy()
    x['past_station_deviation_3_days'] = lag3.stack().reindex(day_site).to_numpy()
    return x.clip(-20., 20.)


def features(data, design, local, reference):
    residual = data.CPM - reference.base
    previous = causal_residuals(data, residual)
    probe = pd.Timestamp('2024-05-12')
    altered = residual.mask(data.Date.ge(probe), residual + 1000.)
    changed = causal_residuals(data, altered)
    pd.testing.assert_frame_equal(previous.loc[data.Date.le(probe)], changed.loc[data.Date.le(probe)], check_exact=True)
    after = data.Date.eq(probe + pd.Timedelta(days=1))
    assert previous.loc[after, 'past_city_mismatch'].ne(changed.loc[after, 'past_city_mismatch']).any()

    names = ['Day_RH', 'Day_T2m', 'Day_TP', 'Day_SSR', 'VC_proxy', 'ws10',
             'doy_sin', 'doy_cos', 'hist_CPM_lag1']
    chosen = ['hourly_seq_max_consecutive_low_ventilation_hours', 'hourly_seq_afternoon_blh',
              'hourly_seq_night_blh', 'hourly_seq_pressure_change_overnight', 'hourly_seq_north_wind_change_overnight']
    x = design[names].join(local[chosen]).join(previous)
    x['base_at_relative_level'] = reference.base / reference.p90
    x['city_event_risk'] = reference.risk
    x['base_minus_yesterday'] = reference.base - design.hist_CPM_lag1
    x['city_relative'] = reference.base - reference.base.groupby(data.Date).transform('median')
    x['usual_city_level'] = reference.base.groupby(data.Date).transform('median') / reference.p90
    x['signed_calibration_before'] = (reference.base - reference.city).clip(-20., 20.)
    x['elapsed_years'] = (data.Date - data.Date.min()).dt.days / 365.25
    site_indicators = pd.get_dummies(data.Site, prefix='site', dtype=float)
    features = x.join(site_indicators)
    assert features.index.equals(data.index) and features.columns.is_unique and 'CPM' not in features
    return features, residual


def protective_weight(reference, dates):
    fraction = reference.base.to_numpy() / reference.p90.to_numpy()
    high = np.clip((fraction - .55)/.31, 0., 1.)
    event = np.clip((reference.risk.to_numpy() - .06)/.08, 0., 1.)
    holiday = dates.isin(protected.COHORT).to_numpy(dtype=float)
    return 1. - np.maximum.reduce([high, event, holiday])


def estimator_for(name):
    if name == 'ridge':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=250.))
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=.055, max_depth=2,
        min_samples_leaf=115, l2_regularization=30., early_stopping=False, random_state=20261130)


def train_calibration(name, x, residual, weight, train):
    value = residual.to_numpy()
    usable = train & np.isfinite(value) & (weight > 0.)
    assert usable.sum() > 3000
    fitted = estimator_for(name)
    weighted = {'ridge__sample_weight' if name == 'ridge' else 'sample_weight': weight[usable]}
    fitted.fit(x.loc[usable], np.clip(value[usable], -18., 18.), **weighted)
    return fitted, int(usable.sum())


def predict(fitted, x, base, weight, valid, fraction):
    adjust = np.clip(fitted.predict(x.loc[valid]), -5., 5.) * weight[valid] * fraction
    return np.maximum(0., base[valid] + adjust)


def chronological_test(data, design, reference, x, residual, weight):
    base = reference.base.to_numpy()
    rows = []
    for year in YEARS:
        train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        valid = dates_in_year(data, year)
        p90 = reference.loc[valid,'p90'].iloc[0]
        assert data.Date[train].max() < data.Date[valid].min() < TEST_START
        rows.append(dict(year=year, learner='identity', amount=0., fitted_rows=0,
                         **scores(data, design, valid, train, base[valid], p90)))
        for name in LEARNERS:
            fitted, size = train_calibration(name, x, residual, weight, train)
            for fraction in WEIGHTS:
                out = predict(fitted, x, base, weight, valid, fraction)
                rows.append(dict(year=year, learner=name, amount=fraction, fitted_rows=size,
                                 **scores(data, design, valid, train, out, p90)))
    return pd.DataFrame(rows)


def select(rows):
    average = rows.groupby(['learner','amount'], as_index=False).mean(numeric_only=True).drop(columns='year')
    origin = average.loc[average.learner.eq('identity')].iloc[0]
    tolerances = (.015, .08, .08, .15, .30)
    logical = [average[name].le(origin[name]+cap) for name,cap in zip(GUARD_METRICS,tolerances)]
    average['passes'] = np.logical_and.reduce(logical) & average.RMSE.lt(origin.RMSE-.01)
    average['criterion'] = average.RMSE + .20 * average.MAE
    eligible = average.loc[average.passes].sort_values('criterion')
    fallback = average.loc[average.learner.ne('identity')].sort_values('criterion')
    return average, (eligible if len(eligible) else fallback).iloc[0]


def write_output(source, design, reference, x, residual, weight, archive, candidate):
    train = source.Date.lt(TEST_START).to_numpy()
    valid = ~train
    base = reference.base.to_numpy()
    estimator, count = train_calibration(candidate.learner, x, residual, weight, train)
    prediction = predict(estimator, x, base, weight, valid, candidate.amount)
    pickle = OUT/'calibration.joblib'
    joblib.dump(estimator,pickle)
    replay = predict(joblib.load(pickle), x, base, weight, valid, candidate.amount)
    np.testing.assert_array_equal(prediction,replay)
    unchanged = weight[valid] == 0.
    np.testing.assert_array_equal(prediction[unchanged], archive.loc[unchanged,REFERENCE].to_numpy())
    archive[MODEL] = prediction
    archive.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    y = archive.CPM.to_numpy()
    previous = design.hist_CPM_lag1[valid].to_numpy()
    threshold = float(reference.loc[valid,'p90'].iloc[0])
    high = y >= threshold
    regular = ~archive.Date.isin(protected.COHORT)
    models = [REFERENCE, MODEL]
    complete = bootstrap_scores(archive,models,threshold).assign(cohort='全部日期')
    other_days = bootstrap_scores(archive.loc[regular].reset_index(drop=True),models,threshold).assign(cohort='排除春节邻日')
    summary = pd.concat([complete,other_days],ignore_index=True)
    summary.to_csv(OUT/'第十三轮_同样本验证.csv',index=False,encoding='utf-8-sig')
    cases = {'高浓度骤升': high & (y-previous > 70.), '高浓度骤降': high & (y-previous < -30.),
             '极端高值': y >= 200.}
    interesting = pd.DataFrame([case_stats(archive,mask,label,model,reference=REFERENCE)
                                for label,mask in cases.items() for model in models])
    interesting.to_csv(OUT/'第十三轮_骤升骤降验证.csv',index=False,encoding='utf-8-sig')
    print(summary.loc[summary.scope.isin(['全部','训练期P90以上'])].round(6).to_string(index=False),flush=True)
    print(interesting.round(5).to_string(index=False),flush=True)
    return {'fitted_rows':count,'validated_rows':len(archive),'replay_max':float(np.abs(prediction-replay).max()),
            'fixed_high_risk_or_holiday_rows':int(unchanged.sum()), 'adjusted_rows':int(np.sum(prediction!=base[valid]))}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data, weather, *_ = prepare()
    _, _, layouts = input_design(data,weather)
    design, ridge = layouts[True]
    reference, local, archive = rebuild_reference(data, design, ridge)
    x, residual = features(data,design,local,reference)
    weight = protective_weight(reference,data.Date)
    annual = chronological_test(data,design,reference,x,residual,weight)
    rank, best = select(annual)
    _, nested = select(annual.loc[annual.year.lt(YEARS[-1])])
    last = annual.loc[annual.year.eq(YEARS[-1]) & ((annual.learner.eq(nested.learner) & annual.amount.eq(nested.amount))
                                                    | annual.learner.eq('identity'))]
    last.to_csv(OUT/'第十三轮_独立时序复核2022.csv',index=False,encoding='utf-8-sig')
    annual.to_csv(OUT/'第十三轮_逐年验证.csv',index=False,encoding='utf-8-sig')
    rank.to_csv(OUT/'第十三轮_早期候选汇总.csv',index=False,encoding='utf-8-sig')
    print(rank.round(5).to_string(index=False),flush=True)
    print('2022 forward-only replay after selection on older folds:',last.round(5).to_string(index=False),flush=True)
    audit = write_output(data, design, reference, x, residual, weight, archive, best)
    details = dict(training='2017–2022 exact out-of-time round-12 forecast residuals; model selection on 2019–2022',
                   earlier_reference='Each stored 2019–2022 metric was reproduced before calibration',
                   time_audit='May 12, 2024 and all later responses perturbed; older and same-day features identical',
                   history='Validated calendar-day lag of known prior station forecast residual',
                   features=x.columns.tolist(), candidate=str(best.learner), blend=float(best.amount),
                   passes_historical_guards=bool(best.passes), holdout='Reused 2023-03 to 2025-02 archive', **audit)
    (OUT/'protocol_and_replay.json').write_text(json.dumps(details,indent=2),encoding='utf-8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
