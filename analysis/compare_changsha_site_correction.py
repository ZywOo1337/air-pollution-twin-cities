"""Adjust station-level PM2.5 using forward-held-out city risk and local evidence."""
from itertools import product

from compare_changsha_intraday_residual import (
    BASE, DEST, EIGHTH, FESTIVALS, GASES, KEYS, PAPER, RAW as ROUND10, TEST_START, YEARS,
    bootstrap_scores, dates_in_year, earlier_reference, hourly_inputs, input_design, json, np, pd,
    prepare, scores,
)
from compare_changsha_jump_risk import check_timing, jump_design, jump_labels, route_features
from review_changsha_sixth_round import case_stats

import joblib
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


OUT = DEST / 'eleventh_site'
REPORT = PAPER / '第十一轮优化'
ORIGINAL = DEST / 'tenth_round_risk_hourly'
CITY = 'city_jump_risk_hourly'
CONFIGS = list(product(('ridge', 'trees'), ('redistribute', 'shrink', 'adjust'), (.35, .7, 1.)))


def fit_city(data, city, lag, train, template):
    threshold = np.quantile(data.CPM[train], .9)
    labels, eligible = jump_labels(data, lag, threshold)
    days = city.index.isin(data.Date[train]) & eligible.reindex(city.index).to_numpy()
    assert days.any() and np.unique(labels.reindex(city.index[days])).size == 2
    model = clone(template).fit(city.loc[days], labels.reindex(city.index[days]))
    return model, threshold


def city_prediction(model, city, dates):
    use = city.index.isin(dates)
    risks = pd.Series(model.predict_proba(city.loc[use])[:, 1], index=city.index[use])
    return dates.map(risks).to_numpy()


def historical_risk(data, design, lag, config):
    city = jump_design(data, design)
    timing = check_timing(data, design, city)
    city = city.join(hourly_inputs(ROUND10 / 'hourly_era5_native.csv', city.index), validate='1:1')
    template = joblib.load(ORIGINAL / 'classifier.joblib')
    assert list(city.columns) == list(template.feature_names_in_)
    probability = pd.Series(np.nan, index=data.index)
    for year in range(2017, 2023):
        train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        valid = dates_in_year(data, year)
        assert data.Date[train].max() < data.Date[valid].min()
        model, _ = fit_city(data, city, lag, train, template)
        probability.loc[valid] = city_prediction(model, city, data.Date[valid])
    train = data.Date.lt(TEST_START).to_numpy()
    model, threshold = fit_city(data, city, lag, train, template)
    previous = pd.read_csv(ORIGINAL / 'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    pd.testing.assert_frame_equal(previous[KEYS], data.loc[~train, KEYS].reset_index(drop=True), check_dtype=False)
    probability.loc[~train] = city_prediction(model, city, data.Date[~train])
    np.testing.assert_allclose(probability.loc[~train], previous.jump_probability, rtol=0, atol=1e-13)
    result = route_features(previous[BASE].to_numpy(), probability.loc[~train].to_numpy(), threshold,
                            config.floor, config.amount, config['mode'])
    np.testing.assert_allclose(result, previous[CITY], rtol=0, atol=1e-12)
    return probability, previous, timing


def local_design(data, model_data, reference, probability):
    pm_lag = model_data.hist_CPM_lag1
    x = pd.DataFrame(dict(base=reference, previous_pm=pm_lag, risk=probability))
    x['base_minus_previous'] = reference - pm_lag
    for name in ('base', 'previous_pm', 'base_minus_previous'):
        x[f'station_{name}_deviation'] = x[name] - x[name].groupby(data.Date).transform('median')
    gas = data.set_index(['Site', 'Date'])[list(GASES)]
    prior = pd.MultiIndex.from_arrays([data.Site, data.Date - pd.Timedelta(days=1)])
    for field in GASES:
        current = np.log1p(data[field].clip(lower=0))
        before = np.log1p(np.maximum(gas[field].reindex(prior).to_numpy(), 0.))
        difference = current - before
        x[f'{field}_local_level'] = current
        x[f'{field}_local_change'] = difference
        x[f'{field}_relative_level'] = current - current.groupby(data.Date).transform('median')
        x[f'{field}_relative_change'] = difference - difference.groupby(data.Date).transform('median')
    x['station_pressure'] = model_data.Day_SLP
    x['station_humidity'] = model_data.Day_RH
    x['station_ventilation'] = np.log1p(model_data.VC_proxy.clip(lower=0))
    x['station_ventilation_relative'] = x.station_ventilation - x.station_ventilation.groupby(data.Date).transform('median')
    return x


def fit_local(x, truth, train, estimator):
    features = x.loc[train]
    error = truth[train] - features.base.to_numpy()
    weight = 1. + 15. * features.risk.clip(0., .6).to_numpy()
    value = np.clip(error, -65., 100.)
    if estimator == 'ridge':
        fit = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=45.))
        fit.fit(features, value, ridge__sample_weight=weight)
    else:
        fit = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=5, max_bins=48, min_samples_leaf=70,
                                            l2_regularization=25., early_stopping=False, random_state=20261125)
        fit.fit(features, value, sample_weight=weight)
    return fit


def per_station(estimate, initial, date, mode, share):
    raw = pd.Series(estimate)
    if mode == 'redistribute':
        day = date.reset_index(drop=True)
        centered = raw - raw.groupby(day).transform('mean')
        # Limit the largest departure symmetrically so that the day's mean is preserved.
        extent = centered.abs().groupby(day).transform('max').clip(lower=1.)
        varied = initial + centered.to_numpy() * np.minimum(1., initial * .8 / extent.to_numpy())
    else:
        ratio = 1. if mode == 'shrink' else 1.45
        varied = np.clip(estimate, 0., ratio * initial)
    output = initial + share * (varied - initial)
    assert np.isfinite(output).all() and (output >= 0.).all()
    assert (output[initial == 0.] == 0.).all()
    if mode == 'redistribute':
        keys = date.to_numpy()
        np.testing.assert_allclose(pd.Series(output).groupby(keys).mean(),
                                   pd.Series(initial).groupby(keys).mean(), rtol=0, atol=1e-12)
    return output


def event_results(data, valid, city_actual, eligible, baseline, new, before):
    """Count meaningful adjustments (at least one original-scale unit in the day mean)."""
    table = pd.DataFrame(dict(Date=data.Date[valid], adjusted=new-baseline, original=before-baseline))
    daily = table.groupby('Date').mean()
    daily = daily.loc[eligible.reindex(daily.index).to_numpy()]
    actual = city_actual.reindex(daily.index).to_numpy()
    triggered = daily.adjusted.to_numpy() >= 1.
    original = daily.original.to_numpy() >= 1.
    return dict(hits=int((triggered & actual).sum()), false_triggers=int((triggered & ~actual).sum()),
                reference_hits=int((original & actual).sum()), reference_false=int((original & ~actual).sum()))


def historical(data, design, lag, x, config):
    result = []
    truth = data.CPM.to_numpy(dtype=float)
    recent = x.base.notna() & x.risk.notna()
    frozen_scores = pd.read_csv(ORIGINAL / 'locked_candidate.csv').iloc[0]
    for year in YEARS:
        valid = dates_in_year(data, year)
        before = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        train = before & recent.to_numpy()
        threshold = np.quantile(truth[before], .9)
        base = x.base[valid].to_numpy()
        proposed = route_features(base, x.risk[valid].to_numpy(), threshold, config.floor,
                                  config.amount, config['mode'])
        correction = proposed - base
        labels, eligible = jump_labels(data, lag, threshold)
        fits = {kind: fit_local(x, truth, train, kind).predict(x.loc[valid]) for kind in ('ridge', 'trees')}
        candidates = [(BASE, 'none', 0., base), (CITY, 'none', 0., proposed)]
        candidates.extend((kind, mode, share, base + per_station(fits[kind], correction, data.Date[valid], mode, share))
                          for kind, mode, share in CONFIGS)
        for kind, mode, share, output in candidates:
            result.append(dict(year=year, estimator=kind, mode=mode, blend=share,
                               **scores(data, design, valid, before, output, threshold),
                               **event_results(data, valid, labels, eligible, base, output, proposed)))
        print('逐站留出验证完成', year, flush=True)
    annual = pd.DataFrame(result)
    average = annual.drop(columns='year').groupby(['estimator', 'mode', 'blend'], as_index=False).mean(numeric_only=True)
    old = average.loc[average.estimator.eq(CITY)].iloc[0]
    for field in ('RMSE', 'MAE', 'P90_RMSE', 'rise_date_MAE'):
        np.testing.assert_allclose(old[field], frozen_scores[field], atol=1e-10, rtol=0)
    keep = average.estimator.isin(('ridge', 'trees'))
    guards = (average.RMSE <= old.RMSE + .02) & (average.MAE <= old.MAE + .03)
    guards &= (average.ordinary_P90_RMSE <= old.ordinary_P90_RMSE + .10)
    guards &= (average.rise_date_MAE <= old.rise_date_MAE + .50) & (average.hits >= old.hits - .25)
    guards &= average.false_triggers <= old.false_triggers
    average['passes'] = keep & guards
    average['loss'] = average.RMSE + .12 * average.rise_date_MAE + .08 * average.false_triggers
    ranked = average.loc[keep].sort_values(['passes', 'loss', 'RMSE'], ascending=[False, True, True])
    rate = ranked.iloc[0].to_dict()
    reshape = ranked.loc[ranked['mode'].eq('redistribute')].iloc[0].to_dict()
    annual.to_csv(REPORT / '第十一轮_逐站修正_逐年验证.csv', index=False, encoding='utf-8-sig')
    average.to_csv(REPORT / '第十一轮_逐站修正_候选汇总.csv', index=False, encoding='utf-8-sig')
    return {'site_risk': rate, 'site_redistribution': reshape}


def finish(data, design, lag, x, previous, timing, choices):
    fit = data.Date.lt(TEST_START).to_numpy()
    valid = ~fit
    fitting = fit & x.base.notna().to_numpy() & x.risk.notna().to_numpy()
    truth = data.CPM.to_numpy(dtype=float)
    base = previous[BASE].to_numpy()
    initial = previous[CITY].to_numpy() - base
    checks = {}
    for name, params in choices.items():
        model = fit_local(x, truth, fitting, params['estimator'])
        fitted = model.predict(x.loc[valid])
        path = OUT / f'{name}.joblib'
        joblib.dump(model, path)
        np.testing.assert_array_equal(joblib.load(path).predict(x.loc[valid]), fitted)
        previous[name] = base + per_station(fitted, initial, data.Date[valid], params['mode'], params['blend'])
        checks[name] = dict(replay_max=0., fit_records=int(fitting.sum()), validation_records=int(valid.sum()),
                            corrected_rows=int(previous[name].ne(previous[BASE]).sum()))
    previous.to_csv(OUT / 'predictions.csv', index=False, encoding='utf-8-sig')
    (OUT / 'replay_verification.json').write_text(json.dumps(dict(city_input_check=timing, models=checks), indent=2),
                                                  encoding='utf-8')
    threshold = np.quantile(truth[fit], .9)
    labels, eligible = jump_labels(data, lag, threshold)
    names = [CITY, BASE, *choices]
    out = bootstrap_scores(previous, names, threshold)
    excluded = previous.Date.isin(pd.concat([FESTIVALS + pd.Timedelta(days=i) for i in (-1, 0, 1)]))
    off = bootstrap_scores(previous.loc[~excluded].reset_index(drop=True), names, threshold)
    measures = pd.concat([out.assign(date_filter='全部'), off.assign(date_filter='排除春节邻日')])
    measures.to_csv(REPORT / '第十一轮_逐站修正_同样本验证.csv', index=False, encoding='utf-8-sig')
    high = truth[valid] >= threshold
    change = truth[valid] - lag[valid]
    groups = {'高浓度骤升': high & (change > 70.), '高浓度骤降': high & (change < -30.),
              '实测200及以上': truth[valid] >= 200., '排除春节邻日的骤升': high & (change > 70.) & ~excluded}
    detail = pd.DataFrame([case_stats(previous, mask, group, model, reference=CITY)
                           for group, mask in groups.items() for model in names])
    detail.to_csv(REPORT / '第十一轮_逐站修正_骤升与回落.csv', index=False, encoding='utf-8-sig')
    signals = pd.DataFrame([dict(model=model, **event_results(data, valid, labels, eligible, base,
                            previous[model].to_numpy(), previous[CITY].to_numpy())) for model in names])
    signals.to_csv(REPORT / '第十一轮_逐站修正_触发与误触发.csv', index=False, encoding='utf-8-sig')
    print(measures[measures.scope.isin(['全部', '训练期P90以上'])].round(5).to_string(index=False), flush=True)
    print(detail.round(4).to_string(index=False), flush=True)
    print(signals.to_string(index=False), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    _, _, designs = input_design(data, weather)
    design, _ = designs[True]
    config = pd.read_csv(ORIGINAL / 'locked_candidate.csv').iloc[0]
    assert config['mode'] == 'all_sites'
    lag = design.hist_CPM_lag1.to_numpy(dtype=float)
    reference = earlier_reference(data, design)
    risk, previous, timing = historical_risk(data, design, lag, config)
    reference.loc[data.Date.ge(TEST_START)] = previous[BASE].to_numpy()
    x = local_design(data, design, reference, risk)
    chosen = historical(data, design, lag, x, config)
    pd.DataFrame([dict(model=name, **choice) for name, choice in chosen.items()]).to_csv(
        OUT / 'frozen_candidates.csv', index=False, encoding='utf-8-sig')
    (OUT / 'protocol.json').write_text(json.dumps(dict(
        selection='2019-2022; same-day PM values are labels only; local learning uses prior OOF errors',
        predictors=x.columns.tolist(), timing='same day observed gas and weather, PM previous day',
        effective_trigger='date-average upward correction >= 1 original-scale unit',
        test='2023-03 to 2025-02 archival holdout, reused',
    ), ensure_ascii=False, indent=2), encoding='utf-8')
    print('冻结候选', pd.DataFrame(chosen).T.to_string(), flush=True)
    finish(data, design, lag, x, previous, timing, chosen)


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
