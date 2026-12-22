"""Learn when the standing round-ten correction improves squared error on prior dates."""
from itertools import product

from compare_changsha_site_correction import (
    BASE, CITY, DEST, FESTIVALS, ORIGINAL, PAPER, TEST_START, YEARS, bootstrap_scores, case_stats,
    dates_in_year, earlier_reference, historical_risk, input_design, joblib, json, jump_labels,
    local_design, make_pipeline, np, pd, prepare, route_features, scores, SimpleImputer,
    StandardScaler, threadpool_limits,
)
from sklearn.linear_model import LogisticRegression


OUT = DEST / 'eleventh_utility'
REPORT = PAPER / '第十一轮优化'
PROBABILITY_FLOORS = (.30, .40, .50)
SUPPRESSION = (.5, 1.)
MODEL = 'utility_gate'


def date_view(data, local, reference):
    # Every predictor is available before using the day's observed target.
    columns = ['risk', 'base', 'previous_pm', 'base_minus_previous', 'station_ventilation',
               'station_pressure', 'station_humidity', 'CCO_local_change', 'CNO2_local_change',
               'CSO2_local_change', 'CO3_local_change']
    fields = local[columns].groupby(data.Date).median()
    fields['base_spread'] = reference.groupby(data.Date).quantile(.85) - reference.groupby(data.Date).quantile(.15)
    return fields


def training_labels(data, risk, base, config):
    available = base.notna() & risk.notna()
    eligible = available & data.Date.lt(TEST_START)
    x = pd.DataFrame(dict(
        date=data.Date[eligible], risk=risk[eligible], base=base[eligible], truth=data.CPM[eligible],
    ))
    proposed = route_features(x.base.to_numpy(), x.risk.to_numpy(), 0., config.floor,
                              config.amount, config['mode'])
    shift = proposed - x.base.to_numpy()
    # The hypothetical minimum bump gives a label for dates close to the risk threshold.
    probe = np.maximum(6., shift)
    x['advantage'] = np.square(x.truth - x.base) - np.square(x.truth - x.base - probe)
    daily = x.groupby('date').agg(advantage=('advantage', 'mean'), risk=('risk', 'first'))
    return daily[daily.risk.ge(.035)]


def fit_gate(fields, daily):
    assert daily.advantage.gt(0.).nunique() == 2
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(C=.15, max_iter=300))
    model.fit(fields.loc[daily.index], daily.advantage.gt(0.),
              logisticregression__sample_weight=1. + 2. * daily.risk.clip(upper=.6))
    return model


def probabilities(fit, fields, dates):
    unique = pd.DatetimeIndex(dates.unique())
    probability = fit.predict_proba(fields.loc[unique])[:, 1]
    return dates.map(pd.Series(probability, index=unique)).to_numpy()


def scale_adjustment(before, delta, probability, floor, strength):
    keep = np.clip((probability - floor) / (.72 - floor), 0., 1.)
    return before + delta * (1. - strength * (1. - keep))


def signal_counts(data, valid, output, before, labels, eligible):
    correction = pd.Series(output-before, index=data.index[valid])
    daily = correction.groupby(data.Date[valid]).mean()
    daily = daily.loc[eligible.reindex(daily.index).to_numpy()]
    observed = labels.reindex(daily.index).to_numpy()
    return dict(
        hits=int((observed & daily.gt(0.)).sum()), false_any=int((~observed & daily.gt(0.)).sum()),
        effective_hits=int((observed & daily.ge(1.)).sum()), effective_false=int((~observed & daily.ge(1.)).sum()),
    )


def historical(data, design, fields, targets, reference, risk, config):
    annual = []
    for year in YEARS:
        start = pd.Timestamp(year, 3, 1)
        train = data.Date.lt(start).to_numpy()
        valid = dates_in_year(data, year)
        labels = targets[targets.index < start]
        assert labels.index.max() < data.Date[valid].min()
        fit = fit_gate(fields, labels)
        probability = probabilities(fit, fields, data.Date[valid])
        original = reference[valid].to_numpy()
        threshold = np.quantile(data.CPM[train], .9)
        city_labels, eligible = jump_labels(data, design.hist_CPM_lag1.to_numpy(), threshold)
        existing = route_features(original, risk[valid].to_numpy(), threshold, config.floor,
                                  config.amount, config['mode'])
        delta = existing-original
        for floor, strength in [(0., 0.), *product(PROBABILITY_FLOORS, SUPPRESSION)]:
            pred = scale_adjustment(original, delta, probability, floor, strength)
            annual.append(dict(year=year, floor=floor, strength=strength, fitting_dates=len(labels),
                               **scores(data, design, valid, train, pred, threshold),
                               **signal_counts(data, valid, pred, original, city_labels, eligible)))
    trials = pd.DataFrame(annual)
    summary = trials.drop(columns='year').groupby(['floor', 'strength'], as_index=False).mean(numeric_only=True)
    baseline = summary.loc[summary.strength.eq(0.)].iloc[0]
    summary['passes'] = (summary.RMSE <= baseline.RMSE + .03) & (summary.MAE <= baseline.MAE + .02)
    summary['passes'] &= (summary.P90_RMSE <= baseline.P90_RMSE + .25)
    summary['passes'] &= (summary.rise_date_MAE <= baseline.rise_date_MAE + .5)
    summary['passes'] &= (summary.effective_hits >= baseline.effective_hits - .25)
    summary['loss'] = summary.RMSE + .10*summary.rise_date_MAE + .12*summary.effective_false
    chosen = summary.loc[summary.strength.gt(0.)].sort_values(['passes','loss'], ascending=[False,True]).iloc[0]
    trials.to_csv(REPORT/'第十一轮_收益门槛_逐年验证.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(REPORT/'第十一轮_收益门槛_早期候选汇总.csv', index=False, encoding='utf-8-sig')
    return chosen


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    source, weather, *_ = prepare()
    _, _, designs = input_design(source, weather)
    design, _ = designs[True]
    config = pd.read_csv(ORIGINAL / 'locked_candidate.csv').iloc[0]
    assert config['mode'] == 'all_sites'
    lag = design.hist_CPM_lag1.to_numpy()
    reference = earlier_reference(source, design)
    risk, archive, _ = historical_risk(source, design, lag, config)
    train = source.Date.lt(TEST_START).to_numpy()
    valid = ~train
    reference.loc[valid] = archive[BASE].to_numpy()
    features = date_view(source, local_design(source, design, reference, risk), reference)
    dates = training_labels(source, risk, reference, config)
    option = historical(source, design, features, dates, reference, risk, config)
    option.to_frame().T.to_csv(OUT/'frozen_candidate.csv', index=False, encoding='utf-8-sig')
    fit = fit_gate(features, dates)
    path = OUT/'utility_gate.joblib'
    joblib.dump(fit, path)
    p = probabilities(fit, features, source.Date[valid])
    replay = probabilities(joblib.load(path), features, source.Date[valid])
    np.testing.assert_array_equal(replay,p)
    archive[MODEL] = scale_adjustment(archive[BASE], archive[CITY]-archive[BASE], p, option.floor, option.strength)
    archive['utility_probability'] = p
    archive.to_csv(OUT/'predictions.csv', index=False, encoding='utf-8-sig')
    threshold = np.quantile(source.CPM[train], .9)
    metrics = bootstrap_scores(archive, [CITY, MODEL], threshold)
    metrics.to_csv(REPORT/'第十一轮_收益门槛_同样本验证.csv', index=False, encoding='utf-8-sig')
    labels, eligible = jump_labels(source, lag, threshold)
    hit = pd.DataFrame([dict(model=model, **signal_counts(source, valid, archive[model].to_numpy(),
                        archive[BASE].to_numpy(), labels, eligible)) for model in (CITY, MODEL)])
    hit.to_csv(REPORT/'第十一轮_收益门槛_触发核查.csv', index=False, encoding='utf-8-sig')
    y = source.CPM[valid].to_numpy()
    jump = (y >= threshold) & (y - lag[valid] > 70.)
    d = case_stats(archive, jump, '高浓度骤升', MODEL, reference=CITY)
    print('锁定收益门槛',option.to_dict(),flush=True)
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)
    print(hit.to_string(index=False),d,flush=True)
    (OUT/'replay_verification.json').write_text(json.dumps(dict(fit_dates=len(dates), rows=len(p), max_diff=0.),indent=2),
                                              encoding='utf-8')
    pd.DataFrame([d]).to_csv(REPORT/'第十一轮_收益门槛_骤升误差.csv',index=False,encoding='utf-8-sig')


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
