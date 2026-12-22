"""Chronological comparison of consensus between Changsha's two ERA5 day windows."""
from dataclasses import asdict, dataclass

from compare_changsha_intraday_residual import hourly_inputs
from compare_changsha_jump_risk import (
    BASE, CNY_TABLE, DEST, KEYS, PAPER, TEST_START, YEARS, SimpleImputer,
    LogisticRegression, StandardScaler, bootstrap_scores, case_stats, dates_in_year,
    earlier_baselines, input_design, json, jump_design, jump_labels, make_pipeline,
    np, pd, prepare, route_features, scores, threadpool_limits,
)


RAW = DEST / 'eleventh_consensus'
REPORT = PAPER / '第十一轮优化'
HOURLY = DEST / 'tenth_round' / 'hourly_era5_native.csv'
ROUND10 = DEST / 'tenth_round_risk_hourly'
MATCH08 = DEST / 'tenth_round_risk_hourly_08_matched'
REFERENCE = 'city_jump_risk_hourly'
CAP = 16.


@dataclass(frozen=True)
class Gate:
    name: str
    mode: str
    floor: float
    confirmation: float = 0.


REFERENCE_GATE = Gate(REFERENCE, 'window00', .15)
GATES = [
    REFERENCE_GATE,
    *[Gate(f'window00_{p:g}', 'window00', p) for p in (.175, .20, .225, .25)],
    *[Gate(f'dual_min_{p:g}', 'dual_min', p) for p in (.10, .125, .15, .175, .20)],
    *[Gate(f'dual_average_{p:g}', 'dual_average', p) for p in (.125, .15, .175, .20, .225)],
    *[Gate(f'window08_confirmation_{p:g}', 'confirmation', .15, p) for p in (.075, .10, .125, .15)],
]


def corrected(baseline, p00, p08, threshold, gate):
    signals = {
        'window00': p00,
        'dual_min': np.minimum(p00, p08),
        'dual_average': (p00 + p08) / 2.,
        'confirmation': np.where(p08 > gate.confirmation, p00, 0.),
    }
    return route_features(baseline, signals[gate.mode], threshold, gate.floor, CAP, 'all_sites')


def fit_window_probabilities(data, windows, lag, train, valid):
    threshold = np.quantile(data.CPM[train], .9)
    labels, eligible = jump_labels(data, lag, threshold)
    fitting_days = eligible.index[eligible & eligible.index.isin(data.Date[train])]
    valid_days = pd.DatetimeIndex(data.Date[valid].unique()).sort_values()
    assert fitting_days.max() < valid_days.min()
    estimated = pd.DataFrame(index=valid_days)
    for caption, design in windows.items():
        model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                              LogisticRegression(C=.12, max_iter=300))
        model.fit(design.loc[fitting_days], labels.loc[fitting_days])
        estimated[caption] = model.predict_proba(design.loc[valid_days])[:, 1]
    estimated['event'] = labels.loc[valid_days]
    estimated['eligible'] = eligible.loc[valid_days]
    return estimated, threshold


def count_triggers(data, valid, base, predictions, estimate):
    measures = pd.Series(np.asarray(predictions) > base, index=data.Date[valid]).groupby(level=0).any()
    active = measures & estimate.eligible
    return dict(positives=int((estimate.event & estimate.eligible).sum()),
                true_triggers=int((active & estimate.event).sum()),
                false_triggers=int((active & ~estimate.event).sum()))


def evaluate_history(data, base, windows, lag):
    baseline = earlier_baselines(data, base)
    rows = []
    date_probabilities = []
    for year in YEARS:
        train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        valid = dates_in_year(data, year)
        assert data.Date[valid].max() < TEST_START
        probabilities, threshold = fit_window_probabilities(data, windows, lag, train, valid)
        current = baseline[year]
        date_probabilities.append(probabilities.assign(fold=year))
        expanded = probabilities.loc[data.Date[valid]]
        p00, p08 = expanded.p00.to_numpy(), expanded.p08.to_numpy()
        rows.append(dict(year=year, model=BASE, mode='reference',
                         **scores(data, base, valid, train, current, threshold)))
        for gate in GATES:
            predicted = corrected(current, p00, p08, threshold, gate)
            rows.append(dict(year=year, model=gate.name, mode=gate.mode,
                             **scores(data, base, valid, train, predicted, threshold),
                             **count_triggers(data, valid, current, predicted, probabilities)))
        print(f'{year} chronological window comparison complete', flush=True)
    daily = pd.concat(date_probabilities).rename_axis('Date')
    daily.to_csv(RAW / 'historical_probabilities.csv', encoding='utf-8-sig')
    return pd.DataFrame(rows)


def select(annual):
    averaged = annual.groupby(['model', 'mode'], sort=False, as_index=False).mean(numeric_only=True).drop(columns='year')
    prev = averaged.loc[averaged.model.eq(REFERENCE)].iloc[0]
    base = averaged.loc[averaged.model.eq(BASE)].iloc[0]
    averaged['passes'] = (averaged.RMSE <= min(prev.RMSE + .03, base.RMSE + .025)) & (
        averaged.MAE <= min(prev.MAE + .025, base.MAE + .06)) & (
        averaged.P90_RMSE <= prev.P90_RMSE + .30) & (
        averaged.ordinary_P90_RMSE <= prev.ordinary_P90_RMSE + .30) & (
        averaged.rise_date_MAE <= prev.rise_date_MAE + 1.) & (
        averaged.fall_date_MAE <= prev.fall_date_MAE + .45) & (
        averaged.true_triggers >= prev.true_triggers - .25) & (
        averaged.false_triggers < prev.false_triggers)
    choices = {}
    for group, names in [('consensus', ['dual_min', 'dual_average', 'confirmation']),
                         ('single_window', ['window00'])]:
        candidates = averaged.loc[averaged['mode'].isin(names) & averaged.model.ne(REFERENCE)]
        acceptable = candidates[candidates.passes]
        if len(acceptable):
            best = acceptable.sort_values(['false_triggers', 'true_triggers', 'P90_RMSE'],
                                          ascending=[True, False, True]).iloc[0]
        else:
            # Preserve one diagnostic even if none passed the pre-holdout guards.
            best = candidates.sort_values(['RMSE', 'rise_date_MAE', 'false_triggers']).iloc[0]
        choices[group] = {'gate': asdict(next(g for g in GATES if g.name == best.model)),
                          'accepted_in_history': bool(len(acceptable)), 'comparisons_passing': len(acceptable)}
    return averaged, choices


def compare_final(data, base, windows, lag, choices):
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    probabilities, threshold = fit_window_probabilities(data, windows, lag, train, valid)
    baseline = pd.read_csv(ROUND10 / 'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    matched08 = pd.read_csv(MATCH08 / 'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    fields = [*KEYS, 'state', 'custom_year', 'get_season', BASE]
    pd.testing.assert_frame_equal(baseline[fields], matched08[fields], check_exact=True)
    pd.testing.assert_frame_equal(baseline[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    assert len(baseline) == valid.sum() == 7304 and len(probabilities) == 731
    station = probabilities.loc[baseline.Date]
    p00, p08 = station.p00.to_numpy(), station.p08.to_numpy()
    core = baseline[BASE].to_numpy()
    replay00 = corrected(core, p00, p08, threshold, REFERENCE_GATE)
    replay08 = corrected(core, p08, p00, threshold, REFERENCE_GATE)
    diffs = [np.max(np.abs(p00 - baseline.jump_probability)),
             np.max(np.abs(p08 - matched08.jump_probability)),
             np.max(np.abs(replay00 - baseline[REFERENCE])),
             np.max(np.abs(replay08 - matched08.city_jump_risk_hourly_08_matched))]
    np.testing.assert_allclose(diffs, 0., rtol=0, atol=1e-10)
    baseline['p08'] = p08
    verification = dict(station_days=int(valid.sum()), dates=len(probabilities),
                        maximum_reference_replay_differences=list(map(float, diffs)))
    (RAW / 'replay_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    final_names = [REFERENCE, *choices]
    for name, choice in choices.items():
        baseline[name] = corrected(core, p00, p08, threshold, Gate(**choice['gate']))
    baseline.to_csv(RAW / 'predictions.csv', index=False, encoding='utf-8-sig')
    festivals = pd.read_csv(CNY_TABLE, parse_dates=['CNY_date']).CNY_date
    holiday = baseline.Date.isin(pd.concat([festivals + pd.Timedelta(days=i) for i in (-1, 0, 1)]))
    verified = pd.concat([bootstrap_scores(sub, [*final_names, BASE], threshold).assign(date_filter=caption)
                        for caption, sub in [('全部日期', baseline),
                                             ('排除春节邻日', baseline.loc[~holiday].reset_index(drop=True))]],
                         ignore_index=True)
    verified.to_csv(REPORT / '第十一轮_双窗口同样本验证.csv', index=False, encoding='utf-8-sig')
    events = []
    delta = baseline.CPM.to_numpy() - lag[valid]
    high = baseline.CPM.ge(threshold).to_numpy()
    cohorts = {'高浓度骤升': high & (delta > 70), '排除春节邻日_高浓度骤升': high & (delta > 70) & ~holiday,
               '高浓度骤降': high & (delta < -30), '实测200及以上': baseline.CPM.ge(200).to_numpy()}
    for name in [*final_names, BASE]:
        events.extend(case_stats(baseline, cohort, event, name, reference=REFERENCE)
                      for event, cohort in cohorts.items() if cohort.any())
    event_results = pd.DataFrame(events)
    event_results.to_csv(REPORT / '第十一轮_双窗口事件误差.csv', index=False, encoding='utf-8-sig')
    date_counts = pd.DataFrame([dict(model=name, **count_triggers(data, valid, core, baseline[name], probabilities))
                                for name in final_names])
    date_counts.to_csv(REPORT / '第十一轮_双窗口触发核查.csv', index=False, encoding='utf-8-sig')
    date_errors = probabilities.copy()
    for name in final_names:
        uplift = baseline[name] - baseline[BASE]
        error = baseline[name] - baseline.CPM
        date_errors[f'{name}_uplift'] = uplift.groupby(baseline.Date).mean()
        date_errors[f'{name}_sse'] = error.pow(2).groupby(baseline.Date).sum()
    triggered = date_errors[[f'{name}_uplift' for name in final_names]].gt(0).any(axis=1)
    date_errors.loc[triggered].rename_axis('Date').to_csv(
        REPORT / '第十一轮_双窗口触发日误差.csv', encoding='utf-8-sig')
    print(date_counts.to_string(index=False), flush=True)
    print(verified.loc[verified.scope.isin(['全部', '训练期P90以上'])].round(5).to_string(index=False), flush=True)
    print(event_results.round(5).to_string(index=False), flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    _, _, designs = input_design(data, weather)
    base, _ = designs[True]
    lag = base.hist_CPM_lag1.to_numpy()
    city = jump_design(data, base)
    windows = {f'p{start:02}': city.join(hourly_inputs(HOURLY, city.index, start), validate='1:1')
               for start in (0, 8)}
    with threadpool_limits(limits=2):
        history = evaluate_history(data, base, windows, lag)
        history.to_csv(RAW / 'historical_scores.csv', index=False, encoding='utf-8-sig')
        ranked, choices = select(history)
        ranked.to_csv(REPORT / '第十一轮_双窗口逐年前置筛选.csv', index=False, encoding='utf-8-sig')
        (RAW / 'selection.json').write_text(json.dumps(choices, indent=2), encoding='utf-8')
        print('Locked before reading holdout:', choices, flush=True)
        compare_final(data, base, windows, lag, choices)


if __name__ == '__main__':
    main()
