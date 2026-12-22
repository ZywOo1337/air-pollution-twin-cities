"""Score a citywide positive-innovation classifier on chronological station-day folds."""
import argparse
from pathlib import Path

from compare_changsha_longer_memory import BASE, EIGHTH, earlier_baselines
from optimize_changsha_adaptive_weights import (
    DEST, KEYS, PAPER, TEST_START, YEARS, bootstrap_scores, dates_in_year, input_design,
    json, np, pd, prepare, scores,
)
from review_changsha_sixth_round import case_stats
from train_changsha_weather_optimization_v3 import CNY_TABLE

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = DEST / 'tenth_round_risk'
REPORT = PAPER / '第十轮优化'
GASES = ('CCO', 'CNO2', 'CSO2', 'CO3')
MODEL = 'city_jump_risk'
FLOORS = (.035, .075, .15)
AMOUNTS = (8., 16., 28.)
MODES = ('all_sites', 'higher_baseline')


def jump_design(data, base):
    regional_columns = [
        'Day_RH', 'Day_BLH', 'Day_SLP', 'Day_TP', 'Day_T2m', 'ws10', 'VC_proxy',
        'doy_sin', 'doy_cos', 'cny_eve', 'cny_day0', 'historical_pm',
    ]
    raw = data[['Date', 'Site', *GASES]].join(
        base[[name for name in regional_columns if name != 'historical_pm']]
    )
    raw['historical_pm'] = base['hist_CPM_lag1']
    raw['Day_BLH'] = np.log1p(raw.Day_BLH.clip(lower=0))
    raw['VC_proxy'] = np.log1p(raw.VC_proxy.clip(lower=0))
    calendar = pd.date_range(raw.Date.min(), raw.Date.max())
    design = raw.groupby('Date')[regional_columns].median().reindex(calendar)
    current = design.copy()
    for name in ('Day_RH', 'Day_BLH', 'Day_SLP', 'Day_T2m', 'ws10', 'VC_proxy', 'historical_pm'):
        design[f'{name}_change'] = current[name].diff()
    for gas in GASES:
        levels = raw.pivot(index='Date', columns='Site', values=gas).reindex(calendar)
        levels = np.log1p(levels.clip(lower=0))
        increments = levels.diff()
        departure = levels - levels.shift().rolling(7, min_periods=4).median()
        design[f'{gas}_median'] = levels.median(axis=1)
        design[f'{gas}_median_increase'] = increments.median(axis=1)
        design[f'{gas}_p80_increase'] = increments.quantile(.8, axis=1)
        design[f'{gas}_site_fraction_increase'] = increments.gt(0).where(increments.notna()).mean(axis=1)
        design[f'{gas}_site_fraction_above_background'] = departure.gt(0).where(departure.notna()).mean(axis=1)
    return design.loc[pd.DatetimeIndex(data.Date.unique()).sort_values()]


def jump_labels(data, lag, threshold):
    can_score = np.isfinite(lag)
    is_jump = data.CPM.ge(threshold) & (data.CPM.to_numpy() - lag > 40.)
    daily = pd.DataFrame({'date': data.Date, 'jump': is_jump & can_score, 'n': can_score})
    counts = daily.groupby('date').sum()
    eligible = counts.n.ge(6)
    label = counts.jump.ge(3) & counts.jump.div(counts.n.replace(0, np.nan)).ge(.30)
    return label, eligible


def route_features(baseline, row_probability, threshold, floor, amount, mode):
    strength = np.clip((row_probability - floor) / (.40 - floor), 0., 1.)
    if mode == 'higher_baseline':
        strength *= np.clip((baseline - .45 * threshold) / (.55 * threshold), 0., 1.)
    return baseline + amount * strength


def fit_models(past_features, past_labels):
    logistic = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(C=.12, max_iter=300))
    booster = HistGradientBoostingClassifier(max_depth=2, max_iter=110, min_samples_leaf=34,
                                             learning_rate=.06, l2_regularization=7., random_state=20261125)
    options = {'logistic': logistic, 'shallow_boost': booster}
    for model in options.values():
        model.fit(past_features, past_labels)
    return options


def history_fold(data, base, city, lag, year, baseline):
    start = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(start).to_numpy()
    valid = dates_in_year(data, year)
    assert data.Date[valid].max() < TEST_START
    threshold = np.quantile(data.CPM[train], .90)
    target, eligible = jump_labels(data, lag, threshold)
    fitting = (city.index < start) & eligible.reindex(city.index).to_numpy()
    new = city.index.isin(data.Date[valid])
    targets = target.reindex(city.index).to_numpy()
    models = fit_models(city.loc[fitting], targets[fitting])
    rows = [dict(year=year, classifier=BASE, floor=0., amount=0., mode='baseline',
                 **scores(data, base, valid, train, baseline, threshold))]
    audit = []
    for name, estimator in models.items():
        risk = pd.Series(estimator.predict_proba(city.loc[new])[:, 1], index=city.index[new])
        evaluation = new & eligible.reindex(city.index).to_numpy()
        actual = targets[evaluation]
        probability = risk.reindex(city.index[evaluation]).to_numpy()
        audit.append(dict(year=year, classifier=name, train_dates=fitting.sum(),
                          train_event_dates=targets[fitting].sum(), test_dates=len(actual),
                          test_event_dates=actual.sum(), base_rate=actual.mean(),
                          average_precision=average_precision_score(actual, probability),
                          brier=brier_score_loss(actual, probability),
                          constant_brier=brier_score_loss(actual, np.repeat(targets[fitting].mean(),len(actual)))))
        station_risk = risk.reindex(data.Date[valid]).to_numpy()
        for floor in FLOORS:
            for amount in AMOUNTS:
                for mode in MODES:
                    predicted = route_features(baseline, station_risk, threshold, floor, amount, mode)
                    rows.append(dict(year=year, classifier=name, floor=floor, amount=amount, mode=mode,
                                     **scores(data, base, valid, train, predicted, threshold)))
    return rows, audit


def select(annual):
    dimensions = ['classifier', 'floor', 'amount', 'mode']
    assert annual.groupby(dimensions).size().eq(len(YEARS)).all()
    averaged = annual.groupby(dimensions, as_index=False).mean(numeric_only=True).drop(columns='year')
    previous = averaged[averaged.classifier.eq(BASE)].iloc[0]
    variants = averaged[averaged.classifier.ne(BASE)]
    eligible = variants[variants.RMSE.le(previous.RMSE + .03)
                        & variants.MAE.le(previous.MAE + .04)
                        & variants.fall_date_MAE.le(previous.fall_date_MAE + .4)
                        & variants.low1_bias.abs().le(abs(previous.low1_bias) + .15)
                        & variants.low2_bias.abs().le(abs(previous.low2_bias) + .15)
                        & variants.rise_date_MAE.lt(previous.rise_date_MAE)
                        & variants.ordinary_P90_RMSE.le(previous.ordinary_P90_RMSE)]
    # If the guards reject every candidate, retain the best prior-period RMSE as a diagnostic.
    options = eligible if len(eligible) else variants
    sort = ['P90_RMSE', 'rise_date_MAE', 'RMSE'] if len(eligible) else ['RMSE', 'P90_RMSE']
    chosen = options.sort_values(sort, kind='stable').iloc[0].to_dict()
    chosen['passing_candidates'] = len(eligible)
    return averaged, chosen


def check_timing(data, base, city):
    day = pd.Timestamp('2023-10-18')
    perturbed = data.copy()
    perturbed.loc[perturbed.Date.eq(day), 'CPM'] += 900.
    affected_lag = base.copy()
    affected_lag.loc[data.Date.eq(day + pd.Timedelta(days=1)), 'hist_CPM_lag1'] += 900.
    rebuilt = jump_design(perturbed, affected_lag)
    past = city.index <= day
    pd.testing.assert_frame_equal(city.loc[past], rebuilt.loc[past], check_exact=True)
    assert rebuilt.at[day + pd.Timedelta(days=1), 'historical_pm'] != city.at[
        day + pd.Timedelta(days=1), 'historical_pm']
    return dict(date=str(day.date()), exact_design_dates=int(past.sum()), next_day_lag_responded=True)


def evaluate_late(data, city, lag, chosen, out, suffix, model_name):
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    frame = pd.read_csv(EIGHTH/'matched_predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    frame = frame[[*KEYS, 'state', 'custom_year', 'get_season', BASE]].copy()
    assert len(frame) == valid.sum() == 7304
    pd.testing.assert_frame_equal(frame[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    threshold = np.quantile(data.CPM[train], .90)
    target, eligible = jump_labels(data, lag, threshold)
    fitting = (city.index < TEST_START) & eligible.reindex(city.index).to_numpy()
    test_dates = city.index >= TEST_START
    models = fit_models(city.loc[fitting], target.reindex(city.index[fitting]).to_numpy())
    model = models[chosen['classifier']]
    path = out/'classifier.joblib'
    joblib.dump(model, path)
    risk = model.predict_proba(city.loc[test_dates])[:, 1]
    replay = joblib.load(path).predict_proba(city.loc[test_dates])[:, 1]
    np.testing.assert_array_equal(risk, replay)
    probabilities = pd.Series(risk, index=city.index[test_dates])
    frame['jump_probability'] = probabilities.reindex(frame.Date).to_numpy()
    frame[model_name] = route_features(frame[BASE].to_numpy(), frame.jump_probability.to_numpy(),
                                       threshold, chosen['floor'], chosen['amount'], chosen['mode'])
    frame.to_csv(out/'predictions.csv', index=False, encoding='utf-8-sig')
    verification = dict(records=len(frame), dates=int(test_dates.sum()), replay_max_abs=float(np.abs(risk-replay).max()))
    (out/'replay_verification.json').write_text(json.dumps(verification,indent=2), encoding='utf-8')
    measurements = bootstrap_scores(frame, [BASE, model_name], threshold)
    climate = pd.read_csv(CNY_TABLE, parse_dates=['CNY_date']).CNY_date
    holiday = frame.Date.isin(pd.concat([climate + pd.Timedelta(days=i) for i in (-1, 0, 1)])).to_numpy()
    off = bootstrap_scores(frame.loc[~holiday].reset_index(drop=True), [BASE, model_name], threshold)
    metrics = pd.concat([measurements.assign(date_filter='全部日期'), off.assign(date_filter='排除春节邻日')])
    metrics.to_csv(REPORT/f'第十轮_骤升风险{suffix}_验证表.csv', index=False, encoding='utf-8-sig')
    truth = frame.CPM.to_numpy()
    increase = truth-lag[valid]
    high = truth>=threshold
    groups = {'高浓度骤升': high & (increase>70), '非春节邻日_高浓度骤升': high & (increase>70) & ~holiday,
              '高浓度骤降': high & (increase< -30), '实测200及以上': truth>=200}
    diagnostics = pd.DataFrame([case_stats(frame,mask,scope,name,reference=BASE)
                                for scope,mask in groups.items() if mask.any() for name in [BASE, model_name]])
    diagnostics.to_csv(REPORT/f'第十轮_骤升风险{suffix}_事件误差.csv', index=False, encoding='utf-8-sig')
    observed = target.reindex(probabilities.index)
    scored = eligible.reindex(probabilities.index)
    classification = pd.DataFrame(dict(date=probabilities.index, probability=probabilities.to_numpy(),
                                       event=observed.to_numpy(), eligible=scored.to_numpy()))
    classification.to_csv(out/'date_risk.csv', index=False, encoding='utf-8-sig')
    triggers = scored & probabilities.gt(chosen['floor'])
    ap = average_precision_score(observed[scored], probabilities[scored])
    fixed = dict(average_precision=float(ap), scored_dates=int(scored.sum()), event_dates=int(observed[scored].sum()),
                 triggered_dates=int(triggers.sum()), true_triggers=int((triggers & observed).sum()),
                 false_triggers=int((triggers & ~observed).sum()), adjusted_station_days=int(frame[model_name].ne(frame[BASE]).sum()))
    (out/'date_risk_metrics.json').write_text(json.dumps(fixed,indent=2), encoding='utf-8')
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False), flush=True)
    print(diagnostics.round(4).to_string(index=False), flush=True)
    print('fixed risk metrics', fixed, 'threshold', threshold, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--hourly', help='Complete verified ERA5-hourly CSV spanning all station-day dates.')
    cli.add_argument('--day-start', type=int, choices=(0, 8), default=0)
    cli.add_argument('--match-config', type=Path, help='Reuse an earlier locked configuration for an ablation.')
    args = cli.parse_args()
    if args.day_start and not args.hourly:
        cli.error('--day-start requires --hourly')
    out, suffix, model_name = OUT, '', MODEL
    if args.hourly:
        out, suffix, model_name = OUT.with_name('tenth_round_risk_hourly'), '_逐小时', 'city_jump_risk_hourly'
        if args.day_start:
            out, suffix, model_name = out.with_name(out.name + '_08'), suffix + '08时', model_name + '_08'
        if args.match_config:
            out, suffix, model_name = out.with_name(out.name + '_matched'), suffix + '_同配置', model_name + '_matched'
    elif args.match_config:
        out, suffix, model_name = OUT.with_name(OUT.name + '_matched'), '_同配置日值', MODEL + '_matched'
    out.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    _, _, designs = input_design(data, weather)
    base, _ = designs[True]
    city = jump_design(data, base)
    lag = base.hist_CPM_lag1.to_numpy()
    timing = check_timing(data, base, city)
    if args.hourly:
        from compare_changsha_intraday_residual import RAW as ERA5_RAW, hourly_inputs
        ERA5_RAW.mkdir(parents=True, exist_ok=True)
        city = city.join(hourly_inputs(args.hourly, city.index, args.day_start), validate='1:1')
    (out/'protocol.json').write_text(json.dumps(dict(
        years=YEARS, event='>=3 and >=30% of sites reach train P90 and rise >40, with >=6 paired sites',
        adjustment=dict(floors=FLOORS, amplitudes=AMOUNTS, modes=MODES),
        city_features=city.columns.tolist(), timing=timing, hourly_path=args.hourly,
        local_start_hour=args.day_start, matched_config=str(args.match_config) if args.match_config else None,
        same_day='Current daily gas and weather allowed; PM2.5 columns only prior days.',
        selection='Historical guards; fixed 2023–2025 period reused for comparison.'),
        ensure_ascii=False, indent=2), encoding='utf-8')
    baselines = earlier_baselines(data, base)
    annual_rows, audit_rows = [], []
    for year in YEARS:
        rows, audit = history_fold(data, base, city, lag, year, baselines[year])
        annual_rows.extend(rows)
        audit_rows.extend(audit)
        print('风险逐年对照', year, flush=True)
    annual = pd.DataFrame(annual_rows)
    annual.to_csv(out/'candidate_cv.csv', index=False, encoding='utf-8-sig')
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(REPORT/f'第十轮_骤升风险{suffix}_逐年分类.csv', index=False, encoding='utf-8-sig')
    averaged, chosen = select(annual)
    averaged.to_csv(out/'candidate_summary.csv', index=False, encoding='utf-8-sig')
    if args.match_config:
        configuration = pd.read_csv(args.match_config).iloc[0]
        match = np.logical_and.reduce([averaged[key].eq(configuration[key])
                                       for key in ('classifier', 'floor', 'amount', 'mode')])
        assert match.sum() == 1
        chosen = averaged.loc[match].iloc[0].to_dict()
        chosen['passing_candidates'] = None
    pd.DataFrame([chosen]).to_csv(out/'locked_candidate.csv', index=False, encoding='utf-8-sig')
    print('locked:', chosen, flush=True)
    print(audit.round(4).to_string(index=False), flush=True)
    evaluate_late(data, city, lag, chosen, out, suffix, model_name)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
