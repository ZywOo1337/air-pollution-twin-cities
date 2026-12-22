"""Calibrate high-lag pollution declines using earlier, out-of-time regional forecasts."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

from calibrate_changsha_daily_dynamics import (
    DEST, KEYS, OOF_YEARS, PAPER, RAW as PRIOR_OOF, TEST_START, YEARS,
    bootstrap_scores, dates_in_year, json, np, pd, prepare, states_at_cutoff,
)
from compare_changsha_catboost_dynamics import (
    OUTPUT as FIFTH_OUTPUT, RECIPES as REGIONAL_RECIPES, cat_predict, fit_trial, input_design,
)
from sklearn.linear_model import LogisticRegression, Ridge

RAW = DEST/'sixth_round'
REPORT = PAPER/'第六轮优化'
REGIONAL = FIFTH_OUTPUT/'extended'
OUTER_NAMES = ['regional_catboost', 'decline_correction']
SURPRISES = (10., 20., 30.)
INTENSITIES = (.50, .85, 1.15)


def historical_prediction(data, features, ridge, settings, year):
    train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
    valid = dates_in_year(data, year)
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    ids = data.source_excel_row[valid].to_numpy()
    path = RAW/f'base_oof_{year}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['ids'], ids)
            return year, archive['prediction']
    with np.load(PRIOR_OOF/f'oof_{year}.npz', allow_pickle=False) as original:
        np.testing.assert_array_equal(original['ids'], ids)
        old = original['catboost']
    rounds = int(settings.rounds)
    model, offset, _ = fit_trial(
        data, features, ridge, train, REGIONAL_RECIPES[settings.recipe], rounds,
    )
    estimate = cat_predict(model, offset, features, valid, 'power065', rounds)
    fitted = old+settings.blend*(estimate-old)
    staged = path.with_suffix('.tmp.npz')
    np.savez_compressed(staged, ids=ids, prediction=fitted)
    staged.replace(path)
    return year, fitted


def general_forecasts(data, features, ridge, settings):
    forecast = np.full(len(data), np.nan)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(historical_prediction, data, features, ridge, settings, year)
                for year in OOF_YEARS]
        for job in as_completed(jobs):
            year, predict = job.result()
            forecast[dates_in_year(data, year)] = predict
            print(f'第五轮区域模型复训 {year}–{year+1}', flush=True)
    years = [
        np.sqrt(np.mean((data.CPM[dates_in_year(data, year)]-forecast[dates_in_year(data, year)])**2))
        for year in YEARS
    ]
    np.testing.assert_allclose(np.mean(years), settings.RMSE, atol=1e-9, rtol=0)
    print('训练期区域模型平均 RMSE', np.mean(years), flush=True)
    return forecast


def decline_inputs(features, estimate):
    names = ['hist_CPM_lag1','pm_lag2','pm_previous_day_change','other_sites_pm_lag1',
             'metro_CCO_daily_change','metro_CSO2_daily_change','metro_CNO2_daily_change',
             'city_CSO2_relative_to_prior_week','delta_Day_BLH','delta_ws10','delta_CCO',
             'delta_CSO2','cny_day0','Day_TP']
    matrix = features[names].astype(float).copy()
    matrix['forecast'] = estimate
    matrix['forecast_change'] = estimate-matrix.hist_CPM_lag1
    excess = matrix.pm_previous_day_change.clip(lower=0)
    gas_fall = (-matrix.metro_CSO2_daily_change).clip(lower=0, upper=1)
    matrix['rising_yesterday_and_SO2_falling'] = excess*gas_fall
    matrix['cny_and_SO2_falling'] = matrix.cny_day0*gas_fall
    assert matrix.index.equals(features.index)
    return matrix


def fit_risk_matrix(data, design, y, lag, fit, predict, threshold, margin):
    supported = lag >= threshold+margin
    use = fit & supported
    rows = design.loc[use].to_numpy(dtype=float)
    incoming = design.loc[predict].to_numpy(dtype=float)
    assert use.sum() > 0
    medians = np.nanmedian(rows, axis=0)
    rows = np.where(np.isfinite(rows), rows, medians)
    incoming = np.where(np.isfinite(incoming), incoming, medians)
    dates = data.Date[use]
    weight = 1./dates.map(dates.value_counts()).to_numpy(dtype=float)
    weight /= weight.mean()
    center = np.average(rows, axis=0, weights=weight)
    scale = np.sqrt(np.average((rows-center)**2, axis=0, weights=weight))
    scale[scale==0] = 1.
    standardized = (rows-center)/scale
    validation = (incoming-center)/scale
    outcome = (y[use]-lag[use]) < -30
    classifier = LogisticRegression(C=.12, solver='lbfgs', max_iter=1000)
    classifier.fit(standardized, outcome, sample_weight=weight)
    probability = classifier.predict_proba(validation)[:,1]
    residual = y[use]-design.forecast[use].to_numpy()
    model = Ridge(alpha=80.)
    model.fit(standardized, residual, sample_weight=weight)
    correction = model.predict(validation)
    artifact = dict(
        columns=design.columns.tolist(), imputation=medians.tolist(), center=center.tolist(),
        scale=scale.tolist(), probability_coefficients=classifier.coef_[0].tolist(),
        probability_intercept=float(classifier.intercept_[0]), correction_coefficients=model.coef_.tolist(),
        correction_intercept=float(model.intercept_), training_station_days=int(use.sum()),
        training_dates=int(dates.nunique()),
    )
    return supported[predict], probability, correction, artifact


def variants(data, design, y, lag, fit, valid, threshold, chosen=None):
    current = design.forecast[valid].to_numpy()
    out = {'regional_catboost':current}
    artifact = None
    for margin in SURPRISES:
        labels = {f'risk_{int(margin)}_prob_{q:g}': ('prob',q) for q in (8.,16.,24.)}
        labels.update({f'risk_{int(margin)}_residual_{s:g}': ('residual',s) for s in INTENSITIES})
        labels.update({f'risk_{int(margin)}_signed_{s:g}': ('signed',s) for s in (.50,.85)})
        if chosen is not None:
            labels = {name:recipe for name,recipe in labels.items() if name==chosen}
        if not labels:
            continue
        risk, fall, residual, artifact = fit_risk_matrix(data, design, y, lag, fit, valid, threshold, margin)
        gas_decrease = np.maximum(0., -design.metro_CCO_daily_change[valid].fillna(0).to_numpy())
        direction_strength = np.clip((fall-.30)/.70, 0., 1.)
        for name, (strategy, amount) in labels.items():
            if strategy == 'prob':
                adjustment = -amount*direction_strength
            elif strategy == 'residual':
                adjustment = amount*np.clip(residual,-40.,0.)*direction_strength
            else:
                adjustment = amount*np.clip(residual,-40.,20.)
                adjustment *= np.where(adjustment<0, .5+.5*direction_strength, .5)
            # Recent CO declines support a stronger learned downward correction.
            adjustment = np.where(adjustment<0, adjustment*(.65+.35*np.clip(gas_decrease/.22,0.,1.)), adjustment)
            out[name] = np.maximum(0., current+np.where(risk, adjustment, 0.))
    if chosen is not None:
        return out[chosen], artifact
    return out


def score(data, lag, y, valid, forecast, threshold, state):
    truth = y[valid]
    errors = forecast-truth
    change = truth-lag[valid]
    dates = data.Date[valid].to_numpy()
    high = truth >= threshold
    fall = high & (change < -30)
    rise = high & (change > 70)
    high_lag = lag[valid]>=threshold+30
    def daily_mae(keep):
        frame = pd.DataFrame(dict(date=dates[keep], e=np.abs(errors[keep])))
        return frame.groupby('date').e.mean().mean()
    return dict(
        RMSE=np.sqrt(np.mean(errors**2)), MAE=np.abs(errors).mean(), bias=errors.mean(),
        P90_RMSE=np.sqrt(np.mean(errors[high]**2)), P90_bias=errors[high].mean(),
        rise_day_MAE=daily_mae(rise), fall_day_MAE=daily_mae(fall),
        high_lag_fall_MAE=daily_mae(high_lag & (change < -30)),
        high_lag_other_MAE=daily_mae(high_lag & (change >= -30)),
        low1_bias=errors[state==2].mean(), low2_bias=errors[state==4].mean(),
    )


def select_earlier(data, design, y, lag):
    history = []
    for year in YEARS:
        previous = data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
        fit = previous & design.forecast.notna().to_numpy()
        valid = dates_in_year(data, year)
        assert data.Date[fit].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
        threshold = np.quantile(y[previous], .9)
        state = states_at_cutoff(data, previous)[valid]
        for name, prediction in variants(data, design, y, lag, fit, valid, threshold).items():
            history.append(dict(candidate=name, year=year, **score(data, lag, y, valid, prediction, threshold, state)))
    explicit = pd.DataFrame(history)
    ranking = explicit.groupby('candidate').mean(numeric_only=True).drop(columns='year')
    ranking['fall_objective'] = .7*ranking.fall_day_MAE+.3*ranking.high_lag_fall_MAE
    assert np.isfinite(ranking.to_numpy()).all()
    baseline = ranking.loc['regional_catboost']
    acceptable = ranking[
        ranking.RMSE.le(baseline.RMSE+.10) &
        ranking.MAE.le(baseline.MAE+.06) &
        ranking.P90_RMSE.le(baseline.P90_RMSE+.50) &
        ranking.rise_day_MAE.le(baseline.rise_day_MAE+.75) &
        ranking.high_lag_other_MAE.le(baseline.high_lag_other_MAE+.75) &
        ranking.low1_bias.abs().le(abs(baseline.low1_bias)+.15) &
        ranking.low2_bias.abs().le(abs(baseline.low2_bias)+.15)
    ]
    chosen = acceptable.sort_values(['fall_objective','RMSE']).index[0]
    return explicit, ranking, chosen


def run_correction(data, features, forecast):
    layout = decline_inputs(features, forecast)
    y = data.CPM.to_numpy(dtype=float)
    lag = features.hist_CPM_lag1.to_numpy(dtype=float)
    protocol = dict(
        selection_years=YEARS, historical_forecast_years=OOF_YEARS,
        objective='Weighted date-MAE 70% for P90 observations falling more than 30, '
                  '30% for all falls >30 after yesterday PM reaches training P90+30.',
        training_support='Previous observed station PM at least past P90 plus candidate margin.',
        guards='Relative to regional CatBoost: overall RMSE +0.10, MAE +0.06, '
               'P90 RMSE +0.50, rise and other high-lag date MAE +0.75, two low biases +0.15.',
        inputs=layout.columns.tolist(), validation='Previously used 2023-03 through 2025-02 historical comparison.',
    )
    (RAW/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    evidence, candidates, chosen = select_earlier(data, layout, y, lag)
    evidence.to_csv(REPORT/'第六轮_回落修正_逐年选参.csv',index=False,encoding='utf-8-sig')
    candidates.to_csv(REPORT/'第六轮_回落修正_候选.csv',encoding='utf-8-sig')
    print('训练期锁定', chosen, flush=True)
    print(candidates.loc[['regional_catboost',chosen]].round(4).to_string(), flush=True)

    frame = pd.read_csv(REGIONAL/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    frame = frame[[*KEYS,'state','custom_year','get_season','best_new_overall']]
    frame = frame.rename(columns={'best_new_overall':'regional_catboost'})
    past = data.Date.lt(TEST_START).to_numpy()
    fit = past & np.isfinite(forecast)
    valid = ~past
    assert len(frame) == valid.sum() == 7304
    pd.testing.assert_frame_equal(frame[KEYS], data.loc[valid,KEYS].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(states_at_cutoff(data, past)[valid], frame.state)
    final_forecast = forecast.copy()
    final_forecast[valid] = frame.regional_catboost
    final_design = decline_inputs(features, final_forecast)
    threshold = np.quantile(y[past], .9)
    output, artifact = variants(data, final_design, y, lag, fit, valid, threshold, chosen)
    rebuilt, _ = variants(data, final_design, y, lag, fit, valid, threshold, chosen)
    np.testing.assert_array_equal(output, rebuilt)
    frame['decline_correction'] = output
    frame.to_csv(RAW/'predictions.csv',index=False,encoding='utf-8-sig')
    (RAW/'decline_correction.json').write_text(json.dumps(dict(
        selected=chosen, fitted=artifact, threshold=threshold, rows=len(frame),
        repeated_fit_max_error=float(np.max(np.abs(output-rebuilt))),
    ),indent=2),encoding='utf-8')
    metrics = bootstrap_scores(frame, OUTER_NAMES, threshold)
    metrics.to_csv(REPORT/'第六轮_回落修正_同样本验证.csv',index=False,encoding='utf-8-sig')
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False),flush=True)
    for name in OUTER_NAMES:
        print(name, score(data, lag, y, valid, frame[name].to_numpy(), threshold, frame.state.to_numpy()), flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    _, _, sets = input_design(data, weather)
    settings = pd.read_csv(REGIONAL/'frozen_candidates.csv').set_index('model').loc['best_new_overall']
    features, ridge = sets[REGIONAL_RECIPES[settings.recipe].short_changes]
    forecast = general_forecasts(data, features, ridge, settings)
    if '--foundation-only' in sys.argv:
        return
    run_correction(data, features, forecast)


if __name__ == '__main__':
    main()
