"""Out-of-fold calibration of the frozen Changsha CatBoost and XGBoost forecasts."""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from optimize_changsha_peak_days import (
    DEST, KEYS, PAPER, RAW as FOURTH, TEST_START, YEARS, PeakRecipe,
    add_peak_features, bootstrap_scores, build_design, combine, fit_specialist, json,
    np, pd, predict, prepare, states_at_cutoff, xgb,
)
from compare_changsha_catboost_peaks import (
    XGB_RECIPE, cat_predict, fit_catboost,
)
from refine_changsha_pollution_model import fit_anchor
from balance_changsha_pollution_model import fit_candidate

RAW = DEST / 'fifth_round'
REPORT = PAPER / '第五轮优化'
CAT = DEST / 'fourth_round_catboost' / 'extended'
OOF_YEARS = (2017, 2018, *YEARS)
FOUNDATIONS = ['catboost', 'xgb_peak']
META_RECIPES = (
    ('ridge', 0, 0, 1.), ('ridge', 0, 0, 2.),
    ('tree', 2, 60, 1.), ('tree', 2, 160, 1.), ('tree', 2, 160, 2.),
    ('tree', 3, 100, 1.), ('tree', 3, 160, 2.),
)


def dates_in_year(data, year):
    start = pd.Timestamp(year, 3, 1)
    end = pd.Timestamp(year+1, 3, 1)
    return (data.Date.ge(start) & data.Date.lt(end)).to_numpy()


def train_foundations(data, existing, expanded, ridge, expanded_ridge, year):
    cutoff = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(cutoff).to_numpy()
    valid = dates_in_year(data, year)
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    ids = data.source_excel_row[valid].to_numpy()
    path = RAW / f'oof_{year}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache['ids'], ids)
            return year, {name: cache[name] for name in FOUNDATIONS}

    cat, offset, _ = fit_catboost(data, existing, ridge, train, 'power065', 1000)
    cat_pred = cat_predict(cat, offset, existing, valid, 'power065', 1000)
    columns = existing.columns.tolist()
    baseline, center, _ = fit_candidate(
        data, existing, columns, ridge, XGB_RECIPE, train, states_at_cutoff(data, train), 850,
    )
    balanced = predict(baseline, center, existing, columns, valid, .65, 850)
    config = json.loads((FOURTH/'peak.json').read_text('utf-8'))
    architecture = PeakRecipe(**config['architecture'])
    locked = config['selection']
    rounds = int(locked['rounds'])
    assert architecture.extended and locked['reference'] == 'balanced'
    columns = config['tree_columns']
    tree, offset, _ = fit_specialist(data, expanded, columns, expanded_ridge, architecture, train, rounds)
    peak_pred = predict(tree, offset, expanded, columns, valid, architecture.power, rounds)
    lower, upper = np.quantile(data.CPM[train], [.7, .9])
    local = combine(balanced, peak_pred, locked['mode'], locked['strength'], lower, upper)
    bundle = {'catboost': cat_pred, 'xgb_peak': local}
    np.savez_compressed(path.with_suffix('.partial.npz'), ids=ids, **bundle)
    path.with_suffix('.partial.npz').replace(path)
    return year, bundle


def foundations(data, existing, expanded, ridge, expanded_ridge):
    res = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train_foundations, data, existing, expanded, ridge, expanded_ridge, year)
                for year in OOF_YEARS]
        for job in as_completed(jobs):
            year, scores = job.result()
            res[year] = scores
            print(f'历史预测复现 {year}–{year+1}', flush=True)
    y = data.CPM.to_numpy(dtype=float)
    metrics = {}
    for name in FOUNDATIONS:
        rmse = [np.sqrt(np.mean((res[year][name]-y[dates_in_year(data, year)])**2)) for year in YEARS]
        metrics[name] = np.mean(rmse)
    benchmark = pd.read_csv(CAT/'frozen_candidates.csv').set_index('model')
    np.testing.assert_allclose(metrics['catboost'], benchmark.loc['catboost_best_standalone','RMSE'], atol=1e-6)
    xgb_bench = json.loads((FOURTH/'peak.json').read_text('utf-8'))['selection']['RMSE']
    np.testing.assert_allclose(metrics['xgb_peak'], xgb_bench, atol=1e-6)
    print('与已锁定的 2019–2022 年基础模型指标对齐', metrics, flush=True)
    return res


def assemble(data, expanded, historical):
    old_cat = pd.read_csv(CAT/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    old_peak = pd.read_csv(FOURTH/'逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    pd.testing.assert_frame_equal(old_cat[KEYS], old_peak[KEYS], check_exact=True)
    fixed = data.Date.ge(TEST_START).to_numpy()
    pd.testing.assert_frame_equal(old_cat[KEYS], data.loc[fixed, KEYS].reset_index(drop=True), check_dtype=False)
    assert len(old_cat) == int(fixed.sum()) == 7304
    forecast = pd.DataFrame(index=data.index, columns=FOUNDATIONS, dtype=float)
    for year, values in historical.items():
        at = dates_in_year(data, year)
        forecast.loc[at, FOUNDATIONS] = np.column_stack([values[name] for name in FOUNDATIONS])
    forecast.loc[fixed, FOUNDATIONS] = np.column_stack([old_cat.catboost_best_standalone, old_peak.peak])
    assert np.isfinite(forecast.loc[data.Date.ge(pd.Timestamp(2017,3,1)), FOUNDATIONS]).all().all()

    subset = ['hist_CPM_lag1','hist_CPM_mean_prev3','other_sites_pm_lag1','pm_previous_day_change',
              'city_CCO_relative_to_prior_week','city_CSO2_relative_to_prior_week',
              'city_CNO2_relative_to_prior_week','local_vs_other_CCO','local_vs_other_CSO2',
              'city_SO2_anomaly_cny_eve','Day_RH','Day_BLH','ws10','delta_Day_BLH']
    context = expanded[subset].join(forecast)
    context['specialist_minus_catboost'] = context.xgb_peak-context.catboost
    context['estimate_minus_yesterday'] = context.catboost-context.hist_CPM_lag1
    context['yesterday_minus_prior_three'] = context.hist_CPM_lag1-context.hist_CPM_mean_prev3
    calendar = pd.date_range(data.Date.min(), data.Date.max())
    daily = data.groupby('Date')[['CCO','CNO2','CSO2','Day_SLP']].median().reindex(calendar)
    for name in ['CCO','CNO2','CSO2']:
        log = np.log1p(daily[name].clip(lower=0))
        context[f'city_{name}_daily_log_change'] = log.diff().reindex(data.Date).to_numpy()
    context['city_pressure_change'] = daily.Day_SLP.diff().reindex(data.Date).to_numpy()
    context['gas_drop_after_high'] = (
        np.maximum(0.,-context.city_CCO_daily_log_change)*context.hist_CPM_lag1
    )
    assert context.index.equals(data.index)
    return context, old_cat[[*KEYS,'state','custom_year','get_season']].copy()


def meta_estimator(data, context, train, valid, recipe, cutoff):
    method, depth, rounds, event_weight = recipe
    actual = data.CPM.to_numpy(dtype=float)
    current = context.catboost.to_numpy()
    lag = context.hist_CPM_lag1.to_numpy()
    delta = actual-lag
    event = ((actual >= cutoff) & (delta > 70)) | ((lag >= cutoff+30) & (delta < -30))
    w = np.where(event[train], event_weight, 1.)
    w /= w.mean()
    residual = actual-current
    columns = context.columns.tolist()
    if method == 'ridge':
        change, artifact = fit_anchor(context, residual, train, w, columns=columns)
        return change[valid], artifact
    params = dict(objective='reg:squarederror', tree_method='hist', max_depth=depth, eta=.05,
                  min_child_weight=35, reg_lambda=8., subsample=.9, colsample_bytree=.9,
                  random_state=20261125, nthread=2)
    matrix = xgb.DMatrix(context.loc[train], label=residual[train], weight=w, nthread=2)
    model = xgb.train(params, matrix, num_boost_round=rounds)
    result = model.predict(xgb.DMatrix(context.loc[valid], nthread=2)).astype(float)
    return result, model


def gate_outputs(context, valid, cutoff):
    row = context.loc[valid]
    cat = row.catboost.to_numpy()
    peak = row.xgb_peak.to_numpy()
    difference = peak-cat
    high_estimate = np.clip((cat-.60*cutoff)/(.40*cutoff), 0., 1.)
    lag = row.hist_CPM_lag1.to_numpy()
    co = np.nan_to_num(row.city_CCO_daily_log_change.to_numpy(), nan=0.)
    high_lag = np.clip((np.nan_to_num(lag,nan=0.)-cutoff)/40.,0.,1.)
    decline = high_lag*np.clip(-co/.22,0.,1.)
    rise = np.clip((co+.02)/.18,0.,1.)
    damping = np.where(difference>0, .35+.65*rise*(1.-decline), 1.)
    candidates = {'catboost':cat, 'fourth_xgb_peak':peak,
                  'blend_25':cat+.25*difference,
                  'co_gate':cat+.55*high_estimate*damping*difference}
    for cut in (8,16):
        candidates[f'co_gate_damp_{cut}'] = np.maximum(0., candidates['co_gate']-cut*decline*high_estimate)
    return candidates


def forecasts(data, context, train, valid, cutoff, selected=None):
    available = gate_outputs(context, valid, cutoff)
    reference = available['catboost']
    artifact = None
    for recipe in META_RECIPES:
        method, depth, rounds, event_weight = recipe
        label = f'{method}_{depth}_{rounds}_{event_weight:g}'
        blends = (.50, 1.)
        if selected is not None:
            blends = tuple(s for s in blends if selected == f'{label}_{s:g}')
        if not blends:
            continue
        change, artifact = meta_estimator(data, context, train, valid, recipe, cutoff)
        bound = np.maximum(8., .30*reference)
        adjustment = np.clip(change, -bound, bound)
        for strength in blends:
            available[f'{label}_{strength:g}'] = np.maximum(0., reference+strength*adjustment)
    if selected is not None:
        return available[selected], artifact
    return available


def assess(data, context, valid, output, threshold, states):
    y = data.CPM[valid].to_numpy(dtype=float)
    lag = context.hist_CPM_lag1[valid].to_numpy(dtype=float)
    dates = data.Date[valid].to_numpy()
    errors = output-y
    high = y >= threshold
    rise = high & (y-lag > 70)
    fall = high & (y-lag < -30)
    risk = (lag >= threshold+30) & (y-lag < -30)
    def day_mae(mask):
        measure = pd.DataFrame({'date':dates[mask], 'abs_error':np.abs(errors[mask])})
        return measure.groupby('date').abs_error.mean().mean()
    return dict(
        RMSE=np.sqrt(np.mean(errors**2)), MAE=np.mean(np.abs(errors)),
        peak_RMSE=np.sqrt(np.mean(errors[high]**2)), peak_bias=np.mean(errors[high]),
        rise_day_MAE=day_mae(rise), fall_day_MAE=day_mae(fall), high_lag_fall_day_MAE=day_mae(risk),
        low1_bias=errors[states==2].mean(), low2_bias=errors[states==4].mean(),
    )


def choose(data, context):
    rows = []
    for year in YEARS:
        cutoff = pd.Timestamp(year,3,1)
        past = data.Date.lt(cutoff).to_numpy()
        fit = past & context.catboost.notna().to_numpy()
        valid = dates_in_year(data, year)
        assert data.Date[fit].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
        assert np.array_equal(fit, past & data.Date.ge(pd.Timestamp(OOF_YEARS[0],3,1)).to_numpy())
        q90 = np.quantile(data.CPM[past], .9)
        states = states_at_cutoff(data, past)[valid]
        for name, value in forecasts(data, context, fit, valid, q90).items():
            rows.append(dict(model=name, year=year, **assess(data, context, valid, value, q90, states)))
    evidence = pd.DataFrame(rows)
    avg = evidence.groupby('model').mean(numeric_only=True).drop(columns='year')
    assert np.isfinite(avg.to_numpy()).all()
    avg['change_error'] = .4*avg.rise_day_MAE+.4*avg.fall_day_MAE+.2*avg.high_lag_fall_day_MAE
    base = avg.loc['catboost']
    pool = avg.drop(index='fourth_xgb_peak')
    allowed = pool[
        pool.RMSE.le(1.005*base.RMSE) & pool.MAE.le(1.005*base.MAE)
        & pool.low1_bias.abs().le(abs(base.low1_bias)+.20)
        & pool.low2_bias.abs().le(abs(base.low2_bias)+.20)
        & pool.peak_RMSE.le(1.015*base.peak_RMSE)
    ]
    best_rmse = allowed.sort_values(['RMSE','change_error']).index[0]
    best_change = allowed.sort_values(['change_error','RMSE']).index[0]
    return evidence, avg, {'best_overall':best_rmse, 'daily_dynamics':best_change}


def run_calibration(data, expanded, historical):
    protocol = dict(
        earlier_base_predictions=list(OOF_YEARS), selection_years=list(YEARS),
        directions='Predicted concentration, previous-day PM and same-day gas changes only.',
        outcome_eval='High rise >70 and high fall <-30 evaluated by date-mean MAE. '
                     'Also evaluate true declines with previous PM at least train P90+30.',
        selection='Overall RMSE or 40/40/20 date-mean change error. Relative to CatBoost: '
                  'overall RMSE/MAE <=100.5%, high RMSE <=101.5%, both low bias magnitudes within +0.20.',
        candidate_recipes=META_RECIPES,
        reporting='The repeatedly used 2023–25 historical holdout is accessed only for comparison.',
    )
    (RAW/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    context, frame = assemble(data, expanded, historical)
    evidence, summary, selections = choose(data, context)
    evidence.to_csv(REPORT/'第五轮_历史逐年_修正模型.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(REPORT/'第五轮_历史汇总_修正模型.csv', encoding='utf-8-sig')
    pd.DataFrame([dict(label=label, selected=name, **summary.loc[name].to_dict())
                  for label,name in selections.items()]).to_csv(
        REPORT/'第五轮_锁定方案_修正模型.csv', index=False, encoding='utf-8-sig',
    )
    print('训练期方案', selections, flush=True)
    past = data.Date.lt(TEST_START).to_numpy()
    fit = past & context.catboost.notna().to_numpy()
    valid = ~past
    cutoff = np.quantile(data.CPM[past], .9)
    frame['catboost'] = context.catboost[valid].to_numpy()
    frame['fourth_xgb_peak'] = context.xgb_peak[valid].to_numpy()
    for label, selected in selections.items():
        output, artifact = forecasts(data, context, fit, valid, cutoff, selected)
        rebuilt, _ = forecasts(data, context, fit, valid, cutoff, selected)
        np.testing.assert_array_equal(output, rebuilt)
        frame[label] = output
        if isinstance(artifact, xgb.Booster):
            artifact.save_model(RAW/f'{label}.ubj')
            artifact = {'tree': f'{label}.ubj', 'columns': context.columns.tolist()}
        (RAW/f'{label}.json').write_text(json.dumps(dict(
            selected=selected, fit_records=int(fit.sum()), q90=cutoff, model=artifact,
        ), indent=2), encoding='utf-8')
    names = ['catboost','fourth_xgb_peak',*selections]
    frame.to_csv(RAW/'predictions.csv', index=False, encoding='utf-8-sig')
    metrics = bootstrap_scores(frame, names, cutoff)
    metrics.to_csv(REPORT/'第五轮_同样本验证_修正模型.csv', index=False, encoding='utf-8-sig')
    changes = pd.DataFrame([
        dict(model=name, **assess(data, context, valid, frame[name].to_numpy(), cutoff, frame.state.to_numpy()))
        for name in names
    ])
    changes.to_csv(REPORT/'第五轮_骤升骤降_修正模型.csv', index=False, encoding='utf-8-sig')
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False), flush=True)
    print(changes.round(4).to_string(index=False), flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    existing, _, ridge = build_design(data, weather)
    expanded, expanded_ridge = add_peak_features(data, existing, ridge)
    historical = foundations(data, existing, expanded, ridge, expanded_ridge)
    if '--foundation-only' in sys.argv:
        return
    run_calibration(data, expanded, historical)


if __name__ == '__main__':
    main()
