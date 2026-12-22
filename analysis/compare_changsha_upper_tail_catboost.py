"""A small time-ordered test of CatBoost upper-tail supplements to the sixth round."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from compare_changsha_catboost_dynamics import (
    CatBoostRegressor, Pool, fit_anchor, input_design, json, np, pd, prepare, replay_ridge, transform,
)
from refine_changsha_decline_risk import (
    DEST, KEYS, OOF_YEARS, RAW as SIXTH, TEST_START, YEARS, bootstrap_scores, dates_in_year,
    decline_inputs, score as score_decline, states_at_cutoff, variants,
)

OUTPUT = DEST/'seventh_round_catboost'
BASE = 'decline_correction'
CHECKPOINTS = (440, 760, 1050)
GATES = ('forecast', 'gas_supported')
SHARES = (.50, .80, 1.0)
CAP = 55.


@dataclass(frozen=True)
class TailRecipe:
    power: float
    loss: str
    peak_weight: float
    rise_weight: float


RECIPES = {
    'power_weighted': TailRecipe(.8, 'RMSE', 1.65, 2.15),
    'raw_quantile75': TailRecipe(1., 'Quantile:alpha=0.75', 1., 1.),
}


def earlier_regional_archive(data):
    prediction = np.full(len(data), np.nan)
    for year in OOF_YEARS:
        valid = dates_in_year(data, year)
        with np.load(SIXTH/f'base_oof_{year}.npz', allow_pickle=False) as old:
            np.testing.assert_array_equal(data.source_excel_row[valid], old['ids'])
            prediction[valid] = old['prediction']
    return prediction


def fit_expert(features, ridge, truth, lag, train, recipe, rounds):
    history_y, history_lag = truth[train], lag[train]
    high = history_y >= np.quantile(history_y, .90)
    rising = high & ((history_y-history_lag)>35.)
    weights = np.where(rising, recipe.rise_weight, np.where(high, recipe.peak_weight, 1.))
    weights /= weights.mean()
    target = transform(truth, recipe.power)
    anchor_prediction, anchor = fit_anchor(features, target, train, weights, columns=ridge)
    estimator = CatBoostRegressor(
        iterations=rounds, depth=5, l2_leaf_reg=6., learning_rate=.07, random_seed=20261124,
        thread_count=3, loss_function=recipe.loss, verbose=False, allow_writing_files=False,
        bootstrap_type='Bernoulli', subsample=.85, rsm=.90, border_count=48,
    )
    estimator.fit(Pool(features.loc[train], label=(target-anchor_prediction)[train], weight=weights))
    return estimator, anchor_prediction, anchor


def expert_prediction(estimator, anchor, features, valid, recipe, rounds):
    residual = estimator.predict(features.loc[valid], ntree_end=rounds, thread_count=3)
    return np.power(np.maximum(anchor[valid]+residual, 1.),1./recipe.power)-1.


def soft_gates(features, lag, baseline, low, high):
    """Every eligibility variable is observed by day t or is model-predicted."""
    jump = np.clip((baseline-lag-5.)/35., 0., 1.)
    attach = np.clip((baseline-low)/(high-low), 0., 1.)
    modest_lag = np.isfinite(lag)&(lag<high+20.)
    gas_signal = np.maximum.reduce([
        np.clip(features[f'metro_{name}_daily_change'].fillna(0).to_numpy()/scale, 0., 1.)
        for name, scale in [('CCO', .18), ('CNO2', .25), ('CSO2', .45)]
    ])
    weather = np.clip((70.-features.Day_RH.to_numpy(dtype=float))/40., 0., 1.)
    gas_attach = np.clip((baseline-(low-12.))/(high-(low-12.)), 0., 1.)
    active = {
        'forecast': attach*jump,
        'gas_supported': gas_attach*np.maximum(jump, gas_signal*(.65+.15*weather)),
    }
    return {name: np.where(modest_lag, x, 0.) for name,x in active.items()}


def supplement(baseline, expert, gate, weight):
    adjustment = np.clip(expert-baseline, 0., CAP)*gate*weight
    assert np.isfinite(adjustment).all()
    return baseline+adjustment


def earlier_score(data, features, truth, lag, valid, prediction, threshold, states):
    main = score_decline(data, lag, truth, valid, prediction, threshold, states)
    nonfestive = features.cny_relative_day.loc[valid].abs().gt(1.).to_numpy()
    high = truth[valid] >= threshold
    errors = prediction-truth[valid]
    main['P90_RMSE_off_cny'] = np.sqrt(np.mean(errors[high & nonfestive]**2))
    return main


def historical_fold(data, features, ridge, layout, truth, lag, selected_sixth, year):
    start = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(start).to_numpy()
    valid = dates_in_year(data, year)
    fit = train & layout.forecast.notna().to_numpy()
    assert data.Date[fit].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    low, high = np.quantile(truth[train], [.70,.90])
    states = states_at_cutoff(data, train)[valid]
    baseline, _ = variants(data, layout, truth, lag, fit, valid, high, selected_sixth)
    gate = soft_gates(features.loc[valid], lag[valid], baseline, low, high)
    assert all(np.all(x[lag[valid] >= high+20.] == 0.) for x in gate.values())
    rows = []

    def keep(recipe, rounds, gate_name, weight, output):
        rows.append(dict(year=year, recipe=recipe, rounds=rounds, gate=gate_name, weight=weight,
                         **earlier_score(data, features, truth, lag, valid, output, high, states)))

    keep(BASE, 0, 'none', 0., baseline)
    for name, recipe in RECIPES.items():
        estimator, anchor, _ = fit_expert(
            features, ridge, truth, lag, train, recipe, max(CHECKPOINTS),
        )
        for rounds in CHECKPOINTS:
            expert = expert_prediction(estimator, anchor, features, valid, recipe, rounds)
            for gate_name in GATES:
                for weight in SHARES:
                    keep(name, rounds, gate_name, weight, supplement(baseline, expert, gate[gate_name], weight))
    return rows


def lock_candidates(rows):
    keys = ['recipe', 'rounds', 'gate', 'weight']
    annual = pd.DataFrame(rows).sort_values([*keys,'year'])
    grouped = annual.groupby(keys, as_index=False)
    assert grouped.size()['size'].eq(len(YEARS)).all()
    avg = grouped.mean(numeric_only=True).drop(columns='year')
    assert np.isfinite(avg.select_dtypes(include='number').to_numpy()).all()
    base = avg.loc[avg.recipe.eq(BASE)].iloc[0]
    trial = avg[avg.recipe.ne(BASE)]
    admissible = trial[
        trial.RMSE.le(base.RMSE+.10)
        & trial.MAE.le(base.MAE+.06)
        & trial.P90_RMSE.le(base.P90_RMSE+.50)
        & trial.P90_RMSE_off_cny.le(base.P90_RMSE_off_cny+.30)
        & trial.fall_day_MAE.le(base.fall_day_MAE+.50)
        & trial.high_lag_fall_MAE.le(base.high_lag_fall_MAE+.50)
        & trial.low1_bias.abs().le(abs(base.low1_bias)+.18)
        & trial.low2_bias.abs().le(abs(base.low2_bias)+.18)
        & trial.rise_day_MAE.lt(base.rise_day_MAE)
    ]
    picked = {}
    if len(admissible):
        picked['catboost_upper_guarded'] = admissible.sort_values(['rise_day_MAE','P90_RMSE','RMSE']).iloc[0]
    return annual, avg, base, picked


def event_sensitivity(table, excess, threshold, lag, names):
    truth = table.CPM.to_numpy(dtype=float)
    change = truth-lag
    peak = truth >= threshold
    cohorts = {
        'P90': peak,
        'P90_off_cny_1': peak & (np.abs(excess)>1.),
        'P90_off_cny_3': peak & (np.abs(excess)>3.),
        'peak_rise_above_70': peak & (change>70.),
        'peak_rise_off_cny_1': peak & (change>70.) & (np.abs(excess)>1.),
        'peak_decline_above_30': peak & (change< -30.),
        'yesterday_high_then_decline_above_30': (lag>=threshold+30.) & (change< -30.),
        'observed_200_or_higher': truth>=200.,
    }
    stats = []
    for label, keep in cohorts.items():
        baseline = table[BASE].to_numpy(dtype=float)[keep]-truth[keep]
        for name in names:
            error = table[name].to_numpy(dtype=float)[keep]-truth[keep]
            daily = pd.DataFrame(dict(
                date=table.Date[keep], loss=np.abs(error), gain=np.abs(baseline)-np.abs(error),
            )).groupby('date').mean()
            assert len(daily)>0
            rng = np.random.default_rng(20261125)
            weights = rng.integers(len(daily),size=(2000,len(daily)))
            lo,hi = np.quantile(daily.gain.to_numpy()[weights].mean(axis=1), [.025,.975])
            stats.append(dict(scope=label, model=name, records=int(keep.sum()),dates=len(daily),
                              RMSE=np.sqrt(np.mean(error**2)),bias=error.mean(),date_MAE=daily.loss.mean(),
                              date_MAE_gain_lo=lo,date_MAE_gain_hi=hi))
    return pd.DataFrame(stats)


def final_comparison(data, features, ridge, forecast, truth, lag, selected_sixth, picked):
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    frame = pd.read_csv(SIXTH/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    assert len(frame) == int(valid.sum()) == 7304
    pd.testing.assert_frame_equal(frame[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(states_at_cutoff(data, train)[valid], frame.state)
    low, high = np.quantile(truth[train],[.70,.90])
    last_prediction = forecast.copy()
    last_prediction[valid] = frame.regional_catboost
    final_layout = decline_inputs(features, last_prediction)
    fitted_sixth, _ = variants(data, final_layout, truth, lag, train & np.isfinite(forecast), valid, high, selected_sixth)
    np.testing.assert_allclose(fitted_sixth, frame[BASE], rtol=0, atol=1e-10)
    baseline = frame[BASE].to_numpy(dtype=float)
    gates = soft_gates(features.loc[valid],lag[valid],baseline,low,high)
    replay = {}
    for name, row in picked.items():
        recipe = RECIPES[row.recipe]
        rounds = int(row.rounds)
        estimator, offset, anchor = fit_expert(features,ridge,truth,lag,train,recipe,rounds)
        fitted = expert_prediction(estimator,offset,features,valid,recipe,rounds)
        frame[name] = supplement(baseline,fitted,gates[row.gate],row.weight)
        path = OUTPUT/f'{row.recipe}_{rounds}.cbm'
        descriptor = OUTPUT/f'{row.recipe}_{rounds}_ridge.json'
        estimator.save_model(str(path))
        descriptor.write_text(json.dumps(dict(ridge=anchor, columns=features.columns.tolist()), indent=2),encoding='utf-8')
        restored = CatBoostRegressor()
        restored.load_model(str(path))
        retained = json.loads(descriptor.read_text('utf-8'))
        inputs = features.loc[valid,retained['columns']]
        linear = replay_ridge(inputs,retained['ridge'])
        expert = np.power(np.maximum(linear+restored.predict(inputs,thread_count=3),1.),1./recipe.power)-1.
        reconstructed = supplement(baseline,expert,gates[row.gate],row.weight)
        np.testing.assert_allclose(reconstructed,frame[name],rtol=0,atol=1e-10)
        replay[name] = dict(records=len(frame), rows_adjusted=int((reconstructed>baseline).sum()),
                            maximum_replay_difference=float(np.max(np.abs(reconstructed-frame[name]))))
    names = [BASE,*picked]
    scores = bootstrap_scores(frame,names,high)
    cny = features.cny_relative_day[valid].to_numpy()
    filtered = frame.loc[np.abs(cny)>1.].reset_index(drop=True)
    holiday_scores = bootstrap_scores(filtered,names,high)
    events = event_sensitivity(frame,cny,high,lag[valid],names)
    frame.to_csv(OUTPUT/'predictions.csv',index=False,encoding='utf-8-sig')
    scores.to_csv(OUTPUT/'scores.csv',index=False,encoding='utf-8-sig')
    holiday_scores.to_csv(OUTPUT/'scores_off_cny_1.csv',index=False,encoding='utf-8-sig')
    events.to_csv(OUTPUT/'event_sensitivity.csv',index=False,encoding='utf-8-sig')
    (OUTPUT/'replay_verification.json').write_text(json.dumps(replay,indent=2),encoding='utf-8')
    print(scores.round(4).to_string(index=False),flush=True)
    print(events.round(4).to_string(index=False),flush=True)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    data,weather,*_ = prepare()
    _,_,sets = input_design(data,weather)
    features,ridge = sets[True]
    assert {'CPM','state','Regime_code'}.isdisjoint(features.columns)
    truth = data.CPM.to_numpy(dtype=float)
    lag = features.hist_CPM_lag1.to_numpy(dtype=float)
    regional = earlier_regional_archive(data)
    layout = decline_inputs(features,regional)
    selected_sixth = json.loads((SIXTH/'decline_correction.json').read_text('utf-8'))['selected']
    protocol = dict(
        selection_years=YEARS, archived_OOF_years=OOF_YEARS, fixed_comparison=str(TEST_START.date()),
        recipes={name:asdict(recipe) for name,recipe in RECIPES.items()}, rounds=CHECKPOINTS,
        gates=GATES, shares=SHARES, positive_adjustment_cap=CAP, reference=selected_sixth,
        objective='Minimum average annual date-balanced MAE on P90 station days that rose by more than 70.',
        guards='Compared with frozen baseline: RMSE +0.10, MAE +0.06, P90 RMSE +0.50, '
               'P90 RMSE outside CNY±1 +0.30, two decline date MAE +0.50, two low-scenario absolute bias +0.18.',
        gate_timing='Baseline forecast, yesterday PM, same-day RH and metro gas changes only. '
                    'Raise only, with no adjustment if yesterday PM is missing or at least past P90 + 20.',
    )
    (OUTPUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(historical_fold,data,features,ridge,layout,truth,lag,selected_sixth,year)
                for year in YEARS]
        for done, job in enumerate(as_completed(jobs),1):
            rows.extend(job.result())
            print(f'Earlier fold complete {done}/{len(YEARS)}',flush=True)
    annual, avg, base, picked = lock_candidates(rows)
    annual.to_csv(OUTPUT/'historical_yearly_scores.csv',index=False,encoding='utf-8-sig')
    avg.to_csv(OUTPUT/'candidate_cv.csv',index=False,encoding='utf-8-sig')
    frozen = pd.DataFrame([dict(model=name,**row.to_dict()) for name,row in {BASE:base,**picked}.items()])
    frozen.to_csv(OUTPUT/'frozen_candidates.csv',index=False,encoding='utf-8-sig')
    print(frozen.round(4).to_string(index=False),flush=True)
    final_comparison(data,features,ridge,regional,truth,lag,selected_sixth,picked)


if __name__ == '__main__':
    main()
