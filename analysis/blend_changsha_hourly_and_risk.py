"""Preserve high-risk predictions while testing where the new hourly model helps."""
from concurrent.futures import ThreadPoolExecutor

from compare_changsha_hourly_sequences import (
    BASE, CITY, CatBoostRegressor, FESTIVALS, ORIGINAL, OUT as HOURLY, RECIPES, REPORT, TEST_START,
    YEARS, bootstrap_scores, choices_for, daily_hypothesis, dates_in_year, earlier_reference, estimate,
    fit, historical_risk, input_design, json, np, pd, prepare, replay_ridge, route_features, scores,
    threadpool_limits,
)


OUT = HOURLY.with_name('twelfth_protected_blend')
MODEL = 'protected_hourly_sequence'
COHORT = pd.concat([FESTIVALS + pd.Timedelta(days=i) for i in (-1,0,1)])
RULES = {
    'hourly_sequence': ('none', 1., False),
    'city_event': ('risk', .12, False),
    'city_event_and_calendar': ('risk', .12, True),
    'high_state': ('concentration', .85, False),
    'high_state_and_calendar': ('concentration', .85, True),
    'high_state_lower_only': ('negative', .85, False),
    'high_current_or_city_event': ('combined', .95, False),
    'high_current_or_city_event_and_calendar': ('combined', .95, True),
}


def blend(old, local, probability, lag, upper, p70, dates, rule):
    tag, level, festival = RULES[rule]
    correction = local - old
    if tag == 'none':
        return local
    if tag == 'risk':
        protect = np.clip((probability-.055)/(level-.055), 0., 1.)
    else:
        context = np.maximum(old, np.nan_to_num(lag, nan=0.)) if tag != 'combined' else old
        protect = np.clip((context - .75*p70)/(level*upper-.75*p70), 0., 1.)
        if tag == 'combined':
            protect = np.maximum(protect, np.clip((probability-.06)/.09, 0., 1.))
        if tag == 'negative':
            protect *= correction < 0.
    if festival:
        protect = np.maximum(protect, dates.isin(COHORT).to_numpy(dtype=float))
    return old + (1.-protect)*correction


def historical(data, design, x, cols, config, city_config, base, risk, year):
    cutoff = pd.Timestamp(year,3,1)
    train = data.Date.lt(cutoff).to_numpy()
    valid = dates_in_year(data,year)
    assert data.Date[train].max() < data.Date[valid].min() < TEST_START
    p70, p90 = np.quantile(data.CPM[train], [.7,.9])
    probs = risk[valid].to_numpy()
    old = route_features(base[valid].to_numpy(), probs, p90, city_config.floor, city_config.amount, city_config['mode'])
    recipe, step = RECIPES[config.recipe], int(config.step)
    model, anchor, _ = fit(data,x,cols,train,recipe,step)
    local = old+config.share*(estimate(model,anchor,x,valid,recipe,step)-old)
    lag = design.hist_CPM_lag1[valid].to_numpy()
    tests = {key:blend(old,local,probs,lag,p90,p70,data.Date[valid],key) for key in RULES}
    tests[CITY] = old
    return [dict(year=year, rule=key, **scores(data,design,valid,train,pred,p90)) for key,pred in tests.items()]


def lock(annual):
    average = annual.groupby('rule').mean(numeric_only=True).drop(columns='year')
    base = average.loc[CITY]
    mean_old = pd.read_csv(HOURLY/'frozen_candidates.csv').set_index('model').loc['hourly_sequence']
    for name in ('RMSE','MAE','P90_RMSE','rise_date_MAE','fall_date_MAE'):
        np.testing.assert_allclose(average.at['hourly_sequence',name],mean_old[name],rtol=0,atol=1e-10)
    average['passes'] = (average.RMSE.le(base.RMSE) & average.MAE.le(base.MAE+.03)
                        & average.P90_RMSE.le(base.P90_RMSE+.10)
                        & average.ordinary_P90_RMSE.le(base.ordinary_P90_RMSE+.10)
                        & average.rise_date_MAE.le(base.rise_date_MAE+.50)
                        & average.fall_date_MAE.le(base.fall_date_MAE+.45))
    average['score'] = average.RMSE+.10*average.rise_date_MAE+.045*average.P90_RMSE
    protected = average.drop(index=[CITY,'hourly_sequence'])
    best = protected.sort_values(['passes','score'],ascending=[False,True]).index[0]
    return best, average


def final(data, design, x, chosen):
    valid = data.Date.ge(TEST_START).to_numpy()
    frame = pd.read_csv(HOURLY/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    p70, p90 = np.quantile(data.CPM[~valid], [.7,.9])
    y = frame[CITY].to_numpy()
    local = frame.hourly_sequence.to_numpy()
    risk = frame.jump_probability.to_numpy()
    lag = design.hist_CPM_lag1[valid].to_numpy()
    frame[MODEL] = blend(y,local,risk,lag,p90,p70,frame.Date,chosen)
    path = OUT/'protocol.json'
    path.write_text(json.dumps(dict(rule=chosen, rule_configuration=RULES[chosen], p70=p70, p90=p90,
                                    early_years=YEARS, common_rows=len(frame)),indent=2),encoding='utf-8')
    meta = json.loads((HOURLY/'hourly_sequence.json').read_text('utf-8'))
    model = CatBoostRegressor()
    model.load_model(str(HOURLY/'hourly_sequence.cbm'))
    full = x.loc[valid]
    raw = np.maximum(1., model.predict(full,thread_count=3) + replay_ridge(full,meta['anchor']))
    local_replayed = y+meta['blend']*(raw**(1/meta['recipe']['power'])-1.-y)
    replay = blend(y,local_replayed,risk,lag,p90,p70,frame.Date,json.loads(path.read_text('utf-8'))['rule'])
    np.testing.assert_allclose(replay,frame[MODEL],rtol=0,atol=1e-10)
    (OUT/'replay_verification.json').write_text(json.dumps(dict(max_replay_diff=float(np.abs(replay-frame[MODEL]).max()),
                                                            n=len(frame)),indent=2),encoding='utf-8')
    frame.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    names = [CITY,'hourly_sequence',MODEL]
    out = bootstrap_scores(frame,names,p90)
    out.to_csv(REPORT/'第十二轮_分情景加权_同样本验证.csv',index=False,encoding='utf-8-sig')
    print(out[out.scope.isin(['全部','训练期P90以上'])].round(6).to_string(index=False),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,weather,*_ = prepare()
    _,_,designs = input_design(data,weather)
    design,ridge = designs[True]
    x,cols = choices_for(design,daily_hypothesis(data),ridge)[True]
    config = pd.read_csv(HOURLY/'frozen_candidates.csv').set_index('model').loc['hourly_sequence']
    city_config = pd.read_csv(ORIGINAL/'locked_candidate.csv').iloc[0]
    base = earlier_reference(data,design)
    lag = design.hist_CPM_lag1.to_numpy()
    risk,_,_ = historical_risk(data,design,lag,city_config)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(historical,data,design,x,cols,config,city_config,base,risk,year) for year in YEARS]
        annual = pd.DataFrame([record for job in jobs for record in job.result()])
    chosen,average = lock(annual)
    annual.to_csv(REPORT/'第十二轮_分情景加权_逐年验证.csv',index=False,encoding='utf-8-sig')
    average.to_csv(REPORT/'第十二轮_分情景加权_候选汇总.csv',encoding='utf-8-sig')
    print('先期冻结',chosen,average.loc[[CITY,chosen]].round(5).to_string(),flush=True)
    final(data,design,x,chosen)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
