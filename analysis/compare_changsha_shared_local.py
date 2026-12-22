"""Evaluate additive city and local CatBoost components on the same Changsha station days."""
from concurrent.futures import ThreadPoolExecutor, as_completed

from compare_changsha_catboost_dynamics import CatBoostRegressor, GASES, Pool
from optimize_changsha_adaptive_weights import (
    ARMS, DEST, KEYS, OOF_YEARS, PAPER, RAW as EIGHTH, TEST_START, YEARS, bootstrap_scores,
    dates_in_year, estimate_options, input_design, json, np, pd, prepare, scores as score_adaptive,
    states_at_cutoff, transform,
)

OUT = DEST/'ninth_round_shared'/'stable'
BASE = 'adaptive_weights'
POWER = .65
CITY_ROUNDS = 550
LOCAL_STEPS = (400, 680, 900)
BLENDS = (.25, .50, .75, 1.)
THREADS = 3
CITY_OOF_YEARS = (2016, *OOF_YEARS)
METHODS = ('joint_additive', 'out_of_time_residual')


def shared_design(data, original):
    dates = data.Date
    calendar = pd.date_range(dates.min(), dates.max())
    context = [c for c in original if c.startswith(('city_', 'metro_', 'doy', 'weekday', 'cny_'))]
    context += [
        *GASES, 'elapsed_years', 'ws10', 'wd10_sin', 'wd10_cos', 'ws500', 'wd500_sin', 'wd500_cos',
        'Day_T2m', 'Day_BLH', 'Day_RH', 'Day_SLP', 'Day_SSR', 'Day_TCC', 'Day_TP',
        'VC_proxy', 'VPD_proxy', 'lantern_calendar_window', 'new_year_calendar_window',
    ]
    same_day = original[context].groupby(dates).transform('median')
    y_by_date = data.groupby('Date').CPM
    median = y_by_date.median().reindex(calendar)
    iqr = (y_by_date.quantile(.75)-y_by_date.quantile(.25)).reindex(calendar)
    shared = same_day.assign(
        pm_all_sites_prev1=median.shift(1).reindex(dates).to_numpy(),
        pm_all_sites_prev2=median.shift(2).reindex(dates).to_numpy(),
        pm_all_sites_prev3=median.shift(3).reindex(dates).to_numpy(),
        pm_all_sites_prev7_mean=median.shift(1).rolling(7, min_periods=3).mean().reindex(dates).to_numpy(),
        pm_all_sites_prev1_iqr=iqr.shift(1).reindex(dates).to_numpy(),
    ).astype(np.float32)
    assert shared.columns.is_unique and shared.index.equals(data.index)
    return shared


def local_design(original, city):
    location_fields = [c for c in original if c.startswith(('site_', 'local_vs_other_', 'hist_CPM'))]
    station_inputs = location_fields + [
        *GASES, 'ws10','wd10_sin','wd10_cos','Day_T2m','Day_BLH','Day_RH','Day_SSR','Day_TP',
        'VC_proxy','VPD_proxy','pm_lag2','pm_lag3','pm_previous_day_change',
        'delta_Day_RH','delta_Day_BLH','delta_ws10','delta_CCO','delta_CNO2','delta_CSO2',
        'hist_CO3_lag1','pm_scaled_by_CCO_change','pm_scaled_by_CNO2_change',
        'cny_relative_day','cny_eve','cny_day0','doy_sin','doy_cos',
    ]
    contrasts = {
        f'local_minus_city_{name}': original[name]-city[name]
        for name in ['Day_RH','Day_BLH','Day_T2m','Day_SSR','ws10','VC_proxy']
    }
    contrasts['local_prev1_pm_minus_city_prev1'] = original.hist_CPM_lag1-city.pm_all_sites_prev1
    output = original[station_inputs].assign(**contrasts).astype(np.float32)
    assert output.columns.is_unique and output.index.equals(original.index)
    assert {'CPM','state','Regime_code'}.isdisjoint(output.columns)
    return output


def tree_fit(features, y, train, component, rounds):
    leaf_options = {'leaf_estimation_method': 'Gradient', 'leaf_estimation_iterations': 1} if component == 'city' else {}
    fit = CatBoostRegressor(
        iterations=rounds, depth=4 if component == 'city' else 5,
        l2_leaf_reg=6. if component == 'city' else 8.,
        learning_rate=.07, random_seed=20261124, thread_count=THREADS,
        loss_function='Huber:delta=2.8' if component == 'city' else 'RMSE',
        verbose=False, allow_writing_files=False, bootstrap_type='Bernoulli',
        subsample=.85, rsm=.9, border_count=48, **leaf_options,
    )
    fit.fit(Pool(features.loc[train], label=y[train]))
    return fit


def city_oof_fold(data, features, powered, year):
    train = data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
    valid = dates_in_year(data,year)
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    model = tree_fit(features,powered,train,'city',CITY_ROUNDS)
    original = model.predict(features,thread_count=THREADS)
    return year,original


def stage2_targets(powered, train, prediction, oof, method):
    if method == 'joint_additive':
        return train, powered-prediction
    use = train & np.isfinite(oof)
    return use, powered-oof


def predict_concentration(shared, local):
    return np.power(np.maximum(shared+local,1.), 1./POWER)-1.


def read_eighth_oof(data):
    archived = pd.DataFrame(index=data.index,columns=ARMS,dtype=float)
    for year in OOF_YEARS:
        valid = dates_in_year(data,year)
        with np.load(EIGHTH/f'arms_{year}.npz',allow_pickle=False) as old:
            np.testing.assert_array_equal(old['ids'], data.source_excel_row[valid].to_numpy())
            archived.loc[valid, ARMS] = np.column_stack([old[key] for key in ARMS])
    return archived


def training_fold(data, original, local, powered, archived_arms, old_selection, city_predictions, city_oof, year):
    train = data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
    valid = dates_in_year(data,year)
    fit = train & archived_arms.sixth_round.notna().to_numpy()
    assert data.Date[fit].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    thresholds = np.quantile(data.CPM[train],[.75,.90])
    prior, _ = estimate_options(data,original,archived_arms,fit,valid,thresholds,old_selection)
    base_score = score_adaptive(data,original,valid,train,prior,thresholds[1])
    stages = []
    rows = [dict(year=year,method=BASE,rounds=0,blend=0.,**base_score)]
    city = city_predictions[year]
    for method in METHODS:
        use,residual = stage2_targets(powered,train,city,city_oof,method)
        assert data.Date[use].max()<data.Date[valid].min() and use.sum()>5000
        model = tree_fit(local,residual,use,'local',max(LOCAL_STEPS))
        stages.append(dict(year=year,method=method,training_station_days=int(use.sum()),
                           first_training_day=str(data.Date[use].min().date()),
                           last_training_day=str(data.Date[use].max().date())))
        for rounds in LOCAL_STEPS:
            innovation = model.predict(local.loc[valid],ntree_end=rounds,thread_count=THREADS)
            prediction = predict_concentration(city[valid],innovation)
            for blend in BLENDS:
                output = prior+blend*(prediction-prior)
                rows.append(dict(year=year,method=method,rounds=rounds,blend=blend,
                                 **score_adaptive(data,original,valid,train,output,thresholds[1])))
    return rows,stages


def select(rows, old_selection):
    keys = ['method','rounds','blend']
    annual = pd.DataFrame(rows).sort_values([*keys,'year'])
    grouped = annual.groupby(keys,as_index=False)
    assert grouped.size()['size'].eq(len(YEARS)).all()
    avg = grouped.mean(numeric_only=True).drop(columns='year')
    base = avg.loc[avg.method.eq(BASE)].iloc[0]
    checked = pd.read_csv(PAPER/'第八轮优化'/'第八轮_权重候选_汇总.csv').set_index('model').loc[old_selection]
    np.testing.assert_allclose(base[['RMSE','MAE','P90_RMSE']].to_numpy(float),
                               checked[['RMSE','MAE','P90_RMSE']].to_numpy(float),rtol=0,atol=1e-8)
    trials = avg.loc[avg.method.ne(BASE)]
    selected = {'shared_local_overall':trials.sort_values(['RMSE','P90_RMSE']).iloc[0]}
    safe = trials[
        trials.RMSE.le(base.RMSE+.03)&trials.MAE.le(base.MAE+.03)
        &trials.P90_RMSE.le(base.P90_RMSE+.25)&trials.ordinary_P90_RMSE.le(base.ordinary_P90_RMSE+.20)
        &trials.fall_date_MAE.le(base.fall_date_MAE+.35)&trials.high_fall_date_MAE.le(base.high_fall_date_MAE+.35)
        &trials.low1_bias.abs().le(abs(base.low1_bias)+.12)&trials.low2_bias.abs().le(abs(base.low2_bias)+.12)
    ]
    if len(safe):
        guarded = safe.sort_values(['RMSE','P90_RMSE']).iloc[0]
        if not guarded.equals(selected['shared_local_overall']):
            selected['shared_local_guarded'] = guarded
    return annual,avg,base,selected,len(safe)


def verify_timing(data, weather, city, local):
    perturb = pd.Timestamp('2022-12-15')
    measurement = data.copy()
    same = measurement.Date.eq(perturb)
    tomorrow = measurement.Date.eq(perturb+pd.Timedelta(days=1))
    measurement.loc[same,'CPM'] += 1000
    measurement.loc[tomorrow,list(GASES)] += 2000
    _,_,test_sets = input_design(measurement,weather)
    test_original = test_sets[True][0]
    copied = shared_design(measurement,test_original)
    copied_local = local_design(test_original,copied)
    through = data.Date.le(perturb)
    pd.testing.assert_frame_equal(city.loc[through],copied.loc[through],check_exact=True)
    pd.testing.assert_frame_equal(local.loc[through],copied_local.loc[through],check_exact=True)
    assert copied.loc[tomorrow,'pm_all_sites_prev1'].gt(city.loc[tomorrow,'pm_all_sites_prev1']).all()
    grouped = city.groupby(data.Date).nunique(dropna=False)
    assert grouped.eq(1).to_numpy().all()
    return dict(
        shared_cols=city.shape[1], local_cols=local.shape[1], date_invariance=True,
        same_day_pm_perturbation_exact_rows=int(through.sum()), perturbation_day=str(perturb.date()),
        tomorrow_gas_perturbation_also_checked=True,
    )


def evaluate_final(data, original, city, local, powered, city_oof, archived_arms, locked, picks):
    persisted = pd.read_csv(EIGHTH/'matched_predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    assert len(persisted) == int(valid.sum()) == 7304 and persisted.Date.nunique() == 731
    pd.testing.assert_frame_equal(persisted[KEYS],data.loc[valid,KEYS].reset_index(drop=True),check_dtype=False)
    np.testing.assert_array_equal(persisted.state,states_at_cutoff(data,train)[valid])
    table = persisted[[*KEYS,'state','custom_year','get_season',BASE,'complementary_blend']].copy()
    all_arms = archived_arms.copy()
    all_arms.loc[valid, ARMS] = persisted[ARMS].to_numpy()
    cutoffs = np.quantile(data.CPM[train],[.75,.90])
    old_fit = train & archived_arms.sixth_round.notna().to_numpy()
    prior,_ = estimate_options(data,original,all_arms,old_fit,valid,cutoffs,locked)
    np.testing.assert_array_equal(prior,table[BASE].to_numpy())

    city_model = tree_fit(city,powered,train,'city',CITY_ROUNDS)
    city_all = city_model.predict(city,thread_count=THREADS)
    native = OUT/'city_component.cbm'
    city_model.save_model(str(native))
    city_reloaded = CatBoostRegressor()
    city_reloaded.load_model(str(native))
    replay_city = city_reloaded.predict(city.loc[valid],thread_count=THREADS)
    np.testing.assert_array_equal(replay_city,city_all[valid])
    audit = {}
    for name,row in picks.items():
        use,residual = stage2_targets(powered,train,city_all,city_oof,row.method)
        rounds = int(row.rounds)
        local_fit = tree_fit(local,residual,use,'local',rounds)
        saved = OUT/f'{row.method}_{rounds}.cbm'
        local_fit.save_model(str(saved))
        innovation = local_fit.predict(local.loc[valid],thread_count=THREADS)
        concentration = predict_concentration(city_all[valid],innovation)
        table[name] = prior+row.blend*(concentration-prior)
        restored = CatBoostRegressor()
        restored.load_model(str(saved))
        replay = predict_concentration(replay_city,restored.predict(local.loc[valid],thread_count=THREADS))
        replay = prior+row.blend*(replay-prior)
        np.testing.assert_array_equal(replay,table[name].to_numpy())
        audit[name] = dict(records=len(replay), max_absolute_difference=float(np.max(np.abs(replay-table[name]))),
                           city_training_rows=int(train.sum()), local_training_rows=int(use.sum()))
    names = [BASE,'complementary_blend',*picks]
    metrics = bootstrap_scores(table,names,cutoffs[1])
    off = table.loc[original.cny_relative_day[valid].abs().gt(1.).to_numpy()].reset_index(drop=True)
    bootstrap_scores(off,names,cutoffs[1]).to_csv(OUT/'scores_off_cny_1.csv',index=False,encoding='utf-8-sig')
    diagnostics = [
        dict(model=name,**score_adaptive(data,original,valid,train,table[name].to_numpy(),cutoffs[1]))
        for name in names
    ]
    table.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(OUT/'scores.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False,encoding='utf-8-sig')
    (OUT/'replay_verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(metrics.loc[metrics.scope.isin(['全部','训练期P90以上'])].round(6).to_string(index=False),flush=True)
    print(pd.DataFrame(diagnostics).round(6).to_string(index=False),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,weather,*_ = prepare()
    _,_,sets = input_design(data,weather)
    original,_ = sets[True]
    city = shared_design(data,original)
    local = local_design(original,city)
    powered = transform(data.CPM.to_numpy(dtype=float),POWER)
    timing = verify_timing(data,weather,city,local)
    old = json.loads((EIGHTH/'locked_weights.json').read_text('utf-8'))['selection']
    arms = read_eighth_oof(data)
    protocol = dict(
        selection_years=YEARS, oof_city_years=CITY_OOF_YEARS, fixed_period_from=str(TEST_START.date()),
        power=POWER, city_rounds=CITY_ROUNDS, local_steps=LOCAL_STEPS, candidate_blends=BLENDS,
        city_fitting='Same city design on all sites for a date, directly fit individual station-day Huber targets.',
        city_leaf_estimation='One Gradient step per leaf. The default Newton pilot diverged on earlier-year folds.',
        local_component='Learn site-day residuals. Joint uses fitted city residual targets but never the city fit as an input '
                        'variable. OOF uses only genuine earlier forecasts and starts in 2016.',
        no_label_aggregation='Every available training response remains an individual station-day.',
        city_columns=city.columns.tolist(), local_columns=local.columns.tolist(), baseline=old,
        protection='Earlier RMSE, MAE +0.03, P90 +0.25, P90 ex-CNY +0.20, two decline MAE +0.35, low bias +0.12.',
    )
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (OUT/'timing_verification.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
    city_predictions = {}
    city_oof = np.full(len(data),np.nan)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(city_oof_fold,data,city,powered,year) for year in CITY_OOF_YEARS]
        for job in as_completed(jobs):
            year,forecast = job.result()
            city_predictions[year] = forecast
            valid = dates_in_year(data,year)
            city_oof[valid] = forecast[valid]
            print('City out-of-time fit',year,flush=True)
    rows,counts = [],[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(training_fold,data,original,local,powered,arms,old,city_predictions,city_oof,year):year
                for year in YEARS}
        for job in as_completed(jobs):
            report,stage_sizes = job.result()
            rows.extend(report)
            counts.extend(stage_sizes)
            print('Local validation fold',jobs[job],flush=True)
    annual,avg,base,picks,feasible = select(rows,old)
    annual.to_csv(OUT/'historical_yearly_scores.csv',index=False,encoding='utf-8-sig')
    avg.to_csv(OUT/'candidate_cv.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(counts).sort_values(['year','method']).to_csv(OUT/'stage_training_rows.csv',index=False,encoding='utf-8-sig')
    frozen = pd.DataFrame([dict(model=name,feasible_count=feasible,**row.to_dict())
                           for name,row in {BASE:base,**picks}.items()])
    frozen.to_csv(OUT/'frozen_candidates.csv',index=False,encoding='utf-8-sig')
    print(frozen.round(5).to_string(index=False),flush=True)
    evaluate_final(data,original,city,local,powered,city_oof,arms,old,picks)


if __name__=='__main__':
    main()
