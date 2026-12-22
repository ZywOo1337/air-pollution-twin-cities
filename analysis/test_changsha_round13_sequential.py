"""Evaluate a causal moving-window correction of earlier Changsha errors."""
import optimize_changsha_round13_calibration as calibration
from optimize_changsha_round13_calibration import (
    KEYS, MODEL as STATIC, OUT, REFERENCE, TEST_START, YEARS, bootstrap_scores, case_stats, dates_in_year,
    input_design, json, np, pd, prepare, protected, scores, threadpool_limits,
)


MODEL = 'sequential_calibration'
WINDOWS = (14, 30, 60)
LEVELS = (.40, .75)


def residual_windows(data, forecast, error, protect):
    # Each date contributes one equally weighted city signal. Earlier PM2.5 observations can be used
    # once available. Calibration never uses the observed value of the station-day being estimated.
    values = np.clip(error, -15., 15.).where(forecast.base.notna() & (protect >= .55))
    calendar = pd.date_range(data.Date.min(), data.Date.max(), freq='D')
    daily = values.groupby(data.Date).agg(['count', 'mean']).reindex(calendar)
    known = daily['mean'].where(daily['count'].ge(5)).shift(1)
    return {w:data.Date.map(known.rolling(w,min_periods=max(5,w//3)).mean()).fillna(0.).to_numpy()
            for w in WINDOWS}


def apply_calibration(reference, correction, protection, strength):
    return np.maximum(0., reference + strength * protection * np.clip(correction, -3., 3.))


def evaluate(data, design, forecast, collection, weights):
    rows = []
    forecast_values = forecast.base.to_numpy()
    for year in YEARS:
        train = data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
        valid = dates_in_year(data,year)
        assert data.Date[train].max() < data.Date[valid].min() < TEST_START
        p90 = float(forecast.p90[valid].iloc[0])
        for duration, levels in [(0,(0.,)), *[(w,LEVELS) for w in WINDOWS]]:
            for level in levels:
                baseline = forecast_values[valid]
                outputs = baseline if duration==0 else apply_calibration(baseline,collection[duration][valid],weights[valid],level)
                rows.append(dict(year=year, window=duration, scale=level,
                                 **scores(data,design,valid,train,outputs,p90)))
    return pd.DataFrame(rows)


def rank(rows):
    table = rows.groupby(['window','scale'],as_index=False).mean(numeric_only=True).drop(columns='year')
    origin = table.loc[table.window.eq(0)].iloc[0]
    table['passes'] = ((table.RMSE < origin.RMSE-.01) & (table.MAE <= origin.MAE+.015)
                       & (table.P90_RMSE <= origin.P90_RMSE+.08)
                       & (table.ordinary_P90_RMSE <= origin.ordinary_P90_RMSE+.08)
                       & (table.rise_date_MAE <= origin.rise_date_MAE+.15)
                       & (table.fall_date_MAE <= origin.fall_date_MAE+.30))
    table['criterion'] = table.RMSE + .20*table.MAE
    pick = table.loc[table.window.gt(0)].sort_values(['passes','criterion'],ascending=[False,True]).iloc[0]
    return table, pick


def statistics(data, design, reference, old, predictions):
    score_names = [REFERENCE,STATIC,MODEL]
    threshold = float(reference.p90[data.Date.ge(TEST_START)].iloc[0])
    normal = ~old.Date.isin(protected.COHORT)
    all_scores = bootstrap_scores(predictions,score_names,threshold).assign(cohort='全部日期')
    most_scores = bootstrap_scores(predictions.loc[normal].reset_index(drop=True),score_names,threshold).assign(cohort='排除春节邻日')
    combined = pd.concat([all_scores,most_scores],ignore_index=True)
    combined.to_csv(OUT/'第十三轮_顺序校准同样本验证.csv', index=False,encoding='utf-8-sig')
    y = predictions.CPM.to_numpy()
    rise = (y >= threshold) & ((y-design.hist_CPM_lag1[data.Date.ge(TEST_START)].to_numpy()) > 70.)
    check = pd.DataFrame([case_stats(predictions,rise,'高浓度骤升',name,reference=REFERENCE) for name in score_names])
    check.to_csv(OUT/'第十三轮_顺序校准骤升验证.csv',index=False,encoding='utf-8-sig')
    print(combined.loc[combined.scope.isin(['全部','训练期P90以上'])].round(6).to_string(index=False),flush=True)
    print(check.round(6).to_string(index=False),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,weather,*_ = prepare()
    _,_,options = input_design(data,weather)
    design, ridge = options[True]
    cache = OUT/'round12_replayed_reference.csv'
    old = pd.read_csv(protected.OUT/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    if cache.is_file():
        earlier = pd.read_csv(cache,parse_dates=['Date'],float_precision='round_trip')
        pd.testing.assert_frame_equal(earlier[KEYS],data[KEYS],check_dtype=False)
        reference = earlier[['base','city','risk','p70','p90']]
    else:
        reference, _, _ = calibration.rebuild_reference(data,design,ridge)
        data[KEYS].join(reference).to_csv(cache,index=False,encoding='utf-8-sig')
    valid = data.Date.ge(TEST_START).to_numpy()
    np.testing.assert_array_equal(reference.base[valid].to_numpy(),old[REFERENCE].to_numpy())
    weights = calibration.protective_weight(reference,data.Date)
    errors = data.CPM-reference.base
    smoothed = residual_windows(data,reference,errors,weights)
    date = pd.Timestamp('2024-05-12')
    check = residual_windows(data,reference,errors.mask(data.Date.ge(date),errors+1000.),weights)
    for w in WINDOWS:
        np.testing.assert_array_equal(smoothed[w][data.Date.le(date)],check[w][data.Date.le(date)])
        assert (smoothed[w][data.Date.gt(date)]!=check[w][data.Date.gt(date)]).any()
    annual = evaluate(data, design, reference,smoothed,weights)
    averaged, candidate = rank(annual)
    _, early = rank(annual.loc[annual.year.lt(YEARS[-1])])
    early_comparison = annual.loc[annual.year.eq(YEARS[-1]) & (annual.window.eq(0) |
                                 (annual.window.eq(early.window) & annual.scale.eq(early.scale)))]
    annual.to_csv(OUT/'第十三轮_顺序校准逐年验证.csv',index=False,encoding='utf-8-sig')
    averaged.to_csv(OUT/'第十三轮_顺序校准候选汇总.csv',index=False,encoding='utf-8-sig')
    early_comparison.to_csv(OUT/'第十三轮_顺序校准时序复核2022.csv',index=False,encoding='utf-8-sig')
    print(averaged.round(5).to_string(index=False),flush=True)
    print(early_comparison.round(5).to_string(index=False),flush=True)
    details = dict(window=int(candidate.window), scale=float(candidate.scale), cap=3.,
                   passed_pre2023=bool(candidate.passes), prior_dates_only=True,
                   records=int(valid.sum()), date_order_perturbation_test='passed',
                   deployment='sequential, requires already observed station-day PM; prior observations only')
    protocol = OUT/'sequential_protocol.json'
    protocol.write_text(json.dumps(details,indent=2),encoding='utf-8')
    loaded = json.loads(protocol.read_text('utf-8'))
    predictions = pd.read_csv(OUT/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    pd.testing.assert_frame_equal(predictions[KEYS],old[KEYS],check_dtype=False)
    predictions[MODEL] = apply_calibration(old[REFERENCE].to_numpy(),smoothed[loaded['window']][valid],
                                           weights[valid],loaded['scale'])
    np.testing.assert_array_equal(predictions[MODEL].to_numpy()[weights[valid]==0.],old[REFERENCE].to_numpy()[weights[valid]==0.])
    predictions.to_csv(OUT/'sequential_predictions.csv',index=False,encoding='utf-8-sig')
    statistics(data,design,reference,old,predictions)
    print('Selected:',details,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
