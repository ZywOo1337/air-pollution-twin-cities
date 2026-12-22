"""Calibrate signed, lagged station-specific errors without using same-day observations."""
from itertools import product

from compare_changsha_correction_utility import signal_counts
from compare_changsha_site_correction import (
    BASE, CITY, DEST, FESTIVALS, ORIGINAL, PAPER, TEST_START, YEARS,
    Ridge, bootstrap_scores, case_stats, dates_in_year, earlier_reference, historical_risk,
    input_design, joblib, json, jump_labels, np, pd, prepare, route_features, scores, threadpool_limits,
)


OUT = DEST / 'twelfth_previous_error'
REPORT = PAPER / '第十二轮优化'
MODEL = 'previous_error_assimilation'
DESIGNS = ('constant', 'weather_varying')
GATES = ('all', 'protect_high_risk')
LIMITS = (5., 10.)


def out_of_time_reference(data, design, config):
    baseline = earlier_reference(data, design)
    lag = design.hist_CPM_lag1.to_numpy()
    risk, holdout, timing = historical_risk(data, design, lag, config)
    stream = pd.Series(np.nan, index=data.index)
    for year in range(2017, 2023):
        valid = dates_in_year(data,year)
        before = data.Date.lt(pd.Timestamp(year,3,1))
        assert data.Date[before].max() < data.Date[valid].min()
        cutoff = np.quantile(data.CPM[before],.9)
        stream.loc[valid] = route_features(baseline[valid].to_numpy(), risk[valid].to_numpy(), cutoff,
                                          config.floor, config.amount, config['mode'])
    stream.loc[data.Date.ge(TEST_START)] = holdout[CITY].to_numpy()
    return stream, risk, holdout, timing


def prior_inputs(data, design, estimate, risk):
    keys = pd.MultiIndex.from_frame(data[['Site','Date']])
    assert keys.is_unique
    previous_dates = data.Date-pd.Timedelta(days=1)
    source_keys = pd.MultiIndex.from_arrays([data.Site,previous_dates])
    residual = data.CPM-estimate
    previous_error = pd.Series(residual.to_numpy(),index=keys).reindex(source_keys).to_numpy()
    previous_observation = pd.Series(data.CPM.to_numpy(),index=keys).reindex(source_keys).to_numpy()
    np.testing.assert_allclose(previous_observation,design.hist_CPM_lag1.to_numpy(),equal_nan=True,rtol=0,atol=0)
    aggregate = residual.groupby(data.Date).agg(['mean','count'])
    aggregate.loc[aggregate['count']<6,'mean'] = np.nan
    common = previous_dates.map(aggregate['mean']).to_numpy()
    local = previous_error-common
    fields = pd.DataFrame(dict(
        prior_common=np.nan_to_num(common).clip(-55.,55.),
        prior_local=np.nan_to_num(local).clip(-35.,35.),
    ),index=data.index)
    for met, scale in (('VC_proxy',.85),('Day_RH',18.),('Day_SLP',850.)):
        source = design[met].where(design[met].notna())
        if met == 'VC_proxy':
            source = np.log1p(source.clip(lower=0.))
        now = source.groupby(data.Date).median()
        prev = now.reindex(now.index-pd.Timedelta(days=1)).to_numpy()
        change = (now-prev)/scale
        city_change = data.Date.map(change).fillna(0.).clip(-2.,2.)
        fields[f'{met}_common_signed'] = fields.prior_common*city_change
        fields[f'{met}_common_shift'] = fields.prior_common*city_change.abs()
    gas = design.metro_CCO_daily_change.fillna(0.).clip(-.5,.5)/.25
    fields['gas_common'] = fields.prior_common*gas
    fields['gas_local'] = fields.prior_local*gas
    fields['high_risk_common'] = fields.prior_common*risk.fillna(0.).clip(0.,.6)
    assert fields.notna().all().all()
    return fields


def feature_names(fields, design):
    return list(fields.columns[:2]) if design == 'constant' else list(fields.columns)


def fit(fields, y, before, layout):
    names = feature_names(fields, layout)
    record = Ridge(alpha=220., fit_intercept=False)
    record.fit(fields.loc[before,names]/10.,y[before].clip(-45.,45.))
    return record,names


def correction(record, fields, names, valid, risk, gate, limit):
    bump = record.predict(fields.loc[valid,names]/10.).clip(-limit,limit)
    if gate == 'protect_high_risk':
        bump = np.where(risk[valid].ge(.15).to_numpy(),0.,bump)
    return bump


def prevalidate(data, design, fields, current, risk):
    results = []
    residual = data.CPM-current
    attached = current.notna() & fields.iloc[:,:2].abs().sum(axis=1).gt(0.)
    for year in YEARS:
        cutoff = pd.Timestamp(year,3,1)
        before = data.Date.lt(cutoff).to_numpy()
        train = before & attached.to_numpy()
        valid = dates_in_year(data,year)
        assert data.Date[train].max()<data.Date[valid].min()
        threshold = np.quantile(data.CPM[before],.9)
        reference = current[valid].to_numpy()
        results.append(dict(year=year,layout='control',gate='none',limit=0.,fit_rows=int(train.sum()),
                            **scores(data, design, valid, before, reference, threshold)))
        for layout in DESIGNS:
            model, names = fit(fields,residual.to_numpy(),train,layout)
            for gate,limit in product(GATES,LIMITS):
                estimate = np.maximum(0.,reference+correction(model,fields,names,valid,risk,gate,limit))
                results.append(dict(year=year,layout=layout,gate=gate,limit=limit,fit_rows=int(train.sum()),
                                    **scores(data,design,valid,before,estimate,threshold)))
        print(f'Previous error fold {year} complete',flush=True)
    trials = pd.DataFrame(results)
    summary = trials.drop(columns='year').groupby(['layout','gate','limit'],as_index=False).mean(numeric_only=True)
    anchor = summary[summary.layout.eq('control')].iloc[0]
    summary['passes'] = (
        summary.RMSE.le(anchor.RMSE+.01) & summary.MAE.le(anchor.MAE+.02)
        & summary.P90_RMSE.le(anchor.P90_RMSE+.12) & summary.ordinary_P90_RMSE.le(anchor.ordinary_P90_RMSE+.12)
        & summary.rise_date_MAE.le(anchor.rise_date_MAE+.25) & summary.fall_date_MAE.le(anchor.fall_date_MAE+.35)
        & summary.low1_bias.abs().le(abs(anchor.low1_bias)+.15) & summary.low2_bias.abs().le(abs(anchor.low2_bias)+.15)
    )
    summary['choice_loss'] = summary.RMSE+.08*summary.ordinary_P90_RMSE+.08*summary.rise_date_MAE
    selected = summary.loc[summary.layout.ne('control')].sort_values(
        ['passes','choice_loss','RMSE'],ascending=[False,True,True]).iloc[0]
    trials.to_csv(REPORT/'第十二轮_前日误差_逐年验证.csv',index=False,encoding='utf-8-sig')
    summary.to_csv(REPORT/'第十二轮_前日误差_候选汇总.csv',index=False,encoding='utf-8-sig')
    return selected,summary.loc[summary.layout.eq('control')].iloc[0]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    data,weather,*_ = prepare()
    _,_,designs = input_design(data,weather)
    design,_ = designs[True]
    config = pd.read_csv(ORIGINAL/'locked_candidate.csv').iloc[0]
    current,risk,frame,timing = out_of_time_reference(data,design,config)
    fields = prior_inputs(data,design,current,risk)
    selected,anchor = prevalidate(data,design,fields,current,risk)
    selected.to_frame().T.to_csv(OUT/'frozen_candidate.csv',index=False,encoding='utf-8-sig')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    fitting = train & current.notna().to_numpy() & fields.iloc[:,:2].abs().sum(axis=1).gt(0.).to_numpy()
    model,names = fit(fields,(data.CPM-current).to_numpy(),fitting,selected.layout)
    path = OUT/'previous_error.joblib'
    joblib.dump(model,path)
    bump = correction(model,fields,names,valid,risk,selected.gate,selected.limit)
    replay = correction(joblib.load(path),fields,names,valid,risk,selected.gate,selected.limit)
    np.testing.assert_array_equal(bump,replay)
    frame['prior_common_error'] = fields.prior_common[valid].to_numpy()
    frame['prior_station_error_deviation'] = fields.prior_local[valid].to_numpy()
    frame[MODEL] = np.maximum(0.,frame[CITY].to_numpy()+bump)
    frame.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    models = [CITY,BASE,MODEL]
    threshold = np.quantile(data.CPM[train],.9)
    no_festival = ~frame.Date.isin(pd.concat([FESTIVALS+pd.Timedelta(days=n) for n in (-1,0,1)]))
    slices = (('全部日期',frame),('排除春节邻日',frame.loc[no_festival].reset_index(drop=True)))
    score = pd.concat([bootstrap_scores(part,models,threshold).assign(date_filter=label) for label,part in slices])
    score.to_csv(REPORT/'第十二轮_前日误差_同样本验证.csv',index=False,encoding='utf-8-sig')
    lag = design.hist_CPM_lag1.to_numpy()
    y = data.CPM[valid].to_numpy()
    change = y-lag[valid]
    high = y>=threshold
    labels,eligible = jump_labels(data,lag,threshold)
    missed = labels.reindex(frame.Date).to_numpy() & frame.jump_probability.lt(config.floor).to_numpy()
    cohorts = {'高浓度骤升':high&(change>70.),'高浓度骤降':high&(change< -30.),'实测200及以上':y>=200.,
               '排除春节邻日的骤升':high&(change>70.)&no_festival.to_numpy(),'第十轮漏判的全市骤升日':missed}
    cases = pd.DataFrame([case_stats(frame,part,name,m,reference=CITY) for name,part in cohorts.items()
                          if part.any() for m in models])
    cases.to_csv(REPORT/'第十二轮_前日误差_事件验证.csv',index=False,encoding='utf-8-sig')
    signals = pd.DataFrame([dict(model=m,**signal_counts(data,valid,frame[m].to_numpy(),frame[BASE].to_numpy(),
                            labels,eligible)) for m in models])
    signals.to_csv(REPORT/'第十二轮_前日误差_触发核查.csv',index=False,encoding='utf-8-sig')
    record = dict(holdout_records=len(frame),fit_station_days=int(fitting.sum()),maximum_reload_difference=0.,
                  history_guards=bool(selected.passes),history_loss=float(selected.choice_loss),
                  control_history_loss=float(anchor.choice_loss),calendar_lag_days=1,
                  coefficients=dict(zip(names,[float(x)/10. for x in model.coef_])),timing=timing)
    (OUT/'replay_verification.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('Selection prior folds:',selected.to_dict(),flush=True)
    print(score[score.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)
    print(cases.round(5).to_string(index=False),flush=True)
    print(record,flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
