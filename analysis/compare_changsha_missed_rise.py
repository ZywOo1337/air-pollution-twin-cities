"""Learn a positive residual correction for dates missed by the round-ten risk gate."""
from itertools import product

from compare_changsha_correction_utility import date_view, signal_counts
from compare_changsha_site_correction import (
    BASE, CITY, DEST, FESTIVALS, KEYS, ORIGINAL, PAPER, TEST_START, YEARS,
    HistGradientBoostingRegressor, Ridge, SimpleImputer, StandardScaler, bootstrap_scores,
    case_stats, dates_in_year, earlier_reference, historical_risk, input_design, joblib,
    json, jump_labels, local_design, make_pipeline, np, pd, prepare, route_features,
    scores, threadpool_limits,
)


OUT = DEST / 'twelfth_gate'
REPORT = PAPER / '第十二轮优化'
MODEL = 'missed_rise_extension'
LOW = .025
OPTIONS = tuple(product(('ridge', 'tree'), (0., 1.5), (4., 8.), (10., 18.)))


def city_features(data, design, baseline, risk):
    local = local_design(data, design, baseline, risk)
    fields = date_view(data, local, baseline)
    fields['past_pm_spread'] = (
        local.previous_pm.groupby(data.Date).quantile(.85)
        - local.previous_pm.groupby(data.Date).quantile(.15)
    )
    calendar = pd.date_range(fields.index.min(), fields.index.max(), freq='D')
    for col in ('previous_pm', 'station_ventilation', 'station_pressure'):
        before = fields[col].reindex(calendar).shift(1).rolling(3, min_periods=2).mean()
        fields[f'{col}_above_prior_3d'] = fields[col]-before.reindex(fields.index)
    for col in ('CCO_local_change', 'CNO2_local_change'):
        available = local[col].notna()
        fields[f'{col}_positive_share'] = local[col].gt(0).where(available).groupby(data.Date).mean()
    return fields


def daily_targets(data, baseline, risk, lag, ceiling):
    available = baseline.notna() & risk.notna() & data.Date.lt(TEST_START)
    daily = pd.DataFrame(dict(date=data.Date[available], risk=risk[available],
                              error=data.CPM[available]-baseline[available],
                              jump=(data.CPM[available].to_numpy()-lag[available]) > 40.))
    groups = daily.groupby('date').agg(error=('error','mean'), risk=('risk','first'),
                                     jump_fraction=('jump','mean'), sites=('error','count'))
    return groups[groups.risk.between(LOW,ceiling,inclusive='left') & groups.sites.ge(6)]


def learn(fields, targets, kind, weight):
    features = fields.loc[targets.index]
    values = targets.error.to_numpy().clip(-45., 70.)
    weights = (1.+weight*targets.jump_fraction).to_numpy()
    if kind == 'ridge':
        model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=45.))
        model.fit(features, values, ridge__sample_weight=weights)
    else:
        model = HistGradientBoostingRegressor(max_iter=95, max_leaf_nodes=3, min_samples_leaf=14,
                                              l2_regularization=15., early_stopping=False,
                                              learning_rate=.065, random_state=20261125)
        model.fit(features, values, sample_weight=weights)
    return model


def eligible_residual(model, fields, risk, dates, ceiling):
    mask = (risk >= LOW) & (risk < ceiling)
    days = pd.DatetimeIndex(dates[mask].unique())
    output = np.zeros(len(dates))
    if len(days):
        output[mask] = dates[mask].map(pd.Series(model.predict(fields.loc[days]),index=days)).to_numpy()
    return output


def adjust(current, residual, margin, cap):
    return current + (residual-margin).clip(0.,cap)


def prevalidate(data, design, baseline, risk, targets, fields, config):
    annual = []
    lag = design.hist_CPM_lag1.to_numpy()
    for year in YEARS:
        cut = pd.Timestamp(year,3,1)
        train = data.Date.lt(cut).to_numpy()
        valid = dates_in_year(data,year)
        available = targets.loc[targets.index < cut]
        assert available.index.max() < data.Date[valid].min()
        threshold = np.quantile(data.CPM[train],.9)
        reference = baseline[valid].to_numpy()
        old = route_features(reference, risk[valid].to_numpy(), threshold,
                             config.floor, config.amount, config['mode'])
        labels, eligible = jump_labels(data, lag, threshold)
        score = scores(data, design, valid, train, old, threshold)
        annual.append(dict(year=year,kind='control',weight=0.,margin=0.,cap=0.,fit_dates=len(available),
                           **score,**signal_counts(data,valid,old,reference,labels,eligible)))
        learned = {}
        for kind, weight, margin, cap in OPTIONS:
            if (kind,weight) not in learned:
                model = learn(fields, available, kind, weight)
                learned[kind,weight] = eligible_residual(model,fields,risk[valid],data.Date[valid],config.floor)
            pred = adjust(old, learned[kind,weight],margin,cap)
            score = scores(data, design, valid, train, pred, threshold)
            annual.append(dict(year=year,kind=kind,weight=weight,margin=margin,cap=cap,fit_dates=len(available),
                               **score,**signal_counts(data,valid,pred,reference,labels,eligible)))
        print(f'Completed prior-year fold {year} with {len(available)} fit dates',flush=True)
    trials = pd.DataFrame(annual)
    summary = trials.drop(columns='year').groupby(['kind','weight','margin','cap'],as_index=False).mean(numeric_only=True)
    anchor = summary[summary.kind.eq('control')].iloc[0]
    frozen = pd.read_csv(ORIGINAL/'locked_candidate.csv').iloc[0]
    np.testing.assert_allclose(anchor[['RMSE','MAE','P90_RMSE','rise_date_MAE']].to_numpy(dtype=float),
                               frozen[['RMSE','MAE','P90_RMSE','rise_date_MAE']].to_numpy(dtype=float),atol=1e-10,rtol=0)
    summary['passes'] = (
        summary.RMSE.le(anchor.RMSE+.015) & summary.MAE.le(anchor.MAE+.02)
        & summary.P90_RMSE.le(anchor.P90_RMSE+.12)
        & summary.ordinary_P90_RMSE.le(anchor.ordinary_P90_RMSE+.12)
        & summary.rise_date_MAE.le(anchor.rise_date_MAE+.25)
        & summary.effective_false.le(anchor.effective_false+1.)
    )
    summary['selection_loss'] = summary.RMSE+.12*summary.rise_date_MAE+.055*summary.effective_false
    chosen = summary.loc[summary.kind.ne('control')].sort_values(
        ['passes','selection_loss','RMSE'],ascending=[False,True,True]).iloc[0]
    trials.to_csv(REPORT/'第十二轮_漏判补偿_逐年验证.csv',index=False,encoding='utf-8-sig')
    summary.to_csv(REPORT/'第十二轮_漏判补偿_候选汇总.csv',index=False,encoding='utf-8-sig')
    return chosen, summary.loc[summary.kind.eq('control')].iloc[0]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    data, weather, *_ = prepare()
    _, _, designs = input_design(data,weather)
    design, _ = designs[True]
    config = pd.read_csv(ORIGINAL/'locked_candidate.csv').iloc[0]
    assert config['mode'] == 'all_sites'
    lag = design.hist_CPM_lag1.to_numpy()
    baseline = earlier_reference(data,design)
    risk, frame, _ = historical_risk(data,design,lag,config)
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    baseline.loc[valid] = frame[BASE].to_numpy()
    fields = city_features(data,design,baseline,risk)
    targets = daily_targets(data,baseline,risk,lag,config.floor)
    selected, anchor = prevalidate(data,design,baseline,risk,targets,fields,config)
    selected.to_frame().T.to_csv(OUT/'frozen_candidate.csv',index=False,encoding='utf-8-sig')
    model = learn(fields,targets,selected.kind,selected.weight)
    path = OUT/'missed_rise.joblib'
    joblib.dump(model,path)
    output = eligible_residual(model,fields,risk[valid],data.Date[valid],config.floor)
    replay = eligible_residual(joblib.load(path),fields,risk[valid],data.Date[valid],config.floor)
    np.testing.assert_array_equal(output,replay)
    frame['common_residual_prediction'] = output
    frame[MODEL] = adjust(frame[CITY].to_numpy(),output,selected.margin,selected.cap)
    inside = frame.jump_probability.between(LOW,config.floor,inclusive='left').to_numpy()
    np.testing.assert_array_equal(frame.loc[~inside,MODEL],frame.loc[~inside,CITY])
    others = pd.read_csv(DEST/'eleventh_consensus'/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    pd.testing.assert_frame_equal(frame[KEYS],others[KEYS],check_dtype=False)
    np.testing.assert_array_equal(frame[CITY],others[CITY])
    frame['single_window'] = others.single_window.to_numpy()
    frame.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    cutoff = np.quantile(data.CPM[train],.9)
    models = [CITY, BASE, 'single_window', MODEL]
    no_festival = ~frame.Date.isin(pd.concat([FESTIVALS + pd.Timedelta(days=n) for n in (-1,0,1)]))
    slices = (('全部日期',frame),('排除春节邻日',frame.loc[no_festival].reset_index(drop=True)))
    score = pd.concat([bootstrap_scores(part,models,cutoff).assign(date_filter=name) for name,part in slices])
    score.to_csv(REPORT/'第十二轮_漏判补偿_同样本验证.csv',index=False,encoding='utf-8-sig')
    labels, eligible = jump_labels(data,lag,cutoff)
    signals = pd.DataFrame([dict(model=m,**signal_counts(data,valid,frame[m].to_numpy(),frame[BASE].to_numpy(),
                            labels,eligible)) for m in models])
    signals.to_csv(REPORT/'第十二轮_漏判补偿_触发核查.csv',index=False,encoding='utf-8-sig')
    y = data.CPM[valid].to_numpy()
    dx = y-lag[valid]
    high = y>=cutoff
    missed = labels.reindex(frame.Date).to_numpy() & frame.jump_probability.lt(config.floor).to_numpy()
    cohorts = {'高浓度骤升':high&(dx>70.),'高浓度骤降':high&(dx < -30.),'实测200及以上':y>=200.,
               '排除春节邻日的骤升':high&(dx>70.)&no_festival.to_numpy(),
               '第十轮漏判的全市骤升日':missed}
    cases = pd.DataFrame([case_stats(frame,part,name,m,reference=CITY) for name,part in cohorts.items()
                          if part.any() for m in models])
    cases.to_csv(REPORT/'第十二轮_漏判补偿_事件验证.csv',index=False,encoding='utf-8-sig')
    delta = frame[MODEL]-frame[CITY]
    record = dict(fit_dates=len(targets),holdout_records=len(frame),max_replay_delta=0.,
                  adjusted_records=int(delta.gt(0.).sum()),adjusted_dates=int(frame.Date[delta.gt(0.)].nunique()),
                  low_risk_floor=LOW,protect_existing_gate=config.floor,
                  mean_earlier_control_loss=anchor.selection_loss,
                  mean_earlier_candidate_loss=selected.selection_loss,passes_earlier_limits=bool(selected.passes),
                  used_columns=fields.columns.tolist())
    (OUT/'replay_verification.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('Locked from training-only folds',selected.to_dict(),flush=True)
    print(score[score.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)
    print(signals.to_string(index=False),flush=True)
    print(cases.round(5).to_string(index=False),flush=True)
    print(record,flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
