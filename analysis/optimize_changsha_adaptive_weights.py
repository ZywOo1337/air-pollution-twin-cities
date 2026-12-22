"""Learn concentration-dependent ensemble weights on historical out-of-time forecasts."""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from calibrate_changsha_upper_concentrations import (
    DEST, KEYS, OOF_YEARS, PAPER, RAW as PRIOR, TEST_START, YEARS, bootstrap_scores,
    dates_in_year, frozen_earlier, input_design, json, np, pd, prepare, states_at_cutoff,
)
from compare_changsha_catboost_structure import (
    OUT as STRUCTURAL, STRUCTURES, cat_predict, evaluation_frame, fit_tree, measure, transform,
)
from compare_changsha_upper_tail_catboost import (
    OUTPUT as QUANTILE, RECIPES, expert_prediction, fit_expert, soft_gates, supplement,
)
from refine_changsha_pollution_model import fit_anchor
from scipy.optimize import lsq_linear

RAW=DEST/'eighth_round'
REPORT=PAPER/'第八轮优化'
ARMS=['sixth_round','structure_overall','catboost_upper_guarded']


def fold_arms(data, design, ridge, structural, upper, baseline, year):
    start=pd.Timestamp(year,3,1)
    train=data.Date.lt(start).to_numpy()
    valid=dates_in_year(data,year)
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    ids=data.source_excel_row[valid].to_numpy()
    path=RAW/f'arms_{year}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            np.testing.assert_array_equal(ids,old['ids'])
            np.testing.assert_array_equal(baseline[valid],old[ARMS[0]])
            return year,{name:old[name] for name in ARMS}
    truth=data.CPM.to_numpy(dtype=float)
    base=baseline[valid]
    low,high=np.quantile(truth[train],[.70,.90])
    transformed=transform(truth,.65)
    offset,_=fit_anchor(design,transformed,train,np.ones(train.sum()),columns=ridge)
    rounds=int(structural.rounds)
    model=fit_tree(design.loc[train],(transformed-offset)[train],STRUCTURES[structural.structure],rounds)
    structure=base+structural.blend*(cat_predict(model,offset,design,valid,'power065',rounds)-base)
    recipe=RECIPES[upper.recipe]
    lag=design.hist_CPM_lag1.to_numpy(dtype=float)
    model,offset,_=fit_expert(design,ridge,truth,lag,train,recipe,int(upper.rounds))
    prediction=expert_prediction(model,offset,design,valid,recipe,int(upper.rounds))
    gates=soft_gates(design.loc[valid],lag[valid],base,low,high)
    tail=supplement(base,prediction,gates[upper.gate],upper.weight)
    out=dict(zip(ARMS,(base,structure,tail)))
    partial=path.with_suffix('.tmp.npz')
    np.savez_compressed(partial,ids=ids,**out)
    partial.replace(path)
    return year,out


def reconstruct(data, design, ridge):
    baseline=frozen_earlier(data,design)
    prior_structure=pd.read_csv(STRUCTURAL/'frozen_candidates.csv').set_index('model').loc['structure_overall']
    prior_upper=pd.read_csv(QUANTILE/'frozen_candidates.csv').set_index('model').loc['catboost_upper_guarded']
    estimates=pd.DataFrame(index=data.index,columns=ARMS,dtype=float)
    rmses={name:[] for name in ARMS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(fold_arms,data,design,ridge,prior_structure,prior_upper,baseline,year)
              for year in OOF_YEARS]
        for job in as_completed(jobs):
            year,arms=job.result()
            valid=dates_in_year(data,year)
            estimates.loc[valid,ARMS]=np.column_stack([arms[name] for name in ARMS])
            if year in YEARS:
                for name,prediction in arms.items():
                    rmses[name].append(np.sqrt(np.mean((prediction-data.CPM[valid].to_numpy())**2)))
            print('复训模型分支',year,flush=True)
    np.testing.assert_allclose(np.mean(rmses['structure_overall']),prior_structure.RMSE,atol=1e-8,rtol=0)
    np.testing.assert_allclose(np.mean(rmses['catboost_upper_guarded']),prior_upper.RMSE,atol=1e-8,rtol=0)
    print('历史两条候选分支与已存训练期指标一致',flush=True)
    return estimates


def context_fields(design, estimates, cutoffs):
    low, high=cutoffs
    base=estimates.sixth_round.to_numpy(dtype=float)
    lag=design.hist_CPM_lag1.to_numpy(dtype=float)
    co_decline=np.maximum(0.,-design.metro_CCO_daily_change.fillna(0).to_numpy(dtype=float))
    delta=np.maximum(0.,lag-base)
    high_previous=np.isfinite(lag)&(lag>=high+20.)
    fall_score=high_previous*np.maximum(np.clip(np.nan_to_num(delta)/45.,0.,1.),
                                         np.clip(co_decline/.22,0.,1.))
    risk=(high_previous & (fall_score>=.40)).astype(int)
    level=np.digitize(base,[low,high])
    level[risk==1]=3
    shifts=estimates[['structure_overall','catboost_upper_guarded']].to_numpy()-base[:,None]
    return base,shifts,fall_score,risk,level


def solve_weights(shifts, y, dates, fit, penalties, anchors):
    x=shifts[fit]
    truth=y[fit]
    selected_dates=dates[fit]
    day_weight=1./selected_dates.map(selected_dates.value_counts()).to_numpy(dtype=float)
    day_weight/=day_weight.mean()
    root=np.sqrt(day_weight)
    ridge=np.sqrt(len(x)*penalties*np.maximum(.3,np.average(x*x,weights=day_weight,axis=0)))
    predictors=np.vstack([x*root[:,None],np.diag(ridge)])
    targets=np.r_[truth*root,ridge*anchors]
    solution=lsq_linear(predictors, targets, bounds=(0.,1.40), tol=1e-11)
    assert solution.success and np.isfinite(solution.x).all()
    return solution.x


def estimate_options(data, design, estimates, fit, valid, cutoffs, selected=None):
    base,shifts,risk,binary,states=context_fields(design,estimates,cutoffs)
    historical_error=data.CPM.to_numpy(dtype=float)-base
    dates=data.Date
    output={'sixth_round':base[valid], 'seventh_round':base[valid]+shifts[valid].sum(axis=1)}
    audit={}
    for attenuation in (.5,1.):
        for weight in (.50,.75,1.):
            tag=f'protect_{attenuation:g}_{weight:g}'
            used=shifts[valid,0]
            positive=np.maximum(0.,used)
            output[tag]=np.maximum(0.,base[valid]+used-attenuation*risk[valid]*positive+weight*shifts[valid,1])
            audit[tag]=dict(protection_strength=attenuation,peak_adjustment_weight=weight)
    for mode, labels in [('one',np.zeros(len(data),dtype=int)),('risk',binary),('level_risk',states)]:
        for strength in (.10,.35):
            tag=f'fit_{mode}_{strength:g}'
            if selected is not None and selected!=tag:
                continue
            global_weights=solve_weights(shifts,historical_error,dates,fit,strength,np.array([1.,.75]))
            result=base[valid].copy()
            fitted={}
            for group in np.unique(labels[valid]):
                sample=fit & (labels==group)
                if mode=='one' or dates[sample].nunique()<12:
                    weight=global_weights
                else:
                    weight=solve_weights(shifts,historical_error,dates,sample,strength,global_weights)
                to=labels[valid]==group
                result[to]+=shifts[valid][to] @ weight
                fitted[str(group)]=dict(weights=weight.tolist(),days=int(dates[sample].nunique()))
            output[tag]=np.maximum(0.,result)
            audit[tag]=dict(mode=mode,regularization=strength,global_weights=global_weights.tolist(),groups=fitted)
    if selected is not None:
        return output[selected],audit.get(selected)
    return output


def scores(data, design, valid, train, estimate, upper):
    frames=evaluation_frame(data,design,valid,train)
    result=measure(frames,estimate,upper)
    truth=frames.CPM.to_numpy(dtype=float)
    lag=frames.hist_CPM_lag1.to_numpy(dtype=float)
    error=np.abs(estimate-truth)
    delta=truth-lag
    was_high=lag>=upper+30.
    other=was_high&(delta>=-30.)
    fall=was_high&(delta< -30.)
    for name,keep in [('high_other_date_MAE',other),('high_fall_date_MAE',fall)]:
        daily=pd.DataFrame({'Date':frames.Date[keep],'error':error[keep]}).groupby('Date').error.mean()
        result[name]=daily.mean()
    return result


def pick_historical(data,design,estimates):
    available=estimates.sixth_round.notna().to_numpy()
    outcomes=[]
    y=data.CPM.to_numpy(dtype=float)
    for year in YEARS:
        start=pd.Timestamp(year,3,1)
        train=data.Date.lt(start).to_numpy()
        fit=train&available
        valid=dates_in_year(data,year)
        assert data.Date[fit].max()<data.Date[valid].min() and data.Date[valid].max()<TEST_START
        cutoffs=np.quantile(y[train],[.75,.9])
        for name,value in estimate_options(data,design,estimates,fit,valid,cutoffs).items():
            outcomes.append(dict(model=name,year=year,**scores(data,design,valid,train,value,cutoffs[1])))
    annual=pd.DataFrame(outcomes)
    average=annual.groupby('model').mean(numeric_only=True).drop(columns='year')
    old=average.loc['seventh_round']
    sixth=average.loc['sixth_round']
    possible=average[
        average.RMSE.le(old.RMSE+.04)&average.MAE.le(old.MAE+.04)
        &average.P90_RMSE.le(old.P90_RMSE+.25)&average.ordinary_P90_RMSE.le(old.ordinary_P90_RMSE+.15)
        &average.fall_date_MAE.le(min(sixth.fall_date_MAE+.35,old.fall_date_MAE+.30))
        &average.high_other_date_MAE.le(old.high_other_date_MAE+.40)
        &average.low1_bias.abs().le(abs(sixth.low1_bias)+.12)
        &average.low2_bias.abs().le(abs(sixth.low2_bias)+.12)
    ].copy()
    possible['loss']=possible.RMSE+.12*possible.fall_date_MAE+.08*possible.high_fall_date_MAE
    candidate=possible.sort_values(['loss','RMSE']).index[0] if len(possible) else 'seventh_round'
    annual.to_csv(REPORT/'第八轮_权重候选_逐年验证.csv',index=False,encoding='utf-8-sig')
    average['passes_guards']=average.index.isin(possible.index)
    average.to_csv(REPORT/'第八轮_权重候选_汇总.csv',encoding='utf-8-sig')
    print('早期四折锁定',candidate,flush=True)
    print(average.loc[['sixth_round','seventh_round',candidate]].round(4).to_string(),flush=True)
    return candidate


def run_calibration(data,design,estimates):
    protocol=dict(
        years=YEARS, initial_forecast_years=OOF_YEARS,
        forecast_values='Out-of-time round-six baseline and two frozen round-seven forecast arms.',
        gates='Prior-day PM2.5, same-day city CO change and the baseline estimate determine applicable groups.',
        selection='Minimize RMSE + 0.12 fall day-MAE + 0.08 high-lag fall day-MAE with prior error guards.',
        limits='Relative to round seven: RMSE and MAE +0.04, P90 RMSE +0.25, ordinary P90 +0.15, '
               'high-lag nonfall +0.40, fall min(round six +0.35, round seven +0.30); '
               'low-group signed bias magnitude within +0.12 of round six.',
        assessment='Fixed 2023–2025 historical comparison, previously inspected.',
    )
    (RAW/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    candidate=pick_historical(data,design,estimates)
    table=pd.read_csv(PRIOR/'matched_predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    train=data.Date.lt(TEST_START).to_numpy()
    valid=~train
    fit=train&estimates.sixth_round.notna().to_numpy()
    assert len(table)==valid.sum()==7304
    pd.testing.assert_frame_equal(table[KEYS],data.loc[valid,KEYS].reset_index(drop=True),check_dtype=False)
    np.testing.assert_array_equal(table.state,states_at_cutoff(data,train)[valid])
    estimates=estimates.copy()
    estimates.loc[valid,ARMS]=table[ARMS].to_numpy()
    cutoffs=np.quantile(data.CPM[train],[.75,.9])
    fresh,record=estimate_options(data,design,estimates,fit,valid,cutoffs,candidate)
    replay,_=estimate_options(data,design,estimates,fit,valid,cutoffs,candidate)
    np.testing.assert_array_equal(fresh,replay)
    (RAW/'locked_weights.json').write_text(json.dumps(dict(
        selection=candidate, thresholds=cutoffs.tolist(), parameters=record,
        records=len(table), maximum_replay_difference=float(np.abs(fresh-replay).max()),
    ),indent=2),encoding='utf-8')
    table=table[[*KEYS,'state','custom_year','get_season',*ARMS,'complementary_blend']].copy()
    table['adaptive_weights']=fresh
    table.to_csv(RAW/'predictions.csv',index=False,encoding='utf-8-sig')
    fields=['complementary_blend','sixth_round','catboost_upper_guarded','adaptive_weights']
    metrics=bootstrap_scores(table,fields,cutoffs[1])
    metrics.to_csv(REPORT/'第八轮_自适应权重_同样本验证.csv',index=False,encoding='utf-8-sig')
    changes=[dict(model=name,**scores(data,design,valid,train,table[name].to_numpy(),cutoffs[1]))
             for name in fields]
    pd.DataFrame(changes).to_csv(REPORT/'第八轮_自适应权重_日际误差.csv',index=False,encoding='utf-8-sig')
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)
    print(pd.DataFrame(changes).round(5).to_string(index=False),flush=True)


def main():
    RAW.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    data,weather,*_=prepare()
    _,_,sets=input_design(data,weather)
    design,ridge=sets[True]
    estimates=reconstruct(data,design,ridge)
    if '--arms-only' in sys.argv:
        return
    run_calibration(data,design,estimates)


if __name__=='__main__':
    main()
