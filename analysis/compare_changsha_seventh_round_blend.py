"""Combine the two locked seventh-round arms with an earlier-fold-only selector."""
from concurrent.futures import ThreadPoolExecutor, as_completed

from compare_changsha_catboost_structure import (
    OUT as STRUCTURE, STRUCTURES, base_history, cat_predict, evaluation_frame,
    fit_tree, measure, transform,
)
from compare_changsha_upper_tail_catboost import (
    OUTPUT as CAT, RECIPES, expert_prediction, fit_expert, soft_gates, supplement,
)
from calibrate_changsha_upper_concentrations import (
    KEYS, RAW, REPORT, TEST_START, YEARS, bootstrap_scores, dates_in_year,
    input_design, json, np, pd, prepare,
)
from refine_changsha_pollution_model import fit_anchor

COEFFICIENTS = (.25, .50, .75, 1.)
OPTIONS = [(protection, weight) for protection in (False, True) for weight in COEFFICIENTS]


def combine(base, structure, tail, lag, cutoff, protect, weight):
    shift = structure-base
    if protect:
        shift = np.where(np.isfinite(lag)&(lag<cutoff+20.), shift, 0.)
    return np.maximum(0.,base+shift+weight*(tail-base))


def fold(data, design, ridge, truth, lag, baseline, year, structural, upper):
    train=data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
    valid=dates_in_year(data,year)
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    low,high=np.quantile(truth[train],[.70,.90])
    target=transform(truth,.65)
    offset,_=fit_anchor(design,target,train,np.ones(train.sum()),columns=ridge)
    rounds=int(structural.rounds)
    tree=fit_tree(design.loc[train],(target-offset)[train],STRUCTURES[structural.structure],rounds)
    prediction=cat_predict(tree,offset,design,valid,'power065',rounds)
    structure=baseline+structural.blend*(prediction-baseline)
    q=RECIPES[upper.recipe]
    tree,offset,_=fit_expert(design,ridge,truth,lag,train,q,int(upper.rounds))
    prediction=expert_prediction(tree,offset,design,valid,q,int(upper.rounds))
    gate=soft_gates(design.loc[valid],lag[valid],baseline,low,high)[upper.gate]
    tail=supplement(baseline,prediction,gate,upper.weight)
    template=evaluation_frame(data,design,valid,train)
    rows=[dict(year=year,method='sixth',protect=False,weight=0.,**measure(template,baseline,high))]
    for protect,weight in OPTIONS:
        estimate=combine(baseline,structure,tail,lag[valid],high,protect,weight)
        rows.append(dict(year=year,method='blend',protect=protect,weight=weight,**measure(template,estimate,high)))
    return rows


def select(data, design, ridge, structural, upper):
    earlier=base_history(data,design)
    y=data.CPM.to_numpy(dtype=float)
    lag=design.hist_CPM_lag1.to_numpy(dtype=float)
    data_rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(fold,data,design,ridge,y,lag,earlier[year],year,structural,upper) for year in YEARS]
        for job in as_completed(jobs):
            result=job.result()
            data_rows.extend(result)
            print('组合预测验证年度',result[0]['year'],flush=True)
    result=pd.DataFrame(data_rows)
    result.to_csv(REPORT/'第七轮_组合_训练期逐年验证.csv',index=False,encoding='utf-8-sig')
    ranked=result.groupby(['method','protect','weight'],as_index=False).mean(numeric_only=True).drop(columns='year')
    old=ranked[ranked.method.eq('sixth')].iloc[0]
    good=ranked[
        ranked.RMSE.le(old.RMSE)&ranked.MAE.le(old.MAE)
        &ranked.fall_date_MAE.le(old.fall_date_MAE+.35)
        &ranked.low1_bias.abs().le(abs(old.low1_bias)+.12)
        &ranked.low2_bias.abs().le(abs(old.low2_bias)+.12)
    ].copy()
    good['high_loss']=.65*good.ordinary_P90_RMSE+.35*good.rise_date_MAE
    choice=good.sort_values(['high_loss','RMSE']).iloc[0]
    print('组合方案在 2019–2022 年锁定',choice.to_dict(),flush=True)
    ranked.to_csv(REPORT/'第七轮_组合_候选.csv',index=False,encoding='utf-8-sig')
    return choice


def main():
    data,weather,*_=prepare()
    _,_,sets=input_design(data,weather)
    design,ridge=sets[True]
    structural=pd.read_csv(STRUCTURE/'frozen_candidates.csv').set_index('model').loc['structure_overall']
    upper=pd.read_csv(CAT/'frozen_candidates.csv').set_index('model').loc['catboost_upper_guarded']
    choice=select(data,design,ridge,structural,upper)
    (RAW/'complementary_blend.json').write_text(json.dumps(dict(
        method=choice.method, protection=bool(choice.protect), weight=float(choice.weight),
        candidate_weights=COEFFICIENTS, selection_years=YEARS,
    ),indent=2),encoding='utf-8')
    ref=pd.read_csv(RAW/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    s=pd.read_csv(STRUCTURE/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    q=pd.read_csv(CAT/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    for table in (s,q):
        pd.testing.assert_frame_equal(ref[KEYS],table[KEYS],check_exact=True)
    np.testing.assert_array_equal(ref.sixth_round,s.sixth_round)
    np.testing.assert_array_equal(ref.sixth_round,q.decline_correction)
    train=data.Date.lt(TEST_START).to_numpy()
    valid=~train
    assert len(ref)==int(valid.sum())==7304
    pd.testing.assert_frame_equal(ref[KEYS],data.loc[valid,KEYS].reset_index(drop=True),check_dtype=False)
    threshold=np.quantile(data.CPM[train],.9)
    base=ref.sixth_round.to_numpy()
    if choice.method=='sixth':
        combined=base
    else:
        combined=combine(base,s.structure_overall.to_numpy(),q.catboost_upper_guarded.to_numpy(),
                         design.hist_CPM_lag1[valid].to_numpy(),threshold,bool(choice.protect),choice.weight)
    ref['complementary_blend']=combined
    ref.to_csv(RAW/'blend_predictions.csv',index=False,encoding='utf-8-sig')
    metrics=bootstrap_scores(ref,['sixth_round','complementary_blend'],threshold)
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
