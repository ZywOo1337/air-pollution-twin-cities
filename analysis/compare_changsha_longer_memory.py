"""Compare longer pre-day pollution and weather histories with the frozen round-eight model."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from optimize_changsha_adaptive_weights import (
    ARMS, DEST, KEYS, PAPER, RAW as EIGHTH, TEST_START, YEARS, bootstrap_scores,
    dates_in_year, estimate_options, input_design, json, np, pd, prepare, scores,
)
from compare_changsha_catboost_dynamics import CatBoostRegressor, Pool, replay_ridge
from refine_changsha_pollution_model import fit_anchor

RAW=DEST/'ninth_round'
REPORT=PAPER/'第九轮优化'
CHECKPOINTS=(520,850,1150,1500)
MIXES=(.35,.70,1.)
BASE='adaptive_weights'


@dataclass(frozen=True)
class Recipe:
    weather_memory: bool
    depth: int
    power: float
    local_offset: float=0.


RECIPES={
    'long_pm':Recipe(False,5,.65),
    'long_pm_and_weather':Recipe(True,5,.65),
    'local_change':Recipe(True,5,.80,.45),
    'upper_scale':Recipe(True,6,.82),
}
GASES=['CCO','CNO2','CSO2','CO3']


def at_dates(series, dates):
    return series.reindex(dates).to_numpy(dtype=float)


def memory_inputs(data,base,ridge):
    calendar=pd.date_range(data.Date.min(),data.Date.max())
    local=pd.DataFrame(index=data.index)
    city=data.groupby('Date')[['CPM',*GASES,'Day_BLH','Day_SLP']].median().reindex(calendar)
    prior_city=city.shift(1)
    additions={}
    for n in (5,10,14):
        additions[f'city_pm_lag{n}']=at_dates(city.CPM.shift(n),data.Date)
    for n in (7,14):
        past=prior_city.CPM.rolling(n,min_periods=5)
        additions[f'city_pm_past{n}_median']=at_dates(past.median(),data.Date)
        additions[f'city_pm_past{n}_range']=at_dates(past.max()-past.min(),data.Date)
    for n in (7,14):
        threshold=5 if n==7 else 9
        for gas in GASES:
            log_days=np.log1p(city[gas].clip(lower=0))
            background=log_days.shift(1).rolling(n,min_periods=threshold).median()
            additions[f'city_{gas}_diff_past{n}_median']=at_dates(log_days-background,data.Date)
    for name in ('Day_BLH','Day_SLP'):
        past=prior_city[name].rolling(7,min_periods=5).median()
        additions[f'city_{name}_past7']=at_dates(city[name]-past,data.Date)
    city_features=pd.DataFrame(additions,index=data.index)

    raw=data[['Site','Date','CPM',*GASES,'Day_TP','Day_RH','Day_SLP','Day_T2m']].join(base[['ws10','VC_proxy']])
    for _,station in raw.groupby('Site',sort=True):
        current=station.set_index('Date').reindex(calendar)
        prev=current.shift(1)
        fields={}
        for n in (5,7,14):
            fields[f'site_pm_lag{n}']=current.CPM.shift(n)
        for n in (7,14):
            required=5 if n==7 else 9
            window=prev.CPM.rolling(n,min_periods=required)
            fields[f'site_pm_past{n}_median']=window.median()
            fields[f'site_pm_past{n}_spread']=window.quantile(.75)-window.quantile(.25)
            fields[f'site_pm_past{n}_max']=window.max()
        for column in ['Day_RH','ws10','VC_proxy','Day_SLP','Day_T2m']:
            for n in (3,7):
                fields[f'site_{column}_past{n}_median']=prev[column].rolling(n,min_periods=n-1).median()
        fields['site_pressure_above_past7']=current.Day_SLP-fields['site_Day_SLP_past7_median']
        dry=prev.Day_TP.eq(0).astype(float).where(prev.Day_TP.notna())
        fields['site_dry_fraction_past7']=dry.rolling(7,min_periods=5).mean()
        for gas in GASES:
            log=np.log1p(current[gas].clip(lower=0))
            past=log.shift(1).rolling(7,min_periods=5).median()
            fields[f'site_{gas}_diff_past7_median']=log-past
        ext=pd.DataFrame(fields).reindex(station.Date)
        local.loc[station.index,ext.columns]=ext.to_numpy()
    extras=pd.concat([city_features,local],axis=1).astype(np.float32)
    long=base.join(extras)
    pm_only=[name for name in extras if name.startswith(('site_pm_','city_pm_'))]
    lean=base.join(extras[pm_only])
    common_anchor=[*ridge,'site_pm_past7_median','city_pm_past7_median']
    bigger_anchor=[*common_anchor,'site_pressure_above_past7','city_CCO_diff_past14_median',
                   'city_Day_BLH_past7']
    assert long.index.equals(data.index) and long.columns.is_unique
    assert {'CPM','state'}.isdisjoint(long.columns)
    return {False:(lean,common_anchor),True:(long,bigger_anchor)}


def fit(data,design,columns,train,recipe,rounds):
    y=data.CPM.to_numpy(dtype=float)
    target=np.power(y+1.,recipe.power)
    anchor,metadata=fit_anchor(design,target,train,np.ones(train.sum()),columns=columns)
    offset=with_local_anchor(design,anchor,recipe)
    tree=CatBoostRegressor(
        iterations=rounds, depth=recipe.depth,l2_leaf_reg=8.,learning_rate=.07,
        random_seed=20261125,thread_count=3,loss_function='RMSE',verbose=False,
        allow_writing_files=False,bootstrap_type='Bernoulli',subsample=.87,
        rsm=.90,border_count=48,
    )
    tree.fit(Pool(design.loc[train],label=(target-offset)[train]))
    return tree,offset,metadata


def with_local_anchor(design, anchor, recipe):
    prev=design.hist_CPM_lag1.to_numpy(dtype=float)
    blended=(1.-recipe.local_offset)*anchor+recipe.local_offset*np.power(np.maximum(prev,0.)+1.,recipe.power)
    return np.where(np.isfinite(prev),blended,anchor)


def infer(tree,offset,design,valid,recipe,rounds):
    residual=tree.predict(design.loc[valid],ntree_end=rounds,thread_count=3)
    return np.power(np.maximum(offset[valid]+residual,1.),1./recipe.power)-1.


def earlier_baselines(data,base):
    history=pd.DataFrame(index=data.index,columns=ARMS,dtype=float)
    for year in range(2017,2023):
        valid=dates_in_year(data,year)
        with np.load(EIGHTH/f'arms_{year}.npz',allow_pickle=False) as cached:
            np.testing.assert_array_equal(cached['ids'],data.source_excel_row[valid].to_numpy())
            history.loc[valid,ARMS]=np.column_stack([cached[name] for name in ARMS])
    gate=json.loads((EIGHTH/'locked_weights.json').read_text('utf-8'))['selection']
    predicted={}
    for year in YEARS:
        past=data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
        selected=past & history.sixth_round.notna().to_numpy()
        valid=dates_in_year(data,year)
        cutoffs=np.quantile(data.CPM[past],[.75,.9])
        prediction,_=estimate_options(data,base,history,selected,valid,cutoffs,gate)
        predicted[year]=prediction
    expected=pd.read_csv(PAPER/'第八轮优化'/'第八轮_权重候选_逐年验证.csv')
    expected=expected[expected.model.eq(gate)].set_index('year')
    for year,value in predicted.items():
        loss=np.sqrt(np.mean((data.CPM[dates_in_year(data,year)].to_numpy()-value)**2))
        np.testing.assert_allclose(loss,expected.loc[year,'RMSE'],atol=1e-8,rtol=0)
    print('逐年复现第八轮基准',gate,flush=True)
    return predicted


def validate(data,sets,base,baselines,year,name):
    past=data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
    valid=dates_in_year(data,year)
    assert data.Date[past].max()<data.Date[valid].min() and data.Date[valid].max()<TEST_START
    cutoff=np.quantile(data.CPM[past],.9)
    baseline=baselines[year]
    if name==BASE:
        return [dict(year=year,recipe=BASE,rounds=0,weight=0.,**scores(data,base,valid,past,baseline,cutoff))]
    recipe=RECIPES[name]
    design,ridge=sets[recipe.weather_memory]
    estimator,offset,_=fit(data,design,ridge,past,recipe,CHECKPOINTS[-1])
    rows=[]
    for rounds in CHECKPOINTS:
        predicted=infer(estimator,offset,design,valid,recipe,rounds)
        for weight in MIXES:
            mix=baseline+weight*(predicted-baseline)
            rows.append(dict(year=year,recipe=name,rounds=rounds,weight=weight,
                             **scores(data,base,valid,past,mix,cutoff)))
    return rows


def lock(annual):
    grouped=annual.groupby(['recipe','rounds','weight'],as_index=False)
    assert grouped.size()['size'].eq(len(YEARS)).all()
    ranked=grouped.mean(numeric_only=True).drop(columns='year')
    old=ranked[ranked.recipe.eq(BASE)].iloc[0]
    variants=ranked[ranked.recipe.ne(BASE)]
    best=variants.sort_values(['RMSE','MAE']).iloc[0]
    viable=variants[
        variants.RMSE.le(old.RMSE)&variants.MAE.le(old.MAE+.05)
        &variants.P90_RMSE.le(old.P90_RMSE+.25)&variants.ordinary_P90_RMSE.le(old.ordinary_P90_RMSE+.15)
        &variants.fall_date_MAE.le(old.fall_date_MAE+.35)
        &variants.low1_bias.abs().le(abs(old.low1_bias)+.18)
        &variants.low2_bias.abs().le(abs(old.low2_bias)+.18)
    ]
    choices={'long_memory_overall':best}
    if len(viable):
        peak=viable.sort_values(['ordinary_P90_RMSE','P90_RMSE']).iloc[0]
        if not peak.equals(best):
            choices['long_memory_guarded']=peak
    return ranked,choices,len(viable)


def evaluate_final(data,sets,base,choices):
    frame=pd.read_csv(EIGHTH/'matched_predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    frame=frame[[*KEYS,'state','custom_year','get_season',BASE]].copy()
    train=data.Date.lt(TEST_START).to_numpy()
    valid=~train
    assert len(frame)==valid.sum()==7304
    pd.testing.assert_frame_equal(frame[KEYS],data.loc[valid,KEYS].reset_index(drop=True),check_dtype=False)
    original=frame[BASE].to_numpy()
    proof={}
    for label,chosen in choices.items():
        recipe=RECIPES[chosen.recipe]
        design,columns=sets[recipe.weather_memory]
        rounds=int(chosen.rounds)
        tree,offset,anchor=fit(data,design,columns,train,recipe,rounds)
        raw=infer(tree,offset,design,valid,recipe,rounds)
        location=RAW/f'{label}.cbm'
        tree.save_model(str(location))
        config=dict(recipe=asdict(recipe),anchor=anchor,inputs=design.columns.tolist(),weight=chosen.weight,rounds=rounds)
        (RAW/f'{label}.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        rebuilt=CatBoostRegressor()
        rebuilt.load_model(str(location))
        reconstructed=with_local_anchor(design.loc[valid],replay_ridge(design.loc[valid],anchor),recipe)
        replay=np.power(np.maximum(reconstructed+rebuilt.predict(design.loc[valid],thread_count=3),1.),1./recipe.power)-1.
        np.testing.assert_allclose(replay,raw,rtol=0,atol=1e-10)
        frame[label]=original+chosen.weight*(raw-original)
        proof[label]=dict(records=len(frame),maximum_difference=float(np.abs(replay-raw).max()))
    names=[BASE,*choices]
    threshold=np.quantile(data.CPM[train],.9)
    measurements=bootstrap_scores(frame,names,threshold)
    measurements.to_csv(RAW/'scores.csv',index=False,encoding='utf-8-sig')
    frame.to_csv(RAW/'predictions.csv',index=False,encoding='utf-8-sig')
    (RAW/'replay_verification.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    diagnostic=pd.DataFrame([dict(model=name,**scores(data,base,valid,train,frame[name].to_numpy(),threshold))
                             for name in names])
    diagnostic.to_csv(RAW/'diagnostics.csv',index=False,encoding='utf-8-sig')
    print(measurements[measurements.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False),flush=True)
    print(diagnostic.round(4).to_string(index=False),flush=True)


def main():
    RAW.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    data,weather,*_=prepare()
    _,_,existing=input_design(data,weather)
    base,ridge=existing[True]
    sets=memory_inputs(data,base,ridge)
    baselines=earlier_baselines(data,base)
    (RAW/'protocol.json').write_text(json.dumps(dict(
        baseline=BASE, historical_years=YEARS, checkpoints=CHECKPOINTS, mixtures=MIXES,
        recipes={name:asdict(recipe) for name,recipe in RECIPES.items()},
        feature_scope='PM windows use only calendar days up to t−1; gas and weather can use t.',
        metrics='RMSE selection and separate non-festival high-value guard; 2023–25 is reused.',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    all_rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(validate,data,sets,base,baselines,year,name)
              for name in (BASE,*RECIPES) for year in YEARS]
        for n,job in enumerate(as_completed(jobs),1):
            all_rows.extend(job.result())
            if n%4==0:
                print('训练期长记忆对照',n,'/',len(jobs),flush=True)
    annual=pd.DataFrame(all_rows)
    ranked,choices,viable=lock(annual)
    annual.to_csv(REPORT/'第九轮_长历史候选_逐年验证.csv',index=False,encoding='utf-8-sig')
    ranked.to_csv(REPORT/'第九轮_长历史候选_汇总.csv',index=False,encoding='utf-8-sig')
    frozen=pd.DataFrame([dict(model=name,**row.to_dict(),guard_candidates=viable) for name,row in choices.items()])
    frozen.to_csv(RAW/'frozen_candidates.csv',index=False,encoding='utf-8-sig')
    print('冻结方案',frozen.round(4).to_string(index=False),flush=True)
    evaluate_final(data,sets,base,choices)


if __name__=='__main__':
    main()
