"""Compare Ordered boosting and Huber regression on matched Changsha data."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from compare_changsha_catboost_structure import (
    BASE, CatBoostRegressor, DEST, KEYS, PAPER, Pool, TEST_START, YEARS, base_history,
    bootstrap_scores, dates_in_year, evaluation_frame, fit_anchor, input_design, json,
    measure, np, pd, prepare, replay_ridge, states_at_cutoff, transform,
)

OUT = DEST/'eighth_round_catboost'
SEVENTH = DEST/'seventh_round'
BLENDS = (.35, .70, 1.)
THREADS = 3
POWER = .65


@dataclass(frozen=True)
class Recipe:
    depth: int
    penalty: float
    loss: str
    scheme: str
    checkpoints: tuple[int, ...]


RECIPES = {
    'ordered_shallow': Recipe(4, 6., 'RMSE', 'Ordered', (160, 300, 480)),
    'plain_huber': Recipe(5, 7., 'Huber:delta=2.2', 'Plain', (420, 720, 1100)),
}


def train_tree(design, residual, recipe, steps):
    options = dict(
        iterations=steps, depth=recipe.depth, l2_leaf_reg=recipe.penalty,
        learning_rate=.07, random_seed=20261124, thread_count=THREADS, loss_function=recipe.loss,
        boosting_type=recipe.scheme, verbose=False, allow_writing_files=False,
        bootstrap_type='Bernoulli', subsample=.85, rsm=.90, border_count=48,
    )
    if recipe.scheme == 'Ordered':
        options['has_time'] = True
        options['fold_len_multiplier'] = 2.5
    model = CatBoostRegressor(**options)
    model.fit(Pool(design, label=residual))
    return model


def inverse_tree_offset(model, design, offset, steps):
    residual = model.predict(design, ntree_end=steps, thread_count=THREADS)
    return np.power(np.maximum(offset+residual, 1.), 1./POWER)-1.


def seasonal_fold(data, design, ridge, prior, name, year):
    train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
    valid = dates_in_year(data, year)
    assert data.Date[train].is_monotonic_increasing
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    truth = data.CPM.to_numpy(dtype=float)
    cutoff = np.quantile(truth[train], .9)
    powered = transform(truth, POWER)
    offset, _ = fit_anchor(design, powered, train, np.ones(train.sum()), columns=ridge)
    recipe = RECIPES[name]
    tree = train_tree(design.loc[train], (powered-offset)[train], recipe, max(recipe.checkpoints))
    inputs = design.loc[valid]
    frame = evaluation_frame(data, design, valid, train)
    rows = []
    for rounds in recipe.checkpoints:
        prediction = inverse_tree_offset(tree, inputs, offset[valid], rounds)
        for blend in BLENDS:
            combined = prior + blend*(prediction-prior)
            rows.append(dict(year=year, recipe=name, rounds=rounds, blend=blend,
                             **measure(frame, combined, cutoff)))
    return rows


def historical_seventh_reference():
    metadata = json.loads((SEVENTH/'complementary_blend.json').read_text('utf-8'))
    candidates = pd.read_csv(PAPER/'第七轮优化'/'第七轮_组合_候选.csv')
    found = candidates[
        candidates.method.eq(metadata['method']) & candidates.protect.eq(metadata['protection'])
        & np.isclose(candidates.weight, metadata['weight'])
    ]
    assert len(found) == 1
    return found.iloc[0]


def lock(history):
    keys = ['recipe','rounds','blend']
    earlier = pd.DataFrame(history).sort_values([*keys,'year'])
    grouped = earlier.groupby(keys, as_index=False)
    assert grouped.size()['size'].eq(len(YEARS)).all()
    means = grouped.mean(numeric_only=True).drop(columns='year')
    reference = historical_seventh_reference()
    trial = means.loc[means.recipe.ne(BASE)]
    selected = {'robust_overall': trial.sort_values(['RMSE','P90_RMSE']).iloc[0]}
    protected = trial[
        trial.RMSE.le(reference.RMSE+.05) & trial.MAE.le(reference.MAE+.05)
        & trial.P90_RMSE.le(reference.P90_RMSE+.30)
        & trial.ordinary_P90_RMSE.le(reference.ordinary_P90_RMSE+.25)
        & trial.fall_date_MAE.le(reference.fall_date_MAE+.35)
        & trial.low1_bias.abs().le(abs(reference.low1_bias)+.20)
        & trial.low2_bias.abs().le(abs(reference.low2_bias)+.20)
    ]
    if len(protected):
        choice = protected.sort_values(['RMSE','P90_RMSE']).iloc[0]
        if not choice.equals(selected['robust_overall']):
            selected['robust_guarded'] = choice
    return earlier, means, selected, reference, len(protected)


def fixed_comparison(data, design, ridge, picks):
    table = pd.read_csv(SEVENTH/'matched_predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    assert len(table) == int(valid.sum()) == 7304 and table.Date.nunique() == 731
    pd.testing.assert_frame_equal(table[KEYS],data.loc[valid,KEYS].reset_index(drop=True),check_dtype=False)
    np.testing.assert_array_equal(table.state,states_at_cutoff(data,train)[valid])
    table = table[[*KEYS,'state','custom_year','get_season',BASE,'structure_overall','complementary_blend']].copy()
    truth = data.CPM.to_numpy(dtype=float)
    cutoff = np.quantile(truth[train], .9)
    powered = transform(truth, POWER)
    offset, anchor = fit_anchor(design, powered, train, np.ones(train.sum()), columns=ridge)
    prior = table[BASE].to_numpy(dtype=float)
    replay = {}
    for name, choice in picks.items():
        rounds = int(choice.rounds)
        tree = train_tree(design.loc[train],(powered-offset)[train],RECIPES[choice.recipe],rounds)
        native = OUT/f'{choice.recipe}_{rounds}.cbm'
        tree.save_model(str(native))
        native.with_suffix('.json').write_text(json.dumps(dict(
            columns=design.columns.tolist(), ridge=anchor, power=POWER,
        ),indent=2),encoding='utf-8')
        predicted = inverse_tree_offset(tree, design.loc[valid], offset[valid], rounds)
        table[name] = prior+choice.blend*(predicted-prior)
        restored = CatBoostRegressor()
        restored.load_model(str(native))
        metadata = json.loads(native.with_suffix('.json').read_text('utf-8'))
        inputs = design.loc[valid,metadata['columns']]
        duplicate = inverse_tree_offset(restored, inputs, replay_ridge(inputs, metadata['ridge']), rounds)
        found = prior+choice.blend*(duplicate-prior)
        np.testing.assert_allclose(found,table[name],rtol=0,atol=1e-10)
        replay[name] = dict(records=len(table), max_absolute_difference=float(
            np.max(np.abs(found-table[name].to_numpy())),
        ))
    names = ['complementary_blend', BASE, 'structure_overall', *picks]
    scores = bootstrap_scores(table, names, cutoff)
    frame = evaluation_frame(data,design,valid,train).reset_index(drop=True)
    rows = [dict(model=name,**measure(frame,table[name].to_numpy(),cutoff)) for name in names]
    yearly = [
        dict(model=name,year=year,**measure(frame.loc[sub.index],sub[name].to_numpy(),cutoff))
        for year,sub in table.groupby('custom_year') for name in names
    ]
    off_cny = bootstrap_scores(
        table.loc[frame.cny_relative_day.abs().gt(1.)].reset_index(drop=True),names,cutoff,
    )
    table.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    scores.to_csv(OUT/'scores.csv',index=False,encoding='utf-8-sig')
    off_cny.to_csv(OUT/'scores_off_cny_1.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rows).to_csv(OUT/'diagnostics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(yearly).to_csv(OUT/'yearly_scores.csv',index=False,encoding='utf-8-sig')
    (OUT/'replay_verification.json').write_text(json.dumps(replay,indent=2),encoding='utf-8')
    print(scores.loc[scores.scope.isin(['全部','训练期P90以上'])].round(6).to_string(index=False),flush=True)
    print(pd.DataFrame(rows).round(6).to_string(index=False),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data, weather, *_ = prepare()
    _,_,sets = input_design(data,weather)
    design,ridge = sets[True]
    assert design.shape[1] == 140 and {'CPM','state','Regime_code'}.isdisjoint(design.columns)
    tuning_plan = dict(
        years=YEARS, recipes={name:asdict(spec) for name,spec in RECIPES.items()},
        blends=BLENDS, input_columns=design.columns.tolist(), power=POWER,
        gates='Earlier-fold average overall RMSE. Also select guarded route if eligible and distinct.',
        guarded='Compared with locked seventh blend: overall RMSE and MAE +.05, P90 RMSE +.30, '
                'P90 RMSE outside CNY±1 +.25, fall date MAE +.35, both low group absolute bias +.20.',
        fixed_comparison='Previously used 2023-03 through 2025-02, predictions read after locking.',
        ordered='Use actual input date order inside the earlier training rows only.',
    )
    (OUT/'protocol.json').write_text(json.dumps(tuning_plan,indent=2),encoding='utf-8')
    baseline = base_history(data,design)
    truth = data.CPM.to_numpy(dtype=float)
    history = []
    for year, predicted in baseline.items():
        train = data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
        valid = dates_in_year(data,year)
        frame = evaluation_frame(data,design,valid,train)
        history.append(dict(year=year,recipe=BASE,rounds=0,blend=0.,
                            **measure(frame,predicted,np.quantile(truth[train],.9))))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {(pool.submit(seasonal_fold,data,design,ridge,baseline[year],name,year)):(name,year)
                for name in RECIPES for year in YEARS}
        for future in as_completed(jobs):
            history.extend(future.result())
            print('Earlier fit complete',jobs[future],flush=True)
    earlier,means,picks,reference,guard_count = lock(history)
    earlier.to_csv(OUT/'historical_yearly_scores.csv',index=False,encoding='utf-8-sig')
    means.to_csv(OUT/'candidate_cv.csv',index=False,encoding='utf-8-sig')
    print('Seventh blend historical RMSE/P90 RMSE',reference.RMSE,reference.P90_RMSE,flush=True)
    frozen = pd.DataFrame([dict(model=name,guarded_candidate_count=guard_count,**row.to_dict())
                           for name,row in picks.items()])
    frozen.to_csv(OUT/'frozen_candidates.csv',index=False,encoding='utf-8-sig')
    print(frozen.round(5).to_string(index=False),flush=True)
    fixed_comparison(data,design,ridge,picks)


if __name__ == '__main__':
    main()
