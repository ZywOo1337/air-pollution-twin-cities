"""Time-ordered CatBoost residual-model and blend comparison for Changsha."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

from balance_changsha_pollution_model import (
    DEST, KEYS, RAW as PRIOR, TEST_START, YEARS, Recipe, bootstrap_scores, build_design,
    evaluate_arrays, fit_anchor, fit_candidate, fit_inputs, json, matrix, np, pd,
    predict, prepare, states_at_cutoff, transform, xgb,
)
from model_changsha_pm25_ozone import ROOT

sys.path.insert(0, str(ROOT / '.optimization_libs_20261112'))
from catboost import CatBoostRegressor, Pool

OUTPUT = DEST / 'fourth_round_catboost'
CHECKPOINTS = (240, 440, 640)
EXTENDED_CHECKPOINTS = (800, 1000, 1200, 1400)
RECIPES = {'power065': (.65, 1.), 'tail_weighted': (1., 1.4)}
BLENDS = (.15, .30, .50)
BASELINES = ('accuracy', 'balanced')
XGB_RECIPE = Recipe(True, True, 5, .65, 1.)


def fit_catboost(data, design, ridge_columns, train, name, rounds):
    power, tail_weight = RECIPES[name]
    truth = data.CPM.to_numpy(dtype=float)
    q90 = np.quantile(truth[train], .90)
    weights = np.where(truth[train] >= q90, tail_weight, 1.)
    weights /= weights.mean()
    transformed = transform(truth, power)
    offset, anchor = fit_anchor(design, transformed, train, weights, columns=ridge_columns)
    estimator = CatBoostRegressor(
        iterations=rounds, depth=5, l2_leaf_reg=6., learning_rate=.07,
        random_seed=20261124, thread_count=3, loss_function='RMSE', verbose=False,
        allow_writing_files=False, bootstrap_type='Bernoulli', subsample=.85,
        rsm=.90, border_count=48,
    )
    estimator.fit(Pool(design.loc[train], label=(transformed-offset)[train], weight=weights))
    return estimator, offset, anchor


def cat_predict(model, offset, design, valid, name, rounds):
    power = RECIPES[name][0]
    residual = model.predict(design.loc[valid], ntree_end=rounds, thread_count=3)
    return np.power(np.maximum(offset[valid]+residual, 1.), 1./power)-1.


def prior_predictions(data, design, base_columns, ridge_columns, train, valid, states, cutoff):
    cols = design.columns.tolist()
    model, offset, _ = fit_candidate(data, design, cols, ridge_columns, XGB_RECIPE, train, states, 850)
    balanced = predict(model, offset, design, cols, valid, .65, 850)
    newer = predict(model, offset, design, cols, valid, .65, 560)
    use, weights, residual, anchor, _, params = fit_inputs(
        data, design, 'ridge_plus_xgb', ('all', 7, 1.), cutoff,
    )
    np.testing.assert_array_equal(use, train)
    old = xgb.train(params, matrix(design, residual, base_columns, train, weights), num_boost_round=176)
    previous = old.predict(matrix(design, residual, base_columns, valid)).astype(float) + anchor[valid]
    return {'accuracy': .75*newer + .25*previous, 'balanced': balanced}


def historical_fold(data, design, base_columns, ridge_columns, year, checkpoints, recipes, include_previous):
    cutoff = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(cutoff).to_numpy()
    valid = (data.Date.ge(cutoff) & data.Date.lt(pd.Timestamp(year+1, 3, 1))).to_numpy()
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    states = states_at_cutoff(data, train)
    truth = data.CPM.to_numpy(dtype=float)
    q90 = np.quantile(truth[train], .90)
    baselines = prior_predictions(data, design, base_columns, ridge_columns, train, valid, states, cutoff)
    rows = []

    def record(prediction, recipe, rounds, base, weight):
        rows.append(dict(year=year, recipe=recipe, rounds=rounds, base=base, weight=weight,
                         **evaluate_arrays(truth[valid], prediction, states[valid], q90)))

    if include_previous:
        for base, pred in baselines.items():
            record(pred, 'previous', 0, base, 0.)
    for recipe in recipes:
        model, offset, _ = fit_catboost(data, design, ridge_columns, train, recipe, max(checkpoints))
        for rounds in checkpoints:
            cat = cat_predict(model, offset, design, valid, recipe, rounds)
            record(cat, recipe, rounds, 'none', 1.)
            for base, baseline in baselines.items():
                for weight in BLENDS:
                    record(weight*cat + (1-weight)*baseline, recipe, rounds, base, weight)
    return rows


def select(rows):
    keys = ['recipe', 'rounds', 'base', 'weight']
    history = pd.DataFrame(rows).sort_values([*keys, 'year'])
    grouped = history.groupby(keys, as_index=False)
    assert grouped.size()['size'].eq(len(YEARS)).all()
    avg = grouped.mean(numeric_only=True).drop(columns='year')
    candidates = avg[avg.recipe.ne('previous')]
    old = avg[avg.recipe.eq('previous')].set_index('base')
    np.testing.assert_allclose(old.loc['accuracy', 'RMSE'], 12.5447, atol=1e-4, rtol=0)
    np.testing.assert_allclose(old.loc['balanced', 'RMSE'], 12.7326, atol=1e-4, rtol=0)
    feasible = candidates[
        candidates.RMSE.le(1.01*old.loc['accuracy', 'RMSE'])
        & candidates.bias_2.abs().le(abs(old.loc['balanced', 'bias_2'])+.5)
        & candidates.bias_4.abs().le(abs(old.loc['balanced', 'bias_4'])+.5)
    ]
    chosen = {
        'catboost_best_standalone': candidates[candidates.base.eq('none')]
        .sort_values(['RMSE', 'peak_RMSE']).iloc[0],
        'catboost_best_overall': candidates.sort_values(['RMSE', 'peak_RMSE']).iloc[0],
    }
    if len(feasible):
        chosen['catboost_peak_balanced'] = feasible.sort_values(['peak_RMSE', 'RMSE']).iloc[0]
    return history, avg, chosen


def confirm_fixed_period(data, design, ridge_columns, candidates, output):
    prior = pd.read_csv(PRIOR/'逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    frame = prior[[*KEYS, 'state', 'custom_year', 'get_season', *BASELINES]].copy()
    assert len(frame) == valid.sum() == 7304
    pd.testing.assert_frame_equal(frame[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(states_at_cutoff(data, train)[valid], frame.state)
    cache = {}
    for name, row in candidates.items():
        recipe, rounds, weight, base = row.recipe, int(row.rounds), float(row.weight), row.base
        key = (recipe, rounds)
        if key not in cache:
            model, offset, anchor = fit_catboost(data, design, ridge_columns, train, recipe, rounds)
            cache[key] = cat_predict(model, offset, design, valid, recipe, rounds)
            model.save_model(str(output/f'{recipe}_{rounds}.cbm'))
            (output/f'{recipe}_{rounds}_ridge.json').write_text(json.dumps(anchor, indent=2), encoding='utf-8')
        pred = cache[key]
        if base != 'none':
            pred = weight*pred+(1-weight)*frame[base].to_numpy()
        frame[name] = pred
    frame.to_csv(output/'predictions.csv', index=False, encoding='utf-8-sig')
    q90 = float(data.loc[train, 'CPM'].quantile(.90))
    scores = bootstrap_scores(frame, [*BASELINES, *candidates], q90)
    scores.to_csv(output/'scores.csv', index=False, encoding='utf-8-sig')
    print(scores.round(4).to_string(index=False), flush=True)


def main(extend=False):
    output = OUTPUT/'extended' if extend else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = EXTENDED_CHECKPOINTS if extend else CHECKPOINTS
    recipes = ('power065',) if extend else tuple(RECIPES)
    rows = []
    if extend:
        pilot_frozen = pd.read_csv(OUTPUT/'frozen_candidates.csv')
        row_at_bound = pilot_frozen.recipe.eq('power065') & pilot_frozen.rounds.eq(max(CHECKPOINTS))
        assert row_at_bound.any(), 'The pilot CV selection did not reach the power-recipe limit.'
        rows = pd.read_csv(OUTPUT/'annual_cv.csv', float_precision='round_trip').to_dict('records')
    data, weather, *_ = prepare()
    design, base_columns, ridge = build_design(data, weather)
    (output/'protocol.json').write_text(json.dumps(dict(
        tuning_years=YEARS, final_holdout_start=str(TEST_START.date()),
        checkpoints=checkpoints, recipes={name: RECIPES[name] for name in recipes},
        initial_checkpoints=CHECKPOINTS,
        extension_rule='Extend power065 only when a pilot selection reaches the earlier-year search limit.',
        blend_weights=BLENDS, predictors=design.columns.tolist(),
        peak_selection='Minimize average annual P90 RMSE within 1% of third-round accuracy annual RMSE, '
        'with each low-group absolute bias within 0.5 of third-round balanced.',
    ), indent=2), encoding='utf-8')
    with ThreadPoolExecutor(max_workers=3 if extend else 4) as executor:
        tasks = [executor.submit(historical_fold, data, design, base_columns, ridge, year,
                                 checkpoints, recipes, not extend) for year in YEARS]
        for done, future in enumerate(as_completed(tasks), 1):
            rows.extend(future.result())
            print(f'Completed earlier-year validation {done}/{len(YEARS)}', flush=True)
    history, choices, winners = select(rows)
    history.to_csv(output/'annual_cv.csv', index=False, encoding='utf-8-sig')
    choices.to_csv(output/'candidate_cv.csv', index=False, encoding='utf-8-sig')
    frozen = pd.DataFrame([dict(model=name, **row.to_dict()) for name, row in winners.items()])
    frozen.to_csv(output/'frozen_candidates.csv', index=False, encoding='utf-8-sig')
    print(frozen.round(4).to_string(index=False), flush=True)
    confirm_fixed_period(data, design, ridge, winners, output)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extend', action='store_true', help='Extend the power recipe after a pilot limit hit.')
    main(parser.parse_args().extend)
