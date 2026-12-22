"""Compare calendar and short-range regional gas features using earlier annual folds."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from compare_changsha_catboost_peaks import (
    CatBoostRegressor, KEYS, OUTPUT as FOURTH, Pool, TEST_START, YEARS, bootstrap_scores,
    build_design, cat_predict, evaluate_arrays, fit_anchor, fit_catboost, json, np, pd,
    prepare, states_at_cutoff, transform,
)
from optimize_changsha_peak_days import add_peak_features

OUTPUT = FOURTH.parent/'fifth_round_catboost'
BASELINE = 'fourth_catboost'
FOURTH_ROUNDS = 1000
GASES = ('CO3', 'CCO', 'CNO2', 'CSO2')
CHECKPOINTS = (360, 620, 860, 1100)
EXTENDED_CHECKPOINTS = (1350, 1600, 1850)
WEIGHTS = (.35, .70, 1.)


@dataclass(frozen=True)
class DynamicsRecipe:
    short_changes: bool
    high_weight: float


RECIPES = {
    'calendar_gas_week': DynamicsRecipe(False, 1.),
    'regional_dynamics': DynamicsRecipe(True, 1.),
    'regional_dynamics_weighted': DynamicsRecipe(True, 1.4),
}


def dynamic_features(data, wide, ridge):
    """Use gases from day t or earlier and align by actual calendar dates."""
    dates = data.Date
    calendar = pd.date_range(dates.min(), dates.max())
    city = data.groupby('Date')[list(GASES)].median().reindex(calendar)
    city = np.log1p(city.clip(lower=0))
    indexed = data.set_index(['Site', 'Date'])
    prior1 = pd.MultiIndex.from_arrays([data.Site, dates-pd.Timedelta(days=1)])
    prior3 = pd.MultiIndex.from_arrays([data.Site, dates-pd.Timedelta(days=3)])
    signals = {}
    anchor = list(ridge)
    for gas in GASES:
        current = city[gas]
        for label, series in [
            ('daily_change', current-current.shift(1)),
            ('past3_change', current-current.shift(3)),
            ('above_past3_mean', current-current.shift(1).rolling(3, min_periods=2).mean()),
            ('prior2_trend', current.shift(1)-current.shift(3)),
        ]:
            name = f'metro_{gas}_{label}'
            signals[name] = series.reindex(dates).to_numpy(dtype=float)
            if gas in ('CCO', 'CSO2') and label == 'daily_change':
                anchor.append(name)

        local = np.log1p(data[gas].clip(lower=0).to_numpy(dtype=float))
        yesterday = np.log1p(indexed[gas].reindex(prior1).clip(lower=0).to_numpy(dtype=float))
        three_ago = np.log1p(indexed[gas].reindex(prior3).clip(lower=0).to_numpy(dtype=float))
        for label, changes in [('one_day', local-yesterday), ('three_days', local-three_ago)]:
            station_change = pd.Series(changes, index=data.index)
            by_date = station_change.groupby(dates)
            median = by_date.transform('median').to_numpy(dtype=float)
            signals[f'site_{gas}_rel_metro_{label}'] = changes-median
            quantiles = by_date.quantile([.25, .75]).unstack()
            signals[f'metro_{gas}_dispersion_{label}'] = dates.map(quantiles[.75]-quantiles[.25])
    enriched = wide.join(pd.DataFrame(signals, index=data.index).astype(np.float32))
    assert enriched.columns.is_unique and enriched.index.equals(data.index)
    assert {'CPM', 'state', 'Regime_code'}.isdisjoint(enriched.columns)
    return enriched, anchor


def input_design(data, weather):
    base, _, base_ridge = build_design(data, weather)
    calendar, rid_calendar = add_peak_features(data, base, base_ridge)
    enriched, rid_enriched = dynamic_features(data, calendar, rid_calendar)
    return base, base_ridge, {
        False: (calendar, rid_calendar),
        True: (enriched, rid_enriched),
    }


def fit_trial(data, design, ridge, train, recipe, rounds):
    raw = data.CPM.to_numpy(dtype=float)
    high = raw[train] >= np.quantile(raw[train], .9)
    weights = np.where(high, recipe.high_weight, 1.)
    weights /= weights.mean()
    target = transform(raw, .65)
    offset, anchor = fit_anchor(design, target, train, weights, columns=ridge)
    model = CatBoostRegressor(
        iterations=rounds, depth=5, l2_leaf_reg=6., learning_rate=.07, random_seed=20261124,
        thread_count=3, loss_function='RMSE', verbose=False, allow_writing_files=False,
        bootstrap_type='Bernoulli', subsample=.85, rsm=.90, border_count=48,
    )
    model.fit(Pool(design.loc[train], label=(target-offset)[train], weight=weights))
    return model, offset, anchor


def historical_fold(data, base_design, base_ridge, feature_sets, year,
                    checkpoints, recipes, include_baseline):
    start = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(start).to_numpy()
    valid = (data.Date.ge(start) & data.Date.lt(pd.Timestamp(year+1, 3, 1))).to_numpy()
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    truth = data.CPM.to_numpy(dtype=float)
    limit = np.quantile(truth[train], .90)
    states = states_at_cutoff(data, train)[valid]
    baseline, offset, _ = fit_catboost(data, base_design, base_ridge, train, 'power065', FOURTH_ROUNDS)
    previous = cat_predict(baseline, offset, base_design, valid, 'power065', FOURTH_ROUNDS)
    rows = []
    if include_baseline:
        rows.append(dict(year=year, recipe=BASELINE, rounds=FOURTH_ROUNDS, blend=0.,
                         **evaluate_arrays(truth[valid], previous, states, limit)))
    for name, recipe in recipes.items():
        design, ridge = feature_sets[recipe.short_changes]
        model, offset, _ = fit_trial(data, design, ridge, train, recipe, max(checkpoints))
        for rounds in checkpoints:
            estimate = cat_predict(model, offset, design, valid, 'power065', rounds)
            for weight in WEIGHTS:
                blended = previous + weight*(estimate-previous)
                rows.append(dict(year=year, recipe=name, rounds=rounds, blend=weight,
                                 **evaluate_arrays(truth[valid], blended, states, limit)))
    return rows


def select(folds):
    keys = ['recipe', 'rounds', 'blend']
    annual = pd.DataFrame(folds).sort_values([*keys, 'year'])
    grouped = annual.groupby(keys, as_index=False)
    assert grouped.size()['size'].eq(len(YEARS)).all()
    average = grouped.mean(numeric_only=True).drop(columns='year')
    old = average.loc[average.recipe.eq(BASELINE)].iloc[0]
    prior = pd.read_csv(FOURTH/'extended'/'frozen_candidates.csv').set_index('model')
    expected = prior.loc['catboost_best_standalone']
    np.testing.assert_allclose(old[['RMSE', 'peak_RMSE']].to_numpy(float),
                               expected[['RMSE', 'peak_RMSE']].to_numpy(float), atol=1e-8, rtol=0)
    candidates = average.loc[average.recipe.ne(BASELINE)]
    eligible = candidates[
        candidates.RMSE.le(old.RMSE*1.005)
        & candidates.bias_2.abs().le(abs(old.bias_2)+.5)
        & candidates.bias_4.abs().le(abs(old.bias_4)+.5)
    ]
    picks = {'best_new_overall': candidates.sort_values(['RMSE', 'peak_RMSE']).iloc[0]}
    if len(eligible):
        picks['best_new_peak_guard'] = eligible.sort_values(['peak_RMSE', 'RMSE']).iloc[0]
    return annual, average, picks


def replay_ridge(frame, anchor):
    values = frame[anchor['columns']].to_numpy(dtype=float)
    clean = np.where(np.isfinite(values), values, anchor['median'])
    return ((clean-anchor['center'])/anchor['scale']) @ anchor['coefficients'] + anchor['intercept']


def validate_final(data, feature_sets, picks, output):
    archived = pd.read_csv(FOURTH/'extended'/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    assert len(archived) == int(valid.sum()) == 7304
    pd.testing.assert_frame_equal(archived[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(states_at_cutoff(data, train)[valid], archived.state)
    frame = archived[[*KEYS, 'state', 'custom_year', 'get_season']].copy()
    frame[BASELINE] = archived.catboost_best_standalone
    replay = {}
    trained = {}
    for output_name, row in picks.items():
        recipe = RECIPES[row.recipe]
        rounds = int(row.rounds)
        weight = float(row.blend)
        key = (row.recipe, rounds)
        if key not in trained:
            design, ridge = feature_sets[recipe.short_changes]
            model, offset, anchor = fit_trial(data, design, ridge, train, recipe, rounds)
            native_path = output/f'{row.recipe}_{rounds}.cbm'
            metadata = dict(ridge=anchor, power=.65, columns=design.columns.tolist())
            metadata_path = output/f'{row.recipe}_{rounds}_ridge.json'
            model.save_model(str(native_path))
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            fit = cat_predict(model, offset, design, valid, 'power065', rounds)

            retained = CatBoostRegressor()
            retained.load_model(str(native_path))
            saved = json.loads(metadata_path.read_text('utf-8'))
            test_frame = design.loc[valid, saved['columns']]
            offset_replay = replay_ridge(test_frame, saved['ridge'])
            residual = retained.predict(test_frame, thread_count=3)
            reproduced = np.power(np.maximum(offset_replay+residual, 1.), 1./saved['power'])-1.
            np.testing.assert_allclose(fit, reproduced, rtol=0, atol=1e-10)
            trained[key] = (fit, reproduced)
        fitted, reproduced = trained[key]
        base = frame[BASELINE].to_numpy(dtype=float)
        frame[output_name] = base + weight*(fitted-base)
        reproduced = base + weight*(reproduced-base)
        replay[output_name] = dict(records=len(frame), max_absolute_difference=float(
            np.max(np.abs(reproduced-frame[output_name].to_numpy(dtype=float))),
        ))

    model_names = [BASELINE, *picks]
    ceiling = float(data.CPM[train].quantile(.90))
    scores = bootstrap_scores(frame, model_names, ceiling)
    by_year = []
    for year, sample in frame.groupby('custom_year'):
        for name in model_names:
            by_year.append(dict(year=year, model=name, **evaluate_arrays(
                sample.CPM.to_numpy(dtype=float), sample[name].to_numpy(dtype=float),
                sample.state.to_numpy(), ceiling,
            )))
    frame.to_csv(output/'predictions.csv', index=False, encoding='utf-8-sig')
    scores.to_csv(output/'scores.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(by_year).to_csv(output/'yearly_scores.csv', index=False, encoding='utf-8-sig')
    (output/'replay_verification.json').write_text(json.dumps(replay, indent=2), encoding='utf-8')
    print(scores.round(4).to_string(index=False), flush=True)


def main(extend=False):
    output = OUTPUT/'extended' if extend else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = EXTENDED_CHECKPOINTS if extend else CHECKPOINTS
    recipes = {'regional_dynamics': RECIPES['regional_dynamics']} if extend else RECIPES
    jobs = []
    if extend:
        locked = pd.read_csv(OUTPUT/'frozen_candidates.csv').set_index('model').loc['best_new_overall']
        assert locked.recipe == 'regional_dynamics' and int(locked.rounds) == max(CHECKPOINTS)
        jobs = pd.read_csv(OUTPUT/'historical_yearly_scores.csv', float_precision='round_trip').to_dict('records')
    data, weather, *_ = prepare()
    base, base_ridge, expanded = input_design(data, weather)
    protocol = dict(
        time_split=YEARS, fixed_period_start=str(TEST_START.date()), checkpoints=checkpoints,
        pilot_checkpoints=CHECKPOINTS,
        recipes={name: asdict(recipe) for name, recipe in recipes.items()},
        extension_rule='Extend unweighted dynamics after its pilot historical RMSE optimum reaches the search limit.',
        fixed_blends=WEIGHTS, baseline=f'fourth-round frozen CatBoost {FOURTH_ROUNDS}',
        expanded_features={str(key): value[0].columns.tolist() for key, value in expanded.items()},
        protect_low_groups='Each absolute bias of low groups within 0.5 of fourth-round baseline.',
        peak_guard='Minimize mean annual P90 RMSE with overall RMSE <= 1.005x fourth round and low groups protected.',
        information_timing='Same-day gases only. All PM2.5 predictors represent earlier calendar dates.',
        cutoff_for_selection='No value from the reused 2023–25 fixed holdout enters selection.',
    )
    (output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks = [executor.submit(historical_fold, data, base, base_ridge, expanded, year,
                                 checkpoints, recipes, not extend) for year in YEARS]
        for ix, future in enumerate(as_completed(tasks), 1):
            jobs.extend(future.result())
            print(f'Earlier annual folds complete: {ix}/{len(YEARS)}', flush=True)
    annual, choices, chosen = select(jobs)
    annual.to_csv(output/'historical_yearly_scores.csv', index=False, encoding='utf-8-sig')
    choices.to_csv(output/'candidate_cv.csv', index=False, encoding='utf-8-sig')
    frozen = pd.DataFrame([dict(model=name, **row.to_dict()) for name, row in chosen.items()])
    frozen.to_csv(output/'frozen_candidates.csv', index=False, encoding='utf-8-sig')
    print(frozen.round(4).to_string(index=False), flush=True)
    validate_final(data, expanded, chosen, output)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extend', action='store_true', help='Extend the unweighted regional recipe after a pilot limit hit.')
    main(parser.parse_args().extend)
