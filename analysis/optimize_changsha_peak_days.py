"""Fit and gate peak-focused estimators using the pre-2023 Changsha annual folds."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from balance_changsha_pollution_model import (
    DEST, KEYS, PAPER, RAW as PRIOR, TEST_START, YEARS, Recipe, bootstrap_scores,
    build_design, evaluate_arrays, fit_anchor, fit_candidate, fit_inputs, json,
    matrix, np, paired_bias, params, pd, predict, prepare, states_at_cutoff, transform, xgb,
)

RAW = DEST / 'fourth_round'
REPORT = PAPER / '第四轮优化'
CHECKPOINTS = (180, 340, 540, 740)
GASES = ('CO3', 'CCO', 'CNO2', 'CSO2')


@dataclass(frozen=True)
class PeakRecipe:
    extended: bool
    depth: int
    power: float
    tail_weight: float
    jump_weight: float = 1.
    persistence_share: float = 0.


RECIPES = {
    'existing_power_weighted': PeakRecipe(False, 5, .65, 2.),
    'extended_power': PeakRecipe(True, 5, .65, 1.),
    'extended_power_weighted': PeakRecipe(True, 5, .65, 1.8),
    'extended_power_strong': PeakRecipe(True, 5, .65, 2.8),
    'extended_raw': PeakRecipe(True, 5, 1., 1.),
    'extended_raw_weighted': PeakRecipe(True, 5, 1., 1.8),
    'extended_jump': PeakRecipe(True, 5, .65, 1., jump_weight=2.8),
    'extended_raw_jump': PeakRecipe(True, 7, 1., 1., jump_weight=2.8),
    'extended_continuity': PeakRecipe(True, 5, .65, 1.8, persistence_share=.4),
}
MIXES = (('direct', 1.), ('direct', .65), ('gate', .65), ('gate', 1.))


def add_peak_features(data, existing, ridge):
    additions = pd.DataFrame(index=data.index)
    calendar = pd.date_range(data.Date.min(), data.Date.max())
    city = data.groupby('Date')[list(GASES)].median().reindex(calendar)
    previous_gas = city.shift(1).rolling(7, min_periods=3).median()
    assert previous_gas.index.equals(city.index)
    event = existing['cny_relative_day'].between(13, 15).astype(float)
    additions['lantern_calendar_window'] = event
    additions['new_year_calendar_window'] = (
        ((data.Date.dt.month == 12) & (data.Date.dt.day == 31))
        | ((data.Date.dt.month == 1) & (data.Date.dt.day == 1))
    ).astype(float)
    for gas in GASES:
        today = city[gas].reindex(data.Date).to_numpy(dtype=float)
        prior = previous_gas[gas].reindex(data.Date).to_numpy(dtype=float)
        additions[f'city_{gas}_above_prior_week'] = today-prior
        additions[f'city_{gas}_relative_to_prior_week'] = np.log1p(np.maximum(today, 0))-np.log1p(np.maximum(prior, 0))
        quantiles = data.groupby('Date')[gas].quantile([.25, .75]).unstack()
        additions[f'city_{gas}_IQR'] = data.Date.map(quantiles[.75]-quantiles[.25])
    for suffix, flag in [('cny_eve', existing.cny_eve), ('cny_day0', existing.cny_day0),
                         ('lantern', event), ('new_year', additions.new_year_calendar_window)]:
        additions[f'city_SO2_anomaly_{suffix}'] = additions.city_CSO2_relative_to_prior_week * flag
    index = data.set_index(['Site', 'Date']).CPM
    for days in (2, 3):
        key = pd.MultiIndex.from_arrays([data.Site, data.Date-pd.Timedelta(days=days)])
        additions[f'pm_lag{days}'] = index.reindex(key).to_numpy(dtype=float)
    additions['pm_previous_day_change'] = existing.hist_CPM_lag1-additions.pm_lag2
    wide = existing.join(additions.astype(np.float32))
    extended_ridge = [
        *ridge, 'city_CSO2_relative_to_prior_week', 'city_CCO_relative_to_prior_week',
        'city_CNO2_relative_to_prior_week', 'city_SO2_anomaly_cny_eve', 'city_SO2_anomaly_cny_day0',
        'lantern_calendar_window', 'new_year_calendar_window', 'pm_previous_day_change',
    ]
    assert {'CPM', 'state', 'Regime_code'}.isdisjoint(wide)
    return wide, extended_ridge


def fit_specialist(data, design, columns, ridge, recipe, train, rounds):
    y = data.CPM.to_numpy(dtype=float)
    source = design.hist_CPM_lag1.to_numpy(dtype=float)
    threshold = np.quantile(y[train], .9)
    high = y[train] >= threshold
    jump = (y-source)[train]
    jump_limit = np.quantile(jump[np.isfinite(jump) & (jump > 0)], .9)
    weights = np.where(high, recipe.tail_weight, 1.)
    weights *= np.where(high & (jump >= jump_limit), recipe.jump_weight, 1.)
    weights /= weights.mean()
    target = transform(y, recipe.power)
    offset, anchor = fit_anchor(design, target, train, weights, columns=ridge)
    share = recipe.persistence_share
    offset = np.where(np.isfinite(source), (1.-share)*offset+share*transform(source, recipe.power), offset)
    model = xgb.train(params(recipe.depth), matrix(design, target-offset, columns, train, weights),
                      num_boost_round=rounds)
    return model, offset, anchor


def run_fold(data, existing, wide, ridge, extended_ridge, year, item):
    cutoff = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(cutoff).to_numpy()
    valid = (data.Date.ge(cutoff) & data.Date.lt(pd.Timestamp(year+1, 3, 1))).to_numpy()
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    if item is None:
        # Rebuild the two frozen third-round comparators with their documented configurations.
        states = states_at_cutoff(data, train)
        columns = existing.columns.tolist()
        cfg = Recipe(True, True, 5, .65, 1.)
        model, offset, _ = fit_candidate(data, existing, columns, ridge, cfg, train, states, 850)
        v560 = predict(model, offset, existing, columns, valid, .65, 560)
        v850 = predict(model, offset, existing, columns, valid, .65, 850)
        base_columns = json.loads((DEST/'second_round'/'high_tail.json').read_text('utf-8'))['tree_columns']
        take, w, labels, second_offset, _, par = fit_inputs(
            data, existing, 'ridge_plus_xgb', ('all', 7, 1.), cutoff,
        )
        tree = xgb.train(par, matrix(existing, labels, base_columns, take, w), num_boost_round=176)
        old = tree.predict(matrix(existing, labels, base_columns, valid)).astype(float) + second_offset[valid]
        return year, {'accuracy': v560*.75+old*.25, 'balanced': v850}
    name, recipe = item
    features = wide if recipe.extended else existing
    columns = features.columns.tolist()
    anchor_columns = extended_ridge if recipe.extended else ridge
    tree, offset, _ = fit_specialist(data, features, columns, anchor_columns, recipe, train, CHECKPOINTS[-1])
    return year, {(name, step): predict(tree, offset, features, columns, valid, recipe.power, step)
                  for step in CHECKPOINTS}


def combine(prior, specialist, mode, strength, lower, upper):
    weight = strength if mode == 'direct' else strength*np.clip((prior-lower)/(upper-lower), 0., 1.)
    return prior + weight*(specialist-prior)


def score_configurations(data, predictions):
    rows = []
    for year in YEARS:
        start = pd.Timestamp(year, 3, 1)
        train = data.Date.lt(start).to_numpy()
        valid = (data.Date.ge(start) & data.Date.lt(pd.Timestamp(year+1, 3, 1))).to_numpy()
        y = data.CPM.to_numpy(dtype=float)
        lower, upper = np.quantile(y[train], [.70, .9])
        group = states_at_cutoff(data, train)[valid]
        base = predictions[year]
        for name in ('accuracy', 'balanced'):
            rows.append(dict(year=year, recipe=name, rounds=0, reference=name, mode='frozen', strength=0.,
                             **evaluate_arrays(y[valid], base[name], group, upper)))
        for recipe_name in RECIPES:
            for step in CHECKPOINTS:
                spec = base[recipe_name, step]
                for mode, weight in MIXES:
                    # Fit and select mixtures against the same chronology as the base model.
                    for name in ('accuracy', 'balanced') if weight < 1 or mode == 'gate' else ('balanced',):
                        out = combine(base[name], spec, mode, weight, lower, upper)
                        rows.append(dict(year=year, recipe=recipe_name, rounds=step, reference=name,
                                         mode=mode, strength=weight,
                                         **evaluate_arrays(y[valid], out, group, upper)))
    annual = pd.DataFrame(rows)
    keys = ['recipe', 'rounds', 'reference', 'mode', 'strength']
    mean = annual.groupby(keys, as_index=False).mean(numeric_only=True).drop(columns='year')
    old = mean.loc[mean.recipe.eq('balanced')].iloc[0]
    baseline = mean.loc[mean.recipe.eq('accuracy')].iloc[0]
    trials = mean[mean['mode'].ne('frozen')]
    allowed = trials[
        trials.RMSE.le(baseline.RMSE*1.01) & trials.MAE.le(old.MAE*1.01)
        & trials.bias_2.abs().le(abs(old.bias_2)+.15)
        & trials.bias_4.abs().le(abs(old.bias_4)+.15)
    ]
    if allowed.empty:
        raise RuntimeError('No candidate satisfies the historical error and bias bounds.')
    chosen = allowed.sort_values(['peak_RMSE', 'RMSE'], kind='stable').iloc[0].to_dict()
    return annual, mean, chosen


def evaluate_holdout(data, existing, wide, ridge, extended_ridge, selected):
    archived = pd.read_csv(PRIOR/'逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    pd.testing.assert_frame_equal(archived[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    assert len(archived) == int(valid.sum()) == 7304
    np.testing.assert_array_equal(states_at_cutoff(data, train)[valid], archived.state)
    recipe = RECIPES[selected['recipe']]
    features = wide if recipe.extended else existing
    columns = features.columns.tolist()
    rounds = int(selected['rounds'])
    anchor_columns = extended_ridge if recipe.extended else ridge
    tree, offset, anchor = fit_specialist(data, features, columns, anchor_columns, recipe, train, rounds)
    spec = predict(tree, offset, features, columns, valid, recipe.power, rounds)
    lower, upper = np.quantile(data.CPM[train], [.70, .9])
    archived['peak'] = combine(archived[selected['reference']].to_numpy(), spec, selected['mode'],
                               selected['strength'], lower, upper)
    tree.save_model(RAW/'peak.ubj')
    (RAW/'peak.json').write_text(json.dumps(dict(
        selection=selected, architecture=asdict(recipe), tree_columns=columns, ridge=anchor,
        gate_low=lower, gate_high=upper,
    ), indent=2, ensure_ascii=False), encoding='utf-8')
    archived.to_csv(RAW/'逐站日预测.csv', index=False, encoding='utf-8-sig')
    compare = ['balanced', 'accuracy', 'peak']
    stats = bootstrap_scores(archived, compare, upper)
    stats.to_csv(REPORT/'第四轮_同样本验证.csv', index=False, encoding='utf-8-sig')
    paired_bias(archived, compare).to_csv(REPORT/'第四轮_偏差变化配对区间.csv', index=False, encoding='utf-8-sig')
    y = archived.CPM.to_numpy(dtype=float)
    lag = existing.hist_CPM_lag1[valid].to_numpy(dtype=float)
    diagnostics = {'P90以上': y >= upper, '实测200及以上': y >= 200,
                   '高浓度且较前日增加70以上': (y >= upper) & (y-lag > 70),
                   '高浓度且较前日下降30以上': (y >= upper) & (y-lag < -30)}
    diagnostics.update({f'留出年份{year}': archived.custom_year.eq(year).to_numpy()
                        for year in archived.custom_year.unique()})
    rows = []
    for label, use in diagnostics.items():
        for name in compare:
            err = archived[name].to_numpy()[use]-y[use]
            rows.append(dict(scope=label, model=name, n=int(use.sum()), days=archived.Date[use].nunique(),
                             RMSE=np.sqrt(np.square(err).mean()), bias=err.mean()))
    diagnostic_table = pd.DataFrame(rows)
    diagnostic_table.to_csv(REPORT/'第四轮_高浓度及骤升骤降复核.csv', index=False, encoding='utf-8-sig')
    print(stats.round(4).to_string(index=False), flush=True)
    print(diagnostic_table.round(4).to_string(index=False), flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    existing, _, ridge = build_design(data, weather)
    wide, extended_ridge = add_peak_features(data, existing, ridge)
    protocol = dict(
        recipes={name: asdict(recipe) for name, recipe in RECIPES.items()},
        checkpoints=CHECKPOINTS, mixture_options=MIXES, selection_years=YEARS,
        same_day_pm_used_as_predictor=False, added=[c for c in wide if c not in existing],
        objective='Lowest annual average P90 RMSE subject to overall and low-scenario constraints.',
        constraints='Overall RMSE <= 101% of third-round accuracy, MAE <= 101% of third-round balanced, '
                    'absolute low-scenario biases <= third-round balanced by at most 0.15 each.',
        gate='Linear weight from historical training P70 to P90 based on the base model estimate.',
        verification='2023–25 are repeated historical comparison dates. Model selection uses prior folds.',
    )
    (RAW/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    predictions = {year: {} for year in YEARS}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(run_fold, data, existing, wide, ridge, extended_ridge, year, item)
                for item in [None, *RECIPES.items()] for year in YEARS]
        for i, job in enumerate(as_completed(jobs), 1):
            year, out = job.result()
            predictions[year].update(out)
            if i % 8 == 0:
                print(f'训练期逐年拟合 {i}/{len(jobs)}', flush=True)
    annual, mean, chosen = score_configurations(data, predictions)
    third = pd.read_csv(PAPER/'第三轮优化'/'第三轮_锁定方案.csv').set_index('model')
    for baseline in ('accuracy', 'balanced'):
        result = mean.loc[mean.recipe.eq(baseline), 'RMSE'].iat[0]
        np.testing.assert_allclose(result, third.loc[baseline, 'RMSE'], atol=1e-6, rtol=0)
    annual.to_csv(REPORT/'第四轮_年度选参.csv', index=False, encoding='utf-8-sig')
    mean.to_csv(REPORT/'第四轮_候选方案.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([chosen]).to_csv(REPORT/'第四轮_锁定方案.csv', index=False, encoding='utf-8-sig')
    print('锁定配置', chosen, flush=True)
    evaluate_holdout(data, existing, wide, ridge, extended_ridge, chosen)


if __name__ == '__main__':
    main()
