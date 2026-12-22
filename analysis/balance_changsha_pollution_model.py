"""Tune lower-concentration calibration using only the historical selection years."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from refine_changsha_pollution_model import (
    ANCHOR_COLUMNS, DEST, PAPER, RAW as PREVIOUS, TEST_START, YEARS, bootstrap_scores,
    fit_anchor, fit_inputs, json, make_design, matrix, np, params, pd, prepare, xgb,
)
from changsha_factor_switch_boot import blocks
from model_changsha_pm25_ozone import GASES

RAW = DEST / 'third_round'
REPORT = PAPER / '第三轮优化'
CHECKPOINTS = (140, 220, 320, 440, 560, 700, 850)
CONCENTRATION_CUTOFF = .90
KEYS = ['source_excel_row', 'Site', 'Date', 'CPM', 'CO3']
GAS_COLUMNS = ['CO3', *GASES]


@dataclass(frozen=True)
class Recipe:
    network: bool
    extended_ridge: bool
    depth: int
    power: float
    low_weight: float


RECIPES = {
    'base_power': Recipe(False, False, 7, .65, 1.),
    'base_low_loss': Recipe(False, False, 7, 1., 1.5),
    'base_sqrt': Recipe(False, False, 7, .5, 1.),
    'network_raw_d5': Recipe(True, True, 5, 1., 1.),
    'network_raw_d7': Recipe(True, True, 7, 1., 1.),
    'network_power_d5': Recipe(True, True, 5, .65, 1.),
    'network_power_d7': Recipe(True, True, 7, .65, 1.),
    'network_low_loss_d5': Recipe(True, True, 5, 1., 1.5),
    'network_low_loss_d7': Recipe(True, True, 7, 1., 1.5),
    'network_sqrt_d7': Recipe(True, True, 7, .5, 1.),
    'network_raw_original_ridge': Recipe(True, False, 7, 1., 1.),
}


def build_design(data, weather):
    original, routes = make_design(data, weather)
    lean = routes['combined']
    signals = {}
    # Only same-day gas observations can enter the network summaries.
    for name in GAS_COLUMNS:
        pivot = data.pivot(index='Date', columns='Site', values=name)
        donors = pivot.reindex(data.Date).to_numpy(dtype=float, copy=True)
        donors[np.arange(len(data)), pivot.columns.get_indexer(data.Site)] = np.nan
        available = np.isfinite(donors).any(axis=1)
        other = np.full(len(data), np.nan)
        other[available] = np.nanmedian(donors[available], axis=1)
        signals[f'other_sites_{name}_same_day'] = other
        signals[f'local_vs_other_{name}'] = data[name].to_numpy(dtype=float) - other
    anchor_extras = [f'other_sites_{name}_same_day' for name in ('CCO', 'CNO2', 'CO3')]
    for name in ['CCO', 'CNO2']:
        current = original[name].clip(lower=0)
        lagged = original[f'lag1_{name}'].clip(lower=0)
        ratio = (current+1) / (lagged+1)
        signals[f'pm_scaled_by_{name}_change'] = original.hist_CPM_lag1 * ratio.clip(.25, 4.)
        signals[f'log_change_{name}'] = np.log(ratio)
        anchor_extras.append(f'pm_scaled_by_{name}_change')
        for phase in ['doy_sin', 'doy_cos']:
            term = f'{name}_times_{phase}'
            signals[term] = current * original[phase]
            anchor_extras.append(term)
    design = original.join(pd.DataFrame(signals, index=data.index).astype(np.float32))
    assert design.index.equals(data.index) and design.columns.is_unique
    assert {'CPM', 'state', 'Regime_code'}.isdisjoint(design.columns)
    return design, lean, [*ANCHOR_COLUMNS, *anchor_extras]


def states_at_cutoff(data, train):
    sample = data.assign(vent=data.Wind_speed * data.Day_BLH)
    keys = ['Site', 'get_season']
    reference = sample[train].groupby(keys).agg(
        vent_median=('vent', 'median'), pm_median=('CPM', 'median'),
    )
    joined = sample.join(reference, on=keys, validate='many_to_one')
    assert joined.pm_median.notna().all() and joined.vent_median.notna().all()
    states = 1 + 2 * joined.vent.lt(joined.vent_median).astype(int) + joined.CPM.le(joined.pm_median)
    return states.to_numpy()


def transform(values, power):
    return np.power(np.maximum(values, 0) + 1., power)


def fit_candidate(data, design, columns, ridge_columns, recipe, train, states, rounds):
    truth = data.CPM.to_numpy(dtype=float)
    weights = np.where(states[train] % 2 == 0, recipe.low_weight, 1.)
    weights /= weights.mean()
    if not recipe.extended_ridge:
        ridge_columns = ANCHOR_COLUMNS
    target = transform(truth, recipe.power)
    offset, anchor = fit_anchor(design, target, train, weights, columns=ridge_columns)
    residual = target - offset
    model = xgb.train(params(recipe.depth), matrix(design, residual, columns, train, weights),
                      num_boost_round=rounds)
    return model, offset, anchor


def predict(model, offset, design, columns, valid, power, rounds):
    values = xgb.DMatrix(design.loc[valid, columns], nthread=2)
    residual = model.predict(values, iteration_range=(0, rounds)).astype(float)
    return np.power(np.maximum(residual + offset[valid], 1.), 1./power) - 1.


def evaluate_arrays(truth, prediction, states, cutoff):
    difference = prediction-truth
    high = truth >= cutoff
    metrics = dict(RMSE=np.sqrt(np.square(difference).mean()),
                   MAE=np.abs(difference).mean(),
                   peak_RMSE=np.sqrt(np.square(difference[high]).mean()),
                   peak_bias=difference[high].mean())
    for state in range(1, 5):
        metrics[f'bias_{state}'] = difference[states == state].mean()
    return metrics


def compare_fold(data, design, base_columns, ridge_columns, cfg, year):
    date = pd.Timestamp(year, 3, 1)
    train = data.Date.lt(date).to_numpy()
    select = (data.Date.ge(date) & data.Date.lt(pd.Timestamp(year+1, 3, 1))).to_numpy()
    assert data.Date[train].max() < data.Date[select].min() and data.Date[select].max() < TEST_START
    states = states_at_cutoff(data, train)
    truth = data.CPM.to_numpy(dtype=float)
    cutoff = np.quantile(truth[train], CONCENTRATION_CUTOFF)
    if cfg is None:
        name = 'second_round'
        take, weights, residual, offset, _, par = fit_inputs(
            data, design, 'ridge_plus_xgb', ('all', 7, 1.), date,
        )
        assert np.array_equal(train, take)
        estimator = xgb.train(par, matrix(design, residual, base_columns, train, weights),
                              num_boost_round=176)
        out = estimator.predict(matrix(design, residual, base_columns, select)).astype(float) + offset[select]
        return [(name, 176, year, out, truth[select], states[select], cutoff)]
    name, recipe = cfg
    columns = design.columns.tolist() if recipe.network else base_columns
    model, offset, _ = fit_candidate(data, design, columns, ridge_columns, recipe, train, states, CHECKPOINTS[-1])
    return [(name, rounds, year, predict(model, offset, design, columns, select, recipe.power, rounds),
             truth[select], states[select], cutoff) for rounds in CHECKPOINTS]


def select_on_past(results):
    prior = {year: values for name, rnd, year, values, *_ in results if name == 'second_round'}
    stats = []
    for name, rounds, year, fitted, y, states, cutoff in results:
        for weight in (1., .75) if name != 'second_round' else (1.,):
            pred = weight*fitted+(1-weight)*prior[year]
            stats.append(dict(recipe=name, rounds=rounds, blend=weight, year=year,
                              **evaluate_arrays(y, pred, states, cutoff)))
    by_year = pd.DataFrame(stats).sort_values(['recipe', 'rounds', 'blend', 'year'])
    keys = ['recipe', 'rounds', 'blend']
    sizes = by_year.groupby(keys).size()
    assert sizes.eq(len(YEARS)).all()
    avg = by_year.groupby(keys, as_index=False).mean(numeric_only=True).drop(columns='year')
    avg['low_bias'] = (avg.bias_2.abs() + avg.bias_4.abs()) / 2.
    old = avg.loc[avg.recipe.eq('second_round')].iloc[0]
    trial = avg[avg.recipe.ne('second_round')]
    winner = trial.sort_values(['RMSE', 'peak_RMSE']).iloc[0]
    screen = trial[
        trial.RMSE.le(min(old.RMSE, 1.02*winner.RMSE))
        & trial.peak_RMSE.le(1.03*old.peak_RMSE)
        & trial.bias_2.abs().le(abs(old.bias_2))
        & trial.bias_4.abs().le(abs(old.bias_4))
    ]
    balanced = screen.sort_values(['low_bias', 'RMSE']).iloc[0] if len(screen) else None
    picks = {'accuracy': winner}
    if balanced is not None:
        picks['balanced'] = balanced
    return by_year, avg, old, picks


def paired_bias(frame, compare):
    rng = np.random.default_rng(20261124)
    strata = blocks(frame)
    report = []
    for group in [0, 1, 2, 3, 4]:
        selected = np.ones(len(frame), dtype=bool) if group == 0 else frame.state.eq(group).to_numpy()
        for model in compare[1:]:
            difference = (frame[model] - frame[compare[0]]).to_numpy()
            draws = np.zeros((2000, 2))
            for stratum in strata:
                summaries = np.asarray([
                    [len(b[selected[b]]), difference[b[selected[b]]].sum()] for b in stratum
                ])
                weights = rng.integers(len(summaries), size=(len(draws), len(summaries)))
                draws += summaries[weights].sum(axis=1)
            valid = draws[:, 0] > 0
            low, high = np.quantile(draws[valid, 1]/draws[valid, 0], [.025, .975])
            report.append(dict(state=group, model=model, bias_change=difference[selected].mean(),
                               bias_change_lo=low, bias_change_hi=high))
    return pd.DataFrame(report)


def evaluate_holdout(data, design, base_columns, ridge_columns, picks):
    previous = pd.read_csv(PREVIOUS / '逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    frame = previous[[*KEYS, 'state', 'custom_year', 'get_season', 'high_tail']].copy()
    frame = frame.rename(columns={'high_tail': 'second_round'})
    assert len(frame) == int(valid.sum()) == 7304
    pd.testing.assert_frame_equal(frame[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    states = states_at_cutoff(data, train)
    np.testing.assert_array_equal(states[valid], frame.state)
    for name, cfg in picks.items():
        recipe = RECIPES[cfg.recipe]
        rounds = int(cfg.rounds)
        columns = design.columns.tolist() if recipe.network else base_columns
        model, offset, anchor = fit_candidate(
            data, design, columns, ridge_columns, recipe, train, states, rounds,
        )
        out = predict(model, offset, design, columns, valid, recipe.power, rounds)
        frame[name] = cfg.blend*out+(1-cfg.blend)*frame.second_round
        model.save_model(RAW / f'{name}.ubj')
        (RAW / f'{name}.json').write_text(json.dumps(dict(
            recipe=cfg.recipe, settings=asdict(recipe), tree_columns=columns, ridge=anchor,
            rounds=rounds, blend=cfg.blend, blend_model='second_round/high_tail',
        ), ensure_ascii=False, indent=2), encoding='utf-8')
    frame.to_csv(RAW / '逐站日预测.csv', index=False, encoding='utf-8-sig')
    models = ['second_round', *picks]
    q90 = float(data.CPM[train].quantile(CONCENTRATION_CUTOFF))
    scores = bootstrap_scores(frame, models, q90)
    scores.to_csv(REPORT / '第三轮_同样本验证.csv', index=False, encoding='utf-8-sig')
    paired_bias(frame, models).to_csv(REPORT / '第三轮_偏差变化配对区间.csv', index=False, encoding='utf-8-sig')
    by_year = [
        dict(model=name, year=year, **evaluate_arrays(
            group.CPM.to_numpy(float), group[name].to_numpy(float), group.state.to_numpy(), q90))
        for year, group in frame.groupby('custom_year') for name in models
    ]
    pd.DataFrame(by_year).to_csv(REPORT / '第三轮_逐年复核.csv', index=False, encoding='utf-8-sig')
    print(scores.round(4).to_string(index=False), flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    design, base_columns, ridge_columns = build_design(data, weather)
    protocol = dict(
        selection_years=YEARS, holdout_start=str(TEST_START.date()), checkpoints=CHECKPOINTS,
        round_extension='Both historical selectors landed at the initial 440-round limit. '
                        'Extend the same grid for every recipe based on that limit.',
        recipes={name: asdict(recipe) for name, recipe in RECIPES.items()}, blend_weights=(1., .75),
        balanced='Minimize mean absolute bias of the two low scenarios, overall RMSE <= previous '
                 'and <= 1.02 x best new, peak RMSE <= 1.03 x previous, both low biases <= previous.',
        accuracy='Lowest mean annual overall RMSE among new candidates.',
        original_inputs=base_columns, added_inputs=[c for c in design if c not in base_columns],
        training_labels='Low concentration weighting applies to training observations only.',
        verification='The final period was already inspected. Use only the earlier years for selection.',
    )
    (RAW / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(compare_fold, data, design, base_columns, ridge_columns, item, year)
                for item in [None, *RECIPES.items()] for year in YEARS]
        for done, job in enumerate(as_completed(jobs), 1):
            results.extend(job.result())
            if done % 8 == 0:
                print(f'逐年验证 {done}/{len(jobs)}', flush=True)
    annually, summary, previous, picks = select_on_past(results)
    reference = json.loads((PREVIOUS / 'high_tail.json').read_text('utf-8'))['training']
    np.testing.assert_allclose(previous.RMSE, reference['cv_rmse'], rtol=0, atol=1e-6)
    np.testing.assert_allclose(previous.peak_RMSE, reference['cv_peak_rmse'], rtol=0, atol=1e-6)
    annually.to_csv(REPORT / '第三轮_训练期逐年筛选.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(REPORT / '第三轮_候选结果.csv', index=False, encoding='utf-8-sig')
    locked = pd.DataFrame([dict(model=name, **r.to_dict()) for name, r in {'second_round': previous, **picks}.items()])
    locked.to_csv(REPORT / '第三轮_锁定方案.csv', index=False, encoding='utf-8-sig')
    print(locked.round(4).to_string(index=False), flush=True)
    evaluate_holdout(data, design, base_columns, ridge_columns, picks)


if __name__ == '__main__':
    main()
