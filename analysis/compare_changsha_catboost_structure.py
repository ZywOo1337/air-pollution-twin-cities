"""Compare a finite grid of CatBoost structures on the frozen Changsha predictors."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from refine_changsha_decline_risk import (
    DEST, KEYS, OOF_YEARS, PAPER, RAW as SIXTH, TEST_START, YEARS, bootstrap_scores,
    dates_in_year, decline_inputs, input_design, json, np, pd, prepare,
    states_at_cutoff, variants as decline_variants,
)
from compare_changsha_catboost_dynamics import (
    CatBoostRegressor, Pool, cat_predict, fit_anchor, replay_ridge, transform,
)

OUT = DEST / 'seventh_round_structure'
BASE = 'sixth_round'
BLENDS = (.35, .70, 1.)
THREADS = 2


@dataclass(frozen=True)
class Structure:
    depth: int
    penalty: float
    checkpoints: tuple[int, ...]


STRUCTURES = {
    'shallow': Structure(4, 4., (700, 1100, 1500, 1900)),
    'medium': Structure(6, 9., (480, 750, 1000, 1300)),
    'deep': Structure(7, 12., (350, 600, 800, 1000)),
}


def base_history(data, features):
    regional = np.full(len(data), np.nan)
    for year in OOF_YEARS:
        valid = dates_in_year(data, year)
        with np.load(SIXTH / f'base_oof_{year}.npz', allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored['ids'], data.source_excel_row[valid].to_numpy())
            regional[valid] = stored['prediction']
    assert np.isfinite(regional[data.Date.between('2017-03-01', '2023-02-28')]).all()
    truth = data.CPM.to_numpy(dtype=float)
    lag = features.hist_CPM_lag1.to_numpy(dtype=float)
    layout = decline_inputs(features, regional)
    selection = json.loads((SIXTH / 'decline_correction.json').read_text('utf-8'))['selected']
    expected = pd.read_csv(PAPER/'第六轮优化'/'第六轮_回落修正_逐年选参.csv')
    expected = expected.loc[expected.candidate.eq(selection)].set_index('year')
    forecasts = {}
    for year in YEARS:
        previous = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        valid = dates_in_year(data, year)
        fit = previous & np.isfinite(regional)
        cutoff = np.quantile(truth[previous], .90)
        prediction, _ = decline_variants(data, layout, truth, lag, fit, valid, cutoff, selection)
        loss = np.sqrt(np.mean((prediction-truth[valid])**2))
        np.testing.assert_allclose(loss, expected.loc[year, 'RMSE'], rtol=0, atol=1e-8)
        forecasts[year] = prediction
    return forecasts


def fit_tree(design, labels, spec, rounds):
    model = CatBoostRegressor(
        iterations=rounds, depth=spec.depth, l2_leaf_reg=spec.penalty, learning_rate=.07,
        random_seed=20261124, thread_count=THREADS, loss_function='RMSE', verbose=False,
        allow_writing_files=False, bootstrap_type='Bernoulli', subsample=.85, rsm=.90,
        border_count=48,
    )
    model.fit(Pool(design, label=labels))
    return model


def measure(frame, pred, cutoff):
    observed = frame.CPM.to_numpy(dtype=float)
    residual = pred-observed
    high = observed >= cutoff
    nonfestival = frame.cny_relative_day.abs().to_numpy() > 1
    change = observed - frame.hist_CPM_lag1.to_numpy()
    fall = high & (change < -30)
    rise = high & (change > 70)
    def rmse(rows):
        return np.sqrt(np.mean(residual[rows]**2))
    def by_date_mae(rows):
        return pd.Series(np.abs(residual[rows]), index=frame.Date[rows]).groupby(level=0).mean().mean()
    return dict(
        R2=1-np.dot(residual, residual)/np.sum((observed-observed.mean())**2),
        RMSE=rmse(slice(None)), MAE=np.abs(residual).mean(), bias=residual.mean(),
        P90_RMSE=rmse(high), P90_bias=residual[high].mean(),
        ordinary_P90_RMSE=rmse(high & nonfestival),
        rise_date_MAE=by_date_mae(rise), fall_date_MAE=by_date_mae(fall),
        low1_bias=residual[frame.state.eq(2)].mean(), low2_bias=residual[frame.state.eq(4)].mean(),
    )


def evaluation_frame(data, design, valid, train):
    frame = data.loc[valid, ['Date', 'CPM']].copy()
    frame['state'] = states_at_cutoff(data, train)[valid]
    for name in ['cny_relative_day', 'hist_CPM_lag1']:
        frame[name] = design[name][valid]
    return frame


def fit_fold(data, design, ridge, year, name, frozen):
    train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
    valid = dates_in_year(data, year)
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    truth = data.CPM.to_numpy(dtype=float)
    cutoff = np.quantile(truth[train], .9)
    target = transform(truth, .65)
    offset, _ = fit_anchor(design, target, train, np.ones(train.sum()), columns=ridge)
    spec = STRUCTURES[name]
    model = fit_tree(design.loc[train], (target-offset)[train], spec, max(spec.checkpoints))
    frame = evaluation_frame(data, design, valid, train)
    trials = []
    for rounds in spec.checkpoints:
        pred = cat_predict(model, offset, design, valid, 'power065', rounds)
        for blend in BLENDS:
            combined = frozen+blend*(pred-frozen)
            results = measure(frame, combined, cutoff)
            trials.append(dict(year=year, structure=name, rounds=rounds, blend=blend, **results))
    return trials


def lock_choices(history):
    ranked = history.groupby(['structure', 'rounds', 'blend'], as_index=False).mean(numeric_only=True)
    ranked = ranked.drop(columns='year')
    base = ranked.loc[ranked.structure.eq(BASE)].iloc[0]
    trials = ranked.loc[ranked.structure.ne(BASE)]
    overall = trials.sort_values(['RMSE', 'P90_RMSE']).iloc[0]
    admissible = trials[
        trials.RMSE.le(base.RMSE) & trials.MAE.le(base.MAE+.04)
        & trials.P90_RMSE.le(base.P90_RMSE+.35)
        & trials.ordinary_P90_RMSE.le(base.ordinary_P90_RMSE+.25)
        & trials.fall_date_MAE.le(base.fall_date_MAE+.6)
        & trials.low1_bias.abs().le(abs(base.low1_bias)+.20)
        & trials.low2_bias.abs().le(abs(base.low2_bias)+.20)
    ]
    choices = {'structure_overall': overall}
    if len(admissible):
        guarded = admissible.sort_values(['RMSE', 'P90_RMSE']).iloc[0]
        if not guarded.equals(overall):
            choices['structure_guarded'] = guarded
    return ranked, choices, len(admissible)


def evaluate_final(data, design, ridge, choices):
    reference = pd.read_csv(SIXTH/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    assert len(reference) == valid.sum() == 7304
    assert reference.Date.nunique() == 731
    pd.testing.assert_frame_equal(reference[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(reference.state, states_at_cutoff(data, train)[valid])
    table = reference[[*KEYS,'state','custom_year','get_season','decline_correction']].copy()
    table.rename(columns={'decline_correction':BASE}, inplace=True)
    truth = data.CPM.to_numpy(dtype=float)
    target = transform(truth, .65)
    cutoff = np.quantile(truth[train], .90)
    offset, anchor = fit_anchor(design, target, train, np.ones(train.sum()), columns=ridge)
    base = table[BASE].to_numpy()
    replay = {}
    saved = {}
    for label, selection in choices.items():
        key = selection.structure, int(selection.rounds)
        if key not in saved:
            structure, rounds = key
            model = fit_tree(design.loc[train], (target-offset)[train], STRUCTURES[structure], rounds)
            path = OUT / f'{structure}_{rounds}.cbm'
            model.save_model(str(path))
            anchor_path = path.with_suffix('.json')
            anchor_path.write_text(json.dumps(dict(ridge=anchor, columns=design.columns.tolist(),
                                                  power=.65), indent=2), encoding='utf-8')
            prediction = cat_predict(model, offset, design, valid, 'power065', rounds)
            restored = CatBoostRegressor()
            restored.load_model(str(path))
            metadata = json.loads(anchor_path.read_text('utf-8'))
            inputs = design.loc[valid, metadata['columns']]
            duplicate = np.power(np.maximum(replay_ridge(inputs, metadata['ridge'])
                                             + restored.predict(inputs, thread_count=THREADS), 1.),
                                 1./metadata['power'])-1.
            np.testing.assert_allclose(duplicate, prediction, rtol=0, atol=1e-10)
            saved[key] = prediction, duplicate
        original, duplicate = saved[key]
        table[label] = base+selection.blend*(original-base)
        replayed = base+selection.blend*(duplicate-base)
        replay[label] = dict(records=len(table), max_absolute_difference=float(
            np.max(np.abs(replayed-table[label].to_numpy())),
        ))
    models = [BASE, *choices]
    scores = bootstrap_scores(table, models, cutoff)
    diagnostic = evaluation_frame(data, design, valid, train).reset_index(drop=True)
    yearly = []
    for year, samples in table.groupby('custom_year'):
        for name in models:
            yearly.append(dict(year=year, model=name, **measure(
                diagnostic.loc[samples.index], samples[name].to_numpy(), cutoff,
            )))
    diagnostic_records = [dict(model=name, **measure(diagnostic, table[name].to_numpy(), cutoff))
                          for name in models]
    table.to_csv(OUT/'predictions.csv', index=False, encoding='utf-8-sig')
    scores.to_csv(OUT/'scores.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(yearly).to_csv(OUT/'yearly_scores.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(diagnostic_records).to_csv(OUT/'diagnostics.csv', index=False, encoding='utf-8-sig')
    (OUT/'replay_verification.json').write_text(json.dumps(replay, indent=2), encoding='utf-8')
    print(scores[scores.scope.isin(['全部','训练期P90以上'])].round(6).to_string(index=False), flush=True)
    print(pd.DataFrame(diagnostic_records).round(6).to_string(index=False), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    _, _, feature_sets = input_design(data, weather)
    design, ridge = feature_sets[True]
    assert design.shape[1] == 140
    protocol = dict(
        selection_years=YEARS, reused_comparison_start=str(TEST_START.date()),
        input_configuration='Fifth round regional_dynamics, 140 verified features.',
        structure_grid={name:asdict(spec) for name, spec in STRUCTURES.items()},
        blends=BLENDS, transformed_power=.65, sample_weight='uniform',
        selectors='Minimum earlier-fold overall RMSE; separately compare guarded winner if different.',
        safeguards='RMSE no higher, MAE +.04, P90 RMSE +.35, nonfestival P90 RMSE +.25, '
                   'date-balanced decline MAE +.60 and absolute low bias +.20, relative to round six.',
        comparison='2023–25 fixed comparison values are read after locking configurations.',
    )
    (OUT/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    frozen = base_history(data, design)
    history = []
    truth = data.CPM.to_numpy(dtype=float)
    for year, prediction in frozen.items():
        train = data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
        valid = dates_in_year(data, year)
        frame = evaluation_frame(data, design, valid, train)
        history.append(dict(year=year, structure=BASE, rounds=0, blend=0.,
                            **measure(frame, prediction, np.quantile(truth[train], .9))))
    with ThreadPoolExecutor(max_workers=3) as executor:
        jobs = {executor.submit(fit_fold, data, design, ridge, y, name, frozen[y]):(y,name)
                for y in YEARS for name in STRUCTURES}
        for n, job in enumerate(as_completed(jobs), 1):
            history.extend(job.result())
            print(f'Historical fits complete {n}/{len(jobs)}: {jobs[job]}', flush=True)
    rows = pd.DataFrame(history).sort_values(['year', 'structure', 'rounds', 'blend'])
    ranked, choices, eligible = lock_choices(rows)
    rows.to_csv(OUT/'historical_yearly_scores.csv', index=False, encoding='utf-8-sig')
    ranked.to_csv(OUT/'candidate_cv.csv', index=False, encoding='utf-8-sig')
    locked = pd.DataFrame([dict(model=label, **selection.to_dict(), feasible_count=eligible)
                           for label, selection in choices.items()])
    locked.to_csv(OUT/'frozen_candidates.csv', index=False, encoding='utf-8-sig')
    print(locked.round(6).to_string(index=False), flush=True)
    evaluate_final(data, design, ridge, choices)


if __name__ == '__main__':
    main()
