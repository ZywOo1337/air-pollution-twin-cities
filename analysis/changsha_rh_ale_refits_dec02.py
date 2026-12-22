"""Replay the fixed RH ALE contrasts with independent train/holdout date-block draws."""
from concurrent.futures import ThreadPoolExecutor, as_completed

from changsha_rh_ale_dec02 import CANDIDATE, FEATURE, inputs, local_differences
from changsha_rh_decomposition_dec02 import BASE, POOLED, SEED, row_stats
from fit_changsha_four_context_threshold import blocks, matrix, params, sample_weights
from model_changsha_pm25_ozone import (
    SOURCE, TEST_START, design_matrix, json, load_records, np, pd, write_csv, xgb,
)


OUT = BASE / 'followup_dec02/ale'
EDGES = np.array([85., CANDIDATE, 92., 95.])
REPEATS = 100


def summarize(prediction_difference, weights, bins):
    counts = np.bincount(bins, weights=weights, minlength=3)
    totals = np.bincount(bins, weights=weights * prediction_difference, minlength=3)
    local = np.divide(totals, counts, out=np.full(3, np.nan), where=counts > 0)
    below, above, upper = local
    slope_diff = above / (92 - CANDIDATE) - below / (CANDIDATE - 85)
    return np.array([below, above, above + upper, slope_diff])


def main():
    frame, evaluate, archived, _ = inputs()
    records = load_records(SOURCE)
    feature_frame, specs, _ = design_matrix(records)
    train_mask = records.Date.lt(TEST_START)
    train = records.loc[train_mask].reset_index(drop=True)
    test = records.loc[~train_mask].reset_index(drop=True)
    xtrain = feature_frame.loc[train_mask, specs['weather_o3']].reset_index(drop=True)
    labels = pd.read_csv(BASE / '四情景_逐站点日分组.csv').state.to_numpy()
    fit_state = labels[train_mask] == 2
    test_state = labels[~train_mask] == 2
    mask = frame[FEATURE].gt(85) & frame[FEATURE].le(95)
    chosen = frame.loc[mask].reset_index(drop=True)
    evaluation = evaluate.loc[mask].reset_index(drop=True)
    bins = np.searchsorted(EDGES[1:-1], chosen[FEATURE], side='left')
    lows, highs = EDGES[bins], EDGES[bins + 1]
    train_blocks, test_blocks = blocks(train), blocks(test)
    point = {
        key: summarize(local_differences(model, evaluation, lows, highs), np.ones(len(chosen)), bins)
        for key, model in archived.items()
    }
    original = pd.read_csv(OUT / '情景2_88.55附近ALE增量.csv')
    for name, contrasts in point.items():
        reference = original[original.model.eq(name) & original.sensitivity.eq('all_archived')]
        for delta, (lo, hi) in zip(contrasts, [(85, CANDIDATE), (CANDIDATE, 92), (CANDIDATE, 95)]):
            expected = reference.loc[reference.rh_lo_pct.eq(lo) & reference.rh_hi_pct.eq(hi), 'local_delta']
            np.testing.assert_allclose(delta, expected.item(), rtol=1e-8, atol=.00001)

    pooled = json.loads((POOLED / '建模元数据.json').read_text(encoding='utf-8'))['models']['weather_o3']
    split = pd.read_csv(BASE / 'stratified/冻结参数.csv').set_index('state').loc[2]
    settings = {
        'pooled': (pooled['parameters'], pooled['selection']['rounds'], np.ones(len(train), dtype=bool)),
        'state2': (params(int(split.depth)), int(split.rounds), fit_state),
    }
    results = np.full((REPEATS, len(settings), 4), np.nan)

    def draw(rep):
        train_w = sample_weights(train_blocks, len(train), np.random.default_rng(SEED + rep))
        test_w = sample_weights(test_blocks, len(test), np.random.default_rng(SEED + 3000 + rep))
        weight = test_w[test_state][mask.to_numpy()]
        estimates = []
        for parameters, rounds, use in settings.values():
            selected = use & (train_w > 0)
            dtrain = matrix(xtrain.loc[selected], train.CPM[selected], train_w[selected].astype('float32'))
            model = xgb.train(dict(parameters, device='cpu', nthread=2), dtrain, num_boost_round=rounds)
            response = local_differences(model, evaluation, lows, highs)
            estimates.append(summarize(response, weight, bins))
        return rep, estimates

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(draw, rep) for rep in range(REPEATS)]
        for done, job in enumerate(as_completed(jobs), start=1):
            rep, estimates = job.result()
            results[rep] = estimates
            if done % 10 == 0:
                print(f'ALE date-block refits {done}/{REPEATS}', flush=True)

    increments = []
    for model_i, (name, contrast) in enumerate(point.items()):
        for position, (low, high) in enumerate([(85, CANDIDATE), (CANDIDATE, 92), (CANDIDATE, 95), (85, 92)]):
            support = chosen[chosen[FEATURE].gt(low) & chosen[FEATURE].le(high)]
            increments.append(dict(
                model=name, measure='increment' if position < 3 else 'slope_change',
                rh_lo_pct=low, rh_hi_pct=high, n=len(support), dates=support.Date.nunique(),
                **row_stats(contrast[position], results[:, model_i, position]),
            ))
    summary = pd.DataFrame(increments)
    write_csv(summary, OUT / '情景2_88.55附近ALE_重训区间.csv')
    np.savez_compressed(OUT / 'ale_refits.npz', draws=results, edges=EDGES, model_ids=list(settings))
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
