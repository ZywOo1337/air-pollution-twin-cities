"""Decompose archived Changsha RH SHAP values and quantify date-block uncertainty."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from fit_changsha_four_context_threshold import KEYS, blocks, matrix, params, sample_weights
from model_changsha_pm25_ozone import (
    OUT as POOLED, ROOT, SOURCE, TEST_START, design_matrix, json, load_records, np, pd,
    write_csv, xgb,
)


BASE = ROOT / 'outputs/changsha_four_states_threshold_20261130'
OUT = BASE / 'followup_dec02/decomposition'
STATE = 2
SEED = 20261202
PREDICT_LOCK = Lock()


def decompose(model, predictors, groups, device, verify=False):
    model.set_param({'device': device, 'nthread': 2})
    humidity = predictors.columns.get_loc('Day_RH')
    with PREDICT_LOCK:
        evaluation = matrix(predictors)
        interaction = model.predict(evaluation, pred_interactions=True)
        shap = model.predict(evaluation, pred_contribs=True)
        if verify:
            prediction = model.predict(evaluation, output_margin=True)
            np.testing.assert_allclose(shap.sum(axis=1, dtype=float), prediction,
                                       atol=.003, rtol=2e-5)
            np.testing.assert_allclose(interaction, interaction.swapaxes(1, 2),
                                       atol=.003, rtol=2e-5)
    np.testing.assert_allclose(interaction.sum(axis=2, dtype=float), shap,
                               atol=.003, rtol=2e-5)
    row = interaction[:, humidity, :-1].astype(float)
    main = row[:, humidity].copy()
    row[:, humidity] = 0
    remainder = row.sum(axis=1)
    np.testing.assert_allclose(main + remainder, shap[:, humidity], atol=.003, rtol=2e-5)
    pairs = [row[:, predictors.columns.get_indexer(names)].sum(axis=1) for names in groups.values()]
    np.testing.assert_allclose(np.sum(pairs, axis=0), remainder, atol=1e-6)
    return np.column_stack([shap[:, humidity], main, remainder, *pairs])


def window_estimates(values, weights, masks):
    means = np.full((len(masks), values.shape[1]), np.nan)
    for i, mask in enumerate(masks):
        weight = weights[mask]
        if weight.sum():
            means[i] = np.average(values[mask], axis=0, weights=weight)
    return means


def row_stats(point, distribution):
    finite = distribution[np.isfinite(distribution)]
    bounds = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
    return dict(mean=point, lo95=bounds[0], hi95=bounds[1], valid_refits=len(finite),
                fraction_negative=(finite < 0).mean() if len(finite) else np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--repeats', type=int, default=100)
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error('--repeats must be nonnegative')
    OUT.mkdir(parents=True, exist_ok=True)

    records = load_records(SOURCE)
    design, specs, feature_groups = design_matrix(records)
    x = design[specs['weather_o3']]
    groups = {label: fields for label, fields in feature_groups.items()
              if 'Day_RH' not in fields and set(fields).issubset(x.columns)}
    assert set(sum(groups.values(), [])) == set(x.columns) - {'Day_RH'}
    labels = pd.read_csv(BASE / '四情景_逐站点日分组.csv', parse_dates=['Date'])
    pd.testing.assert_frame_equal(records[KEYS], labels[KEYS])
    training = records.Date.lt(TEST_START).to_numpy()
    train, test = (records.loc[mask].reset_index(drop=True) for mask in (training, ~training))
    xtrain, xtest = (x.loc[mask].reset_index(drop=True) for mask in (training, ~training))
    train_state = labels.state.to_numpy()[training] == STATE
    test_state = labels.state.to_numpy()[~training] == STATE

    bins = pd.read_csv(BASE / 'followup/season_site/湿度过零点_固定窗口定义.csv').iloc[0]
    moderate = test.Day_RH.between(bins.left_rh_low, bins.left_rh_high)
    high = test.Day_RH.between(bins.right_rh_low, bins.right_rh_high)
    selected = test_state & (moderate | high).to_numpy()
    rows = test.loc[selected, KEYS + ['get_season', 'Day_RH', 'CPM']].reset_index(drop=True)
    explain = xtest.loc[selected].reset_index(drop=True)
    windows = [(restriction, number) for restriction in (0, 1) for number in (1, 2)]
    masks = [(moderate if number == 1 else high).to_numpy()[selected]
             & ((rows.Day_RH <= 100).to_numpy() if restriction else np.ones(len(rows), bool))
             for restriction, number in windows]
    assert [m.sum() for m in masks[:2]] == [722, 228]

    pooled_meta = json.loads((POOLED / '建模元数据.json').read_text(encoding='utf-8'))['models']['weather_o3']
    split_meta = pd.read_csv(BASE / 'stratified/冻结参数.csv').set_index('state').loc[STATE]
    models = [
        (POOLED / '模型/weather_o3.ubj', POOLED / '测试集_SHAP_weather_o3.csv', '相对湿度',
         pooled_meta['parameters'], pooled_meta['selection']['rounds'], np.ones(len(train), bool)),
        (BASE / 'stratified/context_2.ubj', BASE / 'stratified/留出期逐站SHAP.csv', 'RH_shap',
         params(int(split_meta.depth)), int(split_meta.rounds), train_state),
    ]
    components = ['总SHAP', '湿度主效应', '湿度交互贡献合计', *groups]
    points = []
    point_rows = []
    for model_id, (path, archived_path, archived_field, _, _, _) in enumerate(models, start=1):
        model = xgb.Booster()
        model.load_model(path)
        result = decompose(model, explain, groups, args.device, verify=True)
        archive = pd.read_csv(archived_path).set_index('source_excel_row')
        np.testing.assert_allclose(
            result[:, 0], archive.loc[rows.source_excel_row, archived_field], atol=.003, rtol=2e-5)
        point_rows.append(rows.assign(model=model_id, **dict(zip(components, result.T))))
        points.append(window_estimates(result, np.ones(len(rows)), masks))
    write_csv(pd.concat(point_rows), OUT / '湿度SHAP分解_逐站点日.csv')
    print(f'已核对两个存档模型的原始SHAP，共 {len(rows)} 条站点日', flush=True)
    for model, point in enumerate(points, start=1):
        print(model, point[:, :3].round(4).tolist(), flush=True)

    train_blocks, test_blocks = blocks(train), blocks(test)
    simulations = np.full((args.repeats, len(models), len(masks), len(components)), np.nan)

    def draw(rep):
        trw = sample_weights(train_blocks, len(train), np.random.default_rng(SEED + rep))
        tew = sample_weights(test_blocks, len(test), np.random.default_rng(SEED + 3000 + rep))[selected]
        evaluate = tew > 0
        sampled_masks = [mask[evaluate] for mask in masks]
        predictor_rows = explain.loc[evaluate]
        results = []
        for _, _, _, parameters, rounds, tr_mask in models:
            fit = tr_mask & (trw > 0)
            training_matrix = matrix(xtrain.loc[fit], train.CPM[fit], trw[fit].astype('float32'))
            refit = xgb.train(dict(parameters, device='cpu', nthread=2), training_matrix,
                              num_boost_round=rounds)
            shap = decompose(refit, predictor_rows, groups, args.device)
            results.append(window_estimates(shap, tew[evaluate], sampled_masks))
        return rep, results

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(draw, rep) for rep in range(args.repeats)]
        for done, task in enumerate(as_completed(jobs), start=1):
            rep, statistics = task.result()
            simulations[rep] = statistics
            if done % 10 == 0 or done == args.repeats:
                print(f'日期块重训完成 {done}/{args.repeats}，每轮2个模型', flush=True)

    estimates, contrasts = [], []
    for model, point in enumerate(points):
        draws = simulations[:, model]
        for j, component in enumerate(components):
            for i, (restriction, window) in enumerate(windows):
                estimates.append(dict(
                    model=model+1, component=j+1, label=component, physical_only=restriction,
                    window=window, n=int(masks[i].sum()), dates=rows.Date[masks[i]].nunique(),
                    **row_stats(point[i, j], draws[:, i, j]),
                ))
            for restriction in (0, 1):
                lo, hi = restriction * 2, restriction * 2 + 1
                contrasts.append(dict(
                    model=model+1, component=j+1, label=component, physical_only=restriction,
                    **row_stats(point[hi, j] - point[lo, j], draws[:, hi, j] - draws[:, lo, j]),
                ))
    write_csv(pd.DataFrame(estimates), OUT / '湿度SHAP分解_固定窗口.csv')
    write_csv(pd.DataFrame(contrasts), OUT / '湿度SHAP分解_高湿减中湿.csv')
    np.savez_compressed(OUT / 'decomposition_block_refits.npz', draws=simulations, points=points)
    (OUT / 'protocol.json').write_text(json.dumps(dict(
        source=str(SOURCE), target='CPM', holdout_start=str(TEST_START.date()),
        evaluation='state 2 defined retrospectively using observed PM2.5 and dispersion',
        models=[dict(path=str(path), parameters=parameters, rounds=rounds, train_n=int(mask.sum()))
                for path, _, _, parameters, rounds, mask in models],
        train_eval_strata='season-year; independently resampled 14 calendar-day blocks',
        block_days=14, repeats_per_model=args.repeats, seed=SEED,
        fixed_rh_windows=bins.to_dict(), predictors=x.columns.tolist(), groups=groups,
        components=components, SHAP_device=args.device, xgboost=xgb.__version__,
    ), indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
