"""Verify the frozen fourth-round models and summarize matched station-day comparisons."""
from optimize_changsha_peak_days import (
    DEST, KEYS, PRIOR, RAW, REPORT, TEST_START, PeakRecipe, add_peak_features,
    bootstrap_scores, build_design, combine, fit_specialist, json, np, pd,
    predict, prepare,
)
from train_changsha_weather_optimization_v3 import CNY_TABLE

CAT = DEST/'fourth_round_catboost'/'extended'
CAT_CANDIDATES = ['catboost_best_standalone', 'catboost_best_overall', 'catboost_peak_balanced']


def verify_peak(frame, data, existing, ridge, train):
    config = json.loads((RAW/'peak.json').read_text('utf-8'))
    recipe = PeakRecipe(**config['architecture'])
    selected = config['selection']
    extra, extended_ridge = add_peak_features(data, existing, ridge)
    design, anchor_columns = (extra, extended_ridge) if recipe.extended else (existing, ridge)
    rounds = int(selected['rounds'])
    columns = config['tree_columns']
    tree, offset, anchor = fit_specialist(data, design, columns, anchor_columns, recipe, train, rounds)
    actual = predict(tree, offset, design, columns, ~train, recipe.power, rounds)
    rebuilt = combine(frame[selected['reference']].to_numpy(), actual, selected['mode'], selected['strength'],
                      config['gate_low'], config['gate_high'])
    np.testing.assert_allclose(rebuilt, frame.peak, rtol=0, atol=1e-10)
    assert anchor == config['ridge']
    return np.max(np.abs(rebuilt-frame.peak.to_numpy()))


def main():
    frame = pd.read_csv(RAW/'逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    old = pd.read_csv(PRIOR/'逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    cat = pd.read_csv(CAT/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    check = [*KEYS, 'state', 'custom_year', 'get_season', 'accuracy', 'balanced']
    for table in (old, cat):
        pd.testing.assert_frame_equal(frame[check], table[check], check_exact=True)
    frame = frame.join(cat[CAT_CANDIDATES])
    data, weather, *_ = prepare()
    train = data.Date.lt(TEST_START).to_numpy()
    n = len(frame)
    assert n == int((~train).sum()) == 7304
    pd.testing.assert_frame_equal(frame[KEYS], data.loc[~train, KEYS].reset_index(drop=True), check_dtype=False)
    features, _, ridge = build_design(data, weather)
    max_difference = verify_peak(frame, data, features, ridge, train)
    cat_proof = json.loads((CAT/'replay_verification.json').read_text('utf-8'))
    print('XGBoost fresh refit, per-station-day maximum difference', max_difference, flush=True)
    print('CatBoost replay', cat_proof, flush=True)

    names = ['accuracy','balanced','peak',*CAT_CANDIDATES]
    threshold = np.quantile(data.CPM[train], .9)
    scores = bootstrap_scores(frame, names, threshold)
    scores.to_csv(REPORT/'第四轮_统一对照.csv', index=False, encoding='utf-8-sig')
    y = frame.CPM.to_numpy(dtype=float)
    lag = features.hist_CPM_lag1[~train].to_numpy(dtype=float)
    eve_dates = pd.read_csv(CNY_TABLE, parse_dates=['CNY_date']).CNY_date-pd.Timedelta(days=1)
    eve = frame.Date.isin(eve_dates).to_numpy()
    high = y >= threshold
    scopes = {
        '高浓度且非除夕': high & ~eve,
        '高浓度且除夕': high & eve,
        '实测200及以上': y >= 200,
        '高浓度且较前日增加70以上': high & (y-lag > 70),
        '高浓度且较前日下降30以上': high & (y-lag < -30),
    }
    episode_comparison = []
    for scope, keep in scopes.items():
        for name in names:
            error = frame[name].to_numpy()[keep]-y[keep]
            episode_comparison.append(dict(
                scope=scope, model=name, n=int(keep.sum()), days=frame.Date[keep].nunique(),
                RMSE=np.sqrt(np.mean(error**2)), bias=np.mean(error),
            ))
    episodes = pd.DataFrame(episode_comparison)
    episodes.to_csv(REPORT/'第四轮_峰值日期统一对照.csv', index=False, encoding='utf-8-sig')
    print(scores.loc[scores.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False), flush=True)
    print(episodes.round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
