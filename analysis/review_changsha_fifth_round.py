"""Compare the fifth-round locked models on matched dates and change subsets."""
from calibrate_changsha_daily_dynamics import (
    DEST, KEYS, RAW, REPORT, TEST_START, bootstrap_scores, json, np, pd, prepare,
)

CAT = DEST/'fifth_round_catboost'/'extended'
NAMES = ['catboost', 'regional_catboost', 'daily_dynamics', 'best_overall', 'fourth_xgb_peak']


def summarize(frame, truth, subset, name, scope):
    data = frame.loc[subset, ['Date']].copy()
    data['error'] = frame.loc[subset, name].to_numpy()-truth[subset]
    data['abs_error'] = data.error.abs()
    old = np.abs(frame.loc[subset,'catboost'].to_numpy()-truth[subset])
    data['gain'] = old-data.abs_error
    grouped = data.groupby('Date')[['abs_error','gain']].mean()
    date_gain = grouped.gain.to_numpy()
    rng = np.random.default_rng(20261125)
    sampled = rng.integers(len(grouped), size=(2000,len(grouped)))
    low, high = np.quantile(date_gain[sampled].mean(axis=1), [.025,.975])
    return dict(scope=scope, model=name, n=len(data), days=len(grouped),
                RMSE=np.sqrt(np.mean(data.error.to_numpy()**2)), bias=data.error.mean(),
                day_MAE=grouped.abs_error.mean(), day_MAE_improvement=date_gain.mean(),
                day_MAE_improvement_lo=low, day_MAE_improvement_hi=high)


def main():
    meta = pd.read_csv(RAW/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    cat = pd.read_csv(CAT/'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    keys = [*KEYS,'state','custom_year','get_season']
    pd.testing.assert_frame_equal(meta[keys], cat[keys], check_exact=True)
    prediction = meta.copy()
    np.testing.assert_array_equal(prediction.catboost, cat.fourth_catboost)
    prediction['regional_catboost'] = cat.best_new_overall.to_numpy()
    prediction['regional_peak_guard'] = cat.best_new_peak_guard.to_numpy()
    assert len(prediction)==7304 and prediction.Date.nunique()==731
    data, *_ = prepare()
    train = data.Date.lt(TEST_START).to_numpy()
    pd.testing.assert_frame_equal(prediction[KEYS], data.loc[~train, KEYS].reset_index(drop=True),
                                  check_dtype=False)
    cutoff = np.quantile(data.CPM[train], .9)
    scores = bootstrap_scores(prediction, [*NAMES,'regional_peak_guard'], cutoff)
    scores.to_csv(REPORT/'第五轮_统一验证表.csv', index=False, encoding='utf-8-sig')

    raw = data.set_index(['Site','Date']).CPM
    previous = pd.MultiIndex.from_arrays([prediction.Site, prediction.Date-pd.Timedelta(days=1)])
    lag = raw.reindex(previous).to_numpy(dtype=float)
    truth = prediction.CPM.to_numpy(dtype=float)
    high = truth >= cutoff
    change = truth-lag
    scopes = {'高浓度骤升':high & (change>70), '高浓度骤降':high & (change< -30),
              '昨日高位且下降':(lag>=cutoff+30) & (change< -30),
              '昨日高位且未下降30以上':(lag>=cutoff+30) & (change>= -30),
              '实测200及以上':truth>=200}
    comparison = pd.DataFrame([
        summarize(prediction, truth, mask, name, group) for group,mask in scopes.items() for name in NAMES
    ])
    comparison.to_csv(REPORT/'第五轮_骤升回落统一复核.csv', index=False, encoding='utf-8-sig')
    prediction.to_csv(RAW/'matched_predictions.csv', index=False, encoding='utf-8-sig')
    replay = json.loads((CAT/'replay_verification.json').read_text('utf-8'))
    print('Regional CatBoost model replay', replay, flush=True)
    print(scores[scores.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False), flush=True)
    print(comparison.round(4).to_string(index=False), flush=True)


if __name__=='__main__':
    main()
