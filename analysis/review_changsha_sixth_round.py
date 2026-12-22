"""Audit and compare the sixth-round forecasts with the same station-day keys."""
from refine_changsha_decline_risk import (
    DEST, KEYS, RAW, REPORT, TEST_START, bootstrap_scores, decline_inputs,
    input_design, json, np, pd, prepare,
)
from scipy.special import expit
from train_changsha_weather_optimization_v3 import CNY_TABLE

SPATIAL = DEST/'sixth_round_spatial'


def recreate(layout, config):
    saved = config['fitted']
    if saved is None:
        return layout.forecast.to_numpy()
    tag, margin, kind, value = config['selected'].split('_')
    assert tag == 'risk' and kind == 'signed'
    features = layout[saved['columns']].to_numpy(dtype=float)
    features = np.where(np.isfinite(features), features, saved['imputation'])
    standardized = (features-saved['center'])/saved['scale']
    probability = expit(standardized @ saved['probability_coefficients']+saved['probability_intercept'])
    strength = np.clip((probability-.30)/.70,0.,1.)
    residual = standardized @ saved['correction_coefficients']+saved['correction_intercept']
    correction = float(value)*np.clip(residual,-40.,20.)
    correction *= np.where(correction<0, .50+.50*strength,.50)
    gas_decline = np.maximum(0.,-layout.metro_CCO_daily_change.fillna(0).to_numpy())
    correction = np.where(correction<0, correction*(.65+.35*np.clip(gas_decline/.22,0.,1.)),correction)
    viable = layout.hist_CPM_lag1.to_numpy() >= config['threshold']+float(margin)
    return np.maximum(0.,layout.forecast.to_numpy()+np.where(viable,correction,0.))


def case_stats(table, cohort, scope, model, reference='regional_catboost'):
    dates = table.Date[cohort]
    truth = table.CPM[cohort].to_numpy(dtype=float)
    error = table[model][cohort].to_numpy(dtype=float)-truth
    base_error = table[reference][cohort].to_numpy(dtype=float)-truth
    daily = pd.DataFrame(dict(
        date=dates, loss=np.abs(error), gain=np.abs(base_error)-np.abs(error),
    )).groupby('date').mean()
    rng = np.random.default_rng(20261125)
    draws = rng.integers(len(daily),size=(2000,len(daily)))
    low, high = np.quantile(daily.gain.to_numpy()[draws].mean(axis=1), [.025,.975])
    return dict(
        scope=scope,model=model,n=len(dates),dates=len(daily),bias=error.mean(),
        RMSE=np.sqrt(np.mean(error**2)),date_MAE=daily.loss.mean(),
        date_MAE_gain=daily.gain.mean(),date_MAE_gain_lo=low,date_MAE_gain_hi=high,
    )


def main():
    data, weather, *_ = prepare()
    train = data.Date.lt(TEST_START).to_numpy()
    cutoff = np.quantile(data.CPM[train],.9)
    table = pd.read_csv(RAW/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    pd.testing.assert_frame_equal(table[KEYS],data.loc[~train,KEYS].reset_index(drop=True),check_dtype=False)
    settings=json.loads((RAW/'decline_correction.json').read_text('utf-8'))
    _,_,designs = input_design(data, weather)
    wide = designs[True][0]
    baseline = np.full(len(data),np.nan)
    baseline[~train] = table.regional_catboost
    layout=decline_inputs(wide,baseline).loc[~train]
    replay=recreate(layout,settings)
    np.testing.assert_allclose(replay,table.decline_correction,atol=1e-10,rtol=0)
    print('Replayed coefficients, maximum difference',np.abs(replay-table.decline_correction.to_numpy()).max(),flush=True)
    names=['regional_catboost','decline_correction']
    if (SPATIAL/'predictions.csv').is_file():
        space=pd.read_csv(SPATIAL/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
        pd.testing.assert_frame_equal(table[[*KEYS,'state','custom_year','get_season']],
                                      space[[*KEYS,'state','custom_year','get_season']],check_exact=True)
        np.testing.assert_array_equal(table.regional_catboost,space.fifth_regional_catboost)
        for key, title in [('best_new_overall','spatial_catboost'),('best_new_peak_guard','spatial_peak')]:
            if key in space:
                table[title]=space[key]
                names.append(title)

    metrics=bootstrap_scores(table,names,cutoff)
    metrics.to_csv(REPORT/'第六轮_统一验证表.csv',index=False,encoding='utf-8-sig')
    table.to_csv(RAW/'matched_predictions.csv',index=False,encoding='utf-8-sig')
    y=table.CPM.to_numpy(dtype=float)
    lag=layout.hist_CPM_lag1.to_numpy(dtype=float)
    change=y-lag
    hi=y>=cutoff
    was_high=lag>=cutoff+30
    holiday=table.Date.isin(pd.read_csv(CNY_TABLE,parse_dates=['CNY_date']).CNY_date).to_numpy()
    cohorts={
        '高浓度骤升': hi & (change>70),
        '高浓度骤降': hi & (change< -30),
        '高浓度骤降_春节当天': hi & (change< -30) & holiday,
        '高浓度骤降_其余日期': hi & (change< -30) & ~holiday,
        '昨日高位且下降':was_high & (change< -30),
        '昨日高位且未下降30以上':was_high & (change>= -30),
        '实测200及以上':y>=200,
    }
    dynamics=pd.DataFrame([
        case_stats(table,rows,category,model) for category,rows in cohorts.items() for model in names
    ])
    dynamics.to_csv(REPORT/'第六轮_骤升回落及日期敏感性.csv',index=False,encoding='utf-8-sig')
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False),flush=True)
    print(dynamics.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
