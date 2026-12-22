"""Separate concentration persistence from incremental weather information."""
from concurrent.futures import ThreadPoolExecutor

from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from optimize_changsha_joint_lag import KEYS, OUT, PREDICTORS, STRATA, TARGETS, lag_features
from model_changsha_pm25_ozone import np, pd, write_csv, xgb
from sklearn.metrics import average_precision_score
from train_changsha_weather_optimization_v3 import prepare


def collect(data, weather, raw, settings):
    year,q,depth,ratio,recent,rounds = settings
    cutoff = pd.Timestamp(year,3,1)
    before = data.Date.lt(cutoff)
    evaluate = data.custom_year.eq(year)
    threshold = data.loc[before].groupby(STRATA)[TARGETS].quantile(q)
    limits = threshold.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    truth = (data[TARGETS].to_numpy()>=limits).all(axis=1)
    lagged = raw.copy()
    for j,name in enumerate(PREDICTORS):
        lagged[name] = np.log(lagged[name].to_numpy()/limits[:,j//2])
    subsets = dict(
        history_only=lagged,
        weather_pm=pd.concat([weather,lagged[PREDICTORS[:2]]],axis=1),
        weather_o3=pd.concat([weather,lagged[PREDICTORS[2:]]],axis=1),
        weather_lag2=pd.concat([weather,lagged[['CPM_prev2','CO3_prev2']]],axis=1),
        exact_replay=pd.concat([weather,lagged],axis=1),
    )
    fit = before & data.Date.ge(cutoff-pd.DateOffset(years=4)) if recent=='recent4' else before
    weight = np.where(truth[fit],ratio,1).astype(np.float32)
    result = data.loc[evaluate,KEYS+['get_season','custom_year']].assign(quantile=q,truth=truth[evaluate])
    # Missing yesterday receives the lowest persistence score. Weighted XGB handles missing values natively.
    result['persistence'] = lagged.loc[evaluate,['CPM_prev1','CO3_prev1']].min(axis=1,skipna=False).fillna(-10)
    for name, x in subsets.items():
        train = xgb.DMatrix(x.loc[fit],label=truth[fit],weight=weight,nthread=1)
        model = xgb.train(dict(objective='binary:logistic',tree_method='hist',eta=.05,max_depth=depth,
                              min_child_weight=15,reg_lambda=10,nthread=1,max_bin=96,seed=20261203),
                          train,num_boost_round=rounds)
        score = model.predict(xgb.DMatrix(x.loc[evaluate],nthread=1))
        result[name] = score/(score+ratio*(1-score))
    return result


def main():
    data,weather,_,_,_ = prepare()
    lags = lag_features(data)
    saved = pd.read_csv(OUT/'前期污染_滚动留出预测.csv',parse_dates=['Date'])
    selected = pd.read_csv(OUT/'前期污染_逐年内层参数.csv')
    selected = selected[selected.model.eq('yesterday')]
    combinations = list(selected[['year','quantile','depth','positive_weight','lookback','rounds']]
                        .itertuples(index=False,name=None))
    with ThreadPoolExecutor(max_workers=2) as pool:
        values = pd.concat(pool.map(lambda settings:collect(data,weather,lags,settings),
                                     combinations),ignore_index=True)
    for model in ['yesterday','weather']:
        other = saved[saved.model.eq(model)].reset_index(drop=True)
        pd.testing.assert_frame_equal(other[KEYS+['quantile','truth']],values[KEYS+['quantile','truth']])
        values[model] = other.score
    np.testing.assert_allclose(values.exact_replay,values.yesterday,rtol=4e-6,atol=2e-7)
    values = values.drop(columns='exact_replay')
    write_csv(values,OUT/'既往浓度消融_留出预测.csv')
    chart, intervals = [], []
    columns = ['weather','persistence','history_only','weather_pm','weather_o3','weather_lag2','yesterday']
    for q, frame in values.groupby('quantile'):
        frame = frame.reset_index(drop=True)
        location,draws = block_draws(frame)
        y = frame.truth.to_numpy(bool)
        boot = {name:np.asarray(resampled_ap(y,frame[name].to_numpy(),(w[location] for w in draws[::2])))
                for name in columns}
        for period, samples in [('all',frame),*((str(yr),part) for yr,part in frame.groupby('custom_year'))]:
            for method in columns:
                chart.append(dict(quantile=q,period=period,method=method,n=len(samples),
                                  events=int(samples.truth.sum()),AP=average_precision_score(samples.truth,samples[method])))
        for method in columns[:-1]:
            lo,hi = np.quantile(boot['yesterday']-boot[method],[.025,.975])
            intervals.append(dict(quantile=q,method=method,AP=average_precision_score(y,frame[method]),
                                  full_AP=average_precision_score(y,frame.yesterday),lo95=lo,hi95=hi))
    write_csv(pd.DataFrame(chart),OUT/'既往浓度消融_AP.csv')
    one=pd.DataFrame(intervals)
    write_csv(one,OUT/'既往浓度消融_日期块AP差.csv')
    print(one.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
