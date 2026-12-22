"""Isolate the value of yesterday's observations for Changsha joint-high recognition."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

from changsha_joint_outcome_audit import KEYS, STRATA, YEARS
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from model_changsha_pm25_ozone import ROOT, SOURCE, json, np, pd, write_csv, xgb
from sklearn.metrics import average_precision_score
from train_changsha_weather_optimization_v3 import prepare


OUT = ROOT/'outputs/changsha_manuscript_review/joint_optimization/yesterday'
TARGETS = ['CPM','CO3']
QUANTILES = [.75,.90]
PASSES = (120, 300)
GRID = [(depth,weight,mode) for depth in (2,4) for weight in (1,3) for mode in ('all','recent4')]
PREDICTORS = [f'{x}_prev{lag}' for x in TARGETS for lag in (1,2)]


def lag_features(data):
    indexed = data.set_index(['Site','Date'])[TARGETS]
    lags = {}
    for lag in (1,2):
        sources = data.Date-pd.to_timedelta(lag,unit='D')
        assert sources.lt(data.Date).all()
        keys = pd.MultiIndex.from_arrays([data.Site,sources],names=['Site','Date'])
        captured = indexed.reindex(keys).to_numpy(dtype=float)
        for i,col in enumerate(TARGETS):
            lags[f'{col}_prev{lag}'] = captured[:,i]
    frame = pd.DataFrame(lags,index=data.index,dtype=np.float32)
    np.testing.assert_array_equal(frame.CPM_prev1.notna(),frame.CO3_prev1.notna())
    return frame


def day_matrices(data, q, year, features):
    cutoff = pd.Timestamp(year,3,1)
    train = data.Date.lt(cutoff).to_numpy()
    valid = data.custom_year.eq(year).to_numpy()
    limits = data.loc[train].groupby(STRATA)[TARGETS].quantile(q)
    threshold = limits.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    flag = (data[TARGETS].to_numpy()>=threshold).all(axis=1)
    fit_masks = {'all':train,'recent4':train&data.Date.ge(cutoff-pd.DateOffset(years=4)).to_numpy()}
    result = {}
    for model, x in features.items():
        if model=='yesterday':
            x = x.copy()
            for feature in PREDICTORS:
                x[feature] = np.log(x[feature].to_numpy()/threshold[:,TARGETS.index(feature.split('_')[0])])
        tests = xgb.DMatrix(x.loc[valid],nthread=1)
        for depth, ratio, mode in GRID:
            if mode=='recent4' and fit_masks[mode].sum()==fit_masks['all'].sum():
                for rounds in PASSES:
                    result[model,depth,ratio,mode,rounds] = result[model,depth,ratio,'all',rounds]
                continue
            mask = fit_masks[mode]
            weights = np.where(flag[mask],ratio,1).astype('float32')
            tr = xgb.DMatrix(x.loc[mask],label=flag[mask],weight=weights,nthread=1)
            fitted = xgb.train(dict(objective='binary:logistic', tree_method='hist', eta=.05,max_depth=depth,
                                    min_child_weight=15,reg_lambda=10,nthread=1,max_bin=96,seed=20261203),
                               tr,num_boost_round=max(PASSES))
            for rounds in PASSES:
                score = fitted.predict(tests,iteration_range=(0,rounds))
                # Undo the change in training loss class odds before comparing Brier.
                result[model,depth,ratio,mode,rounds] = score/(score+ratio*(1-score))
    return year,q,flag[valid],result


def metrics(outer):
    metrics, intervals = [], []
    for q, frame in outer.groupby('quantile'):
        wide = pd.read_csv(ROOT/'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv',
                           parse_dates=['Date'])
        wide = wide[wide['quantile'].eq(f'P{round(100*q)}')].reset_index(drop=True)
        wide['truth'] = wide.observed_joint.astype(bool)
        wide['custom_year'] = wide.outer_year
        methods = ['season_continuous','direct_weather_only','weather_control','weather_yesterday']
        wide[methods[0]] = wide.main_season_gate_score
        wide[methods[1]] = wide.xgb_probability
        for key,name in [('weather_control','weather'),('weather_yesterday','yesterday')]:
            comp = frame[frame.model.eq(name)].reset_index(drop=True)
            pd.testing.assert_frame_equal(comp[KEYS],wide[KEYS])
            np.testing.assert_array_equal(comp.truth,wide.truth)
            wide[key] = comp.score
            wide['decision_'+key] = comp.decision
            wide['ago1_obs'] = comp.ago1_obs
        wide['decision_'+methods[0]] = wide.main_season_gate_decision
        wide['decision_'+methods[1]] = wide.xgb_decision
        for period,g in [('all',wide),('lag1_available',wide[wide.ago1_obs]),
                         *[(str(y),g) for y,g in wide.groupby('custom_year')]]:
            truth = g.truth.to_numpy()
            for i,name in enumerate(methods):
                calls = g['decision_'+name].to_numpy(bool)
                tp = int((calls&truth).sum())
                metrics.append(dict(quantile=q,period=period,model=name,n=len(g),events=int(truth.sum()),
                                    event_dates=g.Date[truth].nunique(),AP=average_precision_score(truth,g[name]),
                                    alerts=int(calls.sum()),hits=tp,recall=tp/truth.sum(),
                                    precision=tp/calls.sum() if calls.any() else np.nan,
                                    f1=2*tp/(calls.sum()+truth.sum()),
                                    Brier=np.square(g[name]-truth).mean() if i>0 else np.nan))
        loc, draw = block_draws(wide)
        y = wide.truth.to_numpy()
        simulations = [np.asarray(resampled_ap(y,wide[name].to_numpy(),(w[loc] for w in draw[::2])))
                       for name in methods]
        for i,name in enumerate(methods[:-1]):
            lo,hi = np.quantile(simulations[-1]-simulations[i],[.025,.975])
            intervals.append(dict(quantile=q,model=methods[-1],baseline=name,
                                  AP_gain=average_precision_score(y,wide[methods[-1]])-average_precision_score(y,wide[name]),
                                  lo95=lo,hi95=hi))
    return pd.DataFrame(metrics),pd.DataFrame(intervals)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,weather,_,_,_ = prepare()
    lagged = lag_features(data)
    assert set(weather).isdisjoint(PREDICTORS)
    covariates = {'weather':weather,'yesterday':pd.concat([weather,lagged],axis=1)}
    cv = {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(day_matrices,data,q,year,covariates) for year in range(2016,2025) for q in QUANTILES]
        for completed in as_completed(jobs):
            year,q,truth,values=completed.result()
            cv[year,q] = (truth,values)
            print(f'既往污染指标完成 {year} P{q:.0%}',flush=True)
    predictions,choices=[],[]
    for year in YEARS:
        mask = data.custom_year.eq(year)
        for q in QUANTILES:
            y,t = cv[year,q]
            prior = [cv[year-2,q],cv[year-1,q]]
            for model in covariates:
                scores = {key:np.mean([average_precision_score(y0,p[key])-y0.mean() for y0,p in prior])
                          for key in t if key[0]==model}
                opt = max(scores,key=scores.get)
                truth = np.concatenate([y0 for y0,_ in prior])
                inner = np.concatenate([p[opt] for _,p in prior])
                descending = np.argsort(-inner,kind='stable')
                tip = np.r_[np.flatnonzero(np.diff(inner[descending])),len(inner)-1]
                cut = inner[descending][tip[np.argmax(2*np.cumsum(truth[descending])[tip]/(tip+1+truth.sum()))]]
                choices.append(dict(year=year,quantile=q,model=model,depth=opt[1],positive_weight=opt[2],
                                    lookback=opt[3],rounds=opt[4],score=scores[opt],p_cut=cut))
                predictions.append(data.loc[mask,KEYS+['custom_year','get_season']].assign(
                    truth=y,quantile=q,model=model,score=t[opt],threshold=cut,decision=t[opt]>=cut,
                    ago1_obs=lagged.CPM_prev1[mask].notna().to_numpy()))
    outer=pd.concat(predictions,ignore_index=True)
    write_csv(outer,OUT/'前期污染_滚动留出预测.csv')
    write_csv(pd.DataFrame(choices),OUT/'前期污染_逐年内层参数.csv')
    measure,intervals=metrics(outer)
    write_csv(measure,OUT/'前期污染_同样本识别性能.csv')
    write_csv(intervals,OUT/'前期污染_AP增益区间.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        source=SOURCE.name,sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),lag_days=[1,2],
        outer=list(YEARS),quantiles=QUANTILES,features=list(weather),
        extra_predictors=PREDICTORS,nested='past two rolling prediction years select hyperparameters and F1 cut',
        availability='prior observations of the same station date only; NaN when unavailable; contemporaneous weather is used',
        uncertainty='1000 14-calendar-day stratified paired bootstraps of held-out predictions',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(measure[measure.period=='all'].round(4).to_string(index=False),flush=True)
    print(intervals.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
