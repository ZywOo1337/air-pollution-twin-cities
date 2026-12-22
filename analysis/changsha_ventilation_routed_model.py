"""Test whether a meteorological ventilation gate improves PM2.5 prediction."""
from concurrent.futures import ThreadPoolExecutor

from changsha_paired_rh_solar import block_draws
from fit_changsha_four_context_threshold import KEYS, GROUP, matrix, params
from model_changsha_pm25_ozone import (
    ROOT, SOURCE, design_matrix, error_metrics, json, load_records, np, pd, write_csv, xgb,
)


OUT = ROOT/'outputs/changsha_manuscript_review/day_ahead/threshold_evidence/ventilation_routed'
MODES = ('pooled', 'pooled_vent', 'separate_vent')
ROUNDS = (120, 220, 380)
DEPTHS = (2, 3, 5)
INNER = (2019, 2020, 2021, 2022)
OUTER = (2023, 2024)


def folds(data, choose):
    cutoff = pd.Timestamp(choose,3,1)
    train = data.Date.lt(cutoff).to_numpy()
    test = data.Date.ge(cutoff).to_numpy()
    if choose in INNER:
        test = test & data.Date.lt(pd.Timestamp(choose+1,3,1)).to_numpy()
    cut = data.loc[train].groupby(GROUP).VC.median()
    local = cut.reindex(pd.MultiIndex.from_frame(data[GROUP])).to_numpy()
    assert np.isfinite(local).all()
    offset = np.log1p(data.VC.to_numpy()) - np.log1p(local)
    good = offset>=0
    return train,test,good,offset


def fit_fold(data, baseline, year, scope):
    train,test,good,offset = folds(data,year)
    truth = data.CPM.to_numpy(float)
    add = baseline.assign(ventilation_anomaly=offset, good_ventilation=good.astype(float))
    out = {}
    for mode in MODES:
        features = baseline if mode=='pooled' else add
        groups = [good,~good] if mode=='separate_vent' else [np.ones(len(data), bool)]
        result = {(depth,step):np.full(test.sum(),np.nan) for depth in DEPTHS for step in ROUNDS}
        for group in groups:
            dtrain = matrix(features[train&group], truth[train&group])
            dtest = matrix(features[test&group])
            for depth in DEPTHS:
                model = xgb.train(params(depth), dtrain, num_boost_round=max(ROUNDS))
                for step in ROUNDS:
                    result[depth,step][group[test]] = model.predict(dtest,iteration_range=(0,step))
        assert all(np.isfinite(pred).all() for pred in result.values())
        out[mode]=result
    print(f'通风模型已完成 {year} {scope}',flush=True)
    return test,good[test],truth[test],out


def uncertainty(frame, truth, predictions):
    rows = []
    for scope in ('weather_o3','weather'):
        base=predictions[f'{scope}_pooled']
        for category in ('全部','扩散较好','扩散较差'):
            select = np.ones(len(frame),bool) if category=='全部' else frame.ventilation.eq(category).to_numpy()
            y = truth[select]
            here = frame[select].reset_index(drop=True)
            loc, draws = block_draws(here)
            n = draws @ np.bincount(loc)
            for mode in MODES[1:]:
                old = base[select] - y
                new = predictions[f'{scope}_{mode}'][select] - y
                for metric in ('MAE','RMSE'):
                    metric_fn = np.abs if metric=='MAE' else np.square
                    v0, v1 = metric_fn(old), metric_fn(new)
                    apply = np.sqrt if metric=='RMSE' else float
                    draw0 = (draws@np.bincount(loc,weights=v0))/n
                    draw1 = (draws@np.bincount(loc,weights=v1))/n
                    difference = np.sqrt(draw1)-np.sqrt(draw0) if metric=='RMSE' else draw1-draw0
                    low,high = np.quantile(difference,[.025,.975])
                    rows.append(dict(scope=scope,group=category,model=mode,metric=metric,n=int(select.sum()),
                                     delta=apply(v1.mean())-apply(v0.mean()),lo95=low,hi95=high))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data = load_records(SOURCE)
    data['VC'] = data.Wind_speed*data.Day_BLH
    features,specs,_ = design_matrix(data)
    scopes = ('weather_o3','weather')
    tasks = [(year,scope) for year in (*INNER,OUTER[0]) for scope in scopes]
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = {key:pool.submit(fit_fold,data,features[specs[key[1]]],*key) for key in tasks}
        fitted = {key:future.result() for key,future in work.items()}
    scores, predictions = [], {}
    for scope in scopes:
        test, good, truth, forecasts = fitted[OUTER[0],scope]
        for mode in MODES:
            inner = [fitted[year,scope] for year in INNER]
            choices = {option:float(np.mean([error_metrics(outcome,table[mode][option])['RMSE']
                                         for _,_,outcome,table in inner])) for option in forecasts[mode]}
            chosen = min(choices,key=choices.get)
            for (depth, step), rmse in choices.items():
                scores.append(dict(scope=scope,model=mode,depth=depth,rounds=step,
                                   inner_mean_rmse=rmse,selected=(depth,step)==chosen))
            predictions[f'{scope}_{mode}'] = forecasts[mode][chosen]
    held = data.loc[test,[*KEYS,'get_season','custom_year','CPM','CO3','VC']].copy().reset_index(drop=True)
    assert held.custom_year.isin(OUTER).all() and len(held)==7304
    held['ventilation'] = np.where(good,'扩散较好','扩散较差')
    carry = pd.read_csv(ROOT/'outputs/changsha_four_states_threshold_20261130/四情景_逐站点日分组.csv',parse_dates=['Date'])
    carry = carry[carry.period.eq('留出期')].reset_index(drop=True)
    pd.testing.assert_frame_equal(held[KEYS],carry[KEYS])
    np.testing.assert_array_equal(good,carry.state.le(2))
    performance = []
    for column,pred in predictions.items():
        held[column] = pred
        for window,which in [('合并留出期',held),*((str(y),h) for y,h in held.groupby('custom_year'))]:
            for label, frame in [('全部',which),*which.groupby('ventilation')]:
                idx = frame.index
                performance.append(dict(model=column,period=window,group=label,**error_metrics(truth[idx],pred[idx])))
    perf = pd.DataFrame(performance)
    intervals = uncertainty(held,truth,predictions)
    write_csv(held,OUT/'通风分组建模_逐站点日同键预测.csv')
    write_csv(pd.DataFrame(scores),OUT/'通风分组建模_前期选参.csv')
    write_csv(perf,OUT/'通风分组建模_留出性能.csv')
    write_csv(intervals,OUT/'通风分组建模_日期块误差增量.csv')
    receipt = dict(aim='Compare same-day PM2.5 prediction with concurrent weather; same-day O3 in one experiment.',
                   features='Original weather and calendrical/station controls; gate uses historical station-season median wind speed times BLH.',
                   modes={'pooled':'one global model','pooled_vent':'one model adding log ventilation anomaly and historical binary gate',
                          'separate_vent':'two models fit in gate groups and selected wholly by meteorology'},
                   tuning='Common grid and mean annual RMSE over four pre-holdout rolling years. Fit fixed models for two final years.',
                   uncertainty='Same date-block draw for all models. Delta = candidate error minus pooled model error.',
                   cutoff='2023-03-01', inner=INNER, outer=OUTER)
    (OUT/'protocol.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(perf[perf.period.eq('合并留出期')].round(3).to_string(index=False),flush=True)
    print(intervals[intervals.group.eq('全部')].round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
