"""Replay the original XGBoost and ablate the continuous and binary ventilation features."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from changsha_paired_rh_solar import block_draws
from fit_changsha_four_context_threshold import GROUP, KEYS
from model_changsha_pm25_ozone import (
    MAX_ROUNDS, OUT as ORIGINAL, SOURCE, TEST_START, VALIDATION_WINDOWS, design_matrix,
    error_metrics, json, load_records, matrix, np, pd, write_csv, xgb,
)
from changsha_ventilation_routed_model import OUT as ROOT_OUT


OUT = ROOT_OUT/'ablation'
SCOPES = ['weather_o3','weather']
ENCODINGS = dict(absolute=['absolute_VC'],anomaly=['anomaly_VC'],binary=['good_VC'],
                 anomaly_binary=['anomaly_VC','good_VC'])


def enrich(features, data, train, vc):
    median = data.assign(VC=vc)[train].groupby(GROUP).VC.median()
    limit = median.reindex(pd.MultiIndex.from_frame(data[GROUP])).to_numpy()
    assert np.isfinite(limit).all()
    log_vc = np.log1p(vc)
    return features.assign(absolute_VC=log_vc,anomaly_VC=log_vc-np.log1p(limit),
                           good_VC=vc.ge(limit).astype(float))


def candidate(data, x, inner, selection, columns, scope, mode):
    target = data.CPM
    train = data.Date.lt(TEST_START)
    test = ~train
    params = dict(selection['parameters'],nthread=2)
    rounds = selection['selection']['rounds']
    train_dm = matrix(x, target, train, columns, 2)
    test_dm = matrix(x, target, test, columns, 2)
    frozen = xgb.train(params,train_dm,num_boost_round=rounds)
    windows = [(matrix(w,target,fit,columns,2),matrix(w,target,val,columns,2))
               for w,fit,val in inner]
    choices = []
    for depth,rate in product((3,5),(.035,.07)):
        settings = dict(params,max_depth=depth,eta=rate)
        curves = []
        for fit,val in windows:
            history = {}
            xgb.train(settings,fit,num_boost_round=MAX_ROUNDS,evals=[(val,'valid')],
                      evals_result=history,verbose_eval=False)
            curves.append(history['valid']['rmse'])
        error = np.mean(curves,axis=0)
        best = int(error.argmin())
        choices.append((error[best],depth,rate,best+1))
    _,depth,rate,count = min(choices)
    model = xgb.train(dict(params,max_depth=depth,eta=rate),train_dm,num_boost_round=count)
    outputs = [(mode+'_fixed',frozen.predict(test_dm),params['max_depth'],params['eta'],rounds),
               (mode+'_retuned',model.predict(test_dm),depth,rate,count)]
    print(f'通风特征消融已完成 {scope} {mode}',flush=True)
    return outputs


def compare(frame, baseline, updated):
    rows = []
    for label, group in [('全部',frame), *frame.groupby('custom_year')]:
        row = group.index.to_numpy()
        truth = group.CPM.to_numpy()
        old, new = baseline[row], updated[row]
        loc, draws = block_draws(group.reset_index(drop=True))
        n = draws@np.bincount(loc)
        se_old = np.square(old-truth)
        se_new = np.square(new-truth)
        simulation = np.sqrt((draws@np.bincount(loc,weights=se_new))/n)-np.sqrt((draws@np.bincount(loc,weights=se_old))/n)
        metrics = error_metrics(truth,new)
        start = error_metrics(truth,old)['RMSE']
        lo,hi = np.quantile(simulation,[.025,.975])
        rows.append(dict(period=label,baseline_RMSE=start,gain_change=metrics['RMSE']-start,
                         lo95=lo,hi95=hi,**metrics))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data = load_records(SOURCE)
    x,spec,_ = design_matrix(data)
    train = data.Date.lt(TEST_START)
    vc = data.Wind_speed*data.Day_BLH
    inner = []
    for start,stop in VALIDATION_WINDOWS:
        fit = data.Date.lt(pd.Timestamp(start))
        valid = data.Date.ge(pd.Timestamp(start)) & data.Date.lt(pd.Timestamp(stop))
        inner.append((enrich(x,data,fit,vc),fit,valid))
    x = enrich(x,data,train,vc)
    test = data.loc[~train,[*KEYS,'custom_year','get_season','CPM']].reset_index(drop=True)
    archive = pd.read_csv(ORIGINAL/'测试集逐站逐日预测.csv',parse_dates=['Date'])
    pd.testing.assert_frame_equal(test[KEYS],archive[KEYS])
    past = json.loads((ORIGINAL/'建模元数据.json').read_text('utf-8'))['models']
    rows, params = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {(scope,mode):pool.submit(candidate,data,x,inner,past[scope],spec[scope]+columns,scope,mode)
                for scope in SCOPES for mode,columns in ENCODINGS.items()}
        for (scope,mode),task in jobs.items():
            base = archive[f'pred_{scope}'].to_numpy()
            for variant,prediction,depth,rate,count in task.result():
                tag = f'{scope}_{variant}'
                params.append(dict(scope=scope,mode=variant,depth=depth,eta=rate,rounds=count))
                rows.extend(dict(scope=scope,mode=variant,**r) for r in compare(test,base,prediction))
                test[tag] = prediction
    perf=pd.DataFrame(rows)
    write_csv(perf,OUT/'通风特征消融_同键模型与区间.csv')
    write_csv(test,OUT/'通风特征消融_逐站点日预测.csv')
    write_csv(pd.DataFrame(params),OUT/'通风特征消融_模型参数.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        comparator=str(ORIGINAL/'测试集逐站逐日预测.csv'),
        settings='Frozen original model hyperparameters, or exactly the original historical tuning grid and years.',
        leakage_check='Ventilation medians recomputed using dates before each corresponding validation window.',
        features=ENCODINGS,timing='Concurrent weather and O3 association with PM2.5.',
        uncertainty='Pairwise 95% date-block interval, descriptive after considering alternative encodings.'
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(perf[perf.period.eq('全部')].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
