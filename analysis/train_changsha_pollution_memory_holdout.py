"""A separate performance benchmark using strictly prior station pollution observations."""
from concurrent.futures import ThreadPoolExecutor

from optimize_changsha_fixed_holdout import (
    DEST, KEY, OUT, PAPER, STATES, TEST_START, YEARS, bootstrap_scores, joined,
    matrix, np, params, pd, prepare, training, tune, xgb
)
from model_changsha_pm25_ozone import design_matrix
from test_changsha_history_features import POLLUTION_HISTORY, historical_features


def main():
    data, weather, *rest = prepare()
    history, _, _ = historical_features(data)
    base, _, groups = design_matrix(data)
    groups = {**rest[0]['CPM__weather_history_physics_calendar49']['groups'], 'O₃':['CO3'],
              '前期PM₂.₅': [c for c in POLLUTION_HISTORY if 'CPM' in c],
              '前期O₃': [c for c in POLLUTION_HISTORY if 'CO3' in c]}
    design = pd.concat([weather,base[['CO3']],history[POLLUTION_HISTORY]],axis=1)
    cols = design.columns.tolist()
    assert 'CPM' not in cols and len(cols)==54
    choices = [(lookback, depth, weight) for lookback in ('all','decay2')
               for depth in (3,5) for weight in (1.,1.8)]
    stats=[]
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures={(policy,y):workers.submit(tune,data,design,cols,'pollution_memory',policy,y)
                 for policy in choices for y in YEARS}
        for params_tuple in choices:
            curves=np.stack([futures[params_tuple,y].result()[3] for y in YEARS])
            rnd=int(np.argmin(curves.mean(axis=0)))
            stats.append(dict(history=params_tuple[0],depth=params_tuple[1],tail_weight=params_tuple[2],
                rounds=rnd+1,cv_rmse=curves[:,rnd].mean(),**{f'RMSE_{y}':curves[i,rnd] for i,y in enumerate(YEARS)}))
            print('污染背景历史验证',len(stats),'/ ',len(choices),flush=True)
    winner=min(stats,key=lambda s:s['cv_rmse'])
    pd.DataFrame(stats).to_csv(PAPER/'污染背景参照_训练期逐年调参.csv',index=False,encoding='utf-8-sig')
    take,w=training(data,TEST_START,winner['history'],winner['tail_weight'])
    y=data.CPM.to_numpy()
    estimator=xgb.train(params(winner['depth']),matrix(design,y,cols,take,w),num_boost_round=winner['rounds'])
    estimator.save_model(DEST/'pollution_memory.ubj')
    test=data.Date.ge(TEST_START).to_numpy()
    labels=pd.read_csv(STATES,parse_dates=['Date'])
    archived=joined(OUT/'测试集逐站逐日预测.csv',labels)
    assert len(archived)==test.sum()==7304 and archived[['source_excel_row','Date','Site']].equals(
        data.loc[test,['source_excel_row','Date','Site']].reset_index(drop=True))
    frame=archived[[*KEY,'CPM','state','custom_year','get_season']].copy()
    frame['baseline']=archived.pred_weather_o3
    evaluation=matrix(design,y,cols,test)
    frame['pollution_memory']=estimator.predict(evaluation)
    frame.to_csv(DEST/'污染背景参照_逐站日预测.csv',index=False,encoding='utf-8-sig')
    estimator.set_param({'device':'cuda:0'})
    explanation=estimator.predict(evaluation,pred_contribs=True)
    shap=pd.DataFrame({g:explanation[:,[cols.index(c) for c in members]].sum(axis=1)
                       for g,members in groups.items()})
    np.testing.assert_allclose(shap.sum(1)+explanation[:,-1],frame.pollution_memory,rtol=1e-5,atol=.001)
    shap.abs().mean().sort_values(ascending=False).rename('mean_abs_shap').to_csv(
        PAPER/'污染背景参照_SHAP排序.csv',encoding='utf-8-sig')
    summary=bootstrap_scores(frame,['baseline','pollution_memory'],data.CPM[~test].quantile(.90))
    summary.to_csv(PAPER/'污染背景参照_验证效果.csv',index=False,encoding='utf-8-sig')
    print('污染背景参照锁定参数',winner,flush=True)
    print(summary.round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
