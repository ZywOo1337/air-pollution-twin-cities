"""Tune a finite XGBoost comparison before evaluating the fixed 2023–25 holdout."""
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'1')

from changsha_factor_switch import KEY, OUT, ROOT, STATES, TEST_START, joined, np, pd
from changsha_factor_switch_boot import blocks
from model_changsha_pm25_ozone import design_matrix, error_metrics, xgb
from train_changsha_weather_optimization_v3 import prepare

DEST = ROOT/'outputs/changsha_xgb_optimization_fixed_holdout'
PAPER = ROOT/'00_论文工作台/03_实验结果/01_长沙/04_扩散与PM四情景/模型优化'
YEARS = (2019,2020,2021,2022)
MAX_ROUNDS = 800
THREADS = 2
SCHEMES = list(itertools.product(('all','recent3','decay2'),(3,5),(1.,1.8)))


def matrix(features, target, columns, take, weights=None):
    return xgb.DMatrix(features.loc[take,columns],label=target[take],weight=weights,nthread=THREADS)


def training(data, cutoff, policy, tail):
    take = (data.Date<cutoff).to_numpy(copy=True)
    if policy=='recent3':
        take &= (data.Date>=cutoff-pd.DateOffset(years=3)).to_numpy()
    weights=np.ones(take.sum())
    if policy=='decay2':
        age=(cutoff-data.Date[take]).dt.days.to_numpy()
        weights=np.exp2(-age/(2*365.25))
    if tail>1:
        cutoff_p90=data.CPM[take].quantile(.90)
        weights*=np.where(data.CPM[take]>=cutoff_p90,tail,1)
    return take, weights/weights.mean()


def params(depth):
    return dict(objective='reg:squarederror',eval_metric='rmse',tree_method='hist',eta=.05,
                max_depth=depth,min_child_weight=20,reg_lambda=4,subsample=.85,colsample_bytree=.90,
                max_bin=192,seed=20261124,nthread=THREADS,validate_parameters=True)


def tune(data, features, columns, track, scheme, year):
    policy, depth, tail=scheme
    path=DEST/'validation_curves'/f'{track}_{policy}_{depth}_{tail}_{year}.npy'
    if path.exists():
        cached=np.load(path)
        assert cached.shape==(MAX_ROUNDS,) and np.isfinite(cached).all()
        return track,scheme,year,cached
    date=pd.Timestamp(year,3,1)
    take, w=training(data,date,policy,tail)
    valid=((data.Date>=date)&(data.Date<pd.Timestamp(year+1,3,1))).to_numpy()
    assert data.Date[take].max()<data.Date[valid].min() and data.Date[valid].max()<TEST_START
    tr=matrix(features,data.CPM.to_numpy(),columns,take,w)
    va=matrix(features,data.CPM.to_numpy(),columns,valid)
    logs={}
    xgb.train(params(depth),tr,num_boost_round=MAX_ROUNDS,
              evals=[(va,'valid')],evals_result=logs,verbose_eval=False)
    curve=np.asarray(logs['valid']['rmse'])
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npy')
    np.save(tmp,curve)
    tmp.replace(path)
    return track,scheme,year,curve


def bootstrap_scores(table, prediction_columns, high_cutoff):
    truth=table.CPM.to_numpy()
    error=np.column_stack([table[m].to_numpy()-truth for m in prediction_columns])
    score_rows=[]
    scopes=[('全部',np.ones(len(table),dtype=bool)),
            ('训练期P90以上',truth>=high_cutoff)]
    scopes.extend((f'情景{k}',table.state.eq(k).to_numpy()) for k in range(1,5))
    strata=blocks(table)
    for j,(label,keep) in enumerate(scopes):
        rng=np.random.default_rng(46800+j)
        for i,name in enumerate(prediction_columns):
            y,p=truth[keep],table[name].to_numpy()[keep]
            score_rows.append(dict(scope=label,model=name,dates=table.Date[keep].nunique(),
                                   negative=int((p<0).sum()),**error_metrics(y,p)))
        draws=np.zeros((2000,1+2*len(prediction_columns)))
        for stratum in strata:
            totals=[]
            for idx in stratum:
                picked=idx[keep[idx]]
                res=error[picked]
                totals.append(np.r_[len(picked),np.abs(res).sum(0),np.square(res).sum(0)])
            summaries=np.asarray(totals)
            draws+=summaries[rng.integers(len(summaries),size=(len(draws),len(summaries)))].sum(1)
        a=draws[draws[:,0]>0]
        k=len(prediction_columns)
        rmse=np.sqrt(a[:,1+k:]/a[:,:1])
        mae=a[:,1:1+k]/a[:,:1]
        for i in range(1,k):
            row=score_rows[-k+i]
            row['RMSE_improvement_lo'],row['RMSE_improvement_hi']=np.quantile(rmse[:,0]-rmse[:,i],[.025,.975])
            row['MAE_improvement_lo'],row['MAE_improvement_hi']=np.quantile(mae[:,0]-mae[:,i],[.025,.975])
    return pd.DataFrame(score_rows)


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    PAPER.mkdir(exist_ok=True,parents=True)
    data,weather,configs,*_=prepare()
    original,spec,original_groups=design_matrix(data)
    original_columns=spec['weather_o3']
    extra_gases=['CCO','CNO2','CSO2']
    features=weather.assign(**{c:original[c] for c in ['CO3',*extra_gases]})
    tracks={'retuned':original_columns,'weather_history':[*weather.columns,'CO3'],
            'gas_history':[*weather.columns,'CO3',*extra_gases]}
    config=configs['CPM__weather_history_physics_calendar49']
    groups={**config['groups'],**{k:original_groups[k] for k in ('O₃','CO','NO₂','SO₂')}}
    (DEST/'protocol.json').write_text(json.dumps(dict(folds=YEARS,rounds=MAX_ROUNDS,tracks=tracks,
        candidates=SCHEMES,fit_cutoff=str(TEST_START.date()),criterion='minimum mean yearly internal RMSE',
        note='Late period was seen in previous studies. Select using internal years only in this comparison.'),
        ensure_ascii=False,indent=2),encoding='utf-8')
    for policy in ('all','decay2','recent3'):
        take,w=training(data,pd.Timestamp(YEARS[0],3,1),policy,1.8)
        assert len(w)==take.sum() and np.all(w>0)
    results={}
    with ThreadPoolExecutor(max_workers=6) as workers:
        work=[workers.submit(tune,data,features,tracks[track],track,s,y)
              for track in tracks for s in SCHEMES for y in YEARS]
        for i,task in enumerate(as_completed(work),1):
            track,setting,y,curve=task.result()
            results[(track,setting,y)]=curve
            if i%12==0:
                print('历史验证完成',i,'/',len(work),flush=True)
    candidates=[]
    winners={}
    for track in tracks:
        track_rows=[]
        for setting in SCHEMES:
            curves=np.vstack([results[track,setting,y] for y in YEARS])
            r=int(np.argmin(curves.mean(0)))
            row=dict(model=track,history=setting[0],depth=setting[1],tail_weight=setting[2],
                     rounds=r+1,cv_rmse=curves[:,r].mean(),
                     **{f'RMSE_{y}':curves[i,r] for i,y in enumerate(YEARS)})
            track_rows.append(row)
        winners[track]=min(track_rows,key=lambda row: row['cv_rmse'])
        candidates.extend(track_rows)
    pd.DataFrame(candidates).to_csv(PAPER/'训练期逐年调参.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(winners.values()).to_csv(PAPER/'锁定参数.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(DEST/'cv_rmse_curves.npz',curves=np.stack(list(results.values())),
                        keys=np.array([str(k) for k in results]))

    test=(data.Date>=TEST_START).to_numpy()
    y=data.CPM.to_numpy()
    labels=pd.read_csv(STATES,parse_dates=['Date'])
    archived=joined(OUT/'测试集逐站逐日预测.csv',labels)
    assert len(archived)==test.sum()==7304 and archived[['source_excel_row','Date','Site']].equals(
        data.loc[test,['source_excel_row','Date','Site']].reset_index(drop=True))
    prediction=archived[[*KEY,'CPM','state','custom_year','get_season']].copy()
    prediction['baseline']=archived.pred_weather_o3
    prediction['old_gases']=archived.pred_gases_o3
    rankings=[]
    for track, winner in winners.items():
        cols=tracks[track]
        take,w=training(data,TEST_START,winner['history'],winner['tail_weight'])
        m=xgb.train(params(winner['depth']),matrix(features,y,cols,take,w),num_boost_round=winner['rounds'])
        m.save_model(DEST/f'{track}.ubj')
        evaluation=matrix(features,y,cols,test)
        prediction[track]=m.predict(evaluation)
        m.set_param({'device':'cuda:0'})
        sv=m.predict(evaluation,pred_contribs=True)
        np.testing.assert_allclose(sv.sum(1),prediction[track],rtol=1e-5,atol=.001)
        mapping=original_groups if track=='retuned' else groups
        attribution=pd.DataFrame({g:sv[:,[cols.index(c) for c in cs]].sum(1)
            for g,cs in mapping.items() if set(cs).issubset(cols)})
        np.testing.assert_allclose(attribution.sum(1)+sv[:,-1],prediction[track],rtol=1e-5,atol=.001)
        pd.concat([prediction[KEY+['state']],attribution],axis=1).to_csv(
            DEST/f'{track}_SHAP.csv',index=False,encoding='utf-8-sig')
        for state in range(5):
            mask=np.ones(len(attribution),dtype=bool) if state==0 else prediction.state.eq(state)
            for rank,(feature,value) in enumerate(attribution[mask].abs().mean().sort_values(ascending=False).items(),1):
                rankings.append(dict(model=track,state=state,rank=rank,feature=feature,mean_abs_shap=value))
        print('已完成外部期复核',track,winner,flush=True)
    pd.DataFrame(rankings).to_csv(PAPER/'优化模型_SHAP总体及四情景排名.csv',index=False,encoding='utf-8-sig')
    prediction.to_csv(DEST/'逐站日预测.csv',index=False,encoding='utf-8-sig')
    cutoff_p90=data.CPM[~test].quantile(.90)
    scores=bootstrap_scores(prediction,['baseline','old_gases',*tracks],cutoff_p90)
    scores.to_csv(PAPER/'同样本验证与日期块区间.csv',index=False,encoding='utf-8-sig')
    print('训练期P90',cutoff_p90,flush=True)
    print(scores.round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
