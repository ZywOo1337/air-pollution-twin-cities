"""Audit identical station-days and measure which forecast errors are shared by date."""
from compare_changsha_longer_memory import (
    BASE, DEST, EIGHTH, KEYS, RAW, REPORT, TEST_START, bootstrap_scores, json, np, pd, prepare,
)
from review_changsha_sixth_round import case_stats
from train_changsha_weather_optimization_v3 import CNY_TABLE
from model_changsha_pm25_ozone import error_metrics

SHARED=DEST/'ninth_round_shared'/'stable'


def split_by_date(table, masks, models):
    results=[]
    for label,mask in masks.items():
        for name in models:
            group=table.loc[mask,['Date','CPM',name]].copy()
            group['residual']=group[name]-group.CPM
            group['date_error']=group.groupby('Date').residual.transform('mean')
            common=np.square(group.date_error).sum()
            local=np.square(group.residual-group.date_error).sum()
            total=np.square(group.residual).sum()
            np.testing.assert_allclose(common+local,total,rtol=1e-12)
            results.append(dict(scope=label,model=name,n=len(group),dates=group.Date.nunique(),
                                total_SSE=total,common_date_SSE=common,within_date_SSE=local,
                                common_date_share=common/total))
    return pd.DataFrame(results)


def main():
    old=pd.read_csv(EIGHTH/'matched_predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    memory=pd.read_csv(RAW/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    shared=pd.read_csv(SHARED/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    fields=[*KEYS,'state','custom_year','get_season',BASE]
    pd.testing.assert_frame_equal(old[fields],memory[fields],check_exact=True)
    pd.testing.assert_frame_equal(old[fields],shared[fields],check_exact=True)
    names=['long_memory_overall','long_memory_guarded','shared_local_overall','shared_local_guarded']
    used=[name for name in names if name in memory or name in shared]
    forecasts=old[fields].join(memory[[name for name in used if name in memory]])
    forecasts=forecasts.join(shared[[name for name in used if name in shared]])
    assert len(forecasts)==7304 and forecasts.Date.nunique()==731
    data,*_=prepare()
    train=data.Date.lt(TEST_START).to_numpy()
    pd.testing.assert_frame_equal(forecasts[KEYS],data.loc[~train,KEYS].reset_index(drop=True),check_dtype=False)
    truth=forecasts.CPM.to_numpy(dtype=float)
    threshold=np.quantile(data.CPM[train],.9)
    lagidx=pd.MultiIndex.from_arrays([forecasts.Site,forecasts.Date-pd.Timedelta(days=1)])
    lag=data.set_index(['Site','Date']).CPM.reindex(lagidx).to_numpy(dtype=float)
    festival=pd.read_csv(CNY_TABLE,parse_dates=['CNY_date']).CNY_date
    near=pd.concat([festival+pd.Timedelta(days=i) for i in (-1,0,1)])
    holiday=forecasts.Date.isin(near).to_numpy()
    high=truth>=threshold
    models=[BASE,*used]
    scores=bootstrap_scores(forecasts,models,threshold)
    off=bootstrap_scores(forecasts.loc[~holiday].reset_index(drop=True),models,threshold)
    scores.to_csv(REPORT/'第九轮_统一验证表.csv',index=False,encoding='utf-8-sig')
    off.to_csv(REPORT/'第九轮_排除春节邻日复核.csv',index=False,encoding='utf-8-sig')
    groups={
        '高浓度骤升':high&((truth-lag)>70.),
        '高浓度骤降':high&((truth-lag)< -30.),
        '实测200及以上':truth>=200.,
        '非春节邻日_实测200及以上':(truth>=200.)&~holiday,
    }
    events=pd.DataFrame([
        case_stats(forecasts,mask,group,name,reference=BASE)
        for group,mask in groups.items() for name in models
    ])
    events.to_csv(REPORT/'第九轮_峰值骤升骤降复核.csv',index=False,encoding='utf-8-sig')
    decomposition=split_by_date(forecasts,{
        '全部':np.ones(len(forecasts),dtype=bool),'非春节邻日':~holiday,'非春节邻日P90以上':high&~holiday,
    },models)
    decomposition.to_csv(REPORT/'第九轮_日期共同误差分解.csv',index=False,encoding='utf-8-sig')
    annual=[]
    for year,group in forecasts.groupby('custom_year'):
        good=~holiday[group.index]
        for subgroup,members in [('全年',group),('排除春节邻日',group.loc[good])]:
            for name in models:
                values=error_metrics(members.CPM.to_numpy(dtype=float),members[name].to_numpy(dtype=float))
                annual.append(dict(year=year,scope=subgroup,model=name,**values))
    pd.DataFrame(annual).to_csv(REPORT/'第九轮_逐年对照.csv',index=False,encoding='utf-8-sig')
    forecasts.to_csv(RAW/'matched_predictions.csv',index=False,encoding='utf-8-sig')
    print('长历史精确重放',json.loads((RAW/'replay_verification.json').read_text('utf-8')),flush=True)
    print(scores[scores.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False),flush=True)
    print(off[off.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False),flush=True)
    print(events.round(4).to_string(index=False),flush=True)
    print(decomposition.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
