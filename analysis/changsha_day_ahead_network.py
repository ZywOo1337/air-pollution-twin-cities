"""Use strictly lagged leave-one-station-out network information for forecast skill."""
from concurrent.futures import ThreadPoolExecutor,as_completed

from model_changsha_pm25_ozone import json,np,pd,write_csv
from train_changsha_day_ahead_joint import FIELDS,KEYS,OUT,PCT,STRATA,YEARS,align,feature_sets,fit_family,inputs,train_selection


NETWORK=OUT/'network'


def network_by_day(data,ratios):
    """Summarize other stations for each date before applying exact-date lags."""
    expanded=pd.DataFrame(ratios,columns=['PM','O3'],index=data.index)
    expanded['Date']=data.Date
    pre=np.full((len(data),8),np.nan,dtype=np.float32)
    for ids in expanded.groupby('Date').indices.values():
        if len(ids)<6:
            continue
        pair=ratios[ids]
        keep=~np.eye(len(ids),dtype=bool)
        other=pair[np.nonzero(keep)[1]].reshape(len(ids),len(ids)-1,2)
        high=(other>=0)
        co=np.min(other,axis=2)
        pre[ids]=np.column_stack([
            np.median(other,axis=1), np.quantile(other,.75,axis=1),
            high.mean(axis=1), high.all(axis=2).mean(axis=1),np.median(co,axis=1),
        ])
    return pre


def fold(data,calendar,wx,poll,pointers,year,q):
    cut=pd.Timestamp(year,3,1)
    past=data.Date.lt(cut).to_numpy()
    evaluate=data.custom_year.eq(year).to_numpy()
    reference=data.loc[past].groupby(STRATA)[FIELDS].quantile(q)
    limits=reference.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    daily=np.log(data[FIELDS].to_numpy()/limits)
    truth=(data[FIELDS].to_numpy()>=limits).all(axis=1)
    lag=feature_sets(calendar,wx,poll,limits)[0]['past_both']
    network=network_by_day(data,daily)
    prior1=align(network,pointers[1])
    prior2=align(network,pointers[2])
    x=np.column_stack([lag,prior1,prior2,prior1-prior2]).astype(np.float32)
    fit={'network':np.ones(len(data),bool),
         'special_onset':(pointers[1]>=0)&~truth[pointers[1]]}
    return year,q,dict(truth=truth[evaluate],eligibility=fit['special_onset'][evaluate],
                       forecasts={name:fit_family(x[past],x[evaluate],truth[past],mask[past])
                                  for name,mask in fit.items()})


def main():
    NETWORK.mkdir(parents=True,exist_ok=True)
    data,cal,wx,poll,ptr,_,_=inputs()
    collected={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fold,data,cal,wx,poll,ptr,y,q) for y in range(2016,2025) for q in PCT]
        for job in as_completed(jobs):
            year,q,out=job.result()
            collected[year,q]=out
            print(f'城区站网对照 {year} P{round(100*q)} 完成',flush=True)
    values=[]
    setting=[]
    for q in PCT:
        for year in YEARS:
            order=data.loc[data.custom_year.eq(year),KEYS+['custom_year','get_season']].copy()
            current=collected[year,q]
            previous=[collected[inner,q] for inner in (year-2,year-1)]
            order['event']=current['truth']
            order['onset_eligible']=current['eligibility']
            order['quantile']=f'P{round(100*q)}'
            for model in ('network','special_onset'):
                selected,skill,point=train_selection(current,previous,model)
                order['network_onset' if model=='special_onset' else 'network']=point
                setting.append(dict(quantile=q,year=year,model=model,depth=selected[0],weight=selected[1],
                                    rounds=selected[2],validation_AP_above_prevalence=skill))
            values.append(order)
    forecasts=pd.concat(values,ignore_index=True)
    write_csv(forecasts,NETWORK/'提前日_站网留出评分.csv')
    write_csv(pd.DataFrame(setting),NETWORK/'提前日_站网逐年选参.csv')
    (NETWORK/'protocol.json').write_text(json.dumps(dict(
        basis='same data and split as main prior-only training; added pollutants from other stations at dates D−1 and D−2',
        features='other station PM and O3 log ratio to frozen own site-season thresholds: median, upper quartile, individual and joint high frequencies, joint log margin; D−1, D−2 and difference',
        coverage='requires five other observations; missing if same-station matching or network coverage unavailable',
        selection='two earlier forward validation years; no target-day air quality or actual weather in predictors',
    ),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
