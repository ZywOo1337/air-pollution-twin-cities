"""Repeat Changsha double-high scoring with Beijing-calendar meteorology."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from compare_changsha_weather_day_windows import WEATHER, centered_weather, source_data
from evaluate_changsha_day_ahead import allocation
from model_changsha_pm25_ozone import design_matrix, json, np, pd, write_csv
from sklearn.metrics import average_precision_score
from train_changsha_day_ahead_joint import (
    FIELDS, KEYS, OUT, PCT, STRATA, YEARS, align, fit_family, inputs,
)


ROUTES=['pollution_d1','source_d1','calendar_d1','calendar_weather_only','calendar_d2']


def weather_design(compact, pointers):
    weather=compact.to_numpy(np.float32)
    by_day={day:align(weather,pointer) for day,pointer in pointers.items()}
    today,prior,third=(by_day[d] for d in (1,2,3))
    return np.column_stack([today,today-prior,prior-third]), np.column_stack([prior,prior-third])


def fit(year,q,data,cal,raw,local,delay,poll,pointers):
    train=data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
    valid=data.custom_year.eq(year).to_numpy()
    ref=data.loc[train].groupby(STRATA)[FIELDS].quantile(q)
    bounds=ref.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    truth=(data[FIELDS].to_numpy()>=bounds).all(axis=1)
    known=pointers[1]>=0
    eligible=known&~truth[pointers[1]]
    p1,p2,p3=(np.log(poll[day]/bounds) for day in (1,2,3))
    lag=np.column_stack([cal,p1,p2,p3,p1-p2])
    late=np.column_stack([cal,p2,p3,p2-p3])
    by_route=dict(pollution_d1=lag,source_d1=np.column_stack([lag,raw]),
                  calendar_d1=np.column_stack([lag,local]),calendar_weather_only=np.column_stack([cal,local]),
                  calendar_d2=np.column_stack([late,delay]))
    result={name:fit_family(values[train],values[valid],truth[train],np.ones(train.sum(),bool))
            for name,values in by_route.items()}
    return year,q,dict(y=truth[valid],eligible=eligible[valid],preds=result)


def assess(table):
    labels={'all':np.ones(len(table),bool),'onset':table.eligible}
    rows=[]
    for cohort,mask in labels.items():
        for q,g in table[mask].groupby('quantile'):
            g=g.reset_index(drop=True)
            loc,draw=block_draws(g)
            y=g.event.to_numpy()
            bootstrap={name:np.asarray(resampled_ap(y,g[name].to_numpy(float),(w[loc] for w in draw[::2])))
                       for name in ROUTES+['persistence_d1']}
            points={name:average_precision_score(y,g[name]) for name in bootstrap}
            for name in bootstrap:
                flags=allocation(g,g[name].to_numpy(float),.05)
                for reference in ('persistence_d1','pollution_d1'):
                    lo,hi=np.nanquantile(bootstrap[name]-bootstrap[reference],[.025,.975])
                    rows.append(dict(cohort=cohort,quantile=q,model=name,reference=reference,
                                     n=len(y),events=int(y.sum()),dates=g.Date[y].nunique(),AP=points[name],
                                     gain=points[name]-points[reference],lo95=lo,hi95=hi,
                                     flags=flags.sum(),hits=np.dot(y,flags)))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--accum',type=Path,help='Verified ERA5 hourly-accumulation grid-day replay table')
    args=p.parse_args()
    data,calendar,_,poll,pointers,_,_=inputs()
    weather=design_matrix(data)[0]
    source=weather[WEATHER].copy()
    source['Day_RH']=source.Day_RH.where(source.Day_RH.between(0,100))
    local=centered_weather(data,source_data()[0],0)
    if args.accum:
        scalars=pd.read_csv(args.accum,parse_dates=['Date'])
        scalars=scalars[scalars.window.eq('calendar_00_to_00')].copy()
        assert scalars.n_hour_endpoints.eq(24).all()
        scalars['solar_net_MJ']=scalars.ssr_24h_total/1e6
        scalars['precip_mm']=scalars.tp_24h_total*1000.
        grid=data[['Date']].assign(latitude=data.Lat.mul(4).round().div(4),
                                  longitude=data.Lon.mul(4).round().div(4))
        right=grid.merge(scalars,on=['Date','latitude','longitude'],how='left',validate='many_to_one',sort=False)
        assert right.Date.equals(data.Date) and right[['solar_net_MJ','precip_mm']].notna().all().all()
        local=local.assign(solar_net=right.solar_net_MJ,precip=right.precip_mm)
        source=source.assign(solar_net=weather.Day_SSR,precip=weather.Day_TP)
    raw,_=weather_design(source,pointers)
    aligned,delayed=weather_design(local,pointers)
    results={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(fit,y,q,data,calendar,raw,aligned,delayed,poll,pointers)
              for y in range(2016,2025) for q in PCT]
        for job in as_completed(jobs):
            y,q,result=job.result()
            results[y,q]=result
            print(f'北京时间气象回测已完成 {y} P{round(q*100)}',flush=True)
    earlier=pd.read_csv(OUT/'提前日_滚动时间外评分.csv',parse_dates=['Date'])
    collected=[]
    selections=[]
    for y in YEARS:
        for q in PCT:
            part=data.loc[data.custom_year.eq(y),KEYS+['custom_year','get_season']].reset_index(drop=True)
            hist=[results[before,q] for before in (y-2,y-1)]
            following=results[y,q]
            check=earlier[earlier.custom_year.eq(y)&earlier['quantile'].eq(f'P{round(q*100)}')].reset_index(drop=True)
            pd.testing.assert_frame_equal(part[KEYS],check[KEYS])
            np.testing.assert_array_equal(check.event,following['y'])
            np.testing.assert_array_equal(check.onset_eligible,following['eligible'])
            part=part.assign(quantile=q,event=following['y'],eligible=following['eligible'],
                             persistence_d1=check.persistence_d1)
            for name, candidates in following['preds'].items():
                compare={params:np.mean([average_precision_score(f['y'],f['preds'][name][params])-f['y'].mean()
                                          for f in hist]) for params in candidates}
                best=max(compare,key=compare.get)
                part[name]=candidates[best]
                selections.append(dict(year=y,quantile=q,model=name,inner_AP_gain=compare[best],
                                       depth=best[0],weight=best[1],rounds=best[2]))
            collected.append(part)
    test=pd.concat(collected,ignore_index=True)
    result=assess(test)
    dest=OUT/'calendar_aligned'/('reconstructed_weather' if args.accum else 'instantaneous')
    dest.mkdir(parents=True,exist_ok=True)
    write_csv(test,dest/'北京时间回测_同键逐站点日评分.csv')
    write_csv(pd.DataFrame(selections),dest/'北京时间回测_历史选参.csv')
    write_csv(result,dest/'北京时间回测_AP与等筛查量.csv')
    (dest/'protocol.json').write_text(json.dumps(dict(
        time='Local midnight 00–23 instant weather and prior-hour precipitation/solar intervals ending at 24:00 where file supplied.',
        source_columns=list(source),local_columns=list(local),accum=str(args.accum) if args.accum else None,
        benchmark='The source-date task is reconstructed as a timing sensitivity. ERA5 archived model has availability delay.',
        comparability='Identical labels, station-day keys, score methods, and candidate families as the prior-date diagnostic.',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(result[result.reference.eq('persistence_d1')].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
