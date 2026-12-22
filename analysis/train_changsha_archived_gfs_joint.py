"""Historical GFS forecast vintage experiment with strictly earlier pollution observations."""
import argparse
import hashlib
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor

from changsha_joint_episode_review import historical_cut
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from evaluate_changsha_day_ahead import allocation
from model_changsha_pm25_ozone import json,np,pd,write_csv
from sklearn.metrics import average_precision_score
from train_changsha_day_ahead_joint import FIELDS,KEYS,OUT,PCT,STRATA,fit_family,inputs


DEST=OUT/'gfs_model'
MODELS=['persistence_d2','pollution_d2','gfs_only','gfs_d2','gfs_d2_change','gfs_d1_sensitivity']


def verify_daily(archive):
    result=archive.copy()
    result['Date']=pd.to_datetime(result.Date,format='%Y-%m-%d')
    if result.Date.duplicated().any():
        raise ValueError('Expected one complete centroid forecast per local day.')
    cycle=pd.to_datetime(result.init_utc,utc=True)
    target=result.Date.dt.tz_localize('Asia/Shanghai').dt.tz_convert('UTC')
    assert ((target-cycle).dt.total_seconds()==36000).all()
    assert result.forecasts_3h.eq(8).all(), 'Eight original 3-hour snapshots are required for each forecast day.'
    cols=[c for c in result if c.startswith('gfs_') and pd.api.types.is_numeric_dtype(result[c])]
    assert len(cols)>=4
    for col in cols:
        if not np.isfinite(result[col]).all():
            raise ValueError(f'Incomplete daily forecast in {col}')
    return result[['Date',*cols]], cols


def prepare_fold(data,weather,changes,calendar,poll,pointers,has_forecast,year,q):
    cutoff=pd.Timestamp(year,3,1)
    train=data.Date.lt(cutoff).to_numpy()
    assess=data.custom_year.eq(year).to_numpy()
    train=train&has_forecast
    assess=assess&has_forecast
    days=data.Date[train].nunique()
    if days<180 or data.Date[assess].nunique()<160:
        raise ValueError(f'Require at least 180 train / 160 test forecast days for {year}, got {days}')
    # Keep the pollution definition consistent with the original experiment, independent of GFS coverage.
    ref=data.loc[data.Date.lt(cutoff)].groupby(STRATA)[FIELDS].quantile(q)
    limits=ref.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    truth=(data[FIELDS].to_numpy()>=limits).all(axis=1)
    observed_yesterday=pointers[1]>=0
    onset_eligible=observed_yesterday&~truth[pointers[1]]
    onset=truth&onset_eligible
    r={day:np.log(values/limits).astype(np.float32) for day,values in poll.items()}
    before=np.column_stack([calendar,r[2],r[3],r[2]-r[3]])
    prior_ref=r[2][assess].min(axis=1)
    dated=data.loc[assess,KEYS+['custom_year','get_season']].assign(quantile=q,event=truth[assess],
        persistence_d2=np.nan_to_num(prior_ref,nan=-10),
        prior_observed=observed_yesterday[assess], onset=onset[assess])
    x={
        'pollution_d2':before,
        'gfs_only':np.column_stack([calendar,weather]),
        'gfs_d2':np.column_stack([before,weather]),
        'gfs_d2_change':np.column_stack([before,weather,changes]),
        'gfs_d1_sensitivity':np.column_stack([before,weather,r[1],r[1]-r[2]]),
    }
    fitted={name:fit_family(z[train],z[assess],truth[train],np.ones(train.sum(),bool))
            for name,z in x.items()}
    onset_design=x['gfs_d2_change']
    fitted['gfs_onset_preissue']=fit_family(onset_design[train],onset_design[assess],
                                           onset[train],observed_yesterday[train])
    return dated.reset_index(drop=True),fitted


def regional_days(scored, observations):
    keys=['quantile','Date']
    regional_truth=observations.groupby(keys).event.agg(['size','sum'])
    event=regional_truth['sum'].ge(3).where(regional_truth['size'].ge(7))
    available=scored.groupby(keys).size()
    scoped=scored.merge(available[available.ge(7)].rename('station_count'),
                        left_on=keys,right_index=True,validate='many_to_one')
    reg=scoped.groupby(keys).agg(custom_year=('custom_year','first'),
                                  get_season=('get_season','first'),
                                  station_count=('station_count','first'),
                                  positive_stations=('event','sum'))
    for name in MODELS:
        # A regional event requires at least three affected stations.
        reg[name]=scoped.groupby(keys)[name].agg(lambda scores:scores.nlargest(3).iloc[-1])
    reg=reg.reset_index()
    prev=pd.MultiIndex.from_arrays([reg['quantile'],reg.Date-pd.Timedelta(days=1)])
    reg['prior_observed']=event.reindex(prev).notna().to_numpy()
    reg['onset_eligible']=event.reindex(prev).eq(False).to_numpy()
    reg['event']=reg.positive_stations.ge(3)
    reg['onset']=reg.event&reg.onset_eligible
    return reg


def metrics(table,level):
    results=[]
    intervals=[]
    screening=[]
    for (q,subset), data in table.groupby(['quantile','sample']):
        if not data.event.any():
            continue
        names=[*MODELS,'gfs_onset_preissue'] if subset=='onset_preissue' and level=='station' else MODELS
        for tag,g in [('all',data),*((str(y),v) for y,v in data.groupby('custom_year'))]:
            if not g.event.any():
                continue
            for method in names:
                results.append(dict(level=level,quantile=q,sample=subset,period=tag,model=method,n=len(g),
                                    events=int(g.event.sum()),dates=g.Date[g.event].nunique(),
                                    AP=average_precision_score(g.event,g[method])))
        data=data.reset_index(drop=True)
        where,draw=block_draws(data)
        truth=data.event.to_numpy(bool)
        with np.errstate(invalid='ignore'):
            ap={name:np.asarray(resampled_ap(truth,data[name].to_numpy(float),
                                             (w[where] for w in draw[::2]))) for name in names}
        for model in [m for m in names if m.startswith('gfs_')]:
            for base in ('persistence_d2','pollution_d2'):
                delta=ap[model]-ap[base]
                lo,hi=np.nanquantile(delta,[.025,.975]) if np.isfinite(delta).sum()>=900 else [np.nan,np.nan]
                intervals.append(dict(level=level,quantile=q,sample=subset,model=model,baseline=base,
                                      diff_AP=average_precision_score(truth,data[model])-
                                      average_precision_score(truth,data[base]),lo95=lo,hi95=hi))
        count=draw @ np.bincount(where, weights=truth)
        for budget in [.05,.10]:
            work={model:allocation(data,data[model].to_numpy(float),budget) for model in names}
            base_draw=draw @ np.bincount(where,weights=truth*work['pollution_d2'])
            for model, flags in work.items():
                hits=np.dot(flags,truth)
                model_draw=draw @ np.bincount(where,weights=truth*flags)
                sim=np.divide(model_draw-base_draw,count,out=np.full(len(draw),np.nan),where=count>0)
                lo,hi=np.nanquantile(sim,[.025,.975])
                screening.append(dict(level=level,quantile=q,sample=subset,model=model,budget=budget,
                                      n=len(truth),events=int(truth.sum()),flags=flags.sum(),hits=hits,
                                      recall=hits/truth.sum(),precision=hits/flags.sum(),
                                      recall_diff_vs_pollution_d2_lo=lo,recall_diff_vs_pollution_d2_hi=hi))
    return pd.DataFrame(results), pd.DataFrame(intervals), pd.DataFrame(screening)


def historical_alerts(scored,regional,outcomes,fits,selectors,years):
    preissue=[m for m in MODELS if m!='gfs_d1_sensitivity']
    decisions=[]
    for year in years:
        for q in PCT:
            previous=[]
            for past in range(2022,year):
                frame,estimates=fits[past,q]
                frame=frame.copy()
                for name,candidates in estimates.items():
                    frame[name]=candidates[selectors[year,q,name]]
                assert frame.Date.max()<pd.Timestamp(year,3,1)
                previous.append(frame)
            history=pd.concat(previous,ignore_index=True)
            historical_region=regional_days(history,outcomes)
            for level,old,held in [('station',history,scored),('regional',historical_region,regional)]:
                names=preissue+(['gfs_onset_preissue'] if level=='station' else [])
                check=held[held['quantile'].eq(q)&held.custom_year.eq(year)].copy()
                assert check.Date.min()>old.Date.max()
                for name in names:
                    for quota in (.05,.10):
                        cut=historical_cut(old[name],quota)
                        alerted=check[name].gt(cut)
                        part=check[check.prior_observed]
                        alert=alerted.loc[part.index]
                        n,p,hits=len(part),int(part.onset.sum()),int((part.onset&alert).sum())
                        flagged=int(alert.sum())
                        decisions.append(dict(level=level,period=str(year),quantile=q,model=name,
                            historical_quota=quota,cut=cut,historical_days=old.Date.nunique(),
                            n=n,starts=p,flags=flagged,hits=hits))
    annual=pd.DataFrame(decisions)
    keys=['level','quantile','model','historical_quota']
    pooled=annual.groupby(keys)[['n','starts','flags','hits']].sum().reset_index().assign(period='all')
    result=pd.concat([annual,pooled],ignore_index=True)
    return result.assign(real_alert_share=result['flags']/result.n,
                         recall=result.hits/result.starts.replace(0,np.nan),
                         precision=result.hits/result['flags'].replace(0,np.nan))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('daily')
    p.add_argument('--through',type=int,choices=(2023,2024),default=2024)
    args=p.parse_args()
    path=OUT/'weather_archive'/args.daily
    frozen_input=path.read_bytes()
    weather,cols=verify_daily(pd.read_csv(BytesIO(frozen_input)))
    data,calendar,_,poll,pointers,_,_=inputs()
    linked=data[['Date']].merge(weather,on='Date',how='left',validate='many_to_one')
    has=linked[cols].notna().all(axis=1).to_numpy()
    forecast=linked[cols].to_numpy(dtype=np.float32)
    earlier_weather=weather.copy()
    earlier_weather['Date']+=pd.Timedelta(days=1)
    prior=data[['Date']].merge(earlier_weather,on='Date',how='left',validate='many_to_one')
    change=forecast-prior[cols].to_numpy(dtype=np.float32)
    # Fixed calendar cohorts. No skill claims are made for a short pilot.
    rates=data.assign(available=has).groupby(['custom_year','get_season']).available.mean()
    external_years=list(range(2023,args.through+1))
    final_date=data.loc[data.custom_year.eq(args.through),'Date'].max()
    if weather.Date.max()<final_date-pd.Timedelta(days=2):
        print(f'计划检验至 {final_date.date()}，目前预报档案至 {weather.Date.max().date()}',flush=True)
        return 2
    for year in [2022,*external_years]:
        if rates.loc[year].min()<.80:
            print(f'需至少80%季节覆盖，{year} 最低覆盖 {rates.loc[year].min():.1%}',flush=True)
            return 2
    dest=DEST if args.through==2024 else DEST/'first_year'
    dest.mkdir(parents=True,exist_ok=True)
    arguments=[(y,q) for y in [2022,*external_years] for q in PCT]
    with ThreadPoolExecutor(max_workers=2) as pool:
        trained=list(pool.map(lambda item:prepare_fold(data,forecast,change,calendar,poll,pointers,has,*item),
                              arguments))
    archived=pd.read_csv(OUT/'提前日_滚动时间外评分.csv',parse_dates=['Date'])
    archived['quantile']=archived['quantile'].map({'P75':.75,'P90':.9})
    scores=[]
    selectors={}
    output=[]
    results=dict(zip(arguments,trained))
    for y in external_years:
        for q in PCT:
            observation,outer=results[y,q]
            history=[results[k,q] for k in range(2022,y)]
            for name,x in outer.items():
                target='onset' if name=='gfs_onset_preissue' else 'event'
                masks=[frame.prior_observed.to_numpy() if target=='onset' else np.ones(len(frame),bool)
                       for frame,_ in history]
                objective={key:np.mean([average_precision_score(frame[target][mask],predictions[name][key][mask])
                                        -frame[target][mask].mean()
                                        for (frame,predictions),mask in zip(history,masks)]) for key in x}
                chosen=max(objective,key=objective.get)
                selectors[y,q,name]=chosen
                scores.append(dict(quantile=q,year=y,model=name,depth=chosen[0],weight=chosen[1],
                                   rounds=chosen[2],inner_AP_above_prevalence=objective[chosen]))
                observation[name]=x[chosen]
            output.append(observation)
    predicted=pd.concat(output,ignore_index=True)
    linked=predicted.merge(archived[[*KEYS,'quantile','event','onset_eligible']],
                           on=[*KEYS,'quantile'],validate='one_to_one',suffixes=('','_check'))
    assert len(linked)==len(predicted)
    np.testing.assert_array_equal(linked.event,linked.event_check)
    np.testing.assert_array_equal(linked.onset,linked.event&linked.onset_eligible)
    region=regional_days(linked,archived)

    def cohorts(frame):
        return pd.concat([frame.assign(sample='all'),frame[frame.onset_eligible].assign(sample='onset'),
                          frame[frame.prior_observed].assign(sample='onset_preissue',event=lambda d:d.onset)])

    summary=[metrics(cohorts(frame),level) for frame,level in [(linked,'station'),(region,'regional')]]
    numbers,gains,screening=(pd.concat(parts,ignore_index=True) for parts in zip(*summary))
    operating=historical_alerts(linked,region,archived,results,selectors,external_years)
    write_csv(predicted,dest/'原始预报_同键时间外评分.csv')
    write_csv(region,dest/'原始预报_区域日时间外评分.csv')
    write_csv(pd.DataFrame(scores),dest/'原始预报_先期选参.csv')
    write_csv(numbers,dest/'原始预报_分过程与全年AP.csv')
    write_csv(gains,dest/'原始预报_日期块AP增益.csv')
    write_csv(screening,dest/'原始预报_等负担筛查.csv')
    write_csv(operating,dest/'原始预报_历史冻结提醒与命中.csv')
    receipt=dict(date_range=[str(weather.Date.min().date()),str(weather.Date.max().date())],
                 gfs_input_hash=hashlib.sha256(frozen_input).hexdigest(),features=cols,
                 cycle='D−1 06 UTC', lead='local target daily samples',
                 pollution_days=[2,3], sensitivity_pollution_day=1,
                 label='same station and day; also direct onset outcome, where a continuation is a negative.',
                 regional_label='At least 3 positive stations among at least 7 observed stations; third highest station score.',
                 historical_alerts='Threshold from previous years’ prequential scores. All dates scored at issue, truth known retrospectively. Report realized shares.',
                 availability='D−1 observations never provided to preissue models. GFS changes use already archived forecasts for prior target date.',
                 coverage=rates.reset_index().to_dict(orient='records'),
                 external_years=external_years,historical_parameter_years=list(range(2022,args.through)))
    (dest/'protocol.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(numbers[numbers.period.eq('all')].round(4).to_string(index=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
