"""Compare Changsha ahead-of-day models for joint events and new onsets."""
from itertools import product

from changsha_joint_episode_review import historical_cut
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from model_changsha_pm25_ozone import np,pd,write_csv
from sklearn.metrics import average_precision_score
from train_changsha_day_ahead_joint import KEYS,OUT


MODELS=['climatology','persistence_d1','persistence_d2','past_weather','past_pollution',
        'past_both','past_both_delay','special_onset','same_day_weather','same_day_history']


def inputs():
    data=pd.read_csv(OUT/'提前日_滚动时间外评分.csv',parse_dates=['Date','prior_source'])
    archive=OUT.parent.parent/'changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv'
    history=OUT.parent/'joint_optimization/yesterday/既往浓度消融_留出预测.csv'
    old=pd.read_csv(archive,parse_dates=['Date'])[[*KEYS,'quantile','observed_joint',
                                                  'train_rate_probability','main_season_gate_score']]
    lag=pd.read_csv(history,parse_dates=['Date'])[[*KEYS,'quantile','truth','yesterday']]
    lag['quantile']=lag['quantile'].map({.75:'P75',.9:'P90'})
    df=data.merge(old,on=[*KEYS,'quantile'],validate='one_to_one')
    df=df.merge(lag,on=[*KEYS,'quantile'],validate='one_to_one')
    assert len(df)==len(data)==len(old)==len(lag)==49948
    np.testing.assert_array_equal(df.event,df.observed_joint.astype(bool))
    np.testing.assert_array_equal(df.event,df.truth)
    return df.rename(columns=dict(train_rate_probability='climatology',
                                  main_season_gate_score='same_day_weather',yesterday='same_day_history'))


def mask_subset(frame, cohort):
    if cohort=='onset_risk':
        return frame.onset_eligible
    if cohort=='ongoing_risk':
        return frame.prior_observed&~frame.onset_eligible
    return pd.Series(True,index=frame.index)


def day_groups(data):
    rows=[]
    for (q,date),group in data.groupby(['quantile','Date']):
        if len(group)<7:
            continue
        daily={x:np.sort(group[x].to_numpy(dtype=float))[-3] for x in MODELS if x!='special_onset'}
        # A regional event can combine newly affected and already affected stations.
        scores=np.where(group.onset_eligible,group.special_onset,group.past_both)
        daily['special_onset']=np.sort(scores)[-3]
        rows.append(dict(quantile=q,Date=date,custom_year=group.custom_year.iat[0],
                         get_season=group.get_season.iat[0],event=group.event.sum()>=3,
                         n_sites=len(group),**daily))
    result=pd.DataFrame(rows)
    result['prev_key']=result.Date-pd.Timedelta(days=1)
    lookup=result.set_index(['quantile','Date']).event
    prior=lookup.reindex(pd.MultiIndex.from_frame(result[['quantile','prev_key']]))
    result['prior_observed']=prior.notna().to_numpy()
    result['onset_eligible']=prior.eq(False).to_numpy()
    return result


def allocation(frame,score,caps):
    alerts=np.zeros(len(frame))
    for _,ix in frame.groupby('custom_year').indices.items():
        k=max(1,round(len(ix)*caps))
        value=score[ix]
        cut=np.partition(value,len(ix)-k)[len(ix)-k]
        higher=value>cut
        tied=value==cut
        alerts[ix]=higher+tied*(k-higher.sum())/tied.sum()
    return alerts


def compare(data,level):
    summary, expected, bootstrap, historic=[],[],[],[]
    for q,cohort in product(['P75','P90'],['all','onset_risk','ongoing_risk']):
        subset=data[data['quantile'].eq(q)&mask_subset(data,cohort)].reset_index(drop=True)
        # Regional analysis uses identical years as the existing operational burden audit.
        if level=='regional':
            subset=subset[subset.custom_year.ge(2020)].reset_index(drop=True)
        names=[m for m in MODELS if m!='special_onset' or cohort=='onset_risk']
        for period,window in [('all',subset),*((str(y),g) for y,g in subset.groupby('custom_year'))]:
            if not window.event.any():
                continue
            for model in names:
                ap=average_precision_score(window.event,window[model])
                summary.append(dict(level=level,quantile=q,cohort=cohort,period=period,model=model,
                                    n=len(window),events=int(window.event.sum()),
                                    positive_dates=window.Date[window.event].nunique(),AP=ap,
                                    prevalence=window.event.mean()))
        location,draw=block_draws(subset)
        truth=subset.event.to_numpy(bool)
        sims={}
        for model in names:
            with np.errstate(invalid='ignore'):
                sims[model]=np.asarray(resampled_ap(truth,subset[model].to_numpy(float),
                                                    (w[location] for w in draw[::2])))
        for model in names:
            for base in ['persistence_d1','past_pollution','past_both']:
                if model==base:
                    continue
                ratios=sims[model]-sims[base]
                low,high=np.nanquantile(ratios,[.025,.975])
                bootstrap.append(dict(level=level,quantile=q,cohort=cohort,model=model,baseline=base,
                                      mean=average_precision_score(truth,subset[model])
                                      -average_precision_score(truth,subset[base]),lo95=low,hi95=high,
                                      draws=int(np.isfinite(ratios).sum())))
        for capacity in [.05,.10]:
            v=draw @ np.bincount(location,weights=truth)
            bundles={}
            for model in names:
                flag=allocation(subset,subset[model].to_numpy(float),capacity)
                hits=(flag*truth).sum()
                bundles[model]=(flag,hits,draw @ np.bincount(location,weights=flag*truth))
            for model,(flag,hits,sim) in bundles.items():
                common=np.divide(sim-bundles['persistence_d1'][2],v,out=np.full(len(v),np.nan),where=v>0)
                expected.append(dict(level=level,quantile=q,cohort=cohort,model=model,
                                     budget=capacity,events=int(truth.sum()),n=len(truth),flags=flag.sum(),hits=hits,
                                     recall=hits/truth.sum(),precision=hits/flag.sum(),
                                     recall_vs_persistence_lo=np.nanquantile(common,.025),
                                     recall_vs_persistence_hi=np.nanquantile(common,.975)))
                cuts=[]
                h=data[data['quantile'].eq(q)&mask_subset(data,cohort)]
                for year in range(2020,2025):
                    earlier=h[h.custom_year.isin([year-2,year-1])]
                    test=h[h.custom_year.eq(year)]
                    assert earlier.Date.max()<test.Date.min()
                    cutoff=historical_cut(earlier[model],capacity)
                    cuts.append(test[['Date','event']].assign(alert=test[model].gt(cutoff)))
                decisions=pd.concat(cuts,ignore_index=True)
                hits=int((decisions.event & decisions.alert).sum())
                flagged=int(decisions.alert.sum())
                historic.append(dict(level=level,quantile=q,cohort=cohort,model=model,budget=capacity,
                                     n=len(decisions),events=int(decisions.event.sum()),flags=flagged,
                                     hits=hits,actual_fraction=flagged/len(decisions),
                                     recall=hits/decisions.event.sum(),precision=hits/flagged if flagged else np.nan))
    return [pd.DataFrame(x) for x in (summary,bootstrap,expected,historic)]


def main():
    station=inputs()
    region=day_groups(station)
    outputs=[compare(station,'station'),compare(region,'regional')]
    names=['提前日_AP逐年与分过程.csv','提前日_AP日期块区间.csv',
           '提前日_相同筛查量表现.csv','提前日_历史阈值与实际提示.csv']
    for name,parts in zip(names,zip(*outputs)):
        write_csv(pd.concat(parts,ignore_index=True),OUT/name)
    values=pd.concat([s[0] for s in outputs],ignore_index=True)
    print(values[values.period.eq('all')&values['quantile'].eq('P75')].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
