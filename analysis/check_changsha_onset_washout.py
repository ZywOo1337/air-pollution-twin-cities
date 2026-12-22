"""Check two-day onset definition and equal alert burden for the simple models."""
from changsha_day_ahead_onset_simple import KEYS, OUT, STRATA, TARGETS, load_records, SOURCE, np, pd, write_csv
from sklearn.metrics import average_precision_score


def preceding_flags(data, samples):
    observations = data.set_index(['Site','Date'])
    flags = pd.Series(index=samples.index,dtype='float64')
    for (year,quantile), frame in samples.groupby(['custom_year','quantile']):
        fit = data.Date.lt(pd.Timestamp(year,3,1))
        strata = data.loc[fit].groupby(STRATA)[TARGETS].quantile(quantile)
        dates = frame.Date-pd.Timedelta(days=2)
        prior = observations.loc[:, TARGETS+['get_season']].reindex(
            pd.MultiIndex.from_arrays([frame.Site,dates],names=['Site','Date']))
        chosen = pd.MultiIndex.from_arrays([frame.Site,prior.get_season],names=STRATA)
        cutoff = strata.reindex(chosen).to_numpy(dtype=float)
        pair = prior[TARGETS].to_numpy(dtype=float)
        flags.loc[frame.index] = np.where(np.isfinite(pair).all(axis=1),(pair>=cutoff).all(axis=1),np.nan)
    return flags


def equal_workload(part, score, y):
    quota = round(.05*len(part))
    threshold = np.partition(score,len(score)-quota)[len(score)-quota]
    above = score>threshold
    tie = score==threshold
    return quota, (above&y).sum()+(quota-above.sum())*(tie&y).sum()/tie.sum()


def main():
    sample = pd.read_csv(OUT/'次日新发_逐站点日风险.csv',parse_dates=['Date'])
    status = preceding_flags(load_records(SOURCE),sample)
    results, year_checks = [], []
    methods = ['persistence','climatology','calendar','history_logit','past_weather_logit',
               'past_weather_spline','d2_weather_logit','delayed_weather_proxy']
    for q, qdata in sample.groupby('quantile'):
        for year in qdata.custom_year.unique():
            validation = qdata[qdata.custom_year.ne(year)]
            early = average_precision_score(validation.onset,validation.persistence)
            for model in ['history_logit','past_weather_logit','delayed_weather_proxy']:
                new = average_precision_score(validation.onset,validation[model])
                year_checks.append(dict(quantile=q,excluded_year=year,model=model,n=len(validation),
                                        events=int(validation.onset.sum()),AP=new,reference_AP=early,
                                        increment_AP=new-early))
        for endpoint, group in [('d1_no_joint',qdata),('d1_and_d2_no_joint',qdata[status.loc[qdata.index].eq(0)])]:
            y = group.onset.to_numpy(bool)
            for method in methods:
                paired = [equal_workload(part,part[method].to_numpy(),part.onset.to_numpy(bool))
                          for _,part in group.groupby('custom_year')]
                burden, hits = np.sum(paired,axis=0)
                results.append(dict(quantile=q,endpoint=endpoint,method=method,n=len(group),
                                    onsets=int(y.sum()),onset_dates=group.Date[y].nunique(),
                                    AP=average_precision_score(y,group[method]),quota=burden,hits=hits,
                                    recall=hits/y.sum(),precision=hits/burden))
    metrics = pd.DataFrame(results)
    write_csv(metrics,OUT/'双日间隔与相同筛查量.csv')
    write_csv(pd.DataFrame(year_checks),OUT/'逐个剔除研究年度_敏感性.csv')
    print(metrics.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
