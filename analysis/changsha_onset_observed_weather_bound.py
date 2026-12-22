"""Evaluate observed-weather feature groups as a retrospective onset benchmark."""
from concurrent.futures import ThreadPoolExecutor,as_completed

from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from evaluate_changsha_day_ahead import allocation
from model_changsha_pm25_ozone import design_matrix,json,np,pd,write_csv
from sklearn.metrics import average_precision_score
from train_changsha_day_ahead_joint import FIELDS,KEYS,OUT,PCT,STRATA,YEARS,fit_family
from train_changsha_day_ahead_joint import inputs as lagged_inputs


DEST=OUT/'weather_information'
THERMO=['Day_T2m','Day_RH','Day_SSR','Day_TCC','Day_TP','Day_SLP']
VENT=['ws10','wd10_sin','wd10_cos','Day_BLH','ws500','wd500_sin','wd500_cos']
MATCH=['Day_T2m','Day_RH','Day_SSR','Day_TP','ws10','wd10_sin','wd10_cos']


def fit_fold(data,calendar,actual,pollution,pointers,year,q):
    boundary=pd.Timestamp(year,3,1)
    early=data.Date.lt(boundary).to_numpy()
    valid=data.custom_year.eq(year).to_numpy()
    threshold=data.loc[early].groupby(STRATA)[FIELDS].quantile(q)
    limits=threshold.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    joint=(data[FIELDS].to_numpy()>=limits).all(axis=1)
    past_known=pointers[1]>=0
    eligible=past_known&~joint[pointers[1]]
    onset=joint&eligible
    d2,d3=(np.log(pollution[d]/limits) for d in (2,3))
    base=np.column_stack([calendar,d2,d3,d2-d3])
    sets={'past_d2':[],'actual_thermo':THERMO,'actual_vent':VENT,
          'actual_gfs_analogue':MATCH,'actual_full':THERMO+VENT}
    train=early&past_known
    values={}
    # Use a consistent all-days target with ongoing events counted as non-onset.
    for tag,group in sets.items():
        design=np.column_stack([base,actual[group].to_numpy()]).astype(np.float32)
        values[tag]=fit_family(design[train],design[valid],onset[train],np.ones(train.sum(),bool))
    return year,q,dict(eligible=eligible[valid],known=past_known[valid],label=onset[valid],p=values)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    data,cal,_,poll,pointers,_,_=lagged_inputs()
    weather=design_matrix(data)[0]
    weather['Day_RH']=weather.Day_RH.where(weather.Day_RH.between(0,100))
    all_folds={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(fit_fold,data,cal,weather,poll,pointers,y,q)
              for y in range(2016,2025) for q in PCT]
        for job in as_completed(jobs):
            year,q,est=job.result()
            all_folds[year,q]=est
            print(f'实况信息对照 {year} P{round(q*100)}',flush=True)
    recorded=[]
    for q in PCT:
        for y in YEARS:
            frame=data.loc[data.custom_year.eq(y),KEYS+['custom_year','get_season']].copy()
            folded=all_folds[y,q]
            frame=frame.assign(quantile=q,eligible=folded['eligible'],known=folded['known'],event=folded['label'])
            inner=[all_folds[prev,q] for prev in (y-2,y-1)]
            for method, fits in folded['p'].items():
                scores={option:np.mean([average_precision_score(f['label'][f['known']],
                                          f['p'][method][option][f['known']]) for f in inner]) for option in fits}
                frame[method]=fits[max(scores,key=scores.get)]
            recorded.append(frame)
    data=pd.concat(recorded,ignore_index=True)
    reference=pd.read_csv(OUT/'提前日_滚动时间外评分.csv',parse_dates=['Date'])
    reference['quantile']=reference['quantile'].map({'P75':.75,'P90':.90})
    aligned=data.merge(reference[[*KEYS,'quantile','event','onset_eligible']],
                       on=[*KEYS,'quantile'],validate='one_to_one',suffixes=('','_ref'))
    assert len(aligned)==len(data)==len(reference)
    np.testing.assert_array_equal(aligned.eligible,aligned.onset_eligible)
    np.testing.assert_array_equal(aligned.event,aligned.event_ref&aligned.onset_eligible)
    write_csv(data,DEST/'实况气象信息_时间外评分.csv')
    comparisons=[]
    for q,frame in data.groupby('quantile'):
        for sample, g in [('all',frame[frame.known]),('eligible',frame[frame.eligible])]:
            g=g.reset_index(drop=True)
            y=g.event.to_numpy()
            loc,draw=block_draws(g)
            scores={}
            for name in ['past_d2','actual_thermo','actual_vent','actual_gfs_analogue','actual_full']:
                score=g[name].to_numpy()
                point=average_precision_score(y,score)
                flags=allocation(g,score,.10)
                hits=np.dot(y,flags)
                sim=np.asarray(resampled_ap(y,score,(w[loc] for w in draw[::2])))
                scores[name]=(point,sim)
                lo,hi=np.quantile(sim-scores['past_d2'][1],[.025,.975])
                comparisons.append(dict(quantile=q,sample=sample,model=name,n=len(y),events=int(y.sum()),
                                        dates=g.Date[y].nunique(),AP=point,AP_gain=point-scores['past_d2'][0],
                                        lo95=lo,hi95=hi,flags=flags.sum(),hits=hits,recall=hits/y.sum()))
    metrics=pd.DataFrame(comparisons)
    write_csv(metrics,DEST/'实况气象信息_变量组消融.csv')
    (DEST/'protocol.json').write_text(json.dumps(dict(
        scope='Retrospective observed-weather benchmark. Observed target-day fields are never assumed available at issuance.',
        outcome='first site-day P75/P90 occurrence following a known non-event by prior calendar date',
        time='strict outer rolling 2018–2024; previous two inner years choose candidates',
        comparison='calendar/site and past (D−2/D−3) pollution common across all model families',
        groups={'thermodynamics':THERMO,'ventilation':VENT,'approximate_gfs_variable_set':MATCH},
        coherence='different exposure group fits may use correlated physical predictors; no causal measures',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(metrics.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
