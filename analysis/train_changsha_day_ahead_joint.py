"""Rolling Changsha joint-event replay using earlier source-table date labels."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

from changsha_joint_outcome_audit import KEYS,STRATA,YEARS
from model_changsha_pm25_ozone import ROOT,SOURCE,design_matrix,json,load_records,np,pd,write_csv,xgb
from sklearn.metrics import average_precision_score


OUT=ROOT/'outputs/changsha_manuscript_review/day_ahead'
PCT=(.75,.90)
GRID=[(d,r,s) for d in (2,4) for r in (1,3) for s in (100,240)]
FIELDS=['CPM','CO3']
SEED=20261203


def lag_map(data, day):
    source=pd.DatetimeIndex(data.Date-pd.to_timedelta(day,unit='D'))
    key=pd.MultiIndex.from_arrays([data.Site,source])
    pos=pd.MultiIndex.from_frame(data[['Site','Date']]).get_indexer(key)
    match=pos>=0
    np.testing.assert_array_equal(data.Date.iloc[pos[match]].to_numpy(),source[match].to_numpy())
    np.testing.assert_array_equal(data.Site.iloc[pos[match]].to_numpy(),data.Site[match].to_numpy())
    return pos


def align(feature, pointer):
    result=np.full((len(pointer),feature.shape[1]),np.nan,dtype=np.float32)
    present=pointer>=0
    result[present]=feature[pointer[present]]
    return result


def inputs():
    data=load_records(SOURCE)
    ordered, sets, _ =design_matrix(data)
    cal=[c for c in ordered if c.startswith(('site_','doy_','elapsed_'))]
    these=ordered[sets['weather']].drop(columns=cal).copy()
    these['Day_RH']=these.Day_RH.where(these.Day_RH.between(0,100))
    these['VC']=(data.Wind_speed*data.Day_BLH).astype(float)
    calendar=ordered[cal].to_numpy(np.float32)
    calendar=np.column_stack([calendar,2*ordered.doy_cos*ordered.doy_sin,
                              ordered.doy_cos**2-ordered.doy_sin**2]).astype(np.float32)
    pointers={d:lag_map(data,d) for d in (1,2,3)}
    past_w={d:align(these.to_numpy(np.float32),pointer) for d,pointer in pointers.items()}
    past_p={d:align(data[FIELDS].to_numpy(),pointer) for d,pointer in pointers.items()}
    return data,calendar,past_w,past_p,pointers, cal+['doy2_sin','doy2_cos'],list(these)


def feature_sets(calendar,wx,pollution,threshold):
    normalized={n:np.log(p/threshold).astype(np.float32) for n,p in pollution.items()}
    # Exact day lookups. No rolling computation can bridge a missing date.
    weather=np.column_stack([wx[1],wx[1]-wx[2],wx[2]-wx[3]])
    p=np.column_stack([normalized[1],normalized[2],normalized[3],normalized[1]-normalized[2]])
    w2=np.column_stack([wx[2],wx[2]-wx[3]])
    p2=np.column_stack([normalized[2],normalized[3],normalized[2]-normalized[3]])
    return {
        'past_weather': np.column_stack([calendar,weather]),
        'past_pollution': np.column_stack([calendar,p]),
        'past_both': np.column_stack([calendar,weather,p]),
        'past_both_delay': np.column_stack([calendar,w2,p2]),
        'special_onset': np.column_stack([calendar,weather,p]),
    }, normalized


def fit_family(train, test, truth, mask):
    choices={}
    validation=xgb.DMatrix(test,nthread=1)
    assert len(np.unique(truth[mask]))==2
    step=max(item[2] for item in GRID)
    for depth, ratio in sorted(set((d,r) for d,r,_ in GRID)):
        sample=xgb.DMatrix(train[mask],label=truth[mask],
                           weight=np.where(truth[mask],ratio,1),nthread=1)
        model=xgb.train(dict(objective='binary:logistic',tree_method='hist',eta=.052,max_depth=depth,
                             min_child_weight=16,reg_lambda=10,nthread=1,max_bin=88,seed=SEED),
                        sample,num_boost_round=step)
        for _,_,rounds in (g for g in GRID if g[0]==depth and g[1]==ratio):
            value=model.predict(validation,iteration_range=(0,rounds)).astype(float)
            choices[depth,ratio,rounds]=value/(value+ratio*(1-value))
    return choices


def fold(data,calendar,met,poll,pointers,year,q):
    cutoff=pd.Timestamp(year,3,1)
    train=data.Date.lt(cutoff).to_numpy()
    valid=data.custom_year.eq(year).to_numpy()
    limit=data.loc[train].groupby(STRATA)[FIELDS].quantile(q)
    bounds=limit.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    assert np.isfinite(bounds).all()
    truth=(data[FIELDS].to_numpy()>=bounds).all(axis=1)
    pointer=pointers[1]
    known=pointer>=0
    previous_joint=known & truth[pointer]
    eligible=known & ~previous_joint
    model_inputs, normalized=feature_sets(calendar,met,poll,bounds)
    forecasts={}
    for group,design in model_inputs.items():
        available=eligible if group=='special_onset' else np.ones(len(truth),bool)
        forecasts[group]=fit_family(design[train],design[valid],truth[train],available[train])
    scores={}
    for day, f in normalized.items():
        scores[f'persistence_d{day}']=np.nan_to_num(f[valid].min(axis=1),nan=-10)
    return year,q,dict(truth=truth[valid],eligibility=eligible[valid],known=known[valid],
                      scores=scores,forecasts=forecasts,past_source=data.Date.iloc[pointer[valid]].where(
                          known[valid]).to_numpy(),cutoff=cutoff)


def train_selection(outer,inner,model):
    filtered=tuple(f['eligibility'] if model=='special_onset' else np.ones(len(f['truth']),bool) for f in inner)
    chosen={}
    for setup in GRID:
        pairs=[(f['truth'][mask],f['forecasts'][model][setup][mask]) for f,mask in zip(inner,filtered)]
        chosen[setup]=np.mean([average_precision_score(y,p)-y.mean() for y,p in pairs])
    key=max(chosen,key=chosen.get)
    return key, chosen[key], outer['forecasts'][model][key]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,calendar,met,poll,pointers,calendar_fields,weather=inputs()
    old=ROOT/'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv'
    reference=pd.read_csv(old,parse_dates=['Date'])
    records={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(fold,data,calendar,met,poll,pointers,y,q) for y in range(2016,2025) for q in PCT]
        for job in as_completed(jobs):
            year,q,out=job.result()
            records[year,q]=out
            print(f'提前日验证完成 {year} P{round(q*100)}，{len(out["truth"])} 条',flush=True)
    collected,parameters=[],[]
    for q in PCT:
        prefix=f'P{round(q*100)}'
        for year in YEARS:
            current=records[year,q]
            historic=[records[previous,q] for previous in (year-2,year-1)]
            frame=data.loc[data.custom_year.eq(year),KEYS+['custom_year','get_season']].reset_index(drop=True)
            ref=reference[reference['quantile'].eq(prefix)&reference.outer_year.eq(year)].reset_index(drop=True)
            pd.testing.assert_frame_equal(frame[KEYS],ref[KEYS])
            np.testing.assert_array_equal(ref.observed_joint,current['truth'])
            info=dict(quantile=prefix,event=current['truth'],onset_eligible=current['eligibility'],
                      prior_observed=current['known'],prior_source=current['past_source'],
                      **current['scores'])
            for model in current['forecasts']:
                opt,ap,point=train_selection(current,historic,model)
                info[model]=point
                parameters.append(dict(quantile=prefix,year=year,model=model,depth=opt[0],
                                       weight=opt[1],rounds=opt[2],inner_AP_above_prevalence=ap))
            collected.append(frame.assign(**info))
    outcome=pd.concat(collected,ignore_index=True)
    assert not outcome.duplicated(KEYS+['quantile']).any() and len(outcome)==49948
    assert outcome.loc[outcome.prior_observed,'prior_source'].lt(outcome.loc[outcome.prior_observed,'Date']).all()
    write_csv(outcome,OUT/'提前日_滚动时间外评分.csv')
    write_csv(pd.DataFrame(parameters),OUT/'提前日_逐年历史选参.csv')
    (OUT/'提前日_实验协议.json').write_text(json.dumps(dict(
        source=SOURCE.name,sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        models=['past_weather','past_pollution','past_both','past_both_delay','special_onset'],
        calendar=calendar_fields, weather=weather, pollutant=FIELDS,
        only_calendar_from_target_date_row=True,
        weather_clock_audit='Several source-date weather fields include 02:00 and 05:00 Beijing time on the following calendar day.',
        selection='depth, weight and trees picked by preceding two rolling years; maximize mean AP above base prevalence',
        timing='Previous source-date labels with native missing for gaps. Use the local-calendar replay to assess physically nonoverlapping weather days.',
        onset='yesterday observed at same site and non-joint-high by yesterday own season under same fold thresholds',
        semantics='retrospective and assumes daily lagged observations available at issue. Reanalysis publication not guaranteed.',
        years=list(YEARS),seed=SEED,grid=GRID,
    ),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
