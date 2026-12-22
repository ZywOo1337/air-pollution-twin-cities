"""Distinguish new onsets from continuing Changsha joint pollution episodes."""
from changsha_joint_episode_review import OLD, KEYS, MIN_STATIONS
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, json, np, pd, write_csv
from optimize_changsha_joint_lag import OUT as LAG_OUT
from sklearn.metrics import average_precision_score


OUT = ROOT/'outputs/changsha_manuscript_review/day_ahead/onset'
YEARS = range(2020,2025)
METHODS = {
    'season_weather':'main_season_gate_score',
    'same_day_weather_lags':'yesterday',
    'history_only':'history_only',
    'persistence':'persistence',
    'same_day_weather_lag2':'weather_lag2',
}
def observed_history(data, actual, count):
    date = data.Date - pd.to_timedelta(count,unit='D')
    prior = actual.reindex(pd.MultiIndex.from_arrays([date,data.Site],names=['Date','Site']))
    values = prior[['CPM','CO3']].to_numpy()
    observed = np.isfinite(values).all(axis=1)
    columns = ['threshold_CPM','threshold_CO3']
    strata = ['quantile','outer_year','Site','get_season']
    reference = data[strata+columns].drop_duplicates().set_index(strata)
    assert reference.index.is_unique
    keyframe = data[strata].assign(get_season=prior.get_season.to_numpy())
    actual_cut = reference.reindex(pd.MultiIndex.from_frame(keyframe)).to_numpy()
    assert np.isfinite(actual_cut[observed]).all()
    current_cut = data[columns].to_numpy()
    return np.where(observed, (values>=actual_cut).all(axis=1), np.nan), np.where(
        observed,(values>=current_cut).all(axis=1),np.nan)


def station_cohort():
    old = pd.read_csv(OLD,parse_dates=['Date'])
    new = pd.read_csv(LAG_OUT/'既往浓度消融_留出预测.csv',parse_dates=['Date'])
    new['quantile'] = new['quantile'].map({.75:'P75',.90:'P90'})
    joined = old.merge(new[[*KEYS,'quantile','truth','yesterday','history_only','persistence','weather_lag2']],
                       on=[*KEYS,'quantile'],validate='one_to_one')
    assert len(old)==len(new)==len(joined)==49948
    np.testing.assert_array_equal(joined.observed_joint,joined.truth)
    np.testing.assert_array_equal(
        joined.observed_joint,(joined.CPM>=joined.threshold_CPM)&(joined.CO3>=joined.threshold_CO3))
    actual = load_records(SOURCE).set_index(['Date','Site'])
    joined['lag1'],joined['lag1_current_threshold'] = observed_history(joined,actual,1)
    joined['lag2'],joined['lag2_current_threshold'] = observed_history(joined,actual,2)
    complete = joined.lag1.notna()
    np.testing.assert_array_equal(
        joined.loc[complete,'lag1_current_threshold'].eq(1),joined.loc[complete,'persistence'].ge(0))
    return joined.rename(columns={'outer_year':'custom_year','truth':'event'})


def regional_cohort(stations):
    """Use historical daily samples to match the existing 2020–2024 coverage threshold."""
    rows = []
    summary = stations.groupby(['quantile','Date','custom_year','get_season'])
    for (q,day,year,season), group in summary:
        if len(group)<MIN_STATIONS:
            continue
        score = {c:np.partition(group[c].to_numpy(),len(group)-3)[-3] for c in METHODS.values()}
        rows.append(dict(quantile=q,Date=day,custom_year=year,get_season=season,
                         event=group.event.sum()>=3,observed_station_days=len(group),**score))
    data = pd.DataFrame(rows)
    lookup = data.set_index(['quantile','Date']).event
    for t in (1,2):
        days = data.Date-pd.to_timedelta(t,unit='D')
        idx = pd.MultiIndex.from_arrays([data['quantile'], days],names=['quantile','Date'])
        data[f'lag{t}'] = lookup.reindex(idx).to_numpy(dtype=float)
    return data


def quota(x, quota):
    """Expected alert assignment with a fixed workload, treating boundary score ties equally."""
    if not quota:
        return np.zeros(len(x))
    cut = np.partition(x,len(x)-quota)[len(x)-quota]
    above = x > cut
    at = x == cut
    return above + at*(quota-above.sum())/at.sum()


def flags_evaluation(assessment, fit, fraction, score):
    # For exact burden, ranks are within each target research year and ignore labels.
    fixed = np.zeros(len(assessment))
    historical = np.zeros(len(assessment))
    for year, indices in assessment.groupby('custom_year').indices.items():
        earlier = fit[fit.custom_year.isin([year-2,year-1])]
        current = assessment.iloc[indices]
        assert len(earlier)>0 and earlier.Date.max()<current.Date.min()
        cut = np.quantile(earlier[score],1-fraction,method='higher')
        values = current[score].to_numpy()
        historical[indices] = values>cut
        fixed[indices] = quota(values,round(fraction*len(current)))
    return fixed,historical


def interval(samples):
    clean = samples[np.isfinite(samples)]
    return np.quantile(clean,[.025,.975]) if len(clean)>=950 else [np.nan,np.nan]


def event_defs(data):
    prior = data.lag1.to_numpy()
    before = data.lag2.to_numpy()
    return {
        'all':np.ones(len(data),dtype=bool),
        'onset':prior==0,
        'continuation':prior==1,
        'onset_after_two_clear':(prior==0)&(before==0),
    }


def paired_ap(data, scores, prior, target, loc, weights):
    if len(np.unique(loc[target]))<8 or data.Date[target].nunique()<12:
        return np.nan,np.nan
    draws = []
    for names in (scores,prior):
        draws.append(np.asarray(resampled_ap(
            target, names, (w[loc] for w in weights))))
    return interval(draws[0]-draws[1])


def diagnose(cohort, name, proportion, rule):
    metrics,alert_metrics,annual,excluded = [],[],[],[]
    for q, base in cohort.groupby('quantile'):
        row_keys = dict(scale=name,quantile=q,threshold_rule=rule)
        recent = base[base.custom_year.isin(YEARS)].reset_index(drop=True)
        unknown = recent.lag1.isna()
        excluded.append(dict(**row_keys,records=len(recent),all_events=int(recent.event.sum()),
                             missing_prior=int(unknown.sum()),events_missing_prior=int((unknown&recent.event).sum())))
        # Require a verifiable prior day throughout the main comparison including the global workload.
        current = recent[~unknown].reset_index(drop=True)
        past = base[base.lag1.notna()]
        outcome = current.event.to_numpy(bool)
        status = event_defs(current)
        scores = {method:current[col].to_numpy() for method,col in METHODS.items()}
        baseline = scores['season_weather']
        alerts = {method:flags_evaluation(current,past,proportion,col) for method,col in METHODS.items()}
        for population, eligible in status.items():
            label = outcome[eligible]
            group = current[eligible].reset_index(drop=True)
            assert label.sum()>=1
            location,draw = block_draws(group)
            n_pos = int(label.sum())
            days = group.Date[label].nunique()
            for method, values in scores.items():
                score = values[eligible]
                ap = average_precision_score(label,score)
                base_ap = average_precision_score(label,baseline[eligible])
                lo,hi = paired_ap(group,score,baseline[eligible],label,location,draw[::2])
                metrics.append(dict(**row_keys,population=population,method=method,rows=len(group),
                                    positive=n_pos,positive_dates=days,prevalence=label.mean(),
                                    AP=ap,delta_AP=ap-base_ap,delta_AP_lo95=lo,delta_AP_hi95=hi))
                for y, part in group.groupby('custom_year').indices.items():
                    events = int(label[part].sum())
                    annual.append(dict(**row_keys,population=population,method=method,year=y,
                                       rows=len(part),events=events,
                                       event_dates=group.iloc[part].Date[label[part]].nunique(),
                                       AP=average_precision_score(label[part],score[part]) if events else np.nan))
                for protocol, j in [('matched_burden',0),('historical_cut',1)]:
                    predicted = alerts[method][j][eligible]
                    reference = alerts['season_weather'][j][eligible]
                    hits = np.dot(label,predicted)
                    events = draw @ np.bincount(location,weights=label)
                    positive_diff = draw @ np.bincount(location,weights=label*(predicted-reference))
                    recall_diff = np.divide(positive_diff,events,out=np.full(len(events),np.nan),where=events>0)
                    rlo,rhi = interval(recall_diff) if days>=12 and len(np.unique(location[label]))>=8 else [np.nan,np.nan]
                    alert_metrics.append(dict(**row_keys,population=population,method=method,
                                              protocol=protocol,population_positive=n_pos,positive_dates=days,
                                              all_alerts=alerts[method][j].sum(),alerts_in_population=predicted.sum(),
                                              hits=hits,gain_hits=np.dot(label,predicted-reference),
                                              recall=hits/n_pos,precision=hits/predicted.sum() if predicted.sum() else np.nan,
                                              delta_recall_lo95=rlo,delta_recall_hi95=rhi))
    return metrics,alert_metrics,annual,excluded


def specialize(cohort, name, fraction):
    """Reallocate review only to days with an observed clear prior day."""
    rows = []
    for q, block in cohort.groupby('quantile'):
        for target in ['onset','onset_after_two_clear']:
            candidates = block[event_defs(block)[target]]
            sample = candidates[candidates.custom_year.isin(YEARS)].reset_index(drop=True)
            y = sample.event.to_numpy(bool)
            loc,weights = block_draws(sample)
            samples = weights @ np.bincount(loc,weights=y)
            reference = flags_evaluation(sample,candidates,fraction,METHODS['season_weather'])
            for model, field in METHODS.items():
                for i,pred in enumerate(flags_evaluation(sample,candidates,fraction,field)):
                    diff = weights @ np.bincount(loc,weights=y*(pred-reference[i]))
                    ratio = np.divide(diff,samples,out=np.full(len(samples),np.nan),where=samples>0)
                    l,h = interval(ratio)
                    hits = np.dot(pred,y)
                    rows.append(dict(scale=name,quantile=q,population=target,method=model,
                                     protocol=['matched_burden','historical_cut'][i],n_at_risk=len(y),
                                     events=int(y.sum()),event_dates=sample.Date[y].nunique(),
                                     alerts=pred.sum(),hits=hits,recall=hits/y.sum(),
                                     precision=hits/pred.sum() if pred.sum() else np.nan,
                                     delta_recall_lo95=l,delta_recall_hi95=h))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    stations = station_cohort()
    regional = regional_cohort(stations)
    station_alt = stations.assign(lag1=stations.lag1_current_threshold,lag2=stations.lag2_current_threshold)
    audits = [diagnose(stations,'station',.05,'past_day_season'),
              diagnose(station_alt,'station',.05,'current_day_season'),
              diagnose(regional,'regional_3_of_at_least_7',.10,'prior_date_archived')]
    ap,alerts,annual,excluded = (pd.DataFrame([row for part in group for row in part]) for group in zip(*audits))
    write_csv(ap,OUT/'双高首日及延续_条件AP.csv')
    write_csv(alerts,OUT/'双高首日及延续_等负担与历史阈值.csv')
    write_csv(annual,OUT/'双高首日及延续_逐年核验.csv')
    write_csv(excluded,OUT/'双高首日及延续_前日缺测记录.csv')
    specific = specialize(stations,'station',.05)+specialize(regional,'regional_3_of_at_least_7',.10)
    write_csv(pd.DataFrame(specific),OUT/'双高首日_候选日专门筛查.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        assessment_years=list(YEARS),
        station='current fold training-only site-season thresholds; exact previous calendar dates use their own seasonal thresholds; sensitivity fixes the current seasonal threshold for the past days',
        regional='at least 3 jointly elevated within at least 7 observed stations; comparison uses third-highest station score; prior label is prior independently assessed calendar day',
        definitions='onset: previous day not joint; continuation: previous day joint; after_two_clear: previous two days observed and not joint; day gaps not imputed',
        models=METHODS, screening='5% station-day, 10% region-day; evaluated on exact matched counts per assessment year versus strictly previous two annual score windows',
        dedicated_screening='same workload rules re-estimated restricted to eligible onset or two-clear-day risk sets',
        uncertainty='paired 14-day blocks by season and study year, at least 12 positive dates and 8 positive blocks for intervals',
        purpose='audit archived same-day weather recognition, with pollutant observations from t-1 and t-2; not a day-ahead model'
    ),indent=2,ensure_ascii=False),encoding='utf-8')
    report=ap[ap.method.isin(['season_weather','same_day_weather_lags','history_only','persistence'])
              & ap.threshold_rule.ne('current_day_season')]
    print(report.round(4).to_string(index=False),flush=True)
    report=alerts[alerts.method.isin(['season_weather','same_day_weather_lags','history_only'])
                  & alerts.threshold_rule.ne('current_day_season')
                  & (alerts.protocol=='matched_burden')]
    print(report.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
