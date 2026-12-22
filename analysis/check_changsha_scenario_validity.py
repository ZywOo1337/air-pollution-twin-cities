"""Audit time robustness and outcome-independent ventilation comparisons in Changsha."""
import hashlib

from audit_changsha_four_regimes_20261130 import DEST, GROUPS, KEYS, label, reference_cuts
from model_changsha_pm25_ozone import ROOT, SOURCE, TEST_START, json, load_records, np, pd, write_csv
from scipy.stats import t
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


OUT = ROOT/'outputs/changsha_manuscript_review/grouping'
YEARS = range(2019, 2025)
BLOCK_SIZES = (7, 14, 28)


def dispersion_labels(data, train):
    """Fit both dispersion labels using only information preceding a fold."""
    weather = pd.DataFrame(dict(ws=np.log1p(data.Wind_speed), blh=np.log1p(data.Day_BLH)))
    cut = weather.loc[train].groupby([data.Site, data.get_season]).median()
    centered = weather-cut.reindex(pd.MultiIndex.from_frame(data[GROUPS])).set_axis(weather.index)
    with threadpool_limits(limits=2):
        scale = StandardScaler().fit(centered.loc[train])
        transformed = scale.transform(centered)
        fit = KMeans(n_clusters=2, n_init=30, random_state=20261130).fit(transformed[train])
    clusters = fit.predict(transformed)
    ranked = data.loc[train,'VC10'].groupby(clusters[train]).median()
    return clusters == ranked.idxmax()


def interval(y, predictors, controls, dates, n_strata):
    outcome = np.column_stack([predictors,y])
    nuisance, _, rank, _ = np.linalg.lstsq(controls, outcome, rcond=None)
    residualized = outcome-controls@nuisance
    x, y = residualized[:,0], residualized[:,1]
    info = x@x
    assert info > 0
    point = x@y/info
    score = x*(y-point*x)
    for width in BLOCK_SIZES:
        _, ids = np.unique((dates-pd.Timestamp('2019-03-01')).dt.days.to_numpy()//width,
                           return_inverse=True)
        totals = np.bincount(ids,weights=score)
        size = len(totals)
        df = len(x)-n_strata-rank-1
        margin = t.ppf(.975,size-1)*np.sqrt(size/(size-1)*(len(x)-1)/df*(totals@totals))/info
        yield width, size, point, point-margin, point+margin


def association(frame, target, keep, label_mode, model_mode, phase):
    data = frame.loc[keep].copy()
    strata = [data.Site,data.get_season,data.custom_year]
    d = data.assign(y=data[target],x=data[label_mode])
    fields = ['y','x']
    if model_mode in ('weather','weather_prior','weather_prior_and_next_vent'):
        d['time_days'] = (data.Date-pd.Timestamp('2019-03-01')).dt.days
        d['log_precip'] = np.log1p(np.maximum(0,data.Day_TP))
        fields += ['Day_T2m','Day_RH','Day_SSR','CO3','log_precip','time_days']
    if model_mode in ('weather_prior','weather_prior_and_next_vent'):
        fields.append('CPM')
    if model_mode=='weather_prior_and_next_vent':
        fields.append('tomorrow_log_vc')
    centered = d[fields]-d[fields].groupby(strata).transform('mean')
    n_strata = d.groupby(['Site','get_season','custom_year']).ngroups
    support = data['Date'].nunique()
    rows = []
    for width,nblock,estimate,low,high in interval(
            centered.y.to_numpy(),centered.x.to_numpy(),
            centered[fields[2:]].to_numpy(),data.Date,n_strata):
        rows.append(dict(phase=phase,target=target,scope=label_mode,adjustment=model_mode,
                         n=len(data),dates=support,station_season_years=n_strata,block_days=width,
                         n_blocks=nblock,estimate=estimate,lo95=low,hi95=high))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data = load_records(SOURCE)
    data['VC10'] = data.Wind_speed*data.Day_BLH
    assert np.all(data.VC10.gt(0))
    linked = data[KEYS+['CPM','VC10']].copy()
    linked['Date'] -= pd.Timedelta(days=1)
    linked = linked.drop(columns='source_excel_row').rename(columns={'CPM':'tomorrow_PM','VC10':'tomorrow_vc'})
    data = data.merge(linked,on=['Site','Date'],how='left',validate='one_to_one')
    data['tomorrow_log_vc'] = np.log(data.tomorrow_vc)
    data['log_vc'] = np.log(data.VC10)
    original = pd.read_csv(DEST/'四情景_逐站点日分组.csv',parse_dates=['Date'])
    pd.testing.assert_frame_equal(data[KEYS],original[KEYS])
    summaries, folds = [], []
    for year in YEARS:
        # 2023 and 2024 both use the earlier frozen train set.
        train_cut = min(pd.Timestamp(year,3,1),TEST_START)
        train = data.Date.lt(train_cut)
        cuts = reference_cuts(data,train)
        full = data.join(cuts.set_index(GROUPS),on=GROUPS,validate='m:1')
        full['good_vent'] = full.VC10.ge(full.vc50)
        full['high_PM'] = full.CPM.gt(full.pm50)
        full['alternate_good_vent'] = dispersion_labels(data,train)
        full['state'] = label(full.good_vent,full.high_PM)
        if year==2023:
            np.testing.assert_array_equal(full.state,original.state)
            np.testing.assert_array_equal(full.alternate_good_vent,original.state_kmeans.le(2))
        good_share = full.groupby('Date').good_vent.transform('mean')
        full['city_weather_agreement'] = np.maximum(good_share,1-good_share)
        chosen = full.loc[full.custom_year.eq(year)].copy()
        folds.append(chosen)
        subsets = [('全部',chosen),*chosen.groupby('get_season')]
        for season, frame in subsets:
            both = frame.good_vent.eq(frame.alternate_good_vent)
            weather_day = frame[['Date','city_weather_agreement']].drop_duplicates('Date')
            summaries.append(dict(study_year=year,season=season,training_first=str(full.Date.min().date()),
                                  training_last=str(full.Date[train].max().date()),rows=len(frame),
                                  dates=frame.Date.nunique(),VC_good_fraction=frame.good_vent.mean(),
                                  PM_high_fraction=frame.high_PM.mean(),agree_kmeans=both.mean(),
                                  kappa_vent=cohen_kappa_score(frame.good_vent,frame.alternate_good_vent),
                                  days_vent_unanimous=int(weather_day.city_weather_agreement.eq(1).sum()),
                                  days_vent_majority_cohesion=weather_day.city_weather_agreement.mean(),
                                  **{f'state_{s}_n':int(frame.state.eq(s).sum()) for s in range(1,5)}))
    detail = pd.concat(folds,ignore_index=True)
    detail['log_relative_vent'] = np.log2(detail.VC10/detail.vc50)
    results = []
    for phase, selector in [('早期滚动验证2019–2022',detail.custom_year.lt(2023)),
                             ('留出期2023–2024',detail.custom_year.ge(2023)),
                             ('留出期2023',detail.custom_year.eq(2023)),
                             ('留出期2024',detail.custom_year.eq(2024))]:
        for label_mode in ('good_vent','alternate_good_vent','log_relative_vent'):
            for model_mode in ('site_season_year','weather'):
                results.extend(association(detail,'CPM',selector,label_mode,model_mode,phase))
            pairs = selector & detail.tomorrow_PM.notna()
            for model_mode in ('weather_prior','weather_prior_and_next_vent'):
                results.extend(association(detail,'tomorrow_PM',pairs,label_mode,model_mode,phase))
    write_csv(pd.DataFrame(summaries),OUT/'通风划分_逐研究年度与季节一致性.csv')
    result = pd.DataFrame(results)
    write_csv(result,OUT/'通风条件_实测PM当日及次日关联.csv')
    write_csv(detail[[*KEYS,'custom_year','get_season','VC10','vc50','pm50','good_vent',
                      'alternate_good_vent','state','CPM','tomorrow_PM']],OUT/'滚动参照逐站点日核验.csv')
    info = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), years=list(YEARS),
        test_start=str(TEST_START.date()), exact_frozen_labels_replayed=True, stations=data.Site.nunique(),
        exposure='VC10=10m vector wind speed × BLH, a proxy. Binary thresholds fixed by station/season on past years.',
        alternate='2-cluster weather-only K-means with archived scaling and centers ranked by past VC.',
        outcome_selection='none in association: include all observed PM values; same-station next day requires a consecutive observed date',
        controls='within station × season × study year, linear time, temperature, humidity, solar, ozone and log precipitation. Tomorrow models use current PM and sensitivity next-day ventilation.',
        uncertainty='date cluster based on shared nonoverlapping 7-, 14- and 28-day date blocks',
        note='Same-day and lagged associations are conditional descriptions. Meteorology on the next day is not available in a day-ahead real-time task.',
    )
    (OUT/'protocol.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summaries).query("season=='全部'").to_string(index=False))
    print(result.loc[result.block_days.eq(14)&result.scope.eq('good_vent')].round(3).to_string(index=False))


if __name__=='__main__':
    main()
