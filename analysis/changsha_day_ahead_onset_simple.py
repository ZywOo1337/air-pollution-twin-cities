"""Time-forward station onset prediction with transparent pre-day features."""
import hashlib

from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from model_changsha_pm25_ozone import ROOT, SOURCE, json, load_records, np, pd, write_csv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


OUT = ROOT / 'outputs/changsha_manuscript_review/day_ahead/simple'
KEYS = ['source_excel_row', 'Site', 'Date']
STRATA = ['Site', 'get_season']
TARGETS = ['CPM', 'CO3']
WEATHER = ['Day_T2m', 'Day_RH', 'Day_SSR', 'Wind_speed', 'Day_BLH', 'Day_TP', 'Day_SLP', 'Day_TCC']
QUANTILES = [.75, .90]
YEARS = list(range(2018, 2025))
PENALTY = [.025, .16, 1.]
MODELS = ['calendar', 'history_logit', 'past_weather_logit', 'past_weather_spline',
          'd2_weather_logit', 'delayed_weather_proxy']


def source_features(data):
    phase = 2*np.pi*(data.Date.dt.dayofyear-1)/365.25
    phase_frame = pd.DataFrame({f'{kind}{harmonic}': fn(phase*harmonic)
                                for kind, fn in [('sin', np.sin), ('cos', np.cos)]
                                for harmonic in (1, 2)})
    clock = pd.concat([phase_frame, pd.get_dummies(data.Site, dtype=float)], axis=1)
    dated = data.set_index(['Site', 'Date'])
    lag = {}
    for days in (1, 2, 3, 7, 8):
        prior_date = data.Date-pd.Timedelta(days=days)
        index = pd.MultiIndex.from_arrays((data.Site, prior_date), names=['Site', 'Date'])
        assert prior_date.lt(data.Date).all()
        prior = dated[WEATHER+TARGETS+['get_season']].reindex(index).reset_index(drop=True)
        prior['Day_TP'] = np.log1p(prior.Day_TP.clip(lower=0))
        prior['Day_BLH'] = np.log1p(prior.Day_BLH.clip(lower=0))
        prior['Wind_speed'] = np.log1p(prior.Wind_speed.clip(lower=0))
        lag[days] = prior
    return clock, lag


def parent_metrics(y, p):
    if not y.any():
        return np.nan
    return average_precision_score(y, p)


def split_year(data, clock, lag, year, q):
    start = pd.Timestamp(year, 3, 1)
    past = data.Date.lt(start).to_numpy()
    within_year = data.custom_year.eq(year).to_numpy()
    limits = data.loc[past].groupby(STRATA)[TARGETS].quantile(q)
    limit = limits.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    y = (data[TARGETS].to_numpy() >= limit).all(axis=1)
    movements = {}
    for days, prior in lag.items():
        prior_key = pd.MultiIndex.from_arrays((data.Site, prior.get_season), names=STRATA)
        earlier_cut = limits.reindex(prior_key).to_numpy()
        concentration = prior[TARGETS].to_numpy()
        movement = np.log(concentration/earlier_cut)
        add = pd.DataFrame(movement, columns=[f'pm{days}', f'o3_{days}'])
        add[f'min{days}'] = np.minimum(movement[:, 0], movement[:, 1])
        add = pd.concat([add, prior[WEATHER].add_suffix(f'_{days}')], axis=1)
        movements[days] = add
    yesterday = movements[1]['min1'].to_numpy()
    eligible = np.isfinite(yesterday) & (yesterday < 0)
    merge = pd.concat([clock, *movements.values()], axis=1)
    merge['pm_change'] = merge.pm1 - merge.pm2
    merge['o3_change'] = merge.o3_1 - merge.o3_2
    merge['joint_term'] = merge.pm1*merge.o3_1
    training = past & eligible
    validation = within_year & eligible
    history_columns = list(clock.columns)+['pm1','o3_1','pm2','o3_2','pm_change','o3_change','joint_term']
    weather_columns = history_columns+[f'{name}_{lagday}' for lagday in (1,2) for name in WEATHER]
    oldest_columns = (list(clock.columns)+['pm2','o3_2','pm3','o3_3']
                      +[f'{name}_{lagday}' for lagday in (2,3) for name in WEATHER])
    delayed_weather_columns = history_columns+[f'{name}_{lagday}' for lagday in (7,8) for name in WEATHER]
    columns = dict(calendar=list(clock.columns), history_logit=history_columns,
                   past_weather_logit=weather_columns, past_weather_spline=weather_columns,
                   d2_weather_logit=oldest_columns, delayed_weather_proxy=delayed_weather_columns)
    version = data.loc[within_year, KEYS].assign(quantile=q, double_high=y[within_year],
                                                  onset_eligible=eligible[within_year])
    info = data.loc[validation, KEYS+['custom_year', 'get_season']].reset_index(drop=True)
    collection = data.loc[training, STRATA].assign(event=y[training]).groupby(STRATA).event.agg(['sum','count'])
    base_rate = y[training].mean()
    reference = collection.reindex(pd.MultiIndex.from_frame(info[STRATA])).fillna(0)
    # Twenty equivalent records of overall onset prevalence stabilize sparse station/season cells.
    climate = ((reference['sum']+20*base_rate)/(reference['count']+20)).to_numpy()
    return training, validation, y, merge, columns, info, climate, version


def pipeline(method, penalty, frame):
    scale = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
    if method == 'past_weather_spline':
        smooth = ['pm1','o3_1','Day_T2m_1','Day_RH_1','Day_SSR_1',
                  'Wind_speed_1','Day_BLH_1','Day_SLP_1']
        rest = [feature for feature in frame.columns if feature not in smooth]
        smoother = make_pipeline(SimpleImputer(strategy='median'),
                                 SplineTransformer(n_knots=4, degree=2, knots='quantile', include_bias=False),
                                 StandardScaler())
        scale = ColumnTransformer([('smooth', smoother, smooth), ('linear', scale, rest)])
    return make_pipeline(scale, LogisticRegression(C=penalty, solver='lbfgs', max_iter=850))


def historical_threshold(score, target=.05):
    # Midpoint between order statistics keeps the nominal burden when there are no ties.
    order = np.sort(score)
    rank = max(1, int(np.floor(len(order)*target)))
    return (order[-rank-1]+order[-rank])/2


def bootstrap(summary):
    rows = []
    methods = ['history_logit','past_weather_logit','past_weather_spline','d2_weather_logit',
               'delayed_weather_proxy']
    comparisons = [('history_logit','persistence'),('past_weather_logit','persistence'),
                   ('past_weather_spline','persistence'),('past_weather_logit','history_logit'),
                   ('past_weather_spline','history_logit'),('past_weather_spline','past_weather_logit'),
                   ('past_weather_logit','d2_weather_logit'),
                   ('delayed_weather_proxy','history_logit'),('delayed_weather_proxy','persistence')]
    for q, group in summary.groupby('quantile'):
        locations, draws = block_draws(group.reset_index(drop=True))
        target = group.onset.to_numpy(bool)
        scores = {name:group[name].to_numpy() for name in ['persistence',*methods]}
        results = {name:np.asarray(resampled_ap(target, score, (weight[locations] for weight in draws[::2])))
                   for name, score in scores.items()}
        for name, base in comparisons:
            lhs, rhs = scores[name], scores[base]
            delta = results[name]-results[base]
            low, high = np.nanquantile(delta, [.025, .975])
            rows.append(dict(quantile=q, method=name, reference=base, increment_AP=parent_metrics(target,lhs)-
                             parent_metrics(target,rhs),lo95=low,hi95=high))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_records(SOURCE)
    clock, lag = source_features(data)
    archived = pd.read_csv(ROOT/'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv',
                           parse_dates=['Date'])
    archived['quantile'] = archived['quantile'].map({'P75':.75,'P90':.90})
    rows, parameters, scores = [], [], []
    for q in QUANTILES:
        cached = {}
        for year in range(YEARS[0]-2,YEARS[-1]+1):
            train, validation, y, features, groups, ids, climate, check = split_year(data,clock,lag,year,q)
            values = y[validation]
            modelled = dict(persistence=features.loc[validation,'min1'].to_numpy(), climatology=climate)
            assert len(values)==len(ids) and y[train].any()
            for name, cols in groups.items():
                for C in PENALTY:
                    fitted = pipeline(name,C,features[cols]).fit(features.loc[train,cols],y[train])
                    modelled[(name,C)] = fitted.predict_proba(features.loc[validation,cols])[:,1]
            cached[year] = (modelled,values)
            if year not in YEARS:
                continue
            previous = archived.loc[archived.outer_year.eq(year)&archived['quantile'].eq(q), KEYS+['observed_joint']]
            compare = check.merge(previous,on=KEYS,validate='one_to_one')
            assert len(compare)==len(previous)==len(check)
            np.testing.assert_array_equal(compare.double_high,compare.observed_joint)
            result = ids.assign(quantile=q,onset=values)
            for name in ['persistence','climatology',*MODELS]:
                past_years = [year-2,year-1]
                if name in MODELS:
                    penalties = {C:np.mean([log_loss(cached[i][1],cached[i][0][(name,C)],labels=[False,True])
                                           for i in past_years]) for C in PENALTY}
                    best = min(penalties,key=penalties.get)
                    code = (name,best)
                    parameters.append(dict(quantile=q,year=year,method=name,penalty=best,
                                           inner_log_loss=penalties[best]))
                else:
                    code = name
                score = modelled[code]
                past_score = np.concatenate([cached[i][0][code] for i in past_years])
                result[name] = score
                result[name+'_alert'] = score>=historical_threshold(past_score)
            rows.append(result)
            print(f'Onset models complete {year} P{100*q:.0f} with {values.sum()} onsets on {len(values)} station-days',
                  flush=True)
    output = pd.concat(rows,ignore_index=True)
    for q, total in output.groupby('quantile'):
        for scope, part in [('all',total),*((str(year),g) for year,g in total.groupby('custom_year'))]:
            y = part.onset.to_numpy()
            for method in ['persistence','climatology',*MODELS]:
                p = part[method].to_numpy()
                calls = part[method+'_alert'].to_numpy(bool)
                hits = int((calls&y).sum())
                scores.append(dict(quantile=q,scope=scope,method=method,n=len(y),events=int(y.sum()),
                                   event_dates=part.Date[y].nunique(),AP=parent_metrics(y,p),
                                   Brier=np.nan if method=='persistence' else np.square(p-y).mean(),
                                   flags=int(calls.sum()),hits=hits,
                                   recall=hits/y.sum() if y.any() else np.nan,
                                   precision=hits/calls.sum() if calls.any() else np.nan))
    statistic = pd.DataFrame(scores)
    write_csv(output,OUT/'次日新发_逐站点日风险.csv')
    write_csv(pd.DataFrame(parameters),OUT/'次日新发_历史选参.csv')
    write_csv(statistic,OUT/'次日新发_同键指标.csv')
    write_csv(bootstrap(output),OUT/'次日新发_AP配对日期块区间.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), years=YEARS, endpoint='new onset conditional on an observed same-station non-event on the previous exact calendar day',
        labels='station-by-season pollutant cutoffs learned before outer year; previous day classified with its own season and same frozen cutoffs',
        primary='known preceding-day observations, fit calendar date and site plus D-1/D-2 meteorology and pollutants; target-day realized weather and pollutants unavailable',
        delayed='D-2/D-3 weather and pollutants; evaluated in a retrospective subset defined by D-1, not suitable as an operational alert if yesterday is not yet known',
        delayed_weather_proxy='D-7/D-8 archived weather with D-1/D-2 observed pollutants. This proxies the typical ERA5T public release lag but cannot reproduce original ERA5T release vintages.',
        candidates=PENALTY,selection='mean log loss over two preceding rolling cohorts, with their own train-only fits',
        threshold='past two years empirical top five percent, scores fitted forward in time',
        intervals='1000 season-year-stratified 14-day block replicates, all ten sites resampled together',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(statistic[statistic.scope.eq('all')].round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
