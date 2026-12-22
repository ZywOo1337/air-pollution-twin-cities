"""Test weather associations with actual same-station joint highs and single highs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib

from changsha_paired_rh_solar import block_draws
from fit_changsha_four_context_threshold import KEYS
from model_changsha_pm25_ozone import ROOT, SOURCE, design_matrix, json, load_records, np, pd, write_csv, xgb
from sklearn.metrics import average_precision_score


OUT = ROOT/'outputs/changsha_manuscript_review/joint_outcomes'
YEARS = range(2018, 2025)
QUANTILES = [.75, .90]
GRID = (80, 160, 320)
STRATA = ['Site', 'get_season']
LABELS = ['neither', 'pm_only', 'o3_only', 'joint']


def prepare(data, year, quantile):
    cutoff = pd.Timestamp(year, 3, 1)
    fit = data.Date.lt(cutoff).to_numpy()
    validation = data.custom_year.eq(year).to_numpy()
    truth = data[['CPM','CO3']].to_numpy()
    group = data.loc[fit].groupby(STRATA)
    combined = group[['CPM','CO3']].quantile(quantile).join(group[['VC','Day_RH']].median())
    aligned = combined.reindex(pd.MultiIndex.from_frame(data[STRATA]))
    assert np.isfinite(aligned.to_numpy()).all()
    high = truth >= aligned[['CPM','CO3']].to_numpy()
    outcome = high[:,0].astype(int)+2*high[:,1].astype(int)
    ventilation = (data.VC >= aligned.VC.to_numpy()).to_numpy()
    humidity = (data.Day_RH >= aligned.Day_RH.to_numpy()).to_numpy()
    return fit, validation, outcome, ventilation, humidity


def xgb_matrix(x, y=None):
    return xgb.DMatrix(x, label=y, nthread=2)


def booster(x, y):
    settings = dict(objective='multi:softprob', num_class=4, tree_method='hist',
                    max_depth=3, eta=.055, min_child_weight=20, reg_lambda=8, nthread=2,
                    seed=20261202, max_bin=96)
    assert set(y)==set(range(4))
    return xgb.train(settings, xgb_matrix(x,y), num_boost_round=max(GRID))


def forecasts(data, features, design, year, q):
    fit, valid, y, _, _ = design[(year,q)]
    current = data.loc[valid,KEYS+STRATA[1:]+['custom_year']].copy()
    current['outcome'] = y[valid]
    results = []
    for comparison, fields in features.items():
        score = np.zeros(len(GRID))
        for inner in (year-2,year-1):
            train_in, val_in, truth, _, _ = design[(inner,q)]
            model = booster(fields.loc[train_in], truth[train_in])
            matrix = xgb_matrix(fields.loc[val_in])
            for i, steps in enumerate(GRID):
                probabilities = model.predict(matrix, iteration_range=(0,steps))
                assert np.isfinite(probabilities).all()
                index = np.arange(len(probabilities))
                score[i] -= np.log(np.maximum(1e-8, probabilities[index,truth[val_in]])).mean()
        picked = int(np.argmin(score))
        fit_model = booster(fields.loc[fit], y[fit])
        p = fit_model.predict(xgb_matrix(fields.loc[valid]), iteration_range=(0,GRID[picked]))
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
        results.append(current.assign(model=comparison, quantile=q, rounds=GRID[picked],
                                      **dict(zip(LABELS,p.T))))
    print(f'多类别时间验证 {year} P{round(100*q)} 完成', flush=True)
    return pd.concat(results, ignore_index=True)


def probability_score(group, criterion):
    if criterion=='all':
        return group.joint.to_numpy().astype(float)
    return group.joint.to_numpy(dtype=float)/(group.joint+group.o3_only).to_numpy(dtype=float)


def evaluate_predictions(table):
    values, gains = [], []
    for q, quantile in table.groupby('quantile'):
        for period, frame in [('all',quantile), *[(str(y),g) for y,g in quantile.groupby('custom_year')]]:
            for task, subset in [('all',frame), ('O3_high',frame[frame.outcome.isin([2,3])])]:
                scores = {}
                for model, group in subset.groupby('model'):
                    group = group.reset_index(drop=True)
                    truth = group.outcome.eq(3).to_numpy()
                    p = probability_score(group,task)
                    scores[model] = p
                    values.append(dict(quantile=q,period=period, task=task,model=model,
                                       records=len(group),positive=int(truth.sum()),
                                       positive_dates=group.Date[truth].nunique(), prevalence=truth.mean(),
                                       AP=average_precision_score(truth,p),Brier=np.square(p-truth).mean()))
                if period!='all':
                    continue
                location, draws = block_draws(group)
                all_p = {'full':scores['full'], **scores}
                bootstrap = np.asarray([
                    [average_precision_score(truth,p,sample_weight=w[location]) for p in all_p.values()]
                    for w in draws[::2]
                ])
                base = average_precision_score(truth,all_p['full'])
                for idx,(model,p) in enumerate(all_p.items()):
                    if model=='full':
                        continue
                    contrast = bootstrap[:,0]-bootstrap[:,idx]
                    lo,hi = np.quantile(contrast,[.025,.975])
                    gains.append(dict(quantile=q,task=task, comparator=model,
                                      gain_AP=base-average_precision_score(truth,p),lo95=lo,hi95=hi))
    return pd.DataFrame(values), pd.DataFrame(gains)


def observed(data, design):
    cohorts = []
    for year in YEARS:
        for q in QUANTILES:
            _, mask, outcome, vc, humidity = design[(year,q)]
            cohort = data.loc[mask,KEYS+STRATA[1:]+['custom_year']].copy()
            cohort['outcome'] = outcome[mask]
            cohort['vent_good'] = vc[mask]
            cohort['humid'] = humidity[mask]
            cohort['quantile'] = q
            cohorts.append(cohort)
    records = pd.concat(cohorts, ignore_index=True)
    rows = []
    for q, gp in records.groupby('quantile'):
        for year, window in [('all',gp), *[(str(y),f) for y,f in gp.groupby('custom_year')]]:
            reference = window.groupby(['vent_good','humid'])
            for (vent,humidity), group in reference:
                counts = np.bincount(group.outcome,minlength=4)
                p = counts/len(group)
                o3_high = counts[2]+counts[3]
                pm_rate = p[1]+p[3]
                o3_rate = p[2]+p[3]
                # Expected joint counts under independence within the same site, season and year.
                strata = group.assign(PM=group.outcome.isin([1,3]),O3=group.outcome.isin([2,3]))
                strata = strata.groupby([*STRATA,'custom_year'])[['PM','O3']].agg(['sum','size'])
                expected = np.sum(strata[('PM','sum')]*strata[('O3','sum')]/strata[('PM','size')])
                rows.append(dict(quantile=q,period=year,vent_good=int(vent),humid=int(humidity),
                                 n=len(group),dates=group.Date.nunique(),positive_dates=group.Date[group.outcome.eq(3)].nunique(),
                                 pm_rate=pm_rate,o3_rate=o3_rate,joint_rate=p[3],expected_joint=expected,
                                 joint_if_o3_high=counts[3]/o3_high if o3_high else np.nan,
                                 **dict(zip(LABELS,counts))))
    return records, pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data = load_records(SOURCE)
    # Keep the archival labels and all stations. Treat physically out-of-range humidity as missing in predictors.
    data['VC'] = data.Wind_speed * data.Day_BLH
    x, specs, _ = design_matrix(data)
    selected = x[specs['weather']].copy()
    selected['Day_RH'] = selected.Day_RH.where(selected.Day_RH.between(0,100))
    calendar = [c for c in selected if c.startswith(('site_', 'doy_', 'elapsed_'))]
    covariates={
        'full':selected,
        'no_RH':selected.drop(columns='Day_RH'),
        'no_solar':selected.drop(columns='Day_SSR'),
        'no_RH_solar':selected.drop(columns=['Day_RH','Day_SSR']),
        'calendar_site':selected[calendar],
    }
    all_folds = {(y,q):prepare(data,y,q) for y in range(min(YEARS)-2,max(YEARS)+1) for q in QUANTILES}
    record, descriptive = observed(data,all_folds)
    assert len(record)==2*24974
    write_csv(record,OUT/'同站同日逐条四结果.csv')
    write_csv(descriptive,OUT/'气象情景与实测双高发生率.csv')
    tasks = [(y,q) for y in YEARS for q in QUANTILES]
    with ThreadPoolExecutor(max_workers=3) as pool:
        combined = list(pool.map(lambda item:forecasts(data,covariates,all_folds,*item),tasks))
    predictions = pd.concat(combined,ignore_index=True)
    for _, group in predictions.groupby(['quantile','model']):
        assert len(group)==24974 and not group.duplicated(KEYS).any()
    comparison = predictions[predictions.model.eq('full')][KEYS+['quantile','outcome']]
    pd.testing.assert_frame_equal(
        record[comparison.columns].sort_values(['quantile',*KEYS]).reset_index(drop=True),
        comparison.sort_values(['quantile',*KEYS]).reset_index(drop=True),
    )
    metrics,gains = evaluate_predictions(predictions)
    write_csv(predictions,OUT/'多类别滚动留出预测.csv')
    write_csv(metrics,OUT/'双高滚动验证与气象变量消融.csv')
    write_csv(gains,OUT/'双高AP增量_日期块区间.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        source=SOURCE.name,sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        outer_years=list(YEARS),thresholds=QUANTILES,rows=24974,
        outcome='same station and day; pollutant-specific site-season training quantiles',
        labels=LABELS,predictors={k:m.columns.tolist() for k,m in covariates.items()},
        fit='multiclass XGBoost shared fixed depth, chronological inner multiclass log loss chooses rounds',
        uncertainty='1000 calendar-date-block draws, 14-day blocks, all station-days retained, fixed OOF probabilities',
        design='retrospective contemporary-weather estimates; years previously inspected; P75/P90 statistical highs',
        descriptive_weather_groups='training medians of VC and RH by station and season; no realized pollutants used in the weather groups',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(gains.round(4).to_string(index=False))


if __name__=='__main__':
    main()
