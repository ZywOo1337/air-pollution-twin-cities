"""Time-ordered weather-only direct and conditional models for joint tail events."""

from concurrent.futures import ThreadPoolExecutor
import hashlib

from compare_changsha_joint_outcome_routes import resampled_ap
from changsha_paired_rh_solar import block_draws
from model_changsha_pm25_ozone import ROOT, SOURCE, json, np, pd, write_csv, xgb
from sklearn.metrics import average_precision_score, brier_score_loss
from train_changsha_weather_optimization_v3 import KEYS, prepare


OUT = ROOT / 'outputs/changsha_manuscript_review/joint_optimization/hurdle'
ARCHIVE = ROOT / 'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv'
YEARS = range(2018, 2025)
QUANTILES = {'P75':.75, 'P90':.90}
STAGES = ['joint', 'PM', 'O3', 'PM_given_O3', 'O3_given_PM']
ROUNDS = [45, 100, 200]
FAMILIES = [
    ('expanding_shallow',2,20,None), ('expanding_deep',4,16,None),
    ('recent_shallow',2,16,2.0), ('recent_deep',4,12,2.0),
]


def annual_labels(data, year, quantile):
    cutoff = pd.Timestamp(year,3,1)
    train = data.Date.lt(cutoff).to_numpy()
    valid = data.custom_year.eq(year).to_numpy()
    fields = ['Site','get_season']
    reference = data.loc[train].groupby(fields)[['CPM','CO3']].quantile(quantile)
    v = reference.reindex(pd.MultiIndex.from_frame(data[fields])).to_numpy()
    assert np.isfinite(v).all() and data.Date[train].max()<data.Date[valid].min()
    pm, o3 = (data[['CPM','CO3']].to_numpy()>=v).T
    return train,valid,pm,o3,cutoff


def predict_candidates(design, data, x, year, label):
    train, valid, pm, o3, cutoff = design
    val = xgb.DMatrix(x.loc[valid],nthread=2)
    yr = (cutoff-data.Date).dt.days.to_numpy()/365.25
    paired = pm & o3
    designs = [(train,paired),(train,pm),(train,o3),(train & o3,pm),(train & pm,o3)]
    predicts = {}
    for k,(name,depth,child,half_life) in enumerate(FAMILIES):
        for stage,(mask,y) in zip(STAGES,designs):
            assert 0 < y[mask].sum() < mask.sum()
            weight = np.ones(mask.sum()) if half_life is None else np.exp2(-yr[mask]/half_life)
            weight /= weight.mean()
            fit = xgb.DMatrix(x.loc[mask],label=y[mask],weight=weight,nthread=2)
            model = xgb.train(dict(objective='binary:logistic',tree_method='hist',eta=.055,
                                   max_depth=depth,min_child_weight=child,reg_lambda=10,
                                   max_bin=96,nthread=2,seed=20261203),fit,num_boost_round=max(ROUNDS))
            for step in ROUNDS:
                predicts[stage,k,step] = model.predict(val,iteration_range=(0,step)).astype(float)
    print(f'{label} {year} 五个条件和边缘模型完成',flush=True)
    payload = data.loc[valid,[*KEYS,'custom_year','get_season']].copy()
    payload['PM_high'],payload['O3_high'] = pm[valid],o3[valid]
    return payload.reset_index(drop=True),predicts


def select_candidates(cache, label, year):
    prior = [cache[label,y] for y in (year-2,year-1)]
    point,candidates = cache[label,year]
    catalog = []
    chosen = {}
    earlier_scores = []
    marginal_labels = {'joint':('both',None),'PM':('PM_high',None),'O3':('O3_high',None),
                       'PM_given_O3':('PM_high','O3_high'),'O3_given_PM':('O3_high','PM_high')}
    for stage,(target,filter_field) in marginal_labels.items():
        records = []
        for candidate in candidates:
            if candidate[0]!=stage:
                continue
            daily_ap = []
            for frame, predictions in prior:
                keep = frame[filter_field].to_numpy() if filter_field else np.ones(len(frame),bool)
                y = ((frame.PM_high & frame.O3_high) if target=='both' else frame[target]).to_numpy()
                daily_ap.append(average_precision_score(y[keep],predictions[candidate][keep]))
            records.append((np.mean(daily_ap),candidate))
        best_ap, best = max(records,key=lambda r:r[0])
        for score,(_,family,steps) in records:
            catalog.append(dict(quantile=label,year=year,stage=stage,family=FAMILIES[family][0],
                                rounds=steps,AP_inner=score,selected=int((stage,family,steps)==best)))
        chosen[stage] = best
    for frame,predictions in [*prior,(point,candidates)]:
        best = {stage:predictions[key] for stage,key in chosen.items()}
        scores = {'direct':best['joint'],'independence':best['PM']*best['O3'],
                  'o3_then_pm':best['O3']*best['PM_given_O3'],
                  'pm_then_o3':best['PM']*best['O3_given_PM']}
        scores['hurdle_average'] = (scores['o3_then_pm']+scores['pm_then_o3'])/2
        scores['direct_hurdle_average'] = (scores['hurdle_average']+scores['direct'])/2
        earlier_scores.append(frame.assign(**scores))
    out = earlier_scores.pop()
    prior_full = pd.concat(earlier_scores,ignore_index=True)
    out['quantile'] = label
    columns = list(scores)
    thresholds = prior_full[columns].quantile(.95)
    prior_fit = {}
    for col in columns:
        aprs = [average_precision_score(fr.PM_high & fr.O3_high,fr[col]) for fr in earlier_scores]
        prior_fit[col] = float(np.mean(aprs))
        out[f'alert_{col}'] = out[col].ge(thresholds[col])
    selected = max({k:v for k,v in prior_fit.items() if k!='independence'},key=prior_fit.get)
    out['inner_selected'] = out[selected]
    out['alert_inner_selected'] = out[f'alert_{selected}']
    out['route_selected'] = selected
    return out,catalog


def stats(frame, actual, score, alert, label, year, method, iteration=''):
    observed = frame[actual].to_numpy()
    proposed = frame[alert].to_numpy()
    true = (observed & proposed).sum()
    return dict(quantile=label,year=year,model=method,n=len(frame),events=observed.sum(),
                AP=average_precision_score(observed,frame[score]),alerts=proposed.sum(),
                tp=true,recall=true/observed.sum(),precision=true/max(1,proposed.sum()),
                f1=2*true/(observed.sum()+proposed.sum()),iteration=iteration)


def evaluate(predictions):
    ref = pd.read_csv(ARCHIVE,parse_dates=['Date'])
    ref['old_season'] = ref.main_season_gate_score
    ref['alert_old_season'] = ref.main_season_gate_decision
    ref['old_direct'] = ref.xgb_probability
    ref['alert_old_direct'] = ref.xgb_decision
    ref['old_climatology'] = ref.train_rate_probability
    ref['alert_old_climatology'] = ref.train_rate_decision
    references = ['old_season','old_direct','old_climatology']
    fields = [*KEYS,'quantile','observed_joint',*references,*[f'alert_{k}' for k in references]]
    a = predictions.merge(ref[fields],on=[*KEYS,'quantile'],validate='one_to_one')
    a['joint_high'] = a.PM_high & a.O3_high
    np.testing.assert_array_equal(a.joint_high,a.observed_joint)
    assert len(a)==49948
    report, differences = [],[]
    methods = ['direct','independence','o3_then_pm','pm_then_o3','hurdle_average',
               'direct_hurdle_average','inner_selected',*references]
    for q,g in a.groupby('quantile',sort=False):
        g = g.reset_index(drop=True)
        loc, draw = block_draws(g)
        truth = g.joint_high.to_numpy()
        scores = {k:g[k].to_numpy() for k in methods}
        boots = {k:np.asarray(resampled_ap(truth,s,(w[loc] for w in draw[::2]))) for k,s in scores.items()}
        aps = {k:average_precision_score(truth,s) for k,s in scores.items()}
        for k in methods:
            for comparison in ('old_season','old_direct'):
                lo,hi=np.quantile(boots[k]-boots[comparison],[.025,.975])
                differences.append(dict(quantile=q,model=k,comparison=comparison,AP=aps[k],reference_AP=aps[comparison],
                                        gain=aps[k]-aps[comparison],lo95=lo,hi95=hi))
            for yy, sample in [('all',g),*g.groupby('custom_year')]:
                record = stats(sample,'joint_high',k,f'alert_{k}',q,yy,k)
                if k!='old_season':
                    record['Brier']=brier_score_loss(sample.joint_high,sample[k])
                report.append(record)
    difference = pd.DataFrame(differences)
    table = pd.DataFrame(report)
    write_csv(a,OUT/'两阶段模型_时间外分数.csv')
    write_csv(table,OUT/'两阶段模型_逐年与总体指标.csv')
    write_csv(difference,OUT/'两阶段模型_同键AP增量区间.csv')
    print(table[table.year.eq('all')].round(4).to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data, x, _, _, _ = prepare()
    for feature in x.columns:
        assert not any(pollutant in feature.lower() for pollutant in ('cpm','co3','cno2','cco','cso2','state_'))
    assert x.shape==(35646,49)
    years = range(min(YEARS)-2,max(YEARS)+1)
    design={(label,y):annual_labels(data,y,q) for label,q in QUANTILES.items() for y in years}

    def run(task):
        label, year = task
        return task, predict_candidates(design[task],data,x,year,label)

    with ThreadPoolExecutor(max_workers=3) as pool:
        cache=dict(pool.map(run,design))
    tables,catalog=[],[]
    for label in QUANTILES:
        for year in YEARS:
            prediction,history=select_candidates(cache,label,year)
            tables.append(prediction)
            catalog.extend(history)
    write_csv(pd.DataFrame(catalog),OUT/'内层验证_选参明细.csv')
    evaluate(pd.concat(tables,ignore_index=True))
    (OUT/'protocol.json').write_text(json.dumps(dict(
        source=SOURCE.name,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        predictors=list(x.columns),quantiles=QUANTILES,outer_years=list(YEARS),train_policies=FAMILIES,
        conditional_parameters='choose preceding two years mean component AP, conditional stages scored on observed condition in validation only',
        alert='for new model compare scores to prior two forecast years 95th percentile; old scores use archived decision rules',
        paired_interval='1000 paired 14-day date block draws by season and study year',
        score_use='same-day observed weather from all stations; pollution fields only define training response and validate all models',
    ),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
