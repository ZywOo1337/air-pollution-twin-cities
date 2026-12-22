"""Compare shared-leaf joint probabilities and marginal products out of time."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

from changsha_joint_outcome_audit import KEYS, STRATA, YEARS
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from model_changsha_pm25_ozone import ROOT, SOURCE, json, np, pd, write_csv
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import average_precision_score
from train_changsha_weather_optimization_v3 import prepare


OUT = ROOT/'outputs/changsha_manuscript_review/joint_optimization/forest'
QUANTILES = [.75,.90]
SETTINGS = [('all_leaf12',12,0,False), ('all_leaf30',30,0,False),
            ('recent3_leaf18',18,3,False), ('season_leaf14',14,0,True)]
TREES = 80
SEED = 20261203


def margins(data, train, q):
    targets = ['CPM','CO3']
    threshold = data.loc[train].groupby(STRATA)[targets].quantile(q)
    values = threshold.reindex(pd.MultiIndex.from_frame(data[STRATA])).to_numpy()
    observed = data[targets].to_numpy(dtype=float)
    return np.log(observed/values), observed>=values


def predict_forest(x_train, x_valid, target, flag, leaf):
    size = np.std(target,axis=0)
    assert np.isfinite(size).all() and (size>0).all()
    estimator = ExtraTreesRegressor(n_estimators=TREES, min_samples_leaf=leaf, max_features=.75,
                                    max_depth=18, n_jobs=1, random_state=SEED)
    estimator.fit(x_train,target/size)
    member = estimator.apply(x_train)
    apply = estimator.apply(x_valid)
    flags = np.column_stack([flag,flag.all(axis=1)]).astype(float)
    prior = flags.mean(axis=0)
    result = np.zeros((len(x_valid),3))
    for i, tree in enumerate(estimator.estimators_):
        nodes = tree.tree_.node_count
        memberships = np.bincount(member[:,i],minlength=nodes)
        lut = np.column_stack([np.bincount(member[:,i],weights=flags[:,j],minlength=nodes)
                               for j in range(3)])
        # Shrink each leaf probability by two observations of the local training prevalence.
        result += (lut[apply[:,i]]+2*prior)/(memberships[apply[:,i],None]+2)
    result /= TREES
    assert ((result>=0)&(result<=1)).all()
    assert (result[:,2] <= result[:,:2].min(axis=1)+1e-12).all()
    return result


def run_candidate(data, design, year, q, setting):
    name, leaf, years, separated = setting
    cutoff = pd.Timestamp(year,3,1)
    train = data.Date.lt(cutoff).to_numpy()
    validation = data.custom_year.eq(year).to_numpy()
    target, flag = margins(data,train,q)
    if years:
        train = train & data.Date.ge(cutoff-pd.DateOffset(years=years)).to_numpy()
    predicted = np.zeros((int(validation.sum()),3))
    for season in (data.get_season.unique() if separated else [None]):
        subset = data.get_season.eq(season).to_numpy() if separated else np.ones(len(data),bool)
        sample, test = train&subset, validation&subset
        predicted[subset[validation]] = predict_forest(design[sample],design[test],target[sample],flag[sample],leaf)
    truth = flag[validation].all(axis=1)
    assert truth.any() and not truth.all()
    return year,q,name,truth,predicted


def compile_predictions(data, tasks):
    collected, choices = [], []
    for q in QUANTILES:
        for year in YEARS:
            val = data.custom_year.eq(year)
            histories = [year-2,year-1]
            performance = []
            for name, *unused in SETTINGS:
                inner = [tasks[previous,q,name] for previous in histories]
                score = np.mean([average_precision_score(y,p[:,2])-y.mean() for y,p in inner])
                performance.append(score)
            chosen = SETTINGS[int(np.argmax(performance))][0]
            for (name,*_), score in zip(SETTINGS,performance):
                choices.append(dict(year=year,quantile=q,candidate=name,mean_inner_AP_gain=score,
                                    selected=int(name==chosen)))
            truth,prediction = tasks[year,q,chosen]
            history_y = np.concatenate([tasks[y,q,chosen][0] for y in histories])
            hist = np.concatenate([tasks[y,q,chosen][1] for y in histories])
            scores = {'forest_joint':prediction[:,2], 'forest_product':prediction[:,0]*prediction[:,1]}
            for name, score in scores.items():
                h = hist[:,2] if name=='forest_joint' else hist[:,0]*hist[:,1]
                # Select an alert cut by F1 using the previous two chronological fold scores.
                order = np.argsort(-h,kind='stable')
                ends = np.r_[np.flatnonzero(np.diff(h[order])),len(order)-1]
                tp = np.cumsum(history_y[order])[ends]
                f1 = 2*tp/(ends+1+history_y.sum())
                threshold = h[order][ends[f1.argmax()]]
                collected.append(data.loc[val,KEYS+['custom_year','get_season']].assign(
                    quantile=q, model=name, candidate=chosen, observed_joint=truth,
                    score=score, decision=score>=threshold, threshold=threshold,
                    p_pm=prediction[:,0],p_o3=prediction[:,1]))
    return pd.concat(collected,ignore_index=True),pd.DataFrame(choices)


def summary(predicted):
    old_path = ROOT/'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv'
    prior = pd.read_csv(old_path,parse_dates=['Date'])
    prior['quantile'] = prior['quantile'].map({'P75':.75,'P90':.9})
    metrics, intervals = [], []
    for q, frame in predicted.groupby('quantile'):
        data = prior[prior['quantile'].eq(q)].reset_index(drop=True)
        data = data.rename(columns={'outer_year':'custom_year'})
        data['old_label'] = data.observed_joint.astype(bool)
        methods = {
            'season_continuous': ('main_season_gate_score','main_season_gate_decision'),
            'old_binary': ('xgb_probability','xgb_decision'),
        }
        for name, part in frame.groupby('model'):
            part = part.reset_index(drop=True)
            pd.testing.assert_frame_equal(data[KEYS],part[KEYS])
            np.testing.assert_array_equal(data.old_label,part.observed_joint)
            data[name] = part.score
            data[name+'_decision'] = part.decision
            methods[name] = (name,name+'_decision')
        for period, group in [('all',data), *[(str(y),g) for y,g in data.groupby('custom_year')]]:
            y = group.old_label.to_numpy()
            for method,(score, bar) in methods.items():
                alert = group[bar].to_numpy(dtype=bool)
                tp = int((alert&y).sum())
                metrics.append(dict(quantile=q,period=period,method=method,n=len(y),positives=int(y.sum()),
                                    AP=average_precision_score(y,group[score]), alerts=int(alert.sum()),
                                    tp=tp, precision=tp/alert.sum() if alert.any() else np.nan,
                                    recall=tp/y.sum(),f1=2*tp/(alert.sum()+y.sum()),
                                    Brier=(np.square(group[score]-y).mean()
                                           if method!='season_continuous' else np.nan)))
        indices, weights = block_draws(data)
        truth = data.old_label.to_numpy()
        bootstrap = {key:np.asarray(resampled_ap(truth,data[col].to_numpy(),(w[indices] for w in weights[::2])))
                     for key,(col,_) in methods.items()}
        for model in ['forest_joint','forest_product']:
            score = data[methods[model][0]]
            for base in ['season_continuous','old_binary','forest_product']:
                if model==base:
                    continue
                delta = bootstrap[model]-bootstrap[base]
                lo,hi = np.nanquantile(delta,[.025,.975])
                intervals.append(dict(quantile=q,method=model,baseline=base,
                                      gain=average_precision_score(truth,score)-
                                      average_precision_score(truth,data[methods[base][0]]),lo95=lo,hi95=hi))
    return pd.DataFrame(metrics),pd.DataFrame(intervals)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data, x, _, _, _ = prepare()
    assert x.shape==(35646,49)
    assert {'CPM','CO3','CCO','CNO2','CSO2'}.isdisjoint(x.columns)
    design = x.to_numpy(dtype=np.float32)
    combinations = [(y,q,setting) for y in range(min(YEARS)-2,max(YEARS)+1)
                    for q in QUANTILES for setting in SETTINGS]
    tasks = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_candidate,data,design,*item) for item in combinations]
        for i,job in enumerate(as_completed(jobs),start=1):
            year,q,name,truth,p = job.result()
            tasks[year,q,name] = (truth,p)
            if i%4==0:
                print(f'分布森林 {i}/{len(jobs)}',flush=True)
    predicted,select = compile_predictions(data,tasks)
    write_csv(predicted,OUT/'概率森林_滚动留出评分.csv')
    write_csv(select,OUT/'概率森林_历史选参.csv')
    metrics, intervals = summary(predicted)
    write_csv(metrics,OUT/'概率森林_同样本性能.csv')
    write_csv(intervals,OUT/'概率森林_AP差的日期块区间.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        source=SOURCE.name,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        candidates=SETTINGS,trees=TREES,seed=SEED,features=list(x),outer_years=list(YEARS),
        time='previous two yearly predictions choose the joint probability model and F1 cut',
        target='both exceed pollutant-specific training site-season quantile on observed station-day',
        forest='multi-output continuous log-ratio regression learns shared weather neighborhoods; joint empirical leaf frequency vs product of ensemble marginals, Laplace-style prior shrinkage',
        metrics='same-key comparisons on previously inspected historical folds; 1000 stratified 14-day date-block paired AP draws',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(metrics[metrics.period=='all'].round(4).to_string(index=False),flush=True)
    print(intervals.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
