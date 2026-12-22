"""Compare past-only stacking rules for same-station simultaneous high concentrations."""
from hashlib import sha256
from math import ceil

from model_changsha_pm25_ozone import ROOT, json, np, pd, write_csv
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

from changsha_joint_outcome_audit import KEYS
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap


BASE = ROOT/'outputs/changsha_optimization_20261112'
NEW = ROOT/'outputs/changsha_manuscript_review/joint_outcomes'
OUT = ROOT/'outputs/changsha_manuscript_review/joint_optimization/stack'
YEARS = (2021, 2022, 2023, 2024)
CONCENTRATIONS = ['CPM_main_season_gate', 'CO3_main_season_gate',
                  'CPM_main_global', 'CO3_main_global']
GUARDS = ('target', *KEYS)
LOW = 1e-5


def read_sources():
    direct = BASE/'同站双高直接分类_v3/直接分类同键逐站日预测.csv'
    cont = BASE/'同站同日双高评价_v3/全部同键双高判定.csv'
    multi = NEW/'多类别滚动留出预测.csv'
    original = pd.read_csv(direct, parse_dates=['Date']).rename(columns={'quantile':'target'})
    concentration = pd.read_csv(cont, usecols=[*KEYS, *CONCENTRATIONS], parse_dates=['Date'])
    four = pd.read_csv(multi, usecols=[*KEYS,'model','quantile','custom_year','outcome','joint','pm_only','o3_only'],
                       parse_dates=['Date'])
    four = four[four.model.eq('full')].copy()
    four['target'] = four['quantile'].map({.75:'P75',.9:'P90'})
    data = original.merge(concentration,on=KEYS,validate='many_to_one').merge(
        four.drop(columns=['model','quantile']),on=[*KEYS,'target'],validate='one_to_one')
    compare = ['observed_joint','outcome','CPM','CO3']
    assert len(data)==len(original)==len(four)==49948
    assert not data[list(GUARDS)].duplicated().any()
    np.testing.assert_array_equal(data.outer_year,data.custom_year)
    np.testing.assert_array_equal(data.observed_joint,data.outcome.eq(3))
    pm = data.CPM.ge(data.threshold_CPM).to_numpy().astype(int)
    ozone = data.CO3.ge(data.threshold_CO3).to_numpy().astype(int)
    np.testing.assert_array_equal(data.outcome,pm+2*ozone)
    data = data.drop(columns=compare[1:])
    for model in ['season_gate','global']:
        data[f'pm_{model}'] = data[f'CPM_main_{model}']/data.threshold_CPM
        data[f'o3_{model}'] = data[f'CO3_main_{model}']/data.threshold_CO3
        actual = np.minimum(data[f'pm_{model}'],data[f'o3_{model}'])
        np.testing.assert_allclose(actual,data[f'main_{model}_score'],atol=1e-10,rtol=1e-9)
    data['marginal_pm'] = data.joint+data.pm_only
    data['marginal_o3'] = data.joint+data.o3_only
    p75 = data[data.target.eq('P75')][KEYS+['xgb_probability','joint']].rename(
        columns={'xgb_probability':'p75_xgb','joint':'p75_multi'})
    data = data.merge(p75,on=KEYS,validate='many_to_one').sort_values(
        ['target','Date','Site'],kind='stable').reset_index(drop=True)
    return data, {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (direct,cont,multi)}


def as_logit(value):
    return logit(np.asarray(value).clip(LOW,1-LOW))


def empirical_cdf(fit, x):
    ordered = np.sort(fit)
    return (np.searchsorted(ordered,x,'left')+np.searchsorted(ordered,x,'right')+1)/(2*(len(ordered)+1))


def feature_arrays(train,test):
    all_part = pd.concat([train,test],ignore_index=True)
    counts = len(train)
    minscore = all_part.main_season_gate_score.to_numpy()
    p = all_part.pm_season_gate.to_numpy()
    o3 = all_part.o3_season_gate.to_numpy()
    direct = as_logit(all_part.xgb_probability)
    multi = as_logit(all_part.joint)
    signals = np.column_stack([minscore,all_part.main_global_score,direct,multi])
    ranks = np.column_stack([empirical_cdf(col[:counts],col) for col in signals.T])
    averaged = ranks @ np.array([.65,.15,.10,.10])
    phase = (all_part.Date.dt.dayofyear.to_numpy()-1)*2*np.pi/365.25
    season = np.column_stack([np.sin(phase),np.cos(phase)])
    pm_hinge = np.maximum(0,p-1)
    o3_hinge = np.maximum(0,o3-1)
    thresholds = np.vstack([all_part.threshold_CPM,all_part.threshold_CO3]).T
    ratio_X = np.column_stack([minscore,p,o3,pm_hinge,o3_hinge,p*o3])
    stack_X = np.column_stack([ratio_X,all_part.main_global_score,direct,multi,
                               as_logit(all_part.marginal_pm),as_logit(all_part.marginal_o3)])
    risk_X = np.column_stack([stack_X,season,minscore[:,None]*season, np.log(thresholds)])
    borrowed = all_part.target.iat[0]=='P90'
    if borrowed:
        risk_X = np.column_stack([risk_X, as_logit(all_part.p75_xgb),as_logit(all_part.p75_multi)])
    return {'season_calibration':minscore[:,None], 'rank_fusion':as_logit(averaged)[:,None],
            'pollutant_ratios':ratio_X,'score_stack':stack_X,'seasonal_stack':risk_X}


def probability_fit(matrix,y):
    # A fixed ridge penalty guards against correlated scores and sparse P90 events.
    scale = StandardScaler().fit(matrix)
    model = LogisticRegression(C=.15,max_iter=2000,random_state=20261203)
    model.fit(scale.transform(matrix),y)
    return scale,model


def f_threshold(y,score):
    precision,recall,threshold = precision_recall_curve(y,score)
    f = np.divide(2*precision*recall,precision+recall,
                  out=np.zeros_like(precision),where=(precision+recall)>0)[:-1]
    # Prefer fewer alerts when multiple thresholds have the same F1.
    return threshold[np.flatnonzero(np.isclose(f, f.max(),rtol=1e-10,atol=1e-10))[-1]]


def outer_predict(data):
    tables, audit = [], []
    for target,group in data.groupby('target',sort=True):
        for year in YEARS:
            train = group[group.outer_year.lt(year)].reset_index(drop=True)
            test = group[group.outer_year.eq(year)].reset_index(drop=True)
            assert train.Date.max()<test.Date.min()
            arrays = feature_arrays(train,test)
            m = len(train)
            past = train.outcome_label.to_numpy()
            output = test[[*GUARDS,'custom_year','get_season','outcome_label']].copy()
            predictions = {}
            old_names = {'season_ratio':'main_season_gate_score','direct_xgb':'xgb_probability',
                         'multiclass':'joint','station_season_rate':'train_rate_probability'}
            for name,field in old_names.items():
                current = test[field].to_numpy()
                base = train[field].to_numpy()
                prob = np.full(len(test),np.nan) if name=='season_ratio' else current
                predictions[name] = (current,prob,base)
            for name,x in arrays.items():
                scale,model = probability_fit(x[:m],past)
                calibrated = model.predict_proba(scale.transform(x))[:,1]
                ordering_score = x[:,0] if name=='rank_fusion' else calibrated
                predictions[name] = (ordering_score[m:],calibrated[m:],ordering_score[:m])
                audit.append(dict(target=target,year=year,model=name,training_n=m,
                                  training_positive=int(past.sum()),train_last=train.Date.max(),
                                  test_first=test.Date.min(),coefficients=json.dumps(model.coef_.ravel().tolist())))
            for method,(score,prob,previous_score) in predictions.items():
                threshold = f_threshold(past,previous_score)
                tables.append(output.assign(method=method,score=score,prob=prob,threshold=threshold,
                                            f1_decision=(score>=threshold).astype(int)))
    return pd.concat(tables,ignore_index=True),pd.DataFrame(audit)


def fixed_quota(in_frame, fraction):
    ids = in_frame.sort_values(['score','Date','Site'],ascending=[False,True,True],kind='stable').index
    selected = np.zeros(len(in_frame),bool)
    selected[ids[:ceil(fraction*len(ids))]] = True
    return selected


def annual_quota(frame,fraction):
    selected = np.zeros(len(frame),bool)
    for positions in frame.groupby('custom_year',sort=False).indices.values():
        within = fixed_quota(frame.iloc[positions].reset_index(drop=True),fraction)
        selected[positions[within]] = True
    return selected


def summarize_scores(frame, decisions):
    y = frame.outcome_label.to_numpy().astype(bool)
    positive = int(y.sum())
    unique = frame.Date[y].nunique()
    ap = average_precision_score(y,frame.score)
    brier = np.square(frame.prob-y).mean() if frame.prob.notna().all() else np.nan
    summary = []
    for policy,decision in decisions.items():
        hits = int((decision&y).sum())
        alerts = int(decision.sum())
        summary.append(dict(policy=policy,n=len(frame),events=positive,dates=unique,
                            AP=ap,Brier=brier,alerts=alerts,hits=hits,
                            precision=hits/alerts if alerts else np.nan,recall=hits/positive,
                            detected_dates=frame.Date[decision&y].nunique(),
                            F1=2*hits/(positive+alerts)))
    return summary


def metric_tables(oof):
    results, intervals = [], []
    for target,sets in oof.groupby('target'):
        contexts = [('2021–2024',sets), *[(str(k),v) for k,v in sets.groupby('custom_year')]]
        for period,frame in contexts:
            scores = {}
            for method,data in frame.groupby('method'):
                group = data.reset_index(drop=True)
                decisions = {'past_F1':group.f1_decision.to_numpy().astype(bool),
                             'top05':fixed_quota(group,.05),'top10':fixed_quota(group,.10),
                             'annual_top05':annual_quota(group,.05)}
                results.extend(dict(target=target,period=period,method=method,**row)
                               for row in summarize_scores(group,decisions))
                scores[method] = (group,decisions)
            if period!='2021–2024':
                continue
            base, base_choice = scores['season_ratio']
            y = base.outcome_label.to_numpy().astype(bool)
            location,draws = block_draws(base)
            weights = draws[::2]
            normalizer = weights @ np.bincount(location,weights=y,minlength=weights.shape[1])
            base_ap = np.asarray(resampled_ap(y,base.score.to_numpy(),(d[location] for d in weights)))
            day_counts = pd.DataFrame({'day':base.Date,'block':location,'positive':y}).groupby(
                'day',as_index=False).agg({'block':'first','positive':'max'})
            positive_date_weights = weights @ np.bincount(day_counts.block,weights=day_counts.positive,
                                                           minlength=weights.shape[1])
            row_count = weights @ np.bincount(location,minlength=weights.shape[1])
            for method,(current,selection) in scores.items():
                pd.testing.assert_frame_equal(base[list(GUARDS)],current[list(GUARDS)])
                curr_ap = resampled_ap(y,current.score.to_numpy(),(d[location] for d in weights))
                delta_AP = average_precision_score(y,current.score)-average_precision_score(y,base.score)
                estimates=[('AP',delta_AP,curr_ap-base_ap)]
                for policy in ('top05','top10','annual_top05','past_F1'):
                    pred, old = selection[policy],base_choice[policy]
                    hits = pred&y
                    old_hits = old&y
                    block_hits = weights @ np.bincount(location,weights=hits,minlength=weights.shape[1])
                    old_block_hits = weights @ np.bincount(location,weights=old_hits,minlength=weights.shape[1])
                    delta = hits.sum()-old_hits.sum()
                    estimates.append((f'{policy}_recall',delta/y.sum(),
                                      (block_hits-old_block_hits)/normalizer))
                    event_dates = day_counts.day.isin(current.Date[hits]).astype(int)
                    old_dates = day_counts.day.isin(base.Date[old_hits]).astype(int)
                    detected = ((weights @ np.bincount(day_counts.block,weights=event_dates-old_dates,
                                                        minlength=weights.shape[1]))/positive_date_weights)
                    estimates.append((f'{policy}_date_recall',(event_dates.sum()-old_dates.sum())/
                                      day_counts.positive.sum(),detected))
                    if policy=='past_F1':
                        alerts = weights @ np.bincount(location,weights=pred,minlength=weights.shape[1])
                        old_alerts = weights @ np.bincount(location,weights=old,minlength=weights.shape[1])
                        point = 2*hits.sum()/(y.sum()+pred.sum())-2*old_hits.sum()/(y.sum()+old.sum())
                        estimates.append(('past_F1',point,2*block_hits/(normalizer+alerts)
                                          -2*old_block_hits/(normalizer+old_alerts)))
                if current.prob.notna().all():
                    reference = scores['season_calibration'][0].prob.to_numpy()
                    row_error = np.square(current.prob.to_numpy()-y)-np.square(reference-y)
                    counts = np.bincount(location,weights=row_error,minlength=weights.shape[1])
                    estimates.append(('Brier_vs_calibrated_baseline',row_error.mean(),(weights @ counts)/row_count))
                for metric,estimate,sim in estimates:
                    lo,hi=np.quantile(sim,[.025,.975])
                    intervals.append(dict(target=target,method=method,metric=metric,estimate=estimate,
                                          lo95=lo,hi95=hi))
    return pd.DataFrame(results),pd.DataFrame(intervals)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,checks = read_sources()
    data['outcome_label'] = data.pop('observed_joint').astype(int)
    selected,audit = outer_predict(data)
    assert not selected[[*GUARDS,'method']].duplicated().any()
    metrics,blocks = metric_tables(selected)
    write_csv(selected,OUT/'按历史融合_逐站点日预测.csv')
    write_csv(audit,OUT/'按历史融合_训练期核验.csv')
    write_csv(metrics,OUT/'按历史融合_同样本模型得分.csv')
    write_csv(blocks,OUT/'按历史融合_成对日期块区间.csv')
    receipt = {
        'input_file_sha256':checks,'method_ref':'https://doi.org/10.1016/S0893-6080(05)80023-1',
        'strict_rolling_test_starts':YEARS,'past_OOF_scores_start':2018,
        'inputs':'Air quality predictions from same-day weather and past weather, seasonal calibration and forecasts-to-threshold ratios. No concurrent observed concentrations are meta-model inputs.',
        'thresholds':'Past OOF F1 optimum per model and fold; rank-only comparisons use pooled and within-year review quotas. A detected date contains at least one true positive station-day; quotas are retrospective, not deployment thresholds.',
        'uncertainty':'1,000 paired date-block draws per threshold; 14 calendar days within each research year and season. Fixed outer scores and thresholds; no model refits in bootstrap.',
        'status':'design evaluated retrospectively on previously inspected years; no claim of independent untouched test'
    }
    (OUT/'protocol.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(metrics[(metrics.period=='2021–2024')&(metrics.policy=='top05')].round(4).to_string(index=False))
    print(blocks[blocks.metric.eq('AP')].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
