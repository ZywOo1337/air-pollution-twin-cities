"""Same-key comparisons between the new multinomial model and existing direct event scores."""
from changsha_joint_outcome_audit import KEYS, OUT, probability_score
from changsha_paired_rh_solar import block_draws
from model_changsha_pm25_ozone import ROOT, np, pd, write_csv
from sklearn.metrics import average_precision_score


def resampled_ap(truth, scores, row_weights):
    order = np.argsort(scores, kind='stable')[::-1]
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order)-1]
    draws = []
    for weight in row_weights:
        sorted_w = weight[order]
        tp = np.cumsum(sorted_w*truth[order])[ends]
        total = np.cumsum(sorted_w)[ends]
        precision = np.divide(tp,total,out=np.zeros_like(total,dtype=float),where=total>0)
        draws.append(np.dot(precision,np.diff(tp,prepend=0))/tp[-1])
    return draws


def main():
    new = pd.read_csv(OUT/'多类别滚动留出预测.csv',parse_dates=['Date'])
    new = new[new.model.eq('full')].copy()
    new['q_label'] = new['quantile'].map({.75:'P75',.9:'P90'})
    original = ROOT/'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv'
    old = pd.read_csv(original,parse_dates=['Date']).rename(columns={'quantile':'q_label'})
    scores = ['xgb_probability','main_season_gate_score','train_rate_probability']
    paired = new.merge(old[[*KEYS,'q_label','outer_year','observed_joint',*scores]],
                       on=[*KEYS,'q_label'],how='inner',validate='one_to_one')
    assert len(paired)==len(old)==len(new)==49948
    np.testing.assert_array_equal(paired.observed_joint,paired.outcome.eq(3))
    np.testing.assert_array_equal(paired.custom_year,paired.outer_year)
    out = []
    for q,frame in paired.groupby('q_label'):
        for task in ['all','O3_high']:
            subset = frame if task=='all' else frame[frame.outcome.isin([2,3])]
            subset = subset.reset_index(drop=True)
            y = subset.outcome.eq(3).to_numpy()
            newer = probability_score(subset,task)
            location, draws = block_draws(subset)
            scores_dict = {'multiclass':newer, **{k:subset[k].to_numpy() for k in scores}}
            ap = {k:average_precision_score(y,p) for k,p in scores_dict.items()}
            boot = np.asarray([resampled_ap(y,p,(weight[location] for weight in draws[::2]))
                               for p in scores_dict.values()]).T
            for i,p in enumerate(scores_dict.values()):
                np.testing.assert_allclose(boot[0,i],average_precision_score(y,p,sample_weight=draws[0,location]))
            for index, (model, v) in enumerate(ap.items()):
                lo,hi = np.quantile(boot[:,0]-boot[:,index],[.025,.975])
                out.append(dict(quantile=q,task=task,n=len(y),events=int(y.sum()),
                                event_dates=subset.Date[y].nunique(),comparison=model,
                                average_precision=v,multiclass_AP=ap['multiclass'],
                                gain=ap['multiclass']-v,lo95=lo,hi95=hi))
    answer = pd.DataFrame(out)
    write_csv(answer,OUT/'新旧模型同键AP复核.csv')
    print(answer.round(4).to_string(index=False))


if __name__=='__main__':
    main()
