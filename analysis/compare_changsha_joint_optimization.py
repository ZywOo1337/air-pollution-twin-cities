"""Audit every optimization on one station-day cohort and a matched screening budget."""
from changsha_joint_outcome_audit import KEYS
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from model_changsha_pm25_ozone import ROOT, json, np, pd, write_csv
from sklearn.metrics import average_precision_score


OUT = ROOT/'outputs/changsha_manuscript_review/joint_optimization'
QUOTA = .05


def import_score(path, quantile_col, config_col, choice, score_col, truth_col):
    frame = pd.read_csv(path,parse_dates=['Date'])
    if config_col:
        frame = frame[frame[config_col].eq(choice)]
    q = frame[quantile_col]
    if pd.api.types.is_numeric_dtype(q):
        q = q.map({.75:'P75',.9:'P90'})
    selected = frame.loc[:,KEYS].copy()
    selected['quantile'] = q
    selected['event'] = frame[truth_col].astype(bool)
    selected['score'] = frame[score_col]
    assert selected.notna().all().all()
    assert not selected.duplicated([*KEYS,'quantile']).any()
    return selected


def common():
    base = ROOT/'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv'
    new = OUT.parent/'joint_outcomes/多类别滚动留出预测.csv'
    methods = [
        ('season',base,'quantile',None,None,'main_season_gate_score','observed_joint'),
        ('binary',base,'quantile',None,None,'xgb_probability','observed_joint'),
        ('multi',new,'quantile','model','full','joint','outcome'),
        ('hurdle',OUT/'hurdle/两阶段模型_时间外分数.csv','quantile',None,None,
         'direct_hurdle_average','joint_high'),
        ('stack',OUT/'stack/按历史融合_逐站点日预测.csv','target','method','rank_fusion','score','outcome_label'),
        ('forest',OUT/'forest/概率森林_滚动留出评分.csv','quantile','model','forest_joint','score','observed_joint'),
        ('lag_weather',OUT/'yesterday/前期污染_滚动留出预测.csv','quantile','model','weather','score','truth'),
        ('lag_added',OUT/'yesterday/前期污染_滚动留出预测.csv','quantile','model','yesterday','score','truth'),
    ]
    joined = pd.read_csv(base,parse_dates=['Date'],usecols=[*KEYS,'quantile','outer_year','get_season','observed_joint'])
    joined = joined[joined.outer_year.ge(2021)].rename(columns={'outer_year':'custom_year','observed_joint':'event'})
    keys = KEYS+['quantile']
    assert len(joined)==2*14529
    for name,path,q,col,choice,score,truth in methods:
        if name=='multi':
            data = pd.read_csv(path,parse_dates=['Date'])
            data = data[data.model.eq('full')][[*KEYS,'quantile','joint','outcome']].rename(columns={'joint':'score'})
            data['quantile'] = data['quantile'].map({.75:'P75',.9:'P90'})
            data['event'] = data.pop('outcome').eq(3)
        else:
            data = import_score(path,q,col,choice,score,truth)
        joined = joined.merge(data.rename(columns={'event':'model_label','score':name}),
                              on=keys,how='left',validate='one_to_one')
        assert joined[name].notna().all(), name
        np.testing.assert_array_equal(joined.pop('model_label'),joined.event.astype(bool))
    return joined, [name for name,*_ in methods]


def under_budget(truth, scores, fraction):
    """Standardized screening burden; distribute partial ties without using truth."""
    n = round(fraction*len(scores))
    cut = np.partition(scores,len(scores)-n)[len(scores)-n]
    beyond = scores>cut
    tied = scores==cut
    hit = int((truth&beyond).sum())+(n-beyond.sum())*(truth&tied).sum()/tied.sum()
    return n,hit,hit/truth.sum(),hit/n


def main():
    frame,names = common()
    summary,intervals = [],[]
    for quantile,sample in frame.groupby('quantile'):
        for period,records in [('all',sample),*((str(y),s) for y,s in sample.groupby('custom_year'))]:
            records = records.reset_index(drop=True)
            truth = records.event.to_numpy(dtype=bool)
            draws = {}
            estimates = {}
            if period=='all':
                loc,weight = block_draws(records)
            for name in names:
                scores = records[name].to_numpy(dtype=float)
                ap = average_precision_score(truth,scores)
                n,hit,recall,precision = under_budget(truth,scores,QUOTA)
                summary.append(dict(quantile=quantile,period=period,model=name,records=len(truth),
                                    events=int(truth.sum()),dates=records.Date[truth].nunique(),
                                    AP=ap, screening_size=n,expected_hits=hit,recall=recall,precision=precision))
                if period=='all':
                    estimates[name] = ap
                    draws[name] = np.asarray(resampled_ap(truth,scores,(w[loc] for w in weight[::2])))
            if period=='all':
                for baseline in ['season','lag_weather']:
                    for model in names:
                        if model==baseline:
                            continue
                        lo, hi = np.nanquantile(draws[model]-draws[baseline],[.025,.975])
                        intervals.append(dict(quantile=quantile,model=model,baseline=baseline,
                                              mean=estimates[model]-estimates[baseline],lo95=lo,hi95=hi))
    write_csv(frame,OUT/'优化方案_同样本站点日评分.csv')
    metric = pd.DataFrame(summary)
    write_csv(metric,OUT/'优化方案_同样本AP与等负担识别.csv')
    write_csv(pd.DataFrame(intervals),OUT/'优化方案_同样本AP差区间.csv')
    print(metric[metric.period.eq('all')].round(4).to_string(index=False),flush=True)
    (OUT/'comparison_protocol.json').write_text(json.dumps(dict(
        years=[2021,2022,2023,2024], rows_per_quantile=14529, methods=names,
        alert_budget='top 5% for retrospective standardized burden, uniform fractional tie credit',
        uncertainty='1000 paired 14-day block draws, stratified by study year and season',
        basis='all test labels matched by source row/station/date/endpoint; all windows previously inspected',
    ),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
