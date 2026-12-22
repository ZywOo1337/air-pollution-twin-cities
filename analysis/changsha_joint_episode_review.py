"""Retrospective alert-burden and episode verification on common Changsha days."""
import hashlib

from changsha_paired_rh_solar import block_draws
from model_changsha_pm25_ozone import ROOT, json, np, pd, write_csv
from sklearn.metrics import average_precision_score


BASE = ROOT / 'outputs/changsha_manuscript_review'
OLD = ROOT / 'outputs/changsha_optimization_20261112/同站双高直接分类_v3/直接分类同键逐站日预测.csv'
NEW = BASE / 'joint_outcomes/多类别滚动留出预测.csv'
OUT = BASE / 'joint_optimization/episodes'
YEARS = range(2020, 2025)
COUNTS = [1, 3, 5]
BUDGETS = [.05, .10, .20]
PRIMARY = 3
MIN_STATIONS = 7
KEYS = ['source_excel_row', 'Site', 'Date']
SCORE_COLS = {
    'season_gate': 'main_season_gate_score',
    'direct': 'xgb_probability',
    'multiclass': 'joint',
    'climatology': 'train_rate_probability',
}


def read_scores():
    original = pd.read_csv(OLD, parse_dates=['Date'])
    newer = pd.read_csv(NEW, parse_dates=['Date'])
    newer = newer.loc[newer.model.eq('full'), [*KEYS, 'joint', 'quantile', 'outcome']]
    newer['quantile'] = newer['quantile'].map({.75: 'P75', .90: 'P90'})
    merged = original.merge(newer, how='inner', on=[*KEYS, 'quantile'], validate='one_to_one')
    assert len(merged)==len(original)==len(newer)==49948
    np.testing.assert_array_equal(merged.observed_joint, merged.outcome.eq(3))
    return merged


def aggregate(frame):
    """Use the kth highest station score for an observation of at least k stations."""
    rows = []
    for (quantile, day), group in frame.groupby(['quantile','Date']):
        assert len(group.Site.unique()) == len(group)
        row = dict(quantile=quantile, Date=day, n_sites=len(group), custom_year=group.outer_year.iat[0],
                   get_season=group.get_season.iat[0], n_joint=int(group.observed_joint.sum()))
        for model, score in SCORE_COLS.items():
            values = np.sort(group[score].to_numpy())
            for k in COUNTS:
                row[f'{model}_{k}'] = values[-k] if len(values)>=k else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['quantile','Date'], ignore_index=True)


def historical_cut(scores, cap):
    """A deterministic cutoff that never overshoots its workload on history."""
    ranked = np.sort(scores)[::-1]
    quota = int(np.floor(len(ranked)*cap))
    return float(ranked[quota])


def event_ids(frame, k):
    positive = frame.n_joint.ge(k).to_numpy()
    after_gap = frame.Date.diff().dt.days.ne(1).to_numpy()
    after_negative = np.r_[True, ~positive[:-1]]
    starts = positive & (after_gap | after_negative)
    ids = np.cumsum(starts)
    ids[~positive] = 0
    return ids


def score_operating_rows(days):
    decisions, limits = [], []
    for q, frame in days.groupby('quantile'):
        before = frame[frame.n_sites.ge(MIN_STATIONS)]
        for year in YEARS:
            historic = before[before.custom_year.isin([year-2,year-1])]
            holdout = before[before.custom_year.eq(year)].reset_index(drop=True)
            assert historic.Date.max() < holdout.Date.min()
            common = holdout[['quantile', 'custom_year', 'get_season', 'Date', 'n_sites', 'n_joint']]
            for model in SCORE_COLS:
                for k in COUNTS:
                    score = f'{model}_{k}'
                    for cap in BUDGETS:
                        past = historic[score].to_numpy()
                        cut = historical_cut(past,cap)
                        hits = holdout[score].to_numpy()>cut
                        fit_rate = (past>cut).mean()
                        assert fit_rate<=cap
                        decisions.append(common.assign(model=model, k=k, budget=cap, risk=holdout[score],
                                                       positive=holdout.n_joint.ge(k), alert=hits))
                        limits.append(dict(quantile=q, year=year, model=model, k=k, budget=cap,
                                           threshold=cut, history_n=len(past), history_alert_rate=fit_rate,
                                           history_first=str(historic.Date.min().date()),
                                           history_last=str(historic.Date.max().date()),
                                           test_first=str(holdout.Date.min().date()),
                                           realized_rate=hits.mean()))
    return pd.concat(decisions,ignore_index=True), pd.DataFrame(limits)


def safe_ratio(a, b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=np.asarray(b)>0)


def window_summary(y, flags):
    tp = (y&flags).sum()
    fp = (~y&flags).sum()
    fn = (y&~flags).sum()
    assert tp+fn==y.sum() and tp+fp==flags.sum()
    return dict(n=len(y), events=int(y.sum()), alerts=int(flags.sum()), tp=int(tp), fp=int(fp), fn=int(fn),
                alert_rate=flags.mean(), base_rate=y.mean(), recall=safe_ratio(tp,tp+fn).item(),
                precision=safe_ratio(tp,tp+fp).item(),
                F1=safe_ratio(2*tp,2*tp+fp+fn).item())


def operating_summary(decisions):
    summaries = []
    for (q, model, k, cap), group in decisions.groupby(['quantile','model','k','budget']):
        for (scope,name), part in [
            (('全期','all'), group),
            *[(('研究年',str(y)),a) for y,a in group.groupby('custom_year')],
            *[(('季节',s),a) for s,a in group.groupby('get_season')],
        ]:
            data = part.sort_values('Date', ignore_index=True)
            y = data.positive.to_numpy()
            alerts = data.alert.to_numpy()
            line_values = window_summary(y,alerts)
            ap = average_precision_score(y,data.risk) if y.any() else np.nan
            extra = {}
            if scope=='全期':
                ids = event_ids(data,k)
                onset = (ids>0) & (ids != np.r_[0, ids[:-1]])
                unique = np.unique(ids[y])
                seen = np.unique(ids[y&alerts])
                near = pd.Index(data.Date[y])
                fp = data.Date[alerts&~y]
                near_one = np.isin(fp+pd.Timedelta(days=1),near) | np.isin(fp-pd.Timedelta(days=1),near)
                length = int(len(unique))
                extra = dict(episode_count=length, episode_detected=len(seen),
                             episode_recall=safe_ratio(len(seen),length).item(),
                             single_day=int(np.sum(np.bincount(ids)[1:]==1)),
                             onset_alerts=int((onset&alerts).sum()),
                             onset_recall=safe_ratio((onset&alerts).sum(),length).item(),
                             false_alarm_with_event_within_one=int(near_one.sum()))
            summaries.append(dict(quantile=q, model=model, k=k, budget=cap, scope=scope, name=name,
                                  AP=ap, **line_values, **extra))
    return pd.DataFrame(summaries)


def boot_intervals(decisions):
    """Paired uncertainty with whole date blocks and fixed historically set alerts."""
    intervals = []
    for (q,k,cap), sub in decisions.groupby(['quantile','k','budget']):
        baseline = sub[sub.model.eq('season_gate')].sort_values('Date',ignore_index=True)
        loc, draws = block_draws(baseline)
        y = baseline.positive.to_numpy()
        base_alert = baseline.alert.to_numpy()
        base_recall = safe_ratio((draws @ np.bincount(loc,weights=y&base_alert)),
                                 (draws @ np.bincount(loc,weights=y)))
        if cap==.10:
            baseline_ap = weighted_ap(y,baseline.risk.to_numpy(),draws,loc)
        for model, group in sub.groupby('model'):
            g = group.sort_values('Date',ignore_index=True)
            pd.testing.assert_series_equal(g.Date,baseline.Date)
            np.testing.assert_array_equal(g.positive,y)
            risk, alert = g.risk.to_numpy(),g.alert.to_numpy()
            tp = draws @ np.bincount(loc,weights=y&alert)
            flag = draws @ np.bincount(loc,weights=alert)
            count = draws @ np.bincount(loc,weights=y)
            rates = {
                'recall':safe_ratio(tp,count),
                'precision':safe_ratio(tp,flag),
                'difference_recall_vs_season_gate':safe_ratio(tp,count)-base_recall,
            }
            if cap==.10:
                ap = weighted_ap(y,risk,draws,loc)
                rates.update(AP=ap,difference_AP_vs_season_gate=ap-baseline_ap)
            for metric,samples in rates.items():
                available = np.isfinite(samples)
                bound = np.quantile(samples[available],[.025,.975]) if available.sum()>=1900 else [np.nan,np.nan]
                intervals.append(dict(quantile=q,k=k,budget=cap,model=model,metric=metric,
                                      lo95=bound[0],hi95=bound[1],available=int(available.sum())))
    return pd.DataFrame(intervals)


def weighted_ap(truth, score, draw, blocks):
    order = np.argsort(-score,kind='stable')
    breaks = np.r_[np.flatnonzero(np.diff(score[order])),len(order)-1]
    weighted = draw[:,blocks[order]]
    tp = np.cumsum(weighted*truth[order],axis=1)[:,breaks]
    den = np.cumsum(weighted,axis=1)[:,breaks]
    rate = np.divide(tp,den,out=np.zeros_like(tp,dtype=float),where=den>0)
    return safe_ratio((rate*np.diff(tp,prepend=0,axis=1)).sum(axis=1),tp[:,-1])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    stations = read_scores()
    daily = aggregate(stations)
    decisions, settings = score_operating_rows(daily)
    summary = operating_summary(decisions)
    intervals = boot_intervals(decisions)
    write_csv(daily,OUT/'逐日双高站点数及模型分数.csv')
    write_csv(decisions,OUT/'逐日命中漏报与误报.csv')
    write_csv(settings,OUT/'滚动警报阈值与运行量.csv')
    write_csv(summary,OUT/'双高事件逐日警报与过程评分.csv')
    write_csv(intervals,OUT/'双高预警日期块区间.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        station_archive_sha256={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OLD,NEW]},
        reference_years=list(YEARS), minimum_available_sites=MIN_STATIONS,
        events='At least k stations each reporting concurrent relative dual high on the same calendar day',
        primary_k=PRIMARY, k_sensitivity=[1,5], predictor='kth highest contemporaneous weather-only station score',
        budget=BUDGETS, thresholds='Previous two research years; prior quantile with strict inequality to avoid tied-score budget overshoot on history; realized test rates are unconstrained',
        episode='Maximal run of consecutive positive eligible days; ineligible dates break runs. First day in evaluation may be left-truncated.',
        nearby_false_alerts='Probe one adjacent calendar day in either direction; these are diagnostics and remain false positives',
        dates='Each eligible day used once; 14-calendar-day stratified bootstrap for daily scores, thresholds fixed',
        limitations='Same-day meteorological estimates; practical false alerts and ranking evaluated retrospectively, with previous model-development use of dates.',
        sources=['https://doi.org/10.1371/journal.pone.0118432',
                 'https://www.airnow.gov/sites/default/files/2020-06/aq-forecasting-guidance-1016.pdf'],
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    display = summary[summary.scope.eq('全期')&summary.k.eq(3)&summary.budget.eq(.10)]
    print(display.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
