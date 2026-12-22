"""Test prior-year seasonal alert policies under a common historical workload."""
from itertools import product

from changsha_joint_episode_review import (
    YEARS, OUT, MIN_STATIONS, block_draws, historical_cut, np, pd, safe_ratio, write_csv,
)


BUDGET = .10
HISTORY_OPTIONS = [0,.025,.05,.075,.10,.125,.15,.175,.20]
SCORE = 'season_gate_3'
SEASONS = ['春季','夏季','秋季','冬季']


def offsets(historical, field):
    """Seek a shrunk number of hits at a fixed prior-year alert workload."""
    strata = [historical[historical.get_season.eq(s)] for s in SEASONS]
    global_prevalence = historical.n_joint.ge(3).mean()
    cap = int(np.floor(BUDGET*len(historical)))
    cut = np.empty((len(strata),len(HISTORY_OPTIONS)),float)
    alarm = np.empty_like(cut,int)
    regularized_hits = np.empty_like(cut)
    for i,group in enumerate(strata):
        for j,quota in enumerate(HISTORY_OPTIONS):
            cut[i,j] = historical_cut(group[field],quota)
            selected = group[field]>cut[i,j]
            alarm[i,j] = selected.sum()
            # Twenty prior-equivalent alert days pull a noisy hit rate toward the historical
            # aggregate base rate and disfavor brittle allocations with few alerts/events.
            tp = (selected&group.n_joint.ge(3)).sum()
            p = (tp+20*global_prevalence)/(alarm[i,j]+20)
            regularized_hits[i,j] = p*alarm[i,j]
    possibilities = []
    for allocation in product(range(len(HISTORY_OPTIONS)),repeat=len(SEASONS)):
        a = np.asarray(allocation)
        cost = alarm[np.arange(len(SEASONS)),a].sum()
        if cost <= cap:
            predicted_hits = regularized_hits[np.arange(len(SEASONS)),a].sum()
            departure = np.sum(np.square(np.asarray(HISTORY_OPTIONS)[a]-BUDGET))
            possibilities.append((predicted_hits,-departure,cost,allocation))
    allocation = max(possibilities)[-1]
    return {s:float(cut[i,j]) for i,(s,j) in enumerate(zip(SEASONS,allocation))}


def decisions(data):
    frozen = []
    for q,frame in data.groupby('quantile'):
        for yr in YEARS:
            history = frame[frame.custom_year.isin([yr-2,yr-1])].copy()
            test = frame[frame.custom_year.eq(yr)].copy()
            assert history.Date.max()<test.Date.min()
            for name,field,method in [
                ('annual',SCORE,'annual'),
                ('season_equal',SCORE,'equal'),
                ('season_learned',SCORE,'learned'),
                ('season_learned_persistence','persistence','learned'),
            ]:
                if method=='annual':
                    limits = {s:historical_cut(history[field],BUDGET) for s in SEASONS}
                elif method=='equal':
                    limits = {s:historical_cut(history.loc[history.get_season.eq(s),field],BUDGET) for s in SEASONS}
                else:
                    limits = offsets(history,field)
                past_flag = (history[field]>history.get_season.map(limits)).mean()
                assert past_flag<=.10
                outcome = test.n_joint.ge(3)
                thresholds = test.get_season.map(limits)
                frozen.append(test[['Date','quantile','custom_year','get_season','n_sites','n_joint']].assign(
                    policy=name, score=test[field], threshold=thresholds, alert=test[field]>thresholds,
                    positive=outcome, historic_rate=past_flag,
                ))
    return pd.concat(frozen,ignore_index=True)


def scores(all_scored):
    rows, intervals = [], []
    for q,frame in all_scored.groupby('quantile'):
        baseline = frame[frame.policy.eq('annual')].sort_values('Date',ignore_index=True)
        loc, boot = block_draws(baseline)
        y = baseline.positive.to_numpy()
        n_pos = boot @ np.bincount(loc,weights=y)
        hit_base = boot @ np.bincount(loc,weights=y&baseline.alert.to_numpy())
        alert_base = boot @ np.bincount(loc,weights=baseline.alert.to_numpy())
        for policy,group in frame.groupby('policy'):
            group = group.sort_values('Date',ignore_index=True)
            assert group.Date.equals(baseline.Date)
            hits = boot @ np.bincount(loc,weights=y&group.alert.to_numpy())
            sends = boot @ np.bincount(loc,weights=group.alert.to_numpy())
            for label,resamples in [
                ('recall_diff',safe_ratio(hits-hit_base,n_pos)),
                ('precision_diff',safe_ratio(hits,sends)-safe_ratio(hit_base,alert_base)),
                ('alert_rate_diff', (sends-alert_base)/boot[:,loc].sum(axis=1)),
            ]:
                valid = np.isfinite(resamples)
                lo, hi = np.quantile(resamples[valid],[.025,.975])
                intervals.append(dict(quantile=q,policy=policy,metric=label,lo95=lo,hi95=hi,
                                      n_replicates=int(valid.sum())))
            for scope,data in [('all',group),*[(s,g) for s,g in group.groupby('get_season')]]:
                tp = (data.positive&data.alert).sum()
                rows.append(dict(quantile=q, policy=policy, scope=scope, n=len(data),
                                 alerts=int(data.alert.sum()), events=int(data.positive.sum()), hits=int(tp),
                                 recall=safe_ratio(tp,data.positive.sum()).item(),
                                 precision=safe_ratio(tp,data.alert.sum()).item(),
                                 alert_rate=data.alert.mean()))
    return pd.DataFrame(rows),pd.DataFrame(intervals)


def main():
    daily = pd.read_csv(OUT/'逐日双高站点数及模型分数.csv',parse_dates=['Date'])
    daily = daily[daily.n_sites.ge(MIN_STATIONS)].sort_values(['quantile','Date'],ignore_index=True)
    lagged = daily.groupby('quantile')[[SCORE,'Date']].shift(1)
    previous = lagged[SCORE].where(daily.Date.sub(lagged.Date).dt.days.eq(1),daily[SCORE])
    daily['persistence'] = .75*daily[SCORE]+.25*previous
    final = decisions(daily)
    summary, uncertainty = scores(final)
    write_csv(final,OUT/'季节化警报逐日结果.csv')
    write_csv(summary,OUT/'季节化警报收益与误报率.csv')
    write_csv(uncertainty,OUT/'季节化警报变化区间.csv')
    print(summary[summary.scope.eq('all')].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
