"""Check whether station-day gains transfer to regional days and episodes."""
from changsha_joint_episode_review import aggregate, boot_intervals, operating_summary, score_operating_rows
import changsha_joint_episode_review as episode
from changsha_paired_rh_solar import block_draws
from optimize_changsha_joint_lag import KEYS, OUT
from model_changsha_pm25_ozone import np, pd, write_csv


def fixed_budget(grouped):
    """Retrospective equal workload inside each assessment year."""
    total = []
    for q, g in grouped.groupby('quantile'):
        g = g[g.n_sites.ge(episode.MIN_STATIONS)&g.custom_year.isin(episode.YEARS)]
        g = g.sort_values('Date',ignore_index=True)
        truth = g.n_joint.ge(3).to_numpy()
        site, draw = block_draws(g)
        den = draw @ np.bincount(site,weights=truth)
        decisions = {}
        for model in episode.SCORE_COLS:
            indicator = np.zeros(len(g))
            for _, idx in g.groupby('custom_year').indices.items():
                score = g[f'{model}_3'].iloc[idx].to_numpy()
                quota = round(.10*len(score))
                cutoff = np.partition(score,len(score)-quota)[len(score)-quota]
                above = score>cutoff
                tie = score==cutoff
                indicator[idx] = above + tie*(quota-above.sum())/tie.sum()
            decisions[model] = indicator
        baseline = draw @ np.bincount(site,weights=truth*decisions['season_gate'])
        for model, alert in decisions.items():
            simulation = draw @ np.bincount(site,weights=truth*alert)
            diff = (simulation-baseline)/den
            low,high = np.nanquantile(diff,[.025,.975])
            hits = (truth*alert).sum()
            total.append(dict(quantile=q,model=model,days=len(g),events=int(truth.sum()),
                              alerts=alert.sum(),hits=hits,recall=hits/truth.sum(),precision=hits/alert.sum(),
                              lo95_recall_difference=low,hi95_recall_difference=high))
    return pd.DataFrame(total)


def main():
    old = pd.read_csv(episode.OLD,parse_dates=['Date'])
    new = pd.read_csv(OUT/'既往浓度消融_留出预测.csv',parse_dates=['Date'])
    new['quantile'] = new['quantile'].map({.75:'P75',.9:'P90'})
    scores = ['yesterday','history_only','persistence','weather_lag2']
    merged = old.merge(new[[*KEYS,'quantile','truth',*scores]],
                       how='inner',on=[*KEYS,'quantile'],validate='one_to_one')
    assert len(merged)==len(old)==len(new)==49948
    np.testing.assert_array_equal(merged.observed_joint,merged.truth.astype(int))
    # Reuse the exact day and episode definitions and the same historical alert rule.
    episode.SCORE_COLS = {'season_gate':'main_season_gate_score',**{k:k for k in scores}}
    grouped = aggregate(merged)
    decisions,thresholds = score_operating_rows(grouped)
    probability = operating_summary(decisions)
    bounds = boot_intervals(decisions)
    write_csv(probability,OUT/'前期污染_区域逐日与过程比较.csv')
    write_csv(bounds,OUT/'前期污染_区域日期块区间.csv')
    write_csv(thresholds,OUT/'前期污染_区域阈值与实际提示率.csv')
    fixed = fixed_budget(grouped)
    write_csv(fixed,OUT/'前期污染_同等逐年提示负担比较.csv')
    print(probability[(probability.scope=='全期')&(probability.k==3)&(probability.budget==.10)]
          [['quantile','model','AP','events','alerts','tp','recall','precision','episode_detected','episode_count']]
          .round(4).to_string(index=False),flush=True)
    print(fixed.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
