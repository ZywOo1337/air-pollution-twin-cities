"""Standardized dual-high occurrence contrasts between weather-only settings."""
from changsha_joint_outcome_audit import OUT, QUANTILES, STRATA
from changsha_paired_rh_solar import block_draws
from model_changsha_pm25_ozone import np, pd, write_csv


def summarize(frame, factor, condition, level, target):
    used = frame[frame[condition].eq(level)].reset_index(drop=True)
    if target=='O3_high':
        used = used[used.outcome.isin([2,3])].reset_index(drop=True)
    loc, weights = block_draws(used)
    events = used.outcome.eq(3).to_numpy()
    observed = used[factor].to_numpy()
    strata = [positions for positions in used.groupby([*STRATA,'custom_year']).indices.values()
              if min(np.bincount(observed[positions].astype(int),minlength=2))>=5]
    if not strata:
        return dict(n=0, strata=0, events=0, dates=0, event_dates=0, first=np.nan, second=np.nan,
                    difference=np.nan, lo95=np.nan, hi95=np.nan, median_retained_weight=np.nan)
    boot = np.zeros((len(weights),2))
    mass = np.zeros((len(weights),1))
    point = np.zeros(2)
    whole = 0
    kept = []
    for indices in strata:
        groups = [indices[observed[indices]==c] for c in (False,True)]
        common = min(map(len,groups))
        kept.extend(groups)
        counts = np.column_stack([np.bincount(loc[group],minlength=weights.shape[1])
                                  for group in groups])
        positives = np.column_stack([np.bincount(loc[group],weights=events[group],
                                                  minlength=weights.shape[1]) for group in groups])
        den = weights @ counts
        supported = (den>0).all(axis=1)
        # Each date-block draw is re-standardized over the strata represented in both groups.
        boot[supported] += common*(weights[supported] @ positives)/den[supported]
        mass[supported] += common
        point += common*np.asarray([events[group].mean() for group in groups])
        whole += common
    point /= whole
    boot = np.divide(boot,mass,out=np.full(boot.shape,np.nan),where=mass>0)
    selected = np.concatenate(kept)
    confidence = np.nanquantile(boot[:,1]-boot[:,0],[.025,.975])
    return dict(n=len(selected), strata=len(strata), events=int(events[selected].sum()),
                dates=used.Date.iloc[selected].nunique(), event_dates=used.Date.iloc[selected[events[selected]]].nunique(),
                first=point[0],second=point[1],difference=point[1]-point[0],
                lo95=confidence[0],hi95=confidence[1],
                median_retained_weight=np.median(mass)/whole)


def main():
    frame = pd.read_csv(OUT/'同站同日逐条四结果.csv',parse_dates=['Date'])
    rows = []
    for q in QUANTILES:
        part = frame[frame['quantile'].eq(q)]
        for target in ['all','O3_high']:
            for factor, condition in [('humid','vent_good'),('vent_good','humid')]:
                for level in (False,True):
                    rows.append(dict(quantile=q,target=target,factor=factor,condition=condition,
                                     level=int(level),**summarize(part,factor,condition,level,target)))
    out = pd.DataFrame(rows)
    write_csv(out,OUT/'同站同季同年标准化_双高率差.csv')
    print(out.round(4).to_string(index=False))


if __name__=='__main__':
    main()
