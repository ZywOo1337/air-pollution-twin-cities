"""Contrast two neighboring natural-day RH bins using saved bootstrap fits."""

from changsha_paired_rh_solar import block_draws
from model_changsha_pm25_ozone import json, np, pd, write_csv
from refit_changsha_natural_day_rh_solar import FIELDS, MODEL, OUT, inputs


def conditional_draws(test, archived):
    block, weights = block_draws(test)
    labels = [f'local_day_00_{field}_SHAP' for field in FIELDS]
    contributions = archived[labels].abs().to_numpy()
    delta = contributions[:,0] - contributions[:,1]
    output = {}
    for state in range(1,5):
        averages = []
        for lower,upper in [(70,80),(80,90)]:
            keep = (test.state.eq(state) & test.Day_RH.between(lower,upper,inclusive='left')).to_numpy()
            counts = np.bincount(block[keep],minlength=weights.shape[1])
            attribution = np.bincount(block[keep],weights=delta[keep],minlength=weights.shape[1])
            total = weights@counts
            assert (total>0).all()
            averages.append((weights@attribution)/total)
        output[state] = averages[1]-averages[0]
    return pd.DataFrame(output)


def saved_refit_draws():
    archived = pd.read_csv(OUT/'自然日21个支持分箱_各次重训贡献.csv')
    result = {}
    for mode in ('fixed','joint'):
        pivot = archived.pivot(index='replicate',columns=['state','low'],values=mode)
        assert len(pivot)==100
        result[mode] = pivot.xs(80,axis=1,level='low')-pivot.xs(70,axis=1,level='low')
    return result


def main():
    _, test, _, _, archived, _ = inputs()
    estimates = pd.read_csv(OUT/'自然日21个支持分箱_配对贡献与重训区间.csv')
    select = estimates[estimates.low.isin([70,80])].set_index(['state','low']).sort_index()
    high, low = [select.xs(i,level='low') for i in (80,70)]
    point = high.difference-low.difference
    samples = dict(conditional=conditional_draws(test,archived), **saved_refit_draws())
    rows, manifest = [], {}
    for method, matrix in samples.items():
        values = matrix.to_numpy()
        assert np.isfinite(values).all() and np.array_equal(matrix.columns,point.index)
        stdev = values.std(axis=0,ddof=1)
        assert np.all(stdev>0)
        critical = float(np.quantile(np.max(np.abs((values-point.to_numpy())/stdev),axis=1),.95))
        simultaneous = critical*stdev
        lo, hi = np.quantile(values,[.025,.975],axis=0)
        all_shrink = int(matrix.lt(0).all(axis=1).sum())
        manifest[method] = dict(draws=len(matrix), all_scenarios_negative_draws=all_shrink, critical_max_standardized=critical)
        for k,state in enumerate(point.index):
            rows.append(dict(method=method,state=state, delta_70_to_80=low.difference.loc[state],
                             delta_80_to_90=high.difference.loc[state], difference=point.loc[state],
                             n_70_to_80=low.n.loc[state],n_80_to_90=high.n.loc[state],
                             paired_lo95=lo[k],paired_hi95=hi[k],
                             sim_lo=point.loc[state]-simultaneous[k],sim_hi=point.loc[state]+simultaneous[k],
                             negative_draws=int(matrix[state].lt(0).sum()),draws=len(matrix)))
    table = pd.DataFrame(rows)
    write_csv(table,OUT/'自然日_80至90减70至80_归因差收窄.csv')
    (OUT/'adjacent_rh_protocol.json').write_text(json.dumps(dict(
        estimand='within-scenario mean paired abs attribution difference in 80–<90% minus 70–<80% RH bin',
        selection='targeted follow-up contrast on previously examined holdout windows',
        intervals='2.5/97.5 pointwise percentiles, and single critical max standardized error across four scenario contrasts',
        joint='100 saved train refinements and independent heldout date-block resamples',
        fixed='100 saved train refinements with heldout unchanged',
        conditional='2,000 heldout date-block draws under unchanged primary fit',
        results=manifest),ensure_ascii=False,indent=2),encoding='utf-8')
    print(table.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
