"""Weather-adjusted sensitivity for the ozone background SHAP comparison."""
from changsha_o3_background import BASE, KEYS, OUT, grouped_evidence, split_ozone
from changsha_paired_rh_solar import block_draws
from fit_changsha_four_context_threshold import blocks
from model_changsha_pm25_ozone import OUT as POOLED, SOURCE, TEST_START, load_records, np, pd, write_csv
from scipy.stats import t


def weighted_cluster_contrast(y, covariates, high, groups, w):
    design = np.column_stack([high, covariates])
    root = np.sqrt(w)
    weighted_design = design * root[:, None]
    response = y * root
    beta, _, rank, _ = np.linalg.lstsq(weighted_design, response, rcond=None)
    residual = response - weighted_design @ beta
    count = len(np.unique(groups))
    influence = (weighted_design @ np.linalg.pinv(weighted_design.T @ weighted_design)[:, 0])*residual
    scores = np.bincount(groups, weights=influence)
    correction = count/(count-1)*(len(high)-1)/(len(high)-rank)
    se = np.sqrt(correction*np.square(scores).sum())
    margin = t.ppf(.975, count-1)*se
    return beta[0], beta[0]-margin, beta[0]+margin, count


def main():
    archive = pd.read_csv(BASE/'四情景_逐站点日分组.csv', parse_dates=['Date'])
    before = archive.Date.lt(TEST_START)
    frame, _ = split_ozone(archive.loc[~before].reset_index(drop=True), archive.loc[before])
    raw = load_records(SOURCE)
    source = raw.loc[~before, KEYS + ['Day_T2m', 'Day_TP']].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[KEYS], source[KEYS])
    frame[['Day_T2m', 'Day_TP']] = source[['Day_T2m', 'Day_TP']]
    phi = []
    for path, features in [
        (POOLED/'测试集_SHAP_weather_o3.csv', ['相对湿度', '太阳辐射']),
        (BASE/'stratified/留出期逐站SHAP.csv', ['RH_shap', 'SSR_shap']),
    ]:
        archived = pd.read_csv(path, parse_dates=['Date'])
        pd.testing.assert_frame_equal(frame[KEYS], archived[KEYS])
        phi.append(archived[features[0]].abs().to_numpy() - archived[features[1]].abs().to_numpy())
    loc, _ = block_draws(frame)
    references = pd.read_csv(OUT/'四情景_O3背景与配对贡献.csv')
    output = []
    for state in range(1, 5):
        candidate = frame.state.eq(state)&frame.Day_RH.between(80, 90, inclusive='left')
        for scheme in ('median_split', 'tails'):
            grade = frame[scheme].to_numpy()
            common, _, ns, dates, _, enough = grouped_evidence(frame, candidate, grade, loc)
            if not enough:
                continue
            idx = np.concatenate([idx for sides in common for idx in sides])
            mass = np.repeat([min(len(i) for i in sides)/len(group)
                              for sides in common for group in sides],
                             [len(i) for sides in common for i in sides])
            cell = np.repeat(np.arange(len(common)), [sum(len(i) for i in sides) for sides in common])
            chosen = frame.iloc[idx].reset_index(drop=True)
            fixed_effects = pd.get_dummies(cell, dtype=float).to_numpy()
            station = pd.get_dummies(chosen.Site, drop_first=True, dtype=float).to_numpy()
            controls = chosen[['Day_RH','Day_T2m','Day_SSR']].assign(
                log_vc=np.log1p(chosen.VC10), log_precip=np.log1p(np.maximum(0,chosen.Day_TP)))
            controls = ((controls-controls.mean())/controls.std()).to_numpy()
            for window in (7, 14, 28):
                group_ids = np.empty(len(frame), int)
                for group_id, block in enumerate(j for season in blocks(frame,window) for j in season):
                    group_ids[block] = group_id
                for m, values in enumerate(phi, start=1):
                    for model, nuisances in [('fixed_cells', fixed_effects),
                                             ('weather_station', np.column_stack([fixed_effects,station,controls]))]:
                        estimate, lo, hi, nblock = weighted_cluster_contrast(
                            values[idx], nuisances, grade[idx], group_ids[idx], mass)
                        if model=='fixed_cells':
                            s = references[(references.period=='holdout')&(references.split==scheme)
                                           &(references.state==state)&(references.rh_low==80)&(references.model==m)]
                            np.testing.assert_allclose(estimate,s['diff'].item(),atol=1e-8)
                        output.append(dict(state=state, model=m, split=scheme, controls=model,
                                           block_days=window, blocks=nblock, low_n=ns[0], high_n=ns[1],
                                           low_dates=dates[0],high_dates=dates[1], mean=estimate,
                                           lo95=lo,hi95=hi))
    result = pd.DataFrame(output)
    write_csv(result,OUT/'湿度80至90_O3背景天气调整.csv')
    print(result[result.block_days.eq(14)].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
