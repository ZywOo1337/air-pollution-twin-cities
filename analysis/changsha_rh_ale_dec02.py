"""First-order RH ALE for two archived Changsha XGBoost models in held-out state 2."""

import hashlib

from changsha_joint_weather_support import date_replicates
from fit_changsha_four_context_threshold import KEYS
from model_changsha_pm25_ozone import (
    ROOT, SOURCE, TEST_START, design_matrix, json, load_records, np, pd, write_csv, xgb,
)


EXPERIMENT = ROOT / 'outputs/changsha_four_states_threshold_20261130'
ARCHIVE = ROOT / 'outputs/changsha_pm25_ozone_model_20261106'
OUT = EXPERIMENT / 'followup_dec02/ale'
FEATURE = 'Day_RH'
CANDIDATE = 88.55
MODELS = {
    'pooled': ARCHIVE / '模型/weather_o3.ubj',
    'state2': EXPERIMENT / 'stratified/context_2.ubj',
}


def inputs():
    data = load_records(SOURCE)
    features, specs, _ = design_matrix(data)
    late = data.Date.ge(TEST_START)
    state = pd.read_csv(
        EXPERIMENT / 'stratified/留出期逐站SHAP.csv', float_precision='round_trip',
        parse_dates=['Date'],
    )
    pooled = pd.read_csv(
        ARCHIVE / '测试集逐站逐日预测.csv', float_precision='round_trip',
        parse_dates=['Date'],
    )
    heldout = data.loc[late].reset_index(drop=True)
    columns = [*KEYS, 'CPM', FEATURE]
    for archived in (state, pooled):
        pd.testing.assert_frame_equal(heldout[columns], archived[columns], rtol=1e-9)
    mask = state.state.eq(2)
    frame = heldout.loc[mask].reset_index(drop=True)
    x = features.loc[late, specs['weather_o3']].reset_index(drop=True)
    x = x.loc[mask].reset_index(drop=True)
    baseline = {'pooled': pooled.loc[mask, 'pred_weather_o3'], 'state2': state.loc[mask, 'prediction']}
    models = {}
    errors = {}
    for name, path in MODELS.items():
        model = xgb.Booster()
        model.load_model(path)
        model.set_param({'device': 'cpu', 'nthread': 2})
        assert model.feature_names == list(x.columns)
        prediction = model.predict(xgb.DMatrix(x, nthread=2))
        np.testing.assert_allclose(prediction, baseline[name], rtol=3e-5, atol=.002)
        errors[name] = float(np.max(np.abs(prediction - baseline[name])))
        models[name] = model
    assert len(heldout) == 7304 and len(frame) == 3097 and frame.Site.nunique() == 10
    return frame, x, models, errors


def local_differences(model, x, low, high):
    matrix_lo = x.assign(**{FEATURE: low.astype(np.float32)})
    matrix_hi = x.assign(**{FEATURE: high.astype(np.float32)})
    return (
        model.predict(xgb.DMatrix(matrix_hi, nthread=2)).astype(float)
        - model.predict(xgb.DMatrix(matrix_lo, nthread=2)).astype(float)
    )


def interval(vector):
    finite = np.isfinite(vector)
    if not finite.any():
        return np.nan, np.nan, 0
    lower, upper = np.percentile(vector[finite], [2.5, 97.5])
    return lower, upper, finite.sum()


def ale_table(frame, x, models, edges, layout, sensitivity):
    # Right-closed intervals are used, with the first interval including its lower boundary.
    bins = np.searchsorted(edges[1:-1], frame[FEATURE], side='left')
    width = np.diff(edges)
    size = len(width)
    locations, draws = date_replicates(frame)
    block_bin = locations * size + bins
    block_shape = (draws.shape[1], size)
    counts = np.bincount(block_bin, minlength=np.prod(block_shape)).reshape(block_shape)
    draw_counts = draws @ counts
    full_counts = counts.sum(axis=0)
    assert np.all(full_counts > 0) and full_counts.sum() == len(frame)
    bin_info = []
    for i in range(size):
        rows = frame.loc[bins == i]
        bin_info.append({
            'row_count': len(rows),
            'date_count': rows.Date.nunique(),
            'site_count': rows.Site.nunique(),
            'block_count': np.unique(locations[bins == i]).size,
            'winter_dates': rows.loc[rows.get_season.eq('冬季'), 'Date'].nunique(),
        })

    table = []
    contrasts = []
    slope_changes = []
    for model_name, model in models.items():
        difference = local_differences(model, x, edges[bins], edges[bins + 1])
        sums = np.bincount(block_bin, weights=difference, minlength=np.prod(block_shape)).reshape(block_shape)
        local = sums.sum(axis=0) / full_counts
        boot = np.divide(
            draws @ sums, draw_counts, out=np.full(draw_counts.shape, np.nan), where=draw_counts > 0,
        )
        accumulated = np.cumsum(local)
        center = np.average(accumulated, weights=full_counts)
        assert np.isclose(np.average(accumulated - center, weights=full_counts), 0)
        draw_accumulated = np.cumsum(boot, axis=1)
        draw_center = (draw_accumulated * draw_counts).sum(axis=1) / draw_counts.sum(axis=1)
        boot_ale = draw_accumulated - draw_center[:, None]
        for i in range(size):
            lo, hi, n = interval(boot[:, i])
            a_lo, a_hi, a_n = interval(boot_ale[:, i])
            info = bin_info[i]
            table.append({
                'model': model_name, 'sensitivity': sensitivity, 'layout': layout,
                'rh_lo_pct': edges[i], 'rh_hi_pct': edges[i + 1], **info,
                'support_30rows_10dates_4blocks': info['row_count'] >= 30 and info['date_count'] >= 10
                and info['block_count'] >= 4,
                'local_delta': local[i], 'local_q025': lo, 'local_q975': hi,
                'local_slope_per_rh_point': local[i] / width[i],
                'slope_q025': lo / width[i], 'slope_q975': hi / width[i],
                'ale_centered_upper_edge': accumulated[i] - center,
                'ale_q025': a_lo, 'ale_q975': a_hi,
                'valid_local_draws': n, 'valid_ale_draws': a_n,
            })

        if layout == 'candidate_anchored':
            windows = [(82, CANDIDATE), (85, CANDIDATE), (CANDIDATE, 92),
                       (CANDIDATE, 95), (92, 95), (95, 98)]
            for lower, upper in windows:
                selected = (edges[:-1] >= lower) & (edges[1:] <= upper)
                assert np.isclose(width[selected].sum(), upper - lower)
                lo, hi, n = interval(boot[:, selected].sum(axis=1))
                chosen = frame.loc[np.isin(bins, np.flatnonzero(selected))]
                contrasts.append({
                    'model': model_name, 'sensitivity': sensitivity,
                    'rh_lo_pct': lower, 'rh_hi_pct': upper,
                    'row_count': len(chosen), 'date_count': chosen.Date.nunique(),
                    'site_count': chosen.Site.nunique(),
                    'block_count': np.unique(locations[np.isin(bins, np.flatnonzero(selected))]).size,
                    'local_delta': local[selected].sum(), 'local_q025': lo, 'local_q975': hi,
                    'local_slope_per_rh_point': local[selected].sum() / (upper - lower),
                    'slope_q025': lo / (upper - lower), 'slope_q975': hi / (upper - lower),
                    'valid_local_draws': n,
                })
            for lower, upper in [(85, 92), (82, 95)]:
                before = (edges[:-1] >= lower) & (edges[1:] <= CANDIDATE)
                after = (edges[:-1] >= CANDIDATE) & (edges[1:] <= upper)
                before_slope = local[before].sum() / (CANDIDATE - lower)
                after_slope = local[after].sum() / (upper - CANDIDATE)
                draw_before = boot[:, before].sum(axis=1) / (CANDIDATE - lower)
                draw_after = boot[:, after].sum(axis=1) / (upper - CANDIDATE)
                lo, hi, n = interval(draw_after - draw_before)
                slope_changes.append({
                    'model': model_name, 'sensitivity': sensitivity, 'rh_lo_pct': lower,
                    'rh_break_pct': CANDIDATE, 'rh_hi_pct': upper, 'before_slope': before_slope,
                    'after_slope': after_slope, 'after_minus_before_slope': after_slope - before_slope,
                    'q025': lo, 'q975': hi, 'valid_draws': n,
                })
    return table, contrasts, slope_changes


def main():
    frame, x, models, errors = inputs()
    clean = frame[FEATURE].between(0, 100).to_numpy()
    rows = []
    windows = []
    slope_changes = []
    for sensitivity, mask in [('all_archived', np.ones(len(frame), dtype=bool)), ('only_0_to_100', clean)]:
        subset = frame.loc[mask].reset_index(drop=True)
        x_subset = x.loc[mask].reset_index(drop=True)
        rh = subset[FEATURE]
        layouts = {
            'equal_frequency_12': np.unique(np.quantile(rh, np.linspace(0, 1, 13))),
            'candidate_anchored': np.array([rh.min(), 45, 55, 65, 75, 82, 85,
                                            CANDIDATE, 92, 95, 98, rh.max()]),
        }
        for layout, edges in layouts.items():
            found, diagnostic, changes = ale_table(subset, x_subset, models, edges, layout, sensitivity)
            rows.extend(found)
            windows.extend(diagnostic)
            slope_changes.extend(changes)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(pd.DataFrame(rows), OUT / '情景2_相对湿度一阶ALE.csv')
    write_csv(pd.DataFrame(windows), OUT / '情景2_88.55附近ALE增量.csv')
    write_csv(pd.DataFrame(slope_changes), OUT / '情景2_88.55两侧ALE斜率差.csv')
    receipt = {
        'method': 'Apley-Zhu first-order finite-bin ALE (accumulate and center at empirical bin frequencies)',
        'citation': 'https://doi.org/10.1111/RSSB.12377',
        'model_prediction_check_max_abs_error_vs_archive': errors,
        'model_sha256': {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in MODELS.items()},
        'heldout_start': str(TEST_START.date()), 'heldout_end': str(frame.Date.max().date()),
        'state2_rows': len(frame), 'state2_dates': frame.Date.nunique(), 'state2_sites': frame.Site.nunique(),
        'outside_0_to_100_rows': int((~clean).sum()),
        'outside_0_to_100_dates': frame.loc[~clean, 'Date'].nunique(),
        'bootstrap': '2,000 season-year stratified 14-day block draws from held-out state 2; all station rows in a block resampled together; fixed fitted models, bins and labels.',
        'intervals': 'Pointwise percentile intervals; absent bins excluded per draw for increments, complete-bin draws only for accumulated effects.',
        'candidate_rh_pct': CANDIDATE,
        'purpose': 'Compare local fitted PM2.5 changes on either side of a prior RH SHAP attribution crossing; no ALE zero searched.',
    }
    (OUT / 'protocol.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')
    print(pd.DataFrame(slope_changes).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
