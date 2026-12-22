"""Compare measured PM2.5 in the fixed Changsha RH windows."""

import argparse
import hashlib
import json

from model_changsha_pm25_ozone import ROOT, SOURCE, TEST_START, np, pd, write_csv
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, t

BASE = ROOT / 'outputs/changsha_four_states_threshold_20261130'
OUT = BASE / 'followup_dec02/observed'
STATES = BASE / '四情景_逐站点日分组.csv'
WINDOWS = BASE / 'followup/season_site/湿度过零点_固定窗口定义.csv'
IDS = ['source_excel_row', 'Site', 'Date']
STRATA = ['Site', 'get_season', 'custom_year']
WEATHER = ['Day_SSR', 'Day_T2m', 'CO3', 'VC10']
ANCHOR = pd.Timestamp('2023-03-01')
PRIMARY = '固定窗口_主匹配'
STRICT_RH = '剔除RH大于100_主匹配'
LOOSER = '固定窗口_放宽天气卡尺'


def read(all_better_dispersion):
    states = pd.read_csv(STATES, parse_dates=['Date'], float_precision='round_trip')
    source = pd.read_csv(SOURCE, usecols=IDS + ['CPM', 'Day_T2m', 'Day_TP'],
                         parse_dates=['Date'], float_precision='round_trip')
    data = states.merge(source, on=IDS, validate='1:1', suffixes=('', '_verified'))
    assert len(data) == len(states) == len(source) and data.CPM.eq(data.CPM_verified).all()
    bounds = pd.read_csv(WINDOWS).iloc[0]
    assert np.isfinite(data[['CPM', 'Day_RH', *WEATHER]]).all().all()
    state_codes = [1, 2] if all_better_dispersion else [2]
    state = data.loc[data.state.isin(state_codes)].sort_values(['Site', 'Date']).reset_index(drop=True)
    # Keep the original training scale fixed across both samples.
    train = data.loc[data.state.eq(2) & data.Date.lt(TEST_START)]
    held = state.loc[state.Date.ge(TEST_START)].copy()
    if all_better_dispersion:
        assert held.state.value_counts().to_dict() == {2: 3097, 1: 742}
    else:
        assert len(held) == 3097 and held.Date.nunique() == 357
    held['rh_high'] = np.select([
        held.Day_RH.between(bounds.left_rh_low, bounds.left_rh_high),
        held.Day_RH.between(bounds.right_rh_low, bounds.right_rh_high),
    ], [0.0, 1.0], default=np.nan)
    selected = held.loc[held.rh_high.notna()].copy()
    return held, train, selected, bounds


def describe(sample):
    rows = []
    for columns in [['rh_high'], ['rh_high', 'get_season'], ['rh_high', 'custom_year']]:
        for _, records in sample.groupby(columns):
            daily = records.groupby('Date').CPM.mean()
            rows.append({
                'rh_high': int(records.rh_high.iat[0]),
                'season': records.get_season.iat[0] if 'get_season' in columns else '合计',
                'study_year': records.custom_year.iat[0] if 'custom_year' in columns else '合计',
                'records': len(records), 'dates': len(daily), 'sites': records.Site.nunique(),
                'rh_min': records.Day_RH.min(), 'rh_max': records.Day_RH.max(),
                'pm_row_mean': records.CPM.mean(), 'pm_date_equal_weight_mean': daily.mean(),
                'pm_row_median': records.CPM.median(),
                **{f'{field}_mean': records[field].mean() for field in WEATHER},
            })
    return pd.DataFrame(rows)


def match(sample, scale, max_iqr, max_rms, max_days=45):
    pairs, support = [], []
    for key, rows in sample.groupby(STRATA):
        high = rows.loc[rows.rh_high.eq(1)].sort_values('Date')
        mid = rows.loc[rows.rh_high.eq(0)].sort_values('Date')
        support.append({
            **dict(zip(STRATA, key)), 'high_rows': len(high), 'mid_rows': len(mid),
            'eligible_high_rows': 0, 'matched_high_rows': 0,
        })
        if high.empty or mid.empty:
            continue
        deltas = high[WEATHER].to_numpy()[:, None, :] - mid[WEATHER].to_numpy()[None, :, :]
        standardized = deltas / scale.to_numpy()
        distance = np.sqrt(np.mean(np.square(standardized), axis=2))
        days = np.abs((high.Date.to_numpy()[:, None] - mid.Date.to_numpy()[None, :])
                      .astype('timedelta64[D]').astype(int))
        eligible = ((np.abs(standardized).max(axis=2) <= max_iqr)
                    & (distance <= max_rms) & (days <= max_days))
        support[-1]['eligible_high_rows'] = int(eligible.any(axis=1).sum())
        # A dummy has the cost of more than all eligible pair distances combined.
        # The assignment maximizes matched rows, then minimizes combined distance.
        unmatched = len(high) + len(mid) + 1
        real = np.where(eligible, distance + .05 * days / max_days, unmatched ** 2)
        dummy = np.full((len(high), len(high)), unmatched, dtype=float)
        high_indices, assigned = linear_sum_assignment(np.concatenate([real, dummy], axis=1))
        chosen = assigned < len(mid)
        i, j = high_indices[chosen], assigned[chosen]
        assert eligible[i, j].all()
        support[-1]['matched_high_rows'] = len(i)
        for x, y in zip(i, j):
            first, second = high.iloc[x], mid.iloc[y]
            pair = {
                **dict(zip(STRATA, key)), 'high_date': first.Date, 'mid_date': second.Date,
                'high_excel_row': first.source_excel_row, 'mid_excel_row': second.source_excel_row,
                'date_gap_days': days[x, y], 'weather_rms_iqr': distance[x, y],
                'pm_high_rh_minus_mid_rh': first.CPM - second.CPM,
            }
            for field in ['CPM', 'Day_RH', *WEATHER]:
                pair[f'high_{field}'] = first[field]
                pair[f'mid_{field}'] = second[field]
            pairs.append(pair)
    pairs = pd.DataFrame(pairs)
    assert pairs.empty or not pairs[['high_excel_row', 'mid_excel_row']].apply(
        lambda column: column.duplicated().any()).any()
    return pairs, pd.DataFrame(support)


def block_ids(dates, block_days):
    return ((dates - ANCHOR).dt.days // block_days).astype(int)


def endpoint_components(pairs, block_days):
    high = block_ids(pairs.high_date, block_days)
    mid = block_ids(pairs.mid_date, block_days)
    connected = {k: k for k in set(high) | set(mid)}

    def root(block):
        while connected[block] != block:
            block = connected[block]
        return block

    for left, right in zip(high, mid):
        connected[root(left)] = root(right)
    return high.map(root)


def pair_summary(pairs, support, block_days=14):
    summary = {
        'pairs': len(pairs), 'high_rows_in_windows': int(support.high_rows.sum()),
        'mid_rows_in_windows': int(support.mid_rows.sum()),
        'high_rows_with_eligible_match': int(support.eligible_high_rows.sum()),
        'dates_high': pairs.high_date.nunique() if len(pairs) else 0,
        'dates_mid': pairs.mid_date.nunique() if len(pairs) else 0,
    }
    if len(pairs) == 0:
        return summary
    difference = pairs.pm_high_rh_minus_mid_rh
    components = endpoint_components(pairs, block_days)
    component_sizes = components.value_counts()
    effective = float(component_sizes.sum() ** 2 / component_sizes.pow(2).sum())
    summary.update({
        'high_mean_pm': pairs.high_CPM.mean(), 'mid_mean_pm': pairs.mid_CPM.mean(),
        'difference_mean': difference.mean(), 'difference_median': difference.median(),
        'difference_equal_high_date_weight': pairs.groupby('high_date').pm_high_rh_minus_mid_rh.mean().mean(),
        'mean_gap_days': pairs.date_gap_days.mean(), 'median_gap_days': pairs.date_gap_days.median(),
        'dates_total': pd.concat([pairs.high_date, pairs.mid_date]).nunique(),
        'sites': pairs.Site.nunique(), 'median_rms_iqr': pairs.weather_rms_iqr.median(),
        'dependence_block_days': block_days,
        'endpoint_block_components': len(component_sizes), 'effective_components': effective,
        'largest_component_n': int(component_sizes.max()), 'ci_low': np.nan, 'ci_high': np.nan,
    })
    if len(component_sizes) >= 10 and effective >= 8:
        sums = (difference - difference.mean()).groupby(components).sum()
        clusters = len(component_sizes)
        se = np.sqrt((clusters / (clusters - 1)) * np.square(sums).sum()) / len(difference)
        margin = t.ppf(.975, clusters - 1) * se
        summary['ci_low'] = difference.mean() - margin
        summary['ci_high'] = difference.mean() + margin
    return summary


def balances(sample, pairs, scale):
    high = sample.loc[sample.rh_high.eq(1)]
    mid = sample.loc[sample.rh_high.eq(0)]
    return [
        {
            'variable': field, 'training_iqr': scale[field],
            'unmatched_high_minus_mid_over_training_iqr': (high[field].mean() - mid[field].mean()) / scale[field],
            'matched_high_minus_mid_over_training_iqr': (
                (pairs[f'high_{field}'] - pairs[f'mid_{field}']).mean() / scale[field] if len(pairs) else np.nan
            ),
        }
        for field in WEATHER
    ]


def adjusted_association(sample, scale, block_days, include_precipitation=False):
    # Compare only strata with both RH windows represented. Residualize against
    # site by season by study-year intercepts via within-stratum demeaning.
    complete = sample.groupby(STRATA).rh_high.transform('nunique').eq(2)
    subset = sample.loc[complete].copy()
    weather = subset[WEATHER].divide(scale)
    if include_precipitation:
        weather['log_precipitation'] = subset.log_precipitation
    design = weather.assign(
        rh_high=subset.rh_high, time_days=(subset.Date - ANCHOR).dt.days, pm=subset.CPM
    )
    center = design - design.groupby([subset[field] for field in STRATA]).transform('mean')
    controls = center[[*weather.columns, 'time_days']].to_numpy()
    y = center.pm.to_numpy()
    flag = center.rh_high.to_numpy()
    # Frisch-Waugh-Lovell estimates the RH contrast and its cluster score
    # while the nuisance coefficients and intercepts use the same sample.
    nuisance = np.linalg.lstsq(controls, np.column_stack([flag, y]), rcond=None)[0]
    contrast, residual_y = (np.column_stack([flag, y]) - controls @ nuisance).T
    information = contrast @ contrast
    estimate = (contrast @ residual_y) / information
    error = residual_y - contrast * estimate
    scores = pd.Series(contrast * error, index=subset.index)
    blocks = block_ids(subset.Date, block_days)
    cluster_scores = scores.groupby(blocks).sum()
    clusters = len(cluster_scores)
    strata = subset.groupby(STRATA).ngroups
    model_rank = strata + np.linalg.matrix_rank(controls) + 1
    n = len(subset)
    correction = clusters / (clusters - 1) * (n - 1) / (n - model_rank)
    standard_error = np.sqrt(correction * np.square(cluster_scores).sum()) / information
    margin = t.ppf(.975, clusters - 1) * standard_error
    return {
        'records': n, 'high_records': int(subset.rh_high.sum()), 'dates': subset.Date.nunique(), 'strata': strata,
        'high_dates': subset.loc[subset.rh_high.eq(1), 'Date'].nunique(),
        'mid_dates': subset.loc[subset.rh_high.eq(0), 'Date'].nunique(),
        'block_days': block_days, 'clusters': clusters, 'estimate_high_minus_mid': estimate,
        'ci_low': estimate - margin, 'ci_high': estimate + margin,
    }


def correlations(held, window):
    output = []
    for label, frame in [('整个留出期情景', held), ('仅两个固定窗口', window)]:
        for resolution, records in [('站点日', frame), ('日期等权', frame.groupby('Date').mean(numeric_only=True))]:
            for field in [*WEATHER, 'CPM']:
                output.append({
                    'sample': label, 'resolution': resolution, 'n': len(records),
                    'pair_with_rh': field, 'spearman_rho': spearmanr(records.Day_RH, records[field]).statistic,
                })
    return pd.DataFrame(output)


def precipitation_sensitivity(held, train, sample, scale, out):
    rainfall = train.Day_TP
    assert np.isfinite(rainfall).all() and rainfall.ge(0).all()
    assert np.isfinite(held.Day_TP).all() and held.Day_TP.ge(0).all()
    reference = rainfall.loc[rainfall.gt(0)].median()
    assert reference > 0
    augmented = sample.assign(log_precipitation=np.log1p(sample.Day_TP / reference))
    results = []
    for label, records in [('固定窗口', augmented), ('剔除RH大于100', augmented.loc[augmented.Day_RH.le(100)])]:
        for block_days in [14, 7, 28]:
            results.append({'comparison': label, 'precip_transform': 'log1p(Day_TP / reference)',
                            'precip_reference_state2_training_median_positive': reference,
                            **adjusted_association(records, scale, block_days, include_precipitation=True)})
    write_csv(pd.DataFrame(results), out / '实测PM_协变量调整关联_加入降水.csv')
    support = []
    for label, records in [('全部扩散较好留出期', held), ('中湿窗口', sample.loc[sample.rh_high.eq(0)]),
                           ('高湿窗口', sample.loc[sample.rh_high.eq(1)])]:
        dry = records.loc[records.Day_TP.eq(0)]
        support.append({'sample': label, 'records': len(records), 'dates': records.Date.nunique(),
                        'zero_precip_records': len(dry), 'zero_precip_dates': dry.Date.nunique(),
                        'precip_min': records.Day_TP.min(), 'precip_median': records.Day_TP.median(),
                        'precip_max': records.Day_TP.max(), 'precip_mean': records.Day_TP.mean()})
    write_csv(pd.DataFrame(support), out / '固定湿度窗口_降水观测支撑.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-better-dispersion', action='store_true')
    parser.add_argument('--check-precipitation', action='store_true',
                        help='write only the additional precipitation sensitivity tables')
    options = parser.parse_args()
    use_both = options.all_better_dispersion
    if options.check_precipitation and not use_both:
        parser.error('--check-precipitation requires --all-better-dispersion')
    held, train, windows, bounds = read(use_both)
    out = OUT / 'all_better_dispersion' if use_both else OUT
    out.mkdir(parents=True, exist_ok=True)
    scale = train[WEATHER].quantile(.75) - train[WEATHER].quantile(.25)
    assert (scale > 0).all()
    if options.check_precipitation:
        precipitation_sensitivity(held, train, windows, scale, out)
        return
    clipped = windows.loc[windows.Day_RH.le(100)]
    if not use_both:
        assert len(windows) == 950 and len(clipped) == 941
    write_csv(describe(windows), out / '实测PM_固定湿度窗口样本.csv')
    write_csv(correlations(held, windows), out / '湿度与实测及天气_Spearman描述.csv')

    summaries, comparison, adjusted = [], [], []
    for mode, sample, max_iqr, max_rms in [
        (PRIMARY, windows, .75, .60), (STRICT_RH, clipped, .75, .60), (LOOSER, windows, 1., .80)
    ]:
        pairs, support = match(sample, scale, max_iqr, max_rms)
        summary = pair_summary(pairs, support)
        summaries.append({'comparison': mode, 'max_weather_iqr': max_iqr,
                          'max_joint_rms': max_rms, 'max_date_gap_days': 45, **summary})
        comparison.extend({'comparison': mode, **row} for row in balances(sample, pairs, scale))
        if mode == PRIMARY:
            write_csv(pairs, out / '实测PM_固定窗口匹配逐对.csv')
            write_csv(support, out / '实测PM_逐站季年匹配支撑.csv')
            if not pairs.empty:
                by_season = []
                for season, season_pairs in pairs.groupby('get_season'):
                    by_season.append({'season': season, **pair_summary(
                        season_pairs, support.loc[support.get_season.eq(season)])})
                write_csv(pd.DataFrame(by_season), out / '实测PM_固定窗口匹配逐季.csv')

    for mode, sample in [('固定窗口', windows), ('剔除RH大于100', clipped)]:
        for block_days in [14, 7, 28]:
            adjusted.append({'comparison': mode, **adjusted_association(sample, scale, block_days)})
    write_csv(pd.DataFrame(summaries), out / '实测PM_固定窗口匹配汇总.csv')
    write_csv(pd.DataFrame(comparison), out / '实测PM_匹配前后天气平衡.csv')
    write_csv(pd.DataFrame(adjusted), out / '实测PM_协变量调整关联.csv')
    metadata = {
        'input_sha256': {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [SOURCE, STATES, WINDOWS]
        },
        'study_years': sorted(int(year) for year in held.custom_year.unique()),
        'held_state_codes': sorted(int(state) for state in held.state.unique()),
        'held_n': len(held), 'held_dates': held.Date.nunique(),
        'rh_windows_pct': {
            'mid': [bounds.left_rh_low, bounds.left_rh_high],
            'high': [bounds.right_rh_low, bounds.right_rh_high],
        },
        'greater_100_n': len(windows) - len(clipped),
        'greater_100_dates': [date.strftime('%Y-%m-%d') for date in windows.loc[windows.Day_RH.gt(100), 'Date'].unique()],
        'matching': '同站、同季、同季节年，45日以内。一对一无放回，先最大化配对数，再最小化天气标准化RMS与轻量日期距离。天气尺度用训练期情景2的四分位距。',
        'adjustment': '同站同季同季节年固定截距、线性日期与四项气象/污染共变量，仅共同支撑分层，两窗口逐站点日拟合。95%区间按日历块聚类。',
        'scope': ('合并扩散较好的情景1与情景2，按通风条件筛选，包含两种实测PM水平。'
                  if use_both else '按实测PM选出的扩散较好且浓度偏低情景。仅比较该情景的实测PM关联。'),
    }
    (out / '实测PM_固定窗口方法及来源.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
