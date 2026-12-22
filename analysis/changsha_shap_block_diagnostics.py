"""Date-block intervals for fixed-model SHAP ranks and paired interactions."""

import numpy as np
import pandas as pd


SEASONS = ('春季', '夏季', '秋季', '冬季')
REFERENCE_MODEL = 'weather_o3'
MIN_INTERVAL_BLOCKS = 5
MIN_VALID_DRAW_FRACTION = .95
SEED = 20261106

# The saved grouped SHAP tables carry six observation fields before the attributions.
EXPORTED_RECORD_FIELDS = ('source_excel_row', 'Site', 'Date', 'get_season', 'CO3', 'Day_RH')


def _block_draws(test, block_days, repeats):
    if not isinstance(block_days, (int, np.integer)) or block_days < 1:
        raise ValueError('block_days must be a positive integer.')
    if not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError('repeats must be a positive integer.')
    dates = pd.to_datetime(test['Date']).reset_index(drop=True).dt.normalize()
    if dates.empty or dates.isna().any():
        raise ValueError('The test records must have complete calendar dates.')
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)

    months = dates.dt.month.to_numpy()
    season_index = ((months - 3) % 12) // 3
    seasons = np.asarray(SEASONS)[season_index]
    research_year = dates.dt.year.to_numpy() - (months < 3)
    if not np.array_equal(test['get_season'].to_numpy(), seasons):
        raise ValueError('get_season does not match Date.')
    if not np.array_equal(pd.to_numeric(test['custom_year']).to_numpy(), research_year):
        raise ValueError('custom_year must be the calendar year in which the March–February research year begins.')

    starts = pd.to_datetime({'year': research_year, 'month': 3 + 3 * season_index, 'day': 1})
    keys = pd.DataFrame({'year': research_year, 'season': seasons,
                         'block': (dates - starts).dt.days // block_days})
    groups = keys.groupby(['year', 'season', 'block'], sort=True)
    row_blocks = groups.ngroup().to_numpy(dtype=np.intp)
    blocks = groups.size().reset_index(name='n')

    # Draw multiplicities are equivalent to sampling whole blocks with replacement.
    # The same draws apply to every model, feature and cell, including empty cells.
    rng = np.random.default_rng(SEED + block_days)
    weights = np.zeros((repeats, len(blocks)), dtype=np.int64)
    for _, stratum in blocks.groupby(['year', 'season'], sort=True):
        columns = stratum.index.to_numpy()
        weights[:, columns] = rng.multinomial(len(columns), np.full(len(columns), 1 / len(columns)), size=repeats)
    return row_blocks, blocks['season'].to_numpy(), dates, weights


def _aligned_shap(test, frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or len(frame) != len(test):
        raise ValueError('Each SHAP frame must have unique columns and one row per test record.')
    if 'source_excel_row' in frame:
        keys = pd.Index(test['source_excel_row'])
        indexed = frame.set_index('source_excel_row')
        if not keys.is_unique or not indexed.index.is_unique or not keys.isin(indexed.index).all():
            raise ValueError('The SHAP frame and test records must have matching, unique source_excel_row keys.')
        frame = indexed.loc[keys].drop(columns=list(EXPORTED_RECORD_FIELDS[1:]), errors='ignore')

    values = frame.drop(columns='基准预测', errors='ignore')
    if values.empty:
        raise ValueError('A SHAP frame must have at least one attribution column.')
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise ValueError('SHAP attributions must be finite on every test record.')
    return values.columns.to_list(), array


def rank_bootstrap(test, shap_frames, block_days=14, repeats=2000):
    """Return overall and seasonal grouped mean-absolute SHAP and rank intervals.

    ``test`` supplies Date, get_season and custom_year. ``shap_frames`` maps
    model IDs to attribution tables in test row order or saved grouped SHAP
    tables with source_excel_row keys. Intervals condition on the fitted models.
    Tied importance values share the best tied rank.
    """
    row_blocks, block_seasons, dates, weights = _block_draws(test, block_days, repeats)
    row_counts = np.bincount(row_blocks, minlength=len(block_seasons))
    rows = []
    for model, frame in shap_frames.items():
        features, values = _aligned_shap(test, frame)
        sums = np.zeros((len(block_seasons), len(features)), dtype=float)
        np.add.at(sums, row_blocks, np.abs(values))
        for season in ('全部', *SEASONS):
            included = np.ones(len(block_seasons), dtype=bool) if season == '全部' else block_seasons == season
            block_count = int(included.sum())
            if block_count == 0:
                continue
            n = int(row_counts[included].sum())
            means = sums[included].sum(axis=0) / n
            ranks = pd.Series(means).rank(method='min', ascending=False).to_numpy(dtype=int)
            supported = block_count >= MIN_INTERVAL_BLOCKS
            lower = upper = rank_median = rank_lower = rank_upper = np.full(len(features), np.nan)
            if supported:
                selected_weights = weights[:, included]
                drawn_n = selected_weights @ row_counts[included]
                draws = (selected_weights @ sums[included]) / drawn_n[:, None]
                lower, upper = np.quantile(draws, [.025, .975], axis=0)
                drawn_ranks = pd.DataFrame(draws).rank(axis=1, method='min', ascending=False).to_numpy()
                rank_median = np.median(drawn_ranks, axis=0)
                rank_lower, rank_upper = np.quantile(drawn_ranks, [.025, .975], axis=0, method='nearest')

            n_dates = int(dates[included[row_blocks]].nunique())
            for index in np.argsort(ranks, kind='stable'):
                rows.append({'model': model, 'season': season, 'feature': features[index],
                             'rank': ranks[index], 'mean_abs_SHAP': means[index], 'n': n,
                             'n_dates': n_dates, 'n_blocks': block_count,
                             'mean_abs_SHAP_lo95': lower[index], 'mean_abs_SHAP_hi95': upper[index],
                             'rank_bootstrap_median': rank_median[index],
                             'rank_bootstrap_lo95': rank_lower[index], 'rank_bootstrap_hi95': rank_upper[index],
                             'valid_draws': repeats, 'valid_draw_fraction': 1.,
                             'interval_supported': supported, 'block_days': block_days, 'repeats': repeats})
    return pd.DataFrame(rows)


def paired_cell_bootstrap(test, interaction_columns, block_days=14, repeats=2000):
    """Return cell means and paired differences on identical test rows and draws.

    ``test`` supplies Date, get_season, custom_year and positive integer bins
    rh_bin and o3_bin. The grid includes empty cells up to each axis's maximum
    bin. ``interaction_columns`` maps model IDs to finite, already doubled
    pair-interaction columns, including weather_o3 as the reference. A paired
    difference is the sensitivity-model mean minus the reference-model mean.
    Empty draws are tracked. Intervals require at least five occupied blocks
    and at least 95% nonempty draws. The point means are retained for sparse cells.
    """
    row_blocks, block_seasons, dates, weights = _block_draws(test, block_days, repeats)
    bins = test[['rh_bin', 'o3_bin']].to_numpy(dtype=float)
    if not (np.isfinite(bins).all() and (bins >= 1).all() and (bins == np.floor(bins)).all()):
        raise ValueError('rh_bin and o3_bin must contain positive integers.')
    if REFERENCE_MODEL not in interaction_columns:
        raise ValueError(f'interaction_columns must include the reference model {REFERENCE_MODEL}.')
    models = list(interaction_columns)
    values = test[list(interaction_columns.values())].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('All models must have finite interactions on the same test records.')
    reference_index = models.index(REFERENCE_MODEL)
    rh_count, o3_count = bins.max(axis=0).astype(int)
    n_cells = rh_count * o3_count
    indices = bins.astype(int) - 1
    row_cells = indices[:, 0] * o3_count + indices[:, 1]

    block_counts = np.zeros((len(block_seasons), n_cells), dtype=np.int64)
    block_sums = np.zeros((len(block_seasons), n_cells, len(models)), dtype=float)
    np.add.at(block_counts, (row_blocks, row_cells), 1)
    np.add.at(block_sums, (row_blocks, row_cells), values)
    date_cells = pd.DataFrame({'date': dates, 'cell': row_cells})
    rows = []
    for season in ('全部', *SEASONS):
        included = np.ones(len(block_seasons), dtype=bool) if season == '全部' else block_seasons == season
        if not included.any():
            continue
        selected_weights = weights[:, included]
        selected_counts = block_counts[included]
        selected_sums = block_sums[included]
        counts = selected_counts.sum(axis=0)
        sums = selected_sums.sum(axis=0)
        occupied_blocks = np.count_nonzero(selected_counts, axis=0)
        unique_dates = date_cells.loc[included[row_blocks]].drop_duplicates()
        date_counts = np.bincount(unique_dates['cell'], minlength=n_cells)
        drawn_counts = selected_weights @ selected_counts
        drawn_sums = (selected_weights @ selected_sums.reshape(len(selected_counts), -1)).reshape(repeats, n_cells, len(models))

        for cell in range(n_cells):
            rh, o3 = divmod(cell, o3_count)
            n = int(counts[cell])
            means = sums[cell] / n if n else np.full(len(models), np.nan)
            valid = drawn_counts[:, cell] > 0
            valid_draws = int(valid.sum())
            valid_fraction = valid_draws / repeats
            supported = occupied_blocks[cell] >= MIN_INTERVAL_BLOCKS and valid_fraction >= MIN_VALID_DRAW_FRACTION
            lower = upper = delta_lower = delta_upper = np.full(len(models), np.nan)
            if supported:
                draw_means = drawn_sums[valid, cell, :] / drawn_counts[valid, cell, None]
                lower, upper = np.quantile(draw_means, [.025, .975], axis=0)
                paired = draw_means - draw_means[:, [reference_index]]
                delta_lower, delta_upper = np.quantile(paired, [.025, .975], axis=0)

            for index, model in enumerate(models):
                contrast = index != reference_index
                rows.append({'model': model, 'season': season, 'rh_bin': rh + 1, 'o3_bin': o3 + 1,
                             'n_station_days': n, 'n_dates': int(date_counts[cell]),
                             'n_blocks': int(occupied_blocks[cell]), 'mean_pair_SHAP': means[index],
                             'mean_pair_SHAP_lo95': lower[index], 'mean_pair_SHAP_hi95': upper[index],
                             'delta_vs_weather_o3': means[index] - means[reference_index] if contrast else np.nan,
                             'delta_lo95': delta_lower[index] if contrast else np.nan,
                             'delta_hi95': delta_upper[index] if contrast else np.nan,
                             'valid_draws': valid_draws, 'valid_draw_fraction': valid_fraction,
                             'interval_supported': bool(supported), 'block_days': block_days, 'repeats': repeats})
    return pd.DataFrame(rows)
