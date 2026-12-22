"""Fixed-bin SHAP zero crossings and their bootstrap matching diagnostics."""

import numpy as np
import pandas as pd


THRESHOLD_COLUMNS = [
    'candidate_id', 'root_kind', 'direction', 'threshold', 'zero_left', 'zero_right',
    'window_left', 'window_right', 'window_right_closed', 'matched', 'total',
    'match_fraction', 'bootstrap_median', 'lo95', 'hi95', 'reportable', 'anchor_id_20',
]
MATCH_COLUMNS = ['draw', 'candidate_id', 'matched_value', 'reason']


def _vector(values, name, length=None):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not array.size or (length is not None and len(array) != length):
        raise ValueError(f'{name} must be a nonempty vector of the expected length.')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must contain finite values.')
    return array


def _crossings(x, y):
    """Return sign reversals within contiguous supported runs of knots."""
    positions = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    runs = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    roots = []
    for run in runs:
        nonzero = run[y[run] != 0]
        for left, right in zip(nonzero[:-1], nonzero[1:]):
            if np.signbit(y[left]) == np.signbit(y[right]):
                continue
            direction = 'negative_to_positive' if y[left] < 0 else 'positive_to_negative'
            if right == left + 1:
                fraction = y[left] / (y[left] - y[right])
                threshold = x[left] + (x[right] - x[left]) * fraction
                zero_left = zero_right = threshold
                kind = 'linear'
            elif right == left + 2:
                threshold = zero_left = zero_right = x[left + 1]
                kind = 'exact_zero'
            else:
                threshold = np.nan
                zero_left, zero_right = x[left + 1], x[right - 1]
                kind = 'zero_plateau'
            roots.append({
                'root_kind': kind, 'direction': direction, 'threshold': threshold,
                'zero_left': zero_left, 'zero_right': zero_right,
                'window_left': x[max(run[0], left - 1)],
                'window_right': x[min(run[-1], right + 1)],
                'window_right_closed': True,
            })
    return roots


def _separate_windows(candidates):
    for left, right in zip(candidates, candidates[1:]):
        if left['window_right'] >= right['window_left']:
            # For a zero interval, use its nearest endpoint as the separator anchor.
            middle = (left['zero_right'] + right['zero_left']) / 2
            left['window_right'] = min(left['window_right'], middle)
            right['window_left'] = max(right['window_left'], middle)
            if left['window_right'] == right['window_left']:
                left['window_right_closed'] = False


def _in_window(root, window):
    if root['zero_right'] < window['window_left']:
        return False
    end = window['window_right']
    return root['zero_left'] < end or (window['window_right_closed'] and root['zero_left'] == end)


def zero_crossing_diagnostics(
    train_values, test, test_values, baseline, bootstrap,
    n_bins=20, min_records=30, min_dates=10, min_match_fraction=.8, reference_windows=None,
):
    """Return knots, candidate thresholds, per-draw matches, and draw counts.

    Test vectors and B×N SHAP draws follow the row order of ``test`` with Date.
    The training quantiles define fixed bins with open tails and right-closed
    internal intervals. Repeated cuts and cuts at training extrema are removed.
    A draw needs finite SHAP values for every test row of a supported bin to
    contribute its median. The knot table records per-bin valid-draw counts.

    An isolated exact zero needs opposite signs on both sides. A sign-changing
    zero plateau is recorded as an interval without a single threshold. A point
    is matched only when exactly one crossing in its fixed window is a point of
    the original direction. The 95% interval uses only those matched draws, and
    the match fraction uses every supplied draw as its denominator.

    With reference_windows, compare bin resolutions using the same physical
    windows. Each reference window must contain one same-direction point on
    the current original curve before matching its bootstrap draws.
    """
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError('n_bins must be an integer of at least two.')
    if any(not isinstance(value, (int, np.integer)) or value < 1 for value in (min_records, min_dates)):
        raise ValueError('min_records and min_dates must be positive integers.')
    if not 0 < min_match_fraction <= 1:
        raise ValueError('min_match_fraction must be in (0, 1].')

    n = len(test)
    train = _vector(train_values, 'train_values')
    feature = _vector(test_values, 'test_values', n)
    point = _vector(baseline, 'baseline', n)
    values = np.asarray(bootstrap, dtype=float)
    if values.ndim != 2 or values.shape[1] != n or values.shape[0] == 0:
        raise ValueError('bootstrap must be a nonempty B×N matrix in test row order.')
    dates = pd.to_datetime(test['Date']).reset_index(drop=True).dt.normalize()
    if dates.isna().any():
        raise ValueError('All test dates must be present.')

    train_min, train_max = float(train.min()), float(train.max())
    cuts = np.unique(np.quantile(train, np.arange(1, n_bins) / n_bins))
    cuts = cuts[(cuts > train_min) & (cuts < train_max)]
    edges = np.r_[-np.inf, cuts, np.inf]
    assigned = np.searchsorted(cuts, feature, side='left')
    outside_training = (feature < train_min) | (feature > train_max)
    total_draws = len(values)
    curves = np.full((total_draws, len(edges) - 1), np.nan)
    knot_rows = []
    for index in range(curves.shape[1]):
        mask = assigned == index
        count = int(mask.sum())
        days = int(dates[mask].nunique())
        supported = count >= min_records and days >= min_dates
        x = float(np.median(feature[mask])) if count else np.nan
        y = float(np.median(point[mask])) if supported else np.nan
        lower = median = upper = np.nan
        valid_draws = 0
        if supported:
            cell_values = values[:, mask]
            valid = np.isfinite(cell_values).all(axis=1)
            valid_draws = int(valid.sum())
            if valid_draws:
                curves[valid, index] = np.median(cell_values[valid], axis=1)
                lower, median, upper = np.quantile(curves[valid, index], [.025, .5, .975])
        knot_rows.append({
            'bin': index + 1, 'bin_left': edges[index], 'bin_right': edges[index + 1],
            'n_records': count, 'n_dates': days, 'supported': supported, 'x_median': x,
            'baseline_median': y, 'bootstrap_median': median, 'bootstrap_lo95': lower,
            'bootstrap_hi95': upper, 'bootstrap_valid_draws': valid_draws,
            'n_outside_training_range': int(np.count_nonzero(mask & outside_training)),
        })
    knots = pd.DataFrame(knot_rows)
    knots.attrs.update(training_min=train_min, training_max=train_max,
                       requested_bins=int(n_bins), effective_bins=len(knots))

    x = knots['x_median'].to_numpy()
    candidates = _crossings(x, knots['baseline_median'].to_numpy())
    if reference_windows is None:
        _separate_windows(candidates)
        for candidate in candidates:
            candidate['anchor_id_20'] = np.nan
    else:
        linked = []
        for window in reference_windows.to_dict('records'):
            if window['root_kind'] == 'zero_plateau':
                continue
            inside = [candidate for candidate in candidates if _in_window(candidate, window)]
            if len(inside) != 1:
                continue
            root = inside[0]
            if root['root_kind'] == 'zero_plateau' or root['direction'] != window['direction']:
                continue
            linked.append({**root, 'window_left': window['window_left'], 'window_right': window['window_right'],
                           'window_right_closed': window['window_right_closed'], 'anchor_id_20': window['candidate_id']})
        candidates = linked
    point_candidate_count = sum(candidate['root_kind'] != 'zero_plateau' for candidate in candidates)
    matched_values = [[] for _ in candidates]
    match_rows, draw_rows = [], []
    for draw_index, curve in enumerate(curves, 1):
        roots = _crossings(x, curve)
        point_roots = {index for index, root in enumerate(roots) if root['root_kind'] != 'zero_plateau'}
        finite = np.isfinite(curve)
        has_segment = bool(np.any(finite[:-1] & finite[1:]))
        covered_roots = set()
        matches = 0
        for index, candidate in enumerate(candidates):
            in_window = [number for number, root in enumerate(roots) if _in_window(root, candidate)]
            covered_roots.update(in_window)
            matched_value = np.nan
            if candidate['root_kind'] == 'zero_plateau':
                reason = 'baseline_zero_plateau'
            elif not in_window:
                reason = 'no_crossing_in_window' if has_segment else 'no_supported_segment'
            elif len(in_window) > 1:
                reason = 'multiple_crossings_in_window'
            else:
                root = roots[in_window[0]]
                if root['root_kind'] == 'zero_plateau':
                    reason = 'draw_zero_plateau'
                elif root['direction'] != candidate['direction']:
                    reason = 'direction_mismatch'
                else:
                    reason = 'matched'
                    matched_value = root['threshold']
                    matched_values[index].append(matched_value)
                    matches += 1
            match_rows.append({'draw': draw_index, 'candidate_id': index + 1,
                               'matched_value': matched_value, 'reason': reason})
        draw_rows.append({
            'draw': draw_index, 'n_finite_knots': int(finite.sum()),
            'n_point_roots': len(point_roots), 'n_zero_plateaus': len(roots) - len(point_roots),
            'n_matched': matches, 'n_missing_candidates': point_candidate_count - matches,
            'n_unmatched_point_roots': len(point_roots) - matches,
            'n_new_point_roots_outside_windows': len(point_roots - covered_roots),
        })

    threshold_rows = []
    for index, (candidate, matched) in enumerate(zip(candidates, matched_values), 1):
        lower = median = upper = np.nan
        if matched:
            lower, median, upper = np.quantile(matched, [.025, .5, .975])
        fraction = len(matched) / total_draws
        threshold_rows.append({
            'candidate_id': index, **candidate, 'matched': len(matched), 'total': total_draws,
            'match_fraction': fraction, 'bootstrap_median': median, 'lo95': lower, 'hi95': upper,
            'reportable': bool(matched) and fraction >= min_match_fraction,
        })
    return (
        knots, pd.DataFrame(threshold_rows, columns=THRESHOLD_COLUMNS),
        pd.DataFrame(match_rows, columns=MATCH_COLUMNS), pd.DataFrame(draw_rows),
    )
