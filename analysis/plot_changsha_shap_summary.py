"""Plot grouped TreeSHAP contributions for Changsha station-day records."""

from model_changsha_pm25_ozone import FEATURE_GROUPS
from met_benchmark_common import style

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, MultipleLocator


def _swarm_offsets(values, limits):
    """Stack points alternately above and below each row within fixed-width bins."""
    bins = np.floor(160 * (values - limits[0]) / (limits[1] - limits[0])).astype(int)
    order = np.argsort(bins, kind='stable')
    sorted_bins = bins[order]
    starts = np.flatnonzero(np.r_[True, sorted_bins[1:] != sorted_bins[:-1]])
    counts = np.diff(np.r_[starts, len(values)])
    layers = np.arange(len(values)) - np.repeat(starts, counts)
    offsets = np.empty(len(values))
    offsets[order] = ((layers + 1) // 2) * np.where(layers % 2, 1, -1)
    return 0.35 * offsets / max(np.abs(offsets).max(), 1)


def summary_figure(test, shap_values, test_features, *, sample_role='holdout'):
    """Return the 15-group summary for a holdout or a full-period fit."""
    if sample_role not in ('holdout', 'full_fit'):
        raise ValueError("sample_role must be 'holdout' or 'full_fit'.")
    full_fit = sample_role == 'full_fit'
    keys = ['source_excel_row', 'Site', 'Date']
    expected_keys = test[keys].reset_index(drop=True)
    actual_keys = shap_values[keys].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        expected_keys.assign(Date=pd.to_datetime(expected_keys.Date)),
        actual_keys.assign(Date=pd.to_datetime(actual_keys.Date)),
        check_exact=True,
    )
    if test.empty or not test_features.index.equals(test.index):
        raise ValueError('Expected nonempty records with a design matrix aligned by row.')

    groups = {**FEATURE_GROUPS, '站点': [], 'O₃': ['CO3']}
    contributions = shap_values[list(groups)]
    values = contributions.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('SHAP contributions must be finite.')
    importance = contributions.abs().mean().sort_values(ascending=False, kind='stable')
    lower, upper = min(values.min(), 0), max(values.max(), 0)
    margin = max(0.035 * (upper - lower), 0.05)
    limits = lower - margin, upper + margin
    # The same seeded ordering is used in every row so tied bins do not follow calendar order.
    order = np.random.default_rng(20261106).permutation(len(test))
    marker_scale = min(1, 7500 / len(test))
    marker_size = max(1.4, 4.2 * marker_scale**0.42)
    marker_alpha = max(0.29, 0.66 * marker_scale**0.32)

    style()
    fig = plt.figure(figsize=(11.7, 8.3))
    grid = fig.add_gridspec(1, 2, left=0.183, right=0.945, bottom=0.208, top=0.853,
                            wspace=0.08, width_ratios=[9.6, 1.34])
    ax = fig.add_subplot(grid[0])
    stats = fig.add_subplot(grid[1], sharey=ax)
    colormap = LinearSegmentedColormap.from_list('feature_blue_red', ['#1454a3', '#d1ccdf', '#b21835'])
    norm = Normalize(0, 1)

    ax.set_xlim(limits)
    ax.set_ylim(len(importance) - 0.4, -0.6)
    ax.set_yticks(np.arange(len(importance)), importance.index, fontsize=10.8)
    ax.tick_params(axis='y', length=0, pad=9)
    ax.tick_params(axis='x', labelsize=10, length=4, color='#555555')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12) if full_fit else MultipleLocator(10))
    ax.grid(axis='y', color='#dddddd', linestyle=':', linewidth=0.64, zorder=0)
    ax.axvline(0, color='#656565', linewidth=0.8, zorder=1)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#696969')
    ax.set_xlabel('SHAP 值（CPM 原表量纲）', fontsize=11, labelpad=9)

    stats.set_axis_off()
    stats.text(0.5, 1.026, '平均 |SHAP|', transform=stats.transAxes, ha='center',
               va='bottom', fontsize=9.5, fontweight='bold')
    for row, (label, score) in enumerate(importance.items()):
        x = contributions[label].to_numpy(dtype=float)[order]
        y = row + _swarm_offsets(x, limits)
        if len(groups[label]) == 1:
            feature = test_features[groups[label][0]].to_numpy(dtype=float)[order]
            if not np.isfinite(feature).all():
                raise ValueError(f'Nonfinite values in the color data for {label}.')
            p5, p95 = np.percentile(feature, [5, 95])
            if p95 > p5:
                color = np.clip((feature - p5) / (p95 - p5), 0, 1)
            else:
                color = np.interp(np.sign(feature - p5), [-1, 0, 1], [0, 0.5, 1])
            color_options = {'c': color, 'cmap': colormap, 'norm': norm}
        else:
            color_options = {'color': '#777777'}
        ax.scatter(x, y, s=marker_size, linewidths=0, alpha=marker_alpha, rasterized=True, zorder=2,
                   **color_options)
        stats.text(0.5, row, f'{score:.2f}', transform=stats.get_yaxis_transform(),
                   ha='center', va='center', fontsize=10.6, color='#252525')

    dates = pd.to_datetime(test.Date)
    first_date = dates.min().strftime('%Y-%m-%d')
    last_date = dates.max().strftime('%Y-%m-%d')
    fig.text(0.075, 0.945, '长沙 PM₂.₅ 模型 SHAP 蜂群图', fontsize=20, weight='bold')
    subtitle = 'XGBoost  气象、时间、站点及同日 O₃'
    if full_fit:
        subtitle += '  /  全时段拟合解释'
    fig.text(0.076, 0.904, subtitle, fontsize=11, color='#363636')
    fig.text(0.945, 0.904, f'{first_date} 至 {last_date}  /  {len(test):,} 个站点日',
             ha='right', fontsize=10.3, color='#363636')

    color_axis = fig.add_axes((0.186, 0.123, 0.285, 0.012))
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=colormap), cax=color_axis,
                            orientation='horizontal', ticks=[0, 1])
    colorbar.ax.set_xticklabels(['低', '高'], fontsize=9)
    colorbar.ax.tick_params(length=0, pad=2)
    colorbar.outline.set_visible(False)
    fig.text(0.329, 0.141, '特征值', ha='center', fontsize=9.5)
    fig.text(0.512, 0.126, '灰色表示无单一高低顺序的风向、年内周期和站点。',
             fontsize=9.3, color='#4a4a4a')
    fig.text(0.075, 0.066,
             '每点为一条站点日记录。SHAP 正值表示该特征贡献向上，负值表示贡献向下。',
             fontsize=9.15, color='#4a4a4a')
    period = '全时段' if full_fit else '留出期'
    fig.text(0.075, 0.042,
             f'各特征按其{period}第 5–95 百分位着色，超出范围用端点颜色。O₃ 和相对湿度字段统计口径待确认。',
             fontsize=9.15, color='#4a4a4a')
    return fig
