"""Humidity–ozone interaction panels linked to the existing Changsha regimes."""

import matplotlib as mpl
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from met_benchmark_common import plt, style


def interaction_overview(cells, profiles, cuts):
    """Return the 11 regime-specific 5×5 panels with a shared signed color scale."""
    style()
    data = cells.copy()
    if 'model' in data and data['model'].nunique() > 1:
        data = data.loc[data['model'].eq('weather_o3')].copy()
    required = ['season', 'Regime_code', 'rh_bin', 'o3_bin', 'mean_pair_SHAP',
                'n_station_days', 'n_dates']
    if data.empty or not set(required).issubset(data.columns):
        raise ValueError('The cell table is missing the regime-specific interaction fields.')
    if data.duplicated(['season', 'Regime_code', 'rh_bin', 'o3_bin']).any():
        raise ValueError('The interaction table must have one row per regime and grid cell.')
    bins = data[['rh_bin', 'o3_bin']].to_numpy(dtype=float)
    if not (np.isfinite(bins).all() and np.isin(bins, np.arange(1, 6)).all()):
        raise ValueError('The interaction grid must use integer bins 1 through 5.')

    profile = profiles.copy()
    rename = {'code': 'Regime_code', 'cluster': 'Kmeans_cluster', 'n': 'n_records',
              'date_n': 'n_dates', 'WS_mean': 'Wind_speed_mean', 'BLH_mean': 'Day_BLH_mean'}
    profile = profile.rename(columns={old: new for old, new in rename.items()
                                     if old in profile and new not in profile})
    fields = ['season', 'Regime_code', 'Kmeans_cluster', 'n_records', 'n_dates',
              'Wind_speed_mean', 'Day_BLH_mean']
    if not set(fields).issubset(profile.columns):
        raise ValueError('The profile table is missing class counts or original-scale weather means.')
    if profile.duplicated(['season', 'Regime_code']).any():
        raise ValueError('The profile table must have one row per regime.')

    rh_cuts = np.asarray(cuts['Day_RH'], dtype=float)
    o3_cuts = np.asarray(cuts['CO3'], dtype=float)
    if rh_cuts.shape != (4,) or o3_cuts.shape != (4,):
        raise ValueError('cuts must contain the four original internal boundaries per feature.')
    if not (np.isfinite(rh_cuts).all() and np.isfinite(o3_cuts).all()
            and (np.diff(rh_cuts) > 0).all() and (np.diff(o3_cuts) > 0).all()):
        raise ValueError('The original cutpoints must be finite and strictly increasing.')
    rh_text = [f'{value:.1f}' for value in rh_cuts]
    o3_text = [f'{value:.0f}' for value in o3_cuts]
    rh_labels = [f'≤{rh_text[0]}', *[f'{left}–{right}' for left, right in zip(rh_text[:-1], rh_text[1:])], f'>{rh_text[-1]}']
    o3_labels = [f'≤{o3_text[0]}', *[f'{left}–{right}' for left, right in zip(o3_text[:-1], o3_text[1:])], f'>{o3_text[-1]}']

    supported = (data['n_station_days'].ge(30) & data['n_dates'].ge(10)
                 & np.isfinite(data['mean_pair_SHAP']))
    cap = float(data.loc[supported, 'mean_pair_SHAP'].abs().max()) if supported.any() else 0.
    cap = max(.1, np.ceil(cap * 10) / 10)
    norm = mpl.colors.TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
    cmap = mpl.colormaps['RdBu_r'].copy()
    cmap.set_bad('#E6E6E6')
    colors = {1: '#0072B2', 2: '#D55E00', 3: '#008267'}
    seasons = ['春季', '夏季', '秋季', '冬季']
    short_names = {
        'SPR-C1': '偏北较弱风', 'SPR-C2': '东南至南较弱风', 'SPR-C3': '较强风、较高边界层',
        'SUM-C1': '较弱风、来向分散', 'SUM-C2': '偏南较强风',
        'AUT-C1': '偏北较弱风', 'AUT-C2': '东至东南较弱风', 'AUT-C3': '偏北较强风',
        'WIN-C1': '东南较弱风', 'WIN-C2': '偏北较弱风', 'WIN-C3': '偏北较强风',
    }
    fig, axes = plt.subplots(4, 3, figsize=(13.7, 9.4))
    fig.subplots_adjust(left=.105, right=.975, top=.854, bottom=.14, hspace=.64, wspace=.13)
    grid = pd.MultiIndex.from_product([range(1, 6), range(1, 6)], names=['rh_bin', 'o3_bin'])
    for row, season in enumerate(seasons):
        classes = profile.loc[profile['season'].eq(season)].sort_values('Kmeans_cluster')
        if len(classes) != (2 if season == '夏季' else 3):
            raise ValueError('The figure expects the existing 3/2/3/3 Changsha seasonal regimes.')
        for column, record in enumerate(classes.to_dict('records')):
            ax = axes[row, column]
            code, cluster = record['Regime_code'], int(record['Kmeans_cluster'])
            part = data.loc[data['season'].eq(season) & data['Regime_code'].eq(code)]
            if int(part['n_station_days'].sum()) != int(record['n_records']):
                raise ValueError(f'The cell records and original class profile have different counts for {code}.')
            table = part.set_index(['rh_bin', 'o3_bin']).reindex(grid)
            means = table['mean_pair_SHAP'].to_numpy().reshape(5, 5)
            shown = (table['n_station_days'].ge(30) & table['n_dates'].ge(10)
                     & np.isfinite(table['mean_pair_SHAP'])).to_numpy().reshape(5, 5)
            ax.imshow(np.ma.array(means, mask=~shown), origin='lower', interpolation='nearest',
                      aspect='auto', cmap=cmap, norm=norm)
            ax.set_xticks(range(5), labels=o3_labels if row == 3 else [''] * 5)
            ax.set_yticks(range(5), labels=rh_labels if column == 0 else [''] * 5)
            ax.tick_params(axis='both', labelsize=7.2, length=2, pad=3)
            ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
            ax.set_yticks(np.arange(-.5, 5, 1), minor=True)
            ax.tick_params(which='minor', length=0)
            ax.grid(which='minor', color='white', linewidth=.55)
            for rh in range(5):
                for ozone in range(5):
                    if shown[rh, ozone]:
                        ink = 'white' if abs(means[rh, ozone]) >= .58 * cap else '#17212B'
                        ax.text(ozone, rh, f'{means[rh, ozone]:+.2f}', ha='center', va='center',
                                fontsize=8, color=ink)
            for spine in ax.spines.values():
                spine.set_color('#B8B8B8')
                spine.set_linewidth(.6)
            ax.spines['top'].set_color(colors[cluster])
            ax.spines['top'].set_linewidth(2)
            ax.text(0, 1.23, f'{season}  {code}', transform=ax.transAxes, ha='left', va='bottom',
                    fontsize=9.5, fontweight='bold', color=colors[cluster])
            ax.text(1, 1.23, f'{int(record["n_records"]):,}条 / {int(record["n_dates"]):,}日',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=7.7, color='#404040')
            detail = (f'{short_names[code]}  |  合成风速 {record["Wind_speed_mean"]:.2f} m/s'
                      f'  |  BLH {record["Day_BLH_mean"]:.0f} m')
            ax.text(0, 1.075, detail, transform=ax.transAxes, ha='left', va='bottom', fontsize=7.0, color='#333333')
            if column == 0:
                ax.set_ylabel('相对湿度区间', fontsize=8.5, labelpad=8)
            if row == 3:
                ax.set_xlabel('O₃ 原表数值区间', fontsize=8.5, labelpad=6)

    note_ax = axes[1, 2]
    note_ax.set_axis_off()
    position = note_ax.get_position()
    color_ax = fig.add_axes([position.x0 + .02 * position.width, position.y0 + .73 * position.height,
                             .94 * position.width, .13 * position.height])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax, orientation='horizontal')
    bar.set_ticks([-cap, 0, cap], labels=[f'−{cap:.2f}', '0', f'+{cap:.2f}'])
    bar.ax.tick_params(labelsize=8, length=2)
    bar.set_label('格内平均配对 SHAP（2Φ，CPM 原表量纲）', fontsize=8.2, labelpad=5)
    note_ax.add_patch(Rectangle((.02, .27), .045, .075, transform=note_ax.transAxes,
                               facecolor='#E6E6E6', edgecolor='#B8B8B8', linewidth=.6))
    note_ax.text(.09, .30, '灰格为样本支持不足', transform=note_ax.transAxes, va='center', fontsize=8)
    note_ax.text(.02, .13, '有效格至少30条站点日记录、10个日期', transform=note_ax.transAxes, fontsize=8)
    note_ax.text(.02, -.04, '全部11类共用色阶；数字为有符号均值', transform=note_ax.transAxes, fontsize=8)

    fig.suptitle('长沙原季节 K-means 气象类别中的湿度–臭氧交互', y=.979, fontsize=15, fontweight='bold')
    fig.text(.5, .932, '同一全量 PM₂.₅ 模型，按既有气象类别分层；类别编号和配色沿用前图',
             ha='center', fontsize=10, color='#333333')
    fig.text(.5, .066, '沿用原全局固定等频分箱；横纵轴标出原表区间，数字反映该类记录中的平均预测归因。',
             ha='center', fontsize=8.5)
    fig.text(.5, .038, 'C1 / C2 / C3 在各季内定义。红色为正配对归因，蓝色为负配对归因，灰色为样本支持不足。',
             ha='center', fontsize=8.5)
    return fig
