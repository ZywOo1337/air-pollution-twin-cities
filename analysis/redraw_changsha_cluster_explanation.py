"""Make two reader-facing figures linking the existing regimes and attribution."""

import json

from model_changsha_pm25_ozone import ROOT, SEASONS
from met_benchmark_common import plt, style
from report_changsha_shap_comparison import verify_sha
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


SOURCE = ROOT / 'outputs' / 'changsha_cluster_linked_shap_20261107'
OUT = ROOT / 'outputs' / 'changsha_cluster_clear_figures_20261108'
COLORS = ('#0072B2', '#D55E00', '#008267')
DESCRIPTIONS = {
    'SPR-C1': '偏北来风，较弱风、较低边界层',
    'SPR-C2': '东南至南来风，较弱风、中等边界层',
    'SPR-C3': '北向为主并含南向，较强风、较高边界层',
    'SUM-C1': '来风方向分散，较弱风、较低边界层',
    'SUM-C2': '南向为主，较强风、较高边界层',
    'AUT-C1': '偏北来风，较弱风、较低边界层',
    'AUT-C2': '东至东南来风，较弱风、中等边界层',
    'AUT-C3': '北向集中，较强风、较高边界层',
    'WIN-C1': '东南来风，较弱风、较低边界层',
    'WIN-C2': '偏北来风，较弱风、较低边界层',
    'WIN-C3': '北向集中，较强风、较高边界层',
}


def page_title(fig, title, subtitle):
    fig.text(.055, .965, title, fontsize=21, weight='bold', va='top')
    fig.text(.055, .922, subtitle, fontsize=11, color='#444444', va='top')


def pollution_figure(profiles):
    fig = plt.figure(figsize=(14, 11.8))
    page_title(fig, '图1  原气象类别对应怎样的污染水平？',
               '长沙10站 · 2015年3月至2025年2月 · 全部35,646条站点日记录逐条参与')
    fig.text(.055, .871, '① 对照原聚类，识别气象类别', fontsize=13, weight='bold')
    fig.text(.473, .871, '② 比较 PM₂.₅ 水平', fontsize=13, weight='bold')
    fig.text(.751, .871, '③ 比较 O₃ 水平', fontsize=13, weight='bold')
    example = fig.add_axes([.48, .833, .08, .019])
    example.hlines(0, 0, 1, color='#4C4C4C', linewidth=3)
    example.plot(.5, 0, 'o', markersize=6, markerfacecolor='white', color='#4C4C4C')
    example.set_axis_off()
    fig.text(.57, .841, '圆点 = 中位数；横线 = 中间50%的记录', fontsize=10.2, va='center')
    bottoms = [.659, .472, .285, .098]
    for season, bottom in zip(SEASONS, bottoms):
        part = profiles[profiles.season.eq(season)].sort_values('Kmeans_cluster')
        labels = fig.add_axes([.055, bottom, .397, .148])
        pm = fig.add_axes([.477, bottom, .207, .148])
        ozone = fig.add_axes([.755, bottom, .207, .148])
        labels.set_xlim(0, 1)
        labels.set_ylim(2.55, -.55)
        labels.set_axis_off()
        fig.text(.055, bottom + .158, f'{season}  |  {int(part.n_records.sum()):,}条记录', fontsize=12.7, weight='bold')
        for i, row in enumerate(part.itertuples()):
            color = COLORS[int(row.Kmeans_cluster) - 1]
            labels.text(0, i - .16, f'C{row.Kmeans_cluster}  {DESCRIPTIONS[row.Regime_code]}',
                        color=color, fontsize=10.4, weight='bold', va='center')
            labels.text(.044, i + .23,
                        f'风速 {row.Wind_speed_median:.2f} m/s  ·  边界层高度 {row.Day_BLH_median:.0f} m',
                        color='#454545', fontsize=9.8, va='center')
            for ax, variable in [(pm, 'CPM'), (ozone, 'CO3')]:
                middle = getattr(row, variable + '_median')
                ax.hlines(i, getattr(row, variable + '_Q1'), getattr(row, variable + '_Q3'), color=color, linewidth=4, alpha=.8)
                ax.plot(middle, i, 'o', color=color, markersize=7, markerfacecolor='white', markeredgewidth=1.6, zorder=3)
                ax.annotate(f'{middle:.0f}', (middle, i), xytext=(0, 10), textcoords='offset points',
                            ha='center', fontsize=11, weight='bold', color=color)
        for ax, limit, step in [(pm, 105, 25), (ozone, 160, 50)]:
            ax.set_xlim(0, limit)
            ax.set_ylim(2.55, -.55)
            ax.set_yticks(range(len(part)), [f'C{int(value)}' for value in part.Kmeans_cluster], fontsize=10)
            ax.tick_params(axis='y', length=0, pad=7)
            for tick, cluster in zip(ax.get_yticklabels(), part.Kmeans_cluster):
                tick.set_color(COLORS[int(cluster) - 1])
                tick.set_weight('bold')
            ax.set_xticks(np.arange(0, limit, step))
            ax.tick_params(axis='x', labelsize=9)
            ax.grid(axis='x', color='#E3E7EA', linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#A7ADB0')
        if season == '夏季':
            labels.text(.044, 2.1, '该季分为两类', fontsize=10, color='#777777')
        if season == '冬季':
            pm.set_xlabel('PM₂.₅ 浓度（原表数值）', fontsize=10.2, labelpad=7)
            ozone.set_xlabel('O₃ 浓度（原表数值）', fontsize=10.2, labelpad=7)
    fig.text(.055, .038, '每季独立聚类，C编号沿用前图；风速和边界层高度列出类内中位数。两种污染物的单位及臭氧平均时段待核实。', fontsize=9.5)
    return fig


def attribution_figure(profiles, importance):
    fig = plt.figure(figsize=(14, 11.8))
    page_title(fig, '图2  同一气象类别中，哪些变量的模型贡献较大？',
               '与图1逐类对应 · 同一全量PM₂.₅模型 · 显示各类气象与O₃的前三项贡献')
    fig.text(.055, .867, '横条越长，平均贡献幅度越大；条末数字为平均绝对 SHAP 值。', fontsize=11.4)
    fig.text(.055, .838, '气象类别颜色沿用前图，所有小图采用共同横轴。', fontsize=10.5, color='#454545')
    grid = fig.add_gridspec(4, 3, left=.15, right=.958, top=.773, bottom=.105, hspace=1.02, wspace=.72)
    maximum = float(importance[importance.rank_weather_o3.le(3)].mean_abs_SHAP.max())
    right = np.ceil(maximum / 2) * 2 + .7
    for i, season in enumerate(SEASONS):
        part = profiles[profiles.season.eq(season)].sort_values('Kmeans_cluster')
        for j, row in enumerate(part.itertuples()):
            ax = fig.add_subplot(grid[i, j])
            color = COLORS[int(row.Kmeans_cluster) - 1]
            top = importance[importance.Regime_code.eq(row.Regime_code) & importance.rank_weather_o3.le(3)].sort_values('rank_weather_o3')
            ax.barh(range(3), top.mean_abs_SHAP, height=.57, color=color, alpha=.83)
            ax.set_yticks(range(3), top.feature, fontsize=10.4)
            ax.tick_params(axis='y', length=0, pad=6)
            ax.set_ylim(2.6, -.65)
            ax.set_xlim(0, right)
            ax.set_xticks(np.arange(0, right, 2))
            ax.tick_params(axis='x', labelsize=9)
            ax.grid(axis='x', color='#E7EAEC', linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#A7ADB0')
            for y, value in enumerate(top.mean_abs_SHAP):
                ax.text(value + .16, y, f'{value:.2f}', va='center', fontsize=10, weight='bold', color=color)
            ax.text(-.40, 1.47, f'{season}  C{row.Kmeans_cluster}', transform=ax.transAxes,
                    color=color, fontsize=12, weight='bold', va='bottom')
            description = DESCRIPTIONS[row.Regime_code]
            if row.Regime_code == 'SPR-C3':
                description = '北向主含南向，较强风、较高边界层'
            ax.text(-.40, 1.20, description, transform=ax.transAxes, color='#454545', fontsize=9.2, va='bottom')
            if i == 3:
                ax.set_xlabel('平均 |SHAP|', fontsize=10)
        if season == '夏季':
            ax = fig.add_subplot(grid[i, 2])
            ax.set_axis_off()
            ax.text(-.35, .99, '这些数值怎样读？', fontsize=12, weight='bold', transform=ax.transAxes)
            ax.text(-.35, .72,
                    '例如 4.55 表示该类记录中\n该变量的平均绝对贡献为4.55\n（以PM₂.₅原表量纲计）。\n正负方向结合贡献曲线判断。',
                    fontsize=10.2, linespacing=1.5, va='top', transform=ax.transAxes, color='#444444')
    fig.text(.055, .055, '排名范围为气象与O₃的12组；时间和站点项仍参与建模。所有站点日记录均按原聚类标签分组计算。', fontsize=9.6)
    fig.text(.055, .027, 'SHAP描述模型中的预测贡献。这里展示平均绝对贡献幅度，具体正负方向见分气象类别的贡献曲线。', fontsize=9.6)
    return fig


def run():
    OUT.mkdir(exist_ok=True)
    meta = json.loads((SOURCE / '分类SHAP计算元数据.json').read_text(encoding='utf-8'))
    names = ['类别样本与变量统计.csv', '分类普通SHAP重要性.csv']
    for name in names:
        verify_sha(SOURCE / name, meta['output_sha256'][name])
    profiles, importance = [pd.read_csv(SOURCE / name) for name in names]
    assert len(profiles) == 11 and profiles.n_records.sum() == 35646
    assert importance.groupby('Regime_code').size().eq(15).all()
    style()
    pages = [('01_气象类别与污染水平_清晰版', pollution_figure(profiles)),
             ('02_各气象类别主要贡献因素_清晰版', attribution_figure(profiles, importance))]
    with PdfPages(OUT / '长沙_聚类与污染归因_清晰重绘版.pdf', metadata={'Title': '长沙气象类别、污染水平与模型贡献', 'Author': ''}) as pdf:
        for name, fig in pages:
            fig.savefig(OUT / (name + '.png'), dpi=450)
            pdf.savefig(fig, dpi=450)
            plt.close(fig)
    print('CLEAR_FIGURES_EXPORTED', OUT, flush=True)


if __name__ == '__main__':
    run()
