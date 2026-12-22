"""Connect seasonal meteorological K-means regimes to full-model SHAP results."""

import argparse
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT, SEASONS
from met_benchmark_common import plt, style
from report_changsha_shap_comparison import verify_sha
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


OUT = ROOT / 'outputs' / 'changsha_cluster_linked_shap_20261107'
PROFILES = ROOT / 'outputs' / 'changsha_kmeans_for_advisor_annotated_20261106' / '类别特征与占比.csv'
GRID = ROOT / 'outputs' / 'changsha_shap_summary_interactions_20261106' / '分箱与图件元数据.json'
PDF = '长沙_气象聚类与SHAP阈值联动分析.pdf'
COLORS = ('#0072B2', '#D55E00', '#008267')
SHORT_NAMES = [
    '偏北弱风、低BLH', '东南至南弱风、中等BLH', '较强风、高BLH，北向主含南向',
    '来向分散、弱风低BLH', '南向主、较强风高BLH',
    '偏北弱风、低BLH', '东至东南弱风、中等BLH', '北向集中、较强风高BLH',
    '东南弱风、低BLH', '偏北弱风、低BLH', '北向集中、较强风高BLH',
]
DRIVERS = ['O₃', '相对湿度', '气温', '边界层高度', '近地面风速', '近地面风向',
           '高空风速', '高空风向', '海平面气压', '太阳辐射', '总云量', '降水']


def header(fig, title, subtitle):
    fig.text(.055, .948, title, fontsize=19, weight='bold', va='top')
    fig.text(.055, .89, subtitle, fontsize=10.1, color='#454545', va='top')


def group_label(row):
    return f'{row.season} {row.Regime_code}'


def decorate_rows(ax, profiles):
    ax.set_ylim(len(profiles) - .5, -.5)
    ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    for boundary in [2.5, 4.5, 7.5]:
        ax.axhline(boundary, color='#C5CCD0', linewidth=.8, zorder=0)
    ax.tick_params(axis='x', labelsize=9)


def bridge_figure(profiles, importance):
    fig = plt.figure(figsize=(14, 9))
    header(fig, '从气象聚类到污染归因', '同一批长沙全量站点日记录  |  沿用原季内 K-means 类别、编号及颜色')
    label_ax = fig.add_axes([.045, .18, .35, .63])
    pm_ax = fig.add_axes([.405, .18, .145, .63])
    ozone_ax = fig.add_axes([.585, .18, .145, .63])
    driver_ax = fig.add_axes([.775, .18, .21, .63])
    for ax in [label_ax, pm_ax, ozone_ax, driver_ax]:
        decorate_rows(ax, profiles)
    for ax in [label_ax, driver_ax]:
        ax.set_axis_off()
        ax.set_xlim(0, 1)
    label_ax.set_title('(a) 原气象类别及其物理特征', loc='left', fontsize=12, weight='bold', pad=15)
    pm_ax.set_title('(b) PM₂.₅ 分布', loc='left', fontsize=12, weight='bold', pad=15)
    ozone_ax.set_title('(c) O₃ 分布', loc='left', fontsize=12, weight='bold', pad=15)
    driver_ax.set_title('(d) 该类前三项气象与O₃归因', loc='left', fontsize=12, weight='bold', pad=15)
    for index, row in profiles.iterrows():
        color = COLORS[int(row.Kmeans_cluster) - 1]
        label_ax.text(0, index - .16, f'{group_label(row)}  {SHORT_NAMES[index]}', color=color,
                      fontsize=9.1, weight='bold', va='center')
        label_ax.text(0, index + .19,
                      f'{int(row.n_records):,}条 · {100 * row.record_share_in_season:.1f}% · WS {row.Wind_speed_median:.2f} · BLH {row.Day_BLH_median:.0f}',
                      color='#454545', fontsize=8.3, va='center')
        for ax, variable in [(pm_ax, 'CPM'), (ozone_ax, 'CO3')]:
            lower, middle, upper = [row[variable + suffix] for suffix in ['_Q1', '_median', '_Q3']]
            ax.hlines(index, lower, upper, color=color, linewidth=3)
            ax.plot(middle, index, marker='o', color=color, markerfacecolor='white', markersize=5, zorder=3)
            ax.text(middle, index - .21, f'{middle:.0f}', ha='center', fontsize=8.1, color='#303030')
        top = importance[importance.Regime_code.eq(row.Regime_code) & importance.rank_weather_o3.le(3)].sort_values('rank_weather_o3')
        text = '\n'.join(f'{item.feature}  {item.mean_abs_SHAP:.2f}' for item in top.itertuples())
        driver_ax.text(0, index, text, fontsize=8.1, va='center', linespacing=1.10)
    for ax in [pm_ax, ozone_ax]:
        ax.set_xlabel('原表浓度数值', fontsize=9)
        ax.set_xlim(left=0)
        ax.grid(axis='x', color='#E8E8E8', linewidth=.6)
        ax.set_axisbelow(True)
    fig.text(.055, .105, 'WS 为合成风速（m/s），BLH 为边界层高度（m），两者列出类内中位数。百分比以该季全部站点日记录为分母。', fontsize=9.4)
    fig.text(.055, .071, '横线为第25–75百分位，空心点为中位数。右列按平均绝对普通 SHAP 排名，范围限定为气象与O₃的12个特征组。', fontsize=9.4)
    fig.text(.055, .037, '35,646条记录逐站参与。模型包含时间和站点项。各季独立聚类，相同C编号须连同季节和物理描述解读。', fontsize=9.4)
    return fig


def importance_figure(profiles, importance):
    values = importance.pivot(index='Regime_code', columns='feature', values='mean_abs_SHAP').reindex(index=profiles.Regime_code, columns=DRIVERS)
    fig = plt.figure(figsize=(13, 8.7))
    header(fig, '不同气象类别中的气象与臭氧贡献', '同一全量 XGBoost 模型  |  各类平均 |普通 SHAP|  |  全部12组使用共同数值色标')
    ax = fig.add_axes([.19, .225, .75, .58])
    maximum = float(values.to_numpy().max())
    picture = ax.imshow(values, cmap='Blues', norm=PowerNorm(gamma=.65, vmin=0, vmax=maximum), aspect='auto')
    ax.set_xticks(range(len(DRIVERS)), DRIVERS, rotation=38, ha='right', fontsize=9.4)
    ax.set_yticks(range(len(profiles)), [group_label(row) for row in profiles.itertuples()], fontsize=9.5)
    for text, row in zip(ax.get_yticklabels(), profiles.itertuples()):
        text.set_color(COLORS[int(row.Kmeans_cluster) - 1])
        text.set_weight('bold')
    for i, j in np.ndindex(values.shape):
        value = values.iloc[i, j]
        ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=8.2,
                color='white' if value / maximum > .53 else '#202020')
    ax.set_xticks(np.arange(-.5, len(DRIVERS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(profiles)), minor=True)
    ax.grid(which='minor', color='white', linewidth=1)
    ax.tick_params(which='both', length=0)
    ax.spines[:].set_visible(False)
    colorbar = fig.colorbar(picture, cax=fig.add_axes([.955, .225, .012, .58]))
    colorbar.set_label('平均 |SHAP|（CPM 原表量纲）', fontsize=9.3)
    colorbar.ax.tick_params(labelsize=8)
    fig.text(.055, .119, '颜色越深、数值越大，该特征在这一气象类记录中的平均贡献幅度越大。方向需结合后续贡献曲线判断。', fontsize=9.4)
    fig.text(.055, .079, '时间和站点仍包含在模型中。各类全部15组的贡献及两套排名见分类普通SHAP重要性.csv。', fontsize=9.4)
    fig.text(.055, .039, '每一行使用该类全部站点日记录。图中各类代表不同观测条件下的全局模型归因。', fontsize=9.4)
    return fig


def curve_figure(profiles, knots, thresholds, feature):
    is_ozone = feature == 'CO3'
    name = '臭氧' if is_ozone else '相对湿度'
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9))
    header(fig, f'{name}贡献曲线与原气象类别对应', '同一全局模型的普通 SHAP  |  各季共享20箱边界  |  100次全局日期块重训后按原类别汇总')
    fig.subplots_adjust(left=.09, right=.965, top=.805, bottom=.185, hspace=.47, wspace=.22)
    for season, ax in zip(SEASONS, axes.flat):
        view = profiles[profiles.season.eq(season)]
        for row in view.itertuples():
            color = COLORS[int(row.Kmeans_cluster) - 1]
            curve = knots[knots.Regime_code.eq(row.Regime_code) & knots.effect.eq('total') & knots.feature.eq(feature) & knots.n_bins.eq(20)].sort_values('bin')
            x = curve.x_median
            supported = curve.supported
            ax.plot(x, curve.baseline_median.where(supported), color=color, marker='o', markerfacecolor='white',
                    markersize=3, linewidth=1.4, label=f'{row.Regime_code}  {int(row.n_records):,}条 / {int(row.n_dates)}日')
            ax.fill_between(x, curve.bootstrap_lo95.where(supported), curve.bootstrap_hi95.where(supported), color=color, alpha=.10, linewidth=0)
            points = thresholds[thresholds.Regime_code.eq(row.Regime_code) & thresholds.effect.eq('total') & thresholds.feature.eq(feature) & thresholds.n_bins.eq(20) & thresholds.threshold.notna()]
            for root in points.itertuples():
                ax.plot(root.threshold, 0, marker='D', color=color, markerfacecolor=color if root.reportable else 'white', markersize=4)
        ax.axhline(0, color='#656565', linestyle='--', linewidth=.8)
        ax.set_title(season, loc='left', fontsize=12, weight='bold')
        ax.set_xlabel('同日 O₃（CO3 原表数值）' if is_ozone else '相对湿度（原表数值）', fontsize=9.5)
        ax.set_ylabel('普通 SHAP（CPM 原表量纲）', fontsize=9.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E6E6E6', linewidth=.6)
        ax.tick_params(labelsize=8.8)
        ax.legend(loc='upper left', bbox_to_anchor=(0, 1.02), fontsize=7.5, frameon=False)
    fig.text(.055, .118, '线为该气象类在各箱中的归因中位数。阴影为100次全局重训后各箱归因中位数的逐点95%分位带。', fontsize=9.2)
    fig.text(.055, .078, '每箱至少30条记录且10个日期。实心菱形表示过零点至少80/100次匹配，空心菱形表示匹配不足。', fontsize=9.2)
    fig.text(.055, .038, '断线反映该类数据支持不足。曲线为观测条件下的模型归因，过零表示相对全局基准的方向切换。', fontsize=9.2)
    return fig


def root_text(rows, sensitivity):
    roots = rows[rows.reportable & rows.threshold.notna()]
    if roots.empty:
        if rows.empty:
            return '达标箱内无变号点'
        return f'匹配不足，最高 {int(rows.matched.max())}/100'
    text = []
    for row in roots.sort_values('threshold').itertuples():
        direction = '负→正' if row.direction == 'negative_to_positive' else '正→负'
        alternative = sensitivity[sensitivity.Regime_code.eq(row.Regime_code) & sensitivity.effect.eq(row.effect)
                                  & sensitivity.feature.eq(row.feature) & sensitivity.candidate_id_20.eq(row.candidate_id)]
        mark = '*' if len(alternative) != 2 or not alternative.alternative_reportable.all() else ''
        text.append(f'{row.threshold:.1f}{mark} [{row.lo95:.1f}, {row.hi95:.1f}]  {direction}  {int(row.matched)}/100')
    return '\n'.join(text)


def thresholds_figure(profiles, thresholds, sensitivity, feature):
    name = '臭氧' if feature == 'CO3' else '相对湿度'
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, f'按原气象类别核对{name}过零点', '点估计 [成功匹配值的条件95%区间]  ·  方向  ·  匹配次数/100')
    rows = []
    for row in profiles.itertuples():
        selected = thresholds[thresholds.Regime_code.eq(row.Regime_code) & thresholds.feature.eq(feature) & thresholds.n_bins.eq(20)]
        rows.append([group_label(row), f'{int(row.n_records):,}条 / {int(row.n_dates)}日',
                     root_text(selected[selected.effect.eq('main')], sensitivity), root_text(selected[selected.effect.eq('total')], sensitivity)])
    ax = fig.add_axes([.055, .20, .90, .62])
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=['原气象类别', '该类数据规模', '对角主效应', '普通 SHAP'],
                     colWidths=[.15, .15, .35, .35], cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#DCEBF2' if i == 0 else ('#EFF4F7' if i % 2 else '#F8FAFB'))
        if i == 0:
            cell.get_text().set_weight('bold')
        elif j == 0:
            cell.get_text().set_color(COLORS[int(profiles.iloc[i - 1].Kmeans_cluster) - 1])
            cell.get_text().set_weight('bold')
    fig.text(.055, .14, '同季各类共用分箱边界。至少80/100次在原窗口内找到唯一同方向过零点才展示区间，完整诊断见CSV。', fontsize=9.0)
    fig.text(.055, .105, '* 表示15箱或25箱中至少一种未达到同窗80次匹配。细小根位差异需结合区间和分箱敏感性解读。', fontsize=9.0)
    fig.text(.055, .07, '重训固定模型参数、聚类标签和解释参考记录。区间描述这些条件下的模型重训波动。', fontsize=9.0)
    fig.text(.055, .035, f'{name}沿用原表数值。单类数据范围及分箱支持会限制可检出的过零点，过零位置用于解释模型归因。', fontsize=9.0)
    return fig


def write_notes(out, profiles):
    descriptions = '\n'.join(
        f'| {row.season} {row.Regime_code} | {row.Regime_description} | {int(row.n_records):,} | {int(row.n_dates)} | {row.CPM_median:.0f} | {row.CO3_median:.0f} |'
        for row in profiles.itertuples()
    )
    text = f'''# 长沙气象聚类与 SHAP 阈值联动分析

前面的 K-means 以合成风速、圆周编码风向和边界层高度对四季分别分型。这里以已有的11个季节内气象类别为分组，将类别特征、PM₂.₅与O₃观测分布、SHAP贡献、贡献曲线和过零点接到同一条分析链。所有10个站点的35,646条站点日记录逐条使用。各季编号独立，C1须连同季节、风向、风速及BLH描述解读。

## 发送给导师的图

优先发送 `图件/01_聚类与污染归因联动总览.png`，它将每个原气象类的物理特征、样本数、两种污染物分布及前三项气象与O₃贡献放在同一行。再配 `03_分气象类别臭氧贡献曲线.png`，可沿相同类别编号和颜色核对各类臭氧归因曲线。区间数字见05、06页，07页对照各类湿度与臭氧交互。

## 分析范围

气象类用于分层解释同一个全量XGBoost模型。模型以CPM为目标，含气象、同站同日CO3、时间和站点项。各类SHAP与原始记录按source_excel_row、Site、Date一一对齐。每类都保留全部站点日记录，图上中位数和四分位线用于概括类内分布。重要性热图限定气象与O₃的12组，完整15组贡献及排名见CSV。

四季中，较强风、较高BLH类的PM₂.₅中位数均低于同季较弱风类。这是当前观测记录的类别差异。O₃水平和SHAP归因仍需逐类查看，模型归因描述各输入在已有条件下对预测的贡献。

| 气象类 | 原类别描述 | 站点日记录 | 该类观测日 | CPM中位数 | CO3中位数 |
|---|---|---|---|---|---|
{descriptions}

## 分箱和日期块 Bootstrap

使用已完成的全量原模型和100次全局日期块重训。每次固定超参数与516轮，按研究年和季节有放回抽取14日日期块，同一天各站记录一起进入抽样。每次都在全量原记录上计算精确TreeSHAP，再用原有气象类别掩码分层。各季同一变量使用共同20分位箱，类别之间共享切点。每箱至少30条且10日，横纵坐标为该类箱内变量与归因中位数，未达支持处断线。

普通SHAP包含分配给该特征的交互份额，对角主效应取交互矩阵对角项。两套归因分别求相邻达标箱的过零点。同一位置窗内唯一同方向根计为匹配，至少80/100次才报告成功匹配值的第2.5和第97.5百分位。15箱和25箱沿用20箱窗口核查，带星号的点至少一种替代分箱未达规则。两套口径和不同分箱可能给出不同过零位置。

区间反映固定模型参数、原聚类标签和原解释样本后的重训变异。重新聚类和参数选择带来的变异需另行评估。各类日期可重叠，日期数应逐类解读。较小类别和较窄变量范围会限制可检出的过零点。类间过零位置的细小差异须连同区间、支持范围和分箱敏感性解读。

20箱下，O₃对角主效应有5/11类达到匹配规则，普通SHAP有8/11类。RH两种口径均在11类中有达到规则的根。若要求同一候选点在15、20、25箱中全部通过，O₃对角主效应为5类、普通SHAP为7类，RH两种口径各为10类。风速与BLH两种口径均未达到，完整支持表与诊断仍保存在CSV。单类样本范围内未检出稳定根时，仍可通过贡献幅度和曲线判断已学到的预测关联。

## 数值口径

CPM、CO3和RH使用原表数值，污染物单位及臭氧平均时段仍待核实。SHAP过零描述相对全局归因基准的方向切换。污染预警和化学机制推断需要结合独立定义及相应证据。全量归因属于拟合样本解释，原7,304条时间留出记录的预测指标见此前全量报告说明。

## 复现

在原工作目录使用既有全量模型与Bootstrap结果运行以下命令。

```powershell
python analysis/compute_changsha_regime_shap.py
python analysis/plot_changsha_regime_shap.py
```

完整数据、全局模型和100次重训数组已在前一次全量结果包中交付。本次包内附新增脚本、九个计算CSV、计算元数据和联动图件。每项计算输出有SHA256指纹。
'''
    (out / '聚类与SHAP联动分析说明.md').write_text(text, encoding='utf-8')


def run(out):
    from plot_changsha_regime_interactions import interaction_overview

    metadata = json.loads((out / '分类SHAP计算元数据.json').read_text(encoding='utf-8'))
    for name, digest in metadata['output_sha256'].items():
        verify_sha(out / name, digest)
    profiles = pd.read_csv(out / '类别样本与变量统计.csv')
    original = pd.read_csv(PROFILES)
    profiles = profiles.set_index('Regime_code').loc[original.code].reset_index()
    np.testing.assert_array_equal(profiles.n_records, original.n)
    importance = pd.read_csv(out / '分类普通SHAP重要性.csv')
    knots = pd.read_csv(out / '分类分箱曲线.csv')
    thresholds = pd.read_csv(out / '分类过零点.csv')
    sensitivity = pd.read_csv(out / '分类分箱敏感性.csv')
    cells = pd.read_csv(out / '分类湿度臭氧配对热图.csv')
    cuts = json.loads(GRID.read_text(encoding='utf-8'))['cuts']
    write_notes(out, profiles)
    style()
    pages = [
        ('01_聚类与污染归因联动总览', bridge_figure(profiles, importance)),
        ('02_分气象类别SHAP贡献', importance_figure(profiles, importance)),
        ('03_分气象类别臭氧贡献曲线', curve_figure(profiles, knots, thresholds, 'CO3')),
        ('04_分气象类别湿度贡献曲线', curve_figure(profiles, knots, thresholds, 'Day_RH')),
        ('05_分气象类别臭氧过零点', thresholds_figure(profiles, thresholds, sensitivity, 'CO3')),
        ('06_分气象类别湿度过零点', thresholds_figure(profiles, thresholds, sensitivity, 'Day_RH')),
        ('07_分气象类别湿度臭氧交互', interaction_overview(cells, original, cuts)),
    ]
    figures = out / '图件'
    figures.mkdir(exist_ok=True)
    with PdfPages(out / PDF, metadata={'Title': '长沙气象聚类与SHAP阈值联动分析', 'Author': ''}) as pdf:
        for name, figure in pages:
            figure.savefig(figures / (name + '.png'), dpi=450)
            pdf.savefig(figure, dpi=450)
            plt.close(figure)
    print('REGIME_LINKED_REPORT_EXPORTED', out / PDF, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    options = parser.parse_args()
    run(options.out)
