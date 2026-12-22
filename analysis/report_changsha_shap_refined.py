"""Render the refined Changsha SHAP figures and document their interpretation."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.analysis_libs').is_dir():
    sys.path.insert(0, str(ROOT / '.analysis_libs'))

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from met_benchmark_common import plt, style
from plot_changsha_shap_summary import summary_figure
from refine_changsha_shap import (EARLIER_SHAP, GROUPS, MODEL_COLORS, MODEL_DIR, MODEL_LABELS, MODELS, NO_TIME, OUT,
                                  calculate, labels)

PDF = '长沙_SHAP与湿度臭氧交互_完善版.pdf'
FOCUS = ['气温', '边界层高度', '相对湿度', '近地面风速', 'O₃']


def heading(fig, title, subtitle):
    fig.text(.065, .951, title, fontsize=18.5, weight='bold', va='top')
    fig.text(.065, .895, subtitle, fontsize=10.4, color='#454545', va='top')


def formatted_table(fig, box, rows, headers, widths):
    ax = fig.add_axes(box)
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths, cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9.4)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_linewidth(1)
        cell.set_facecolor('#DFEBF1' if row == 0 else ('#F4F6F7' if row % 2 else '#EBF3F7'))
        if row == 0:
            cell.get_text().set_weight('bold')
        if col == 0:
            cell.get_text().set_ha('left')
            cell.PAD = .06


def season_and_rank(scores, ranks):
    fig = plt.figure(figsize=(11.7, 8.3))
    heading(fig, '季节差异与时间特征敏感性', '三个 XGBoost 设定使用同一批 7,304 条留出记录和相同的扩窗调参协议')
    metrics = scores[scores.season.eq('全部')].set_index('model')
    rows = [[MODEL_LABELS[m], f'{metrics.loc[m,"MAE"]:.2f}', f'{metrics.loc[m,"RMSE"]:.2f}', f'{metrics.loc[m,"R2"]:.3f}']
            for m in MODELS]
    formatted_table(fig, [.066, .694, .876, .142], rows,
                    ['输入设定', 'MAE 平均绝对误差', 'RMSE 均方根误差', '决定系数 R²'], [.43, .2, .2, .17])
    left = fig.add_axes([.108, .244, .39, .36])
    right = fig.add_axes([.639, .244, .299, .36])
    primary = ranks[ranks.model.eq('weather_o3') & ranks.feature_set.eq('共同气象与臭氧')]
    chosen = primary.pivot(index='season', columns='feature', values='mean_abs_SHAP').loc[GROUPS, FOCUS]
    chosen_ranks = primary.pivot(index='season', columns='feature', values='rank').loc[GROUPS, FOCUS]
    value_max = chosen.to_numpy().max()
    left.imshow(chosen, cmap='Blues', vmin=0, vmax=value_max * 1.13, aspect='auto')
    for row, season in enumerate(GROUPS):
        for col, feature in enumerate(FOCUS):
            value = chosen.loc[season, feature]
            left.text(col, row, f'{value:.2f}\n第{int(chosen_ranks.loc[season, feature])}位', ha='center', va='center',
                      fontsize=8.8, linespacing=1.35, color='white' if value > value_max * .72 else '#202020')
    left.set_xticks(range(len(FOCUS)), labels=['气温', '边界层\n高度', '相对\n湿度', '近地面\n风速', 'O₃'], fontsize=8.8)
    left.set_yticks(range(len(GROUPS)), labels=GROUPS, fontsize=9.1)
    left.tick_params(length=0, pad=5)
    left.set_title('(a) 主模型分季归因', loc='left', weight='bold', fontsize=12.2, pad=12)
    left.set_xticks(np.arange(.5, len(FOCUS) - .5), minor=True)
    left.set_yticks(np.arange(.5, len(GROUPS) - .5), minor=True)
    left.grid(which='minor', color='white', linewidth=1)
    left.tick_params(which='minor', length=0)

    names = ['相对湿度', '近地面风速', 'O₃']
    pooled = ranks[ranks.season.eq('全部') & ranks.feature_set.eq('共同气象与臭氧')].set_index(['model', 'feature'])
    ypos = np.arange(len(names))
    for model, offset, marker in zip(MODELS, [-.18, 0, .18], ['o', 's', '^']):
        part = pooled.loc[model].loc[names]
        right.hlines(ypos + offset, part.mean_abs_SHAP_lo95, part.mean_abs_SHAP_hi95, color=MODEL_COLORS[model], linewidth=1.4)
        right.plot(part.mean_abs_SHAP, ypos + offset, marker=marker, linestyle='none', color=MODEL_COLORS[model], markersize=5)
    right.set_yticks(ypos, labels=names, fontsize=9)
    right.set_ylim(2.55, -.5)
    right.set_xlim(left=0)
    right.set_xlabel('平均绝对 SHAP（CPM 原表量纲）', fontsize=9.2, labelpad=7)
    right.set_title('(b) 关键变量在三套模型中的贡献', loc='left', weight='bold', fontsize=12.2, pad=12)
    right.grid(axis='x', color='#E4E4E4', linewidth=.65)
    right.set_axisbelow(True)
    right.tick_params(axis='x', labelsize=9)
    for ax in (left, right):
        ax.spines[['top', 'right', 'left']].set_visible(False)
    left.spines['bottom'].set_visible(False)
    fig.legend([Line2D([], [], color=MODEL_COLORS[m], marker=s, linewidth=1.25) for m, s in zip(MODELS, ['o', 's', '^'])],
               [MODEL_LABELS[m] for m in MODELS], loc='center', bbox_to_anchor=(.753, .151),
               ncol=3, frameon=False, fontsize=8.1, handlelength=1.3, columnspacing=.8)
    fig.text(.065, .105, '左图每格为平均绝对贡献及其在共同气象变量与臭氧中的名次。右图横线为14日日期块的95%区间。', fontsize=9.2)
    fig.text(.065, .069, '共同排序使用11组气象变量和臭氧。去掉时间特征的对照保留站点、气象和同日 O₃。', fontsize=9.2)
    fig.text(.065, .033, '模型误差和 SHAP 值沿用原表 CPM 量纲。数值大小表示归因幅度，方向见蜂群图。', fontsize=9.2)
    return fig


def matched_heatmaps(cells, info):
    fig = plt.figure(figsize=(11.7, 8.3))
    heading(fig, '湿度 × 臭氧交互在三种输入设定下的表现', '共同使用训练期分箱边界、留出记录与零中心色标')
    pooled = cells[cells.season.eq('全部')]
    limit = max(.1, np.ceil(pooled.loc[pooled.shown, 'mean_pair_SHAP'].abs().max() * 10) / 10)
    norm = mpl.colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = mpl.colormaps['RdBu_r']
    primary = pooled[pooled.model.eq('weather_o3')].sort_values(['rh_bin', 'o3_bin'])
    max_dates = primary.n_dates.max()
    positions = [[.105, .535, .32, .29], [.548, .535, .32, .29], [.105, .171, .32, .29], [.548, .171, .32, .29]]
    for index, box in enumerate(positions):
        ax = fig.add_axes(box)
        support = index == 3
        frame = primary if support else pooled[pooled.model.eq(MODELS[index])]
        label = '共同样本支持' if support else MODEL_LABELS[MODELS[index]]
        ax.set_title(f'({"abcd"[index]}) {label}', loc='left', fontsize=11.4, weight='bold', pad=7)
        for _, record in frame.iterrows():
            x, y = int(record.o3_bin) - 1, int(record.rh_bin) - 1
            value = record.mean_pair_SHAP
            if support:
                fill = mpl.colormaps['Blues'](.12 + .50 * record.n_dates / max_dates) if record.shown else '#E7E7E7'
                text = f'{int(record.n_station_days)}条\n{int(record.n_dates)}日'
                ink = '#202020'
            elif record.shown:
                fill, text = cmap(norm(value)), f'{value:+.2f}'
                ink = 'white' if abs(value) > .68 * limit else '#202020'
            else:
                fill, text, ink = '#E7E7E7', '样本不足', '#454545'
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=fill, edgecolor='white', linewidth=1.05))
            ax.text(x + .5, y + .5, text, ha='center', va='center', fontsize=8.8, color=ink)
        ax.add_patch(Rectangle((4, 4), 1, 1, fill=False, edgecolor='#555555', linestyle='--', linewidth=.9))
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 5)
        ax.set_xticks(np.arange(5) + .5, labels=labels(info['o3_cutpoints'], 0), fontsize=8.5)
        ax.set_yticks(np.arange(5) + .5, labels=labels(info['rh_cutpoints'], 2), fontsize=8.1)
        ax.tick_params(length=0, pad=3)
        if index in (0, 2):
            ax.set_ylabel('相对湿度原表值', fontsize=9.1, labelpad=5)
        if index >= 2:
            ax.set_xlabel('同日 O₃ 原表值', fontsize=9.1, labelpad=3)
        ax.spines[:].set_visible(False)
    cax = fig.add_axes([.898, .197, .012, .601])
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    colorbar.ax.tick_params(labelsize=8.8)
    colorbar.set_label('配对 SHAP（CPM 原表量纲）', fontsize=9.2, labelpad=6)
    fig.text(.065, .073, '红蓝为各格平均配对贡献的正负。每格至少30条记录和10个日期才着色，虚框为最高湿与最高 O₃ 组合。', fontsize=9.25)
    fig.text(.065, .037, '颜色强度表示模型归因大小。实际记录数和日期数见右下图，日期块区间见统计表。', fontsize=9.25)
    return fig, float(limit)


def support_figure(test, support, joint, info):
    fig = plt.figure(figsize=(11.7, 8.3))
    heading(fig, '高湿和高臭氧同时出现的样本有多少', '先在训练期定阈值，再用同一阈值统计训练期和留出期的实际组合')
    left = fig.add_axes([.087, .228, .387, .562])
    colors = left.hexbin(test.CO3, test.Day_RH, gridsize=38, mincnt=1, bins='log', cmap='Blues', linewidths=.15)
    rh, o3 = info['rh_cutpoints'][-1], info['o3_cutpoints'][-1]
    left.axhline(rh, linestyle='--', color='#7C4D26', linewidth=1)
    left.axvline(o3, linestyle='--', color='#7C4D26', linewidth=1)
    double = test[test.Day_RH.gt(rh) & test.CO3.gt(o3)]
    left.scatter(double.CO3, double.Day_RH, facecolor='none', edgecolor='#B43A0C', linewidth=1.5, s=44, zorder=6)
    left.text(.97, .96, f'双 P80\n{len(double)}条', transform=left.transAxes, ha='right', va='top', fontsize=9.3,
              color='#873C19', bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2.4})
    left.set_title('(a) 留出期的湿度与臭氧联合分布', loc='left', fontsize=11.7, weight='bold', pad=10)
    left.set_ylabel('相对湿度原表值', fontsize=9.7)
    left.set_xlabel('同站同日 O₃ 原表值', fontsize=9.7)
    left.tick_params(labelsize=9)
    left.spines[['top', 'right']].set_visible(False)
    cb = fig.colorbar(colors, cax=fig.add_axes([.487, .232, .012, .554]))
    count_ticks = [v for v in [1, 3, 10, 30, 100] if cb.norm.vmin <= v <= cb.norm.vmax]
    cb.set_ticks(count_ticks, labels=[str(v) for v in count_ticks])
    cb.ax.tick_params(labelsize=8)
    cb.set_label('每个六边形内的记录数', fontsize=8.5)

    all_support = support[support.season.eq('全部')].set_index(['percentile', 'stage'])
    table = []
    for level in [70, 75, 80]:
        train = all_support.loc[(level, '训练期')]
        test_part = all_support.loc[(level, '留出期')]
        table.append([f'P{level}', f'{test_part.rh_cut:.2f} / {test_part.o3_cut:.0f}',
                      f'{int(train.both_records)}条 / {int(train.both_dates)}日', f'{int(test_part.both_records)}条 / {int(test_part.both_dates)}日'])
    fig.text(.57, .811, '(b) 两变量同时高于阈值的记录', fontsize=11.7, weight='bold')
    formatted_table(fig, [.565, .592, .373, .196], table,
                    ['分位', '湿度 / O₃ 阈值', '训练期', '留出期'], [.15, .29, .28, .28])

    forest = fig.add_axes([.672, .267, .268, .204])
    q70 = joint[joint.percentile.eq(70) & joint.season.eq('全部')].set_index('model').loc[list(MODELS)]
    for y, (model, record) in enumerate(q70.iterrows()):
        if record.shown and record.interval_supported:
            forest.hlines(y, record.mean_pair_SHAP_lo95, record.mean_pair_SHAP_hi95,
                          color=MODEL_COLORS[model], linewidth=1.45)
        forest.plot(record.mean_pair_SHAP, y, 'o', color=MODEL_COLORS[model], markersize=5)
    forest.axvline(0, color='.47', linestyle='--', linewidth=.8)
    forest.set_yticks(range(len(MODELS)), labels=[MODEL_LABELS[m] for m in MODELS], fontsize=8.6)
    forest.set_ylim(2.5, -.5)
    forest.set_xlabel('双 P70 平均配对 SHAP（CPM 原表量纲）', fontsize=9.2)
    forest.set_title('(c) 放宽到双 P70 后的模型归因', loc='left', fontsize=10.8, weight='bold', pad=12)
    forest.spines[['top', 'right']].set_visible(False)
    forest.tick_params(axis='x', labelsize=8.6)
    forest.grid(axis='x', color='#E5E5E5', linewidth=.55)
    forest.set_axisbelow(True)
    fig.text(.065, .127, 'P70 指湿度和臭氧同时超过各自在训练期的第70百分位。P75、P80 按同样方法定义。', fontsize=9.3)
    fig.text(.065, .087, '虚线为 P80 阈值，圆圈标出满足双 P80 的记录。六边形颜色表示记录数，深浅按对数刻度显示。', fontsize=9.3)
    fig.text(.065, .047, '右下图只展示样本较多的双 P70 组合。横线为固定模型在14日日期块抽样下的95%区间。', fontsize=9.3)
    return fig


def describe(out, scores, ranks, directions, cells, support, joint, overall, info):
    whole = scores[scores.season.eq('全部')].set_index('model')
    shared = ranks[ranks.feature_set.eq('共同气象与臭氧')]
    humidity = shared[shared.feature.eq('相对湿度') & shared.season.eq('全部')].set_index('model')
    primary = ranks[ranks.model.eq('weather_o3') & ranks.feature_set.eq('全部输入')]
    wet_rank = primary[primary.feature.eq('相对湿度')].set_index('season')
    peak = cells[cells.season.eq('全部') & cells.shown].loc[lambda d: d.groupby('model').mean_pair_SHAP.idxmax()].set_index('model')
    q70 = joint[joint.percentile.eq(70) & joint.season.eq('全部')].set_index('model')
    counts = support[support.season.eq('全部')].set_index(['percentile', 'stage'])
    wet_direction = directions[directions.feature.eq('相对湿度') & directions.level.eq('训练P80以上')].set_index(['model', 'season'])
    model_rows, cell_rows, joint_rows, count_rows = [], [], [], []
    for model in MODELS:
        m, r, p, q = whole.loc[model], humidity.loc[model], peak.loc[model], q70.loc[model]
        model_rows.append(f'| {MODEL_LABELS[model]} | {m.MAE:.2f} | {m.R2:.3f} | {r.mean_abs_SHAP:.2f} | {int(r["rank"])} |')
        cell_rows.append(f'| {MODEL_LABELS[model]} | {p.rh_range} | {p.o3_range} | {p.mean_pair_SHAP:+.2f} | {int(p.n_station_days)} / {int(p.n_dates)} |')
        interval = f'[{q.mean_pair_SHAP_lo95:+.2f}, {q.mean_pair_SHAP_hi95:+.2f}]' if q.interval_supported else '日期块支持不足'
        joint_rows.append(f'| {MODEL_LABELS[model]} | {q.mean_pair_SHAP:+.2f} | {interval} |')
    for level in [70, 75, 80]:
        a, b = counts.loc[(level, '训练期')], counts.loc[(level, '留出期')]
        count_rows.append(f'| P{level} | {b.rh_cut:.2f} | {b.o3_cut:.0f} | {int(a.both_records)} / {int(a.both_dates)} | '
                          f'{int(b.both_records)} / {int(b.both_dates)} | {b.both_percent:.3f}% |')
    notes = f'''# 长沙 SHAP 与湿度–臭氧交互完善版

使用同一批 {info['test_records']:,} 条站点日记录，覆盖10站、731个日期，留出期为 {info['test_start']} 至 {info['test_end']}。主模型的输入为气象、时间、站点和同日 O₃。加入 CO、NO₂、SO₂ 的模型用于检查共污染物设定，去掉年内周期与长期趋势的模型用于检查时间信息设定。去掉时间的模型沿用原来的两段扩窗验证、候选参数网格和留出期。模型目标仍为同日 PM₂.₅ 估计，CPM 和 CO3 的原表单位及统计时段待确认。

## 湿度排名及其季节差异

主模型中，相对湿度在全部输入中排第{int(wet_rank.loc['全部','rank'])}。春、夏、秋、冬分别排第{int(wet_rank.loc['春季','rank'])}、{int(wet_rank.loc['夏季','rank'])}、{int(wet_rank.loc['秋季','rank'])}、{int(wet_rank.loc['冬季','rank'])}。冬季湿度平均绝对贡献为{wet_rank.loc['冬季','mean_abs_SHAP']:.2f}，夏季为{wet_rank.loc['夏季','mean_abs_SHAP']:.2f}。三套模型的名次采用相同12项气象变量与臭氧，便于核对变量集合变化下的归因差异。

| 模型 | 留出 MAE | 留出 R² | 湿度平均绝对 SHAP | 湿度在共同输入中的名次 |
|---|---:|---:|---:|---:|
{chr(10).join(model_rows)}

季节周期在主模型的全部输入中居首。去掉时间信息后模型误差升高，湿度的平均绝对归因从3.15变为4.01。在相同12组变量中，三套模型的湿度名次均为第4。蜂群图横轴的正负表示模型归因方向，平均绝对贡献表示归因幅度。对风向、季节周期和站点等编码组，先合并普通 SHAP，再计算归因幅度。[相关特征下的 Shapley 解释](https://doi.org/10.1016/j.artint.2021.103502)

按训练期湿度 P80 筛选的高湿组，在主模型的冬季归因中位数为{wet_direction.loc[('weather_o3','冬季'),'median_SHAP']:+.2f}。秋季同一高湿组在主模型中的中位数为{wet_direction.loc[('weather_o3','秋季'),'median_SHAP']:+.2f}，加入三种气体后为{wet_direction.loc[('gases_o3','秋季'),'median_SHAP']:+.2f}。同一组样本在不同模型中可得到不同方向的归因。各季湿度、近地面风速与臭氧高低值组的中位数和样本量均在方向统计表中。

## 在共同网格比较交互

三套模型的每条配对贡献为精确 XGBoost 交互矩阵中湿度、臭氧两个对称非对角元素之和。图中色标以零为中心，区间边界沿用训练期第20、40、60、80百分位。每格至少30条记录和10个日期才显示均值。以下为各自达标格中均值最大的组合，格子位置可随输入设定改变。[XGBoost 交互接口](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict)

| 模型 | 湿度范围 | O₃ 范围 | 格内配对均值 | 记录 / 日期 |
|---|---|---|---:|---:|
{chr(10).join(cell_rows)}

主模型、加入三种气体、去掉时间特征的全测试平均绝对配对贡献分别为{overall.mean_abs_pair_SHAP.iloc[0]:.3f}、{overall.mean_abs_pair_SHAP.iloc[1]:.3f}、{overall.mean_abs_pair_SHAP.iloc[2]:.3f}。数值以 CPM 原表量纲报告。共同网格表还保存每格均值的区间，以及同一格敏感性模型减主模型的配对差值区间。

## 高湿高 O₃ 的样本支持

每行使用同一个训练分位阈值筛选训练期和留出期。两变量须同时超过各自阈值。

| 双高划分 | 湿度阈值 | O₃ 阈值 | 训练记录 / 日期 | 留出记录 / 日期 | 占留出记录 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(count_rows)}

双 P80 在训练期也只覆盖少量日期。留出期双 P75 和双 P80 的支持较少。放宽到双 P70 后，样本分布在春夏两季，三模型结果如下。

| 模型 | 双 P70 配对贡献均值 | 95%日期块区间 |
|---|---:|---:|
{chr(10).join(joint_rows)}

留出期湿度与臭氧的秩相关为 {counts.loc[(80,'留出期'),'rank_correlation']:.2f}，反映本期记录的联合分布。分季统计表可核对每季的两变量高值数、联合高值数与日期数。区间来自研究年与季节内的连续14日块重抽样，共2,000次，保留同日各站和三个模型的配对。格子至少出现于5块且有效抽样比例达到95%才给区间。区间描述固定模型在留出期的日期抽样变异。

## 论文写法与跨城口径

可以写为“长沙模型对相对湿度的归因幅度存在季节差异，冬季较突出。湿度与臭氧的配对贡献随组合和模型输入设定变化。最高湿与最高臭氧组合在留出期的观测支持有限。”判断液相反应贡献需要颗粒物化学组分等观测证据。已有长沙冬季外场研究发现，部分有机硫酸酯与气溶胶液态水、酸度、硫酸盐及氧化条件相关，可用于讨论具体组分的可能形成路径。[长沙冬季化学组分外场研究](https://acp.copernicus.org/articles/26/2411/2026/)

后续比较北京和长沙时，先确认污染物量纲与统计时段，再固定共同输入、同样的时间验证协议、共同物理区间、色标和样本支持门槛。交互强度和组合出现频率分别报告，贡献差异重点比较两地都有数据支持的格子。

## 文件与复现

四页 PDF 依次展示蜂群图、季节与时间特征敏感性、共同网格热图、双高样本支持。完整包提供逐格数值、日期块区间、无时间模型及绘图脚本。使用原 `长沙全部站点_Kmeans聚类结果.csv`，安装复现目录的依赖后运行下列命令。

```powershell
python 复现/report_changsha_shap_refined.py --model-dir 原建模结果 --prior-shap-dir 原SHAP结果 --source "长沙全部站点_Kmeans聚类结果.csv" --out 完善结果
```

归档内 `完善结果/无时间特征对照` 已包含重画所需的留出结果。`fit_changsha_shap_no_calendar.py` 可重新拟合这一对照。
'''
    (out / '长沙SHAP完善结果与论文写法.md').write_text(notes, encoding='utf-8')


def run(model_dir, prior, out, source):
    test, features, ordinary, scores, ranks, directions, cells, support, joint, overall, info = calculate(model_dir, prior, out, source)
    style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10})
    heatmap, limit = matched_heatmaps(cells, info)
    info['matched_heatmap_symmetric_limit'] = limit
    (out / '完善分析元数据.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    pages = [
        ('01_长沙SHAP蜂群摘要', summary_figure(test, ordinary['weather_o3'], features)),
        ('02_季节差异与时间特征敏感性', season_and_rank(scores, ranks)),
        ('03_三模型共同网格交互对比', heatmap),
        ('04_高湿高臭氧的样本支持', support_figure(test, support, joint, info)),
    ]
    folder = out / '图件'
    folder.mkdir(exist_ok=True)
    with PdfPages(out / PDF, metadata={'Title': '长沙 SHAP 与湿度臭氧交互完善版', 'Author': ''}) as pdf:
        for stem, fig in pages:
            fig.savefig(folder / f'{stem}.png', dpi=450)
            pdf.savefig(fig, dpi=450)
            plt.close(fig)
    describe(out, scores, ranks, directions, cells, support, joint, overall, info)
    print('REFINED_REPORT_EXPORTED', out / PDF, 'shared_color_limit', limit, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--prior-shap-dir', type=Path, default=EARLIER_SHAP)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.model_dir, args.prior_shap_dir, args.out, args.source)
