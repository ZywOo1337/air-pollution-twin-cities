"""Export the Changsha pollutant distributions and XGBoost results for review."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.analysis_libs').is_dir():
    sys.path.insert(0, str(ROOT / '.analysis_libs'))

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from met_benchmark_common import SEASONS, plt, style
from plot_changsha_pollutants_by_regime import pollutant_figure, per_regime_summary

OUT = ROOT / 'outputs' / 'changsha_pm25_ozone_model_20261106'
PDF = '长沙_PM25与臭氧_XGBoost建模汇报.pdf'
BLUE, ORANGE = '#0072B2', '#D55E00'
MODEL_LABELS = {
    'weather': '气象、时间与站点',
    'weather_o3': '气象、时间与站点 + O₃',
    'gases': '气象、时间与站点 + CO、NO₂、SO₂',
    'gases_o3': '气象、时间与站点 + CO、NO₂、SO₂ + O₃',
}


def heading(fig, title, subtitle):
    fig.text(.07, .951, title, fontsize=19, weight='bold', va='top')
    fig.text(.07, .891, subtitle, fontsize=11, color='#444444', va='top')


def metrics_figure(scores, gains, importance, meta):
    fig = plt.figure(figsize=(11.7, 8.27))
    heading(fig, '加入臭氧后，PM₂.₅ 的估计误差如何变化',
            f'留出测试期 {meta["test_start"]} 至 {meta["test_end"]}  |  {meta["test_records"]:,} 条站点日记录  |  两组比较采用相同测试记录')
    whole = scores[scores.season.eq('全部')].set_index('model')
    table_ax = fig.add_axes([.07, .657, .88, .184])
    table_ax.set_axis_off()
    cells = [[label, f'{whole.loc[name, "MAE"]:.2f}', f'{whole.loc[name, "RMSE"]:.2f}',
              f'{whole.loc[name, "R2"]:.3f}', f'{whole.loc[name, "bias"]:+.2f}']
             for name, label in MODEL_LABELS.items()]
    table = table_ax.table(cellText=cells, colLabels=['输入变量', 'MAE 平均绝对误差', 'RMSE 均方根误差', '决定系数 R²', '平均偏差'],
                           colWidths=[.44, .15, .16, .12, .13], cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_linewidth(1)
        cell.set_facecolor('#DFEBF1' if row == 0 else ['#F7F7F7', '#EBF5FA', '#F7F7F7', '#FFF0E7'][row - 1])
        cell.get_text().set_weight('bold' if row == 0 else 'normal')
        if col == 0:
            cell.get_text().set_ha('left')
            cell.PAD = .035

    left = fig.add_axes([.112, .207, .389, .357])
    rank_seasons = ['全部', *SEASONS]
    gain_view = gains[gains.metric.eq('MAE') & gains.block_days.eq(14)]
    positions = np.arange(len(rank_seasons))
    for group, color, offset, marker, label in [
        ('主比较', BLUE, -.13, 'o', '气象基准'),
        ('共污染物调整', ORANGE, .13, 's', '另含 CO、NO₂、SO₂'),
    ]:
        rows = gain_view[gain_view.comparison.eq(group)].set_index('season').loc[rank_seasons]
        left.hlines(positions + offset, rows.lo95, rows.hi95, color=color, linewidth=1.5)
        left.plot(rows.gain, positions + offset, linestyle='none', marker=marker, markersize=5.4,
                  color=color, label=label)
    left.axvline(0, linestyle='--', linewidth=.8, color='.48')
    left.set_yticks(positions, labels=rank_seasons)
    left.set_ylim(len(positions) - .52, -.5)
    left.set_xlabel('加入 O₃ 后减少的平均绝对误差（原表 CPM 数值）', fontsize=9.2)
    left.set_title('(a) 同一测试集上 O₃ 的增量', loc='left', fontsize=12, weight='bold', pad=23)
    left.legend(loc='upper left', bbox_to_anchor=(-.012, 1.10), frameon=False, ncol=2,
                fontsize=8.4, borderaxespad=0, handletextpad=.45, columnspacing=.9)

    right = fig.add_axes([.648, .207, .296, .357])
    top = importance[importance.model.eq('weather_o3') & importance.season.eq('全部')].nsmallest(8, 'rank')
    bars = right.barh(top.feature, top.mean_abs_SHAP,
                      color=[ORANGE if name == 'O₃' else BLUE for name in top.feature], height=.58)
    right.bar_label(bars, fmt='%.2f', padding=3, fontsize=8.7)
    right.invert_yaxis()
    right.set_xlim(0, top.mean_abs_SHAP.max() * 1.22)
    right.set_title('(b) 加入 O₃ 后的模型贡献排序', loc='left', fontsize=12, weight='bold', pad=10)
    right.set_xlabel('平均绝对 SHAP 值（原表 CPM 数值）', fontsize=9.2)

    for ax in [left, right]:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', color='.90', linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
    fig.text(.07, .116, '左图的数值越大，表示加入 O₃ 后误差降得越多。横线为按连续14日块重抽样得到的95%区间。', fontsize=9.4)
    fig.text(.07, .078, '右图按测试记录的平均绝对贡献排序。同一物理量的编码列先合并，再计算绝对值的均值。', fontsize=9.4)
    fig.text(.07, .04, '平均偏差是预测减观测的均值，正值为平均高估。误差和贡献沿用原表 CPM 量纲。', fontsize=9.4)
    return fig


def ozone_dependence(predictions):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.27), sharex=True, sharey=True)
    heading(fig, '臭氧在不同季节怎样进入 PM₂.₅ 的预测',
            '每个点对应测试期的一个站点日。点的颜色表示当天的相对湿度。')
    fig.subplots_adjust(left=.09, right=.882, top=.821, bottom=.192, hspace=.33, wspace=.16)
    norm = mpl.colors.Normalize(predictions.Day_RH.min(), predictions.Day_RH.max())
    bands = []
    for letter, season, ax in zip('abcd', SEASONS, axes.flat):
        part = predictions[predictions.get_season.eq(season)].copy()
        ax.scatter(part.CO3, part.O3_SHAP_weather_o3, c=part.Day_RH, cmap='viridis', norm=norm,
                   s=8, linewidths=0, alpha=.38, rasterized=True)
        part['ozone_bin'] = pd.qcut(part.CO3, 8, duplicates='drop')
        medians = part.groupby('ozone_bin', observed=True).agg(
            O3_median=('CO3', 'median'), SHAP_median=('O3_SHAP_weather_o3', 'median'),
            n=('CPM', 'size'), O3_min=('CO3', 'min'), O3_max=('CO3', 'max'),
        ).reset_index(drop=True)
        medians.insert(0, 'season', season)
        bands.append(medians)
        ax.plot(medians.O3_median, medians.SHAP_median, color='black', marker='o',
                markerfacecolor='white', markeredgecolor='black', markersize=3.5, linewidth=1.35, zorder=5)
        ax.axhline(0, color='.35', linestyle='--', linewidth=.8, zorder=0)
        ax.set_title(f'({letter}) {season}  {len(part):,}条记录', loc='left', fontsize=11.5, weight='bold')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(color='.92', linewidth=.55)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel('臭氧的 SHAP 贡献\n（原表 CPM 数值）', fontsize=10.2)
    for ax in axes[1]:
        ax.set_xlabel('同站同日 O₃（CO3 原表数值）', fontsize=10.2)
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap='viridis'),
                            cax=fig.add_axes([.906, .242, .016, .511]))
    colorbar.set_label('相对湿度（原表数值）', fontsize=10.2)
    colorbar.ax.tick_params(labelsize=9)
    fig.text(.07, .117, '黑线连接每季按臭氧数值分成约八个等人数分组后的 SHAP 中位数。', fontsize=9.4)
    fig.text(.07, .079, 'SHAP 大于0表示该条记录的臭氧特征对模型预测的归因为正。散点颜色帮助读出湿度背景。', fontsize=9.4)
    fig.text(.07, .041, 'SHAP 描述模型归因。评估臭氧变化对实际颗粒物浓度的因果效应需要额外的识别设计。', fontsize=9.4)
    return fig, pd.concat(bands, ignore_index=True)


def write_report_notes(out, meta, scores, gains, importance):
    gains14 = gains[gains.metric.eq('MAE') & gains.block_days.eq(14)]
    main = gains14[gains14.comparison.eq('主比较')].set_index('season')
    adjusted = gains14[gains14.comparison.eq('共污染物调整')].set_index('season')
    all_scores = scores[scores.season.eq('全部')].set_index('model')
    rank = importance.loc[(importance.model == 'weather_o3') & (importance.season == '全部') & (importance.feature == 'O₃'), 'rank'].iloc[0]
    flags = pd.read_csv(out / '待核查值剔除敏感性.csv').set_index('model')
    gain_percent = 100 * main.loc['全部', 'gain'] / main.loc['全部', 'baseline']
    comparisons = '\n'.join(
        f'| {season} | {int(main.loc[season, "n"]):,} | {main.loc[season, "gain"]:+.2f} [{main.loc[season, "lo95"]:+.2f}, {main.loc[season, "hi95"]:+.2f}] '
        f'| {adjusted.loc[season, "gain"]:+.2f} [{adjusted.loc[season, "lo95"]:+.2f}, {adjusted.loc[season, "hi95"]:+.2f}] |'
        for season in ['全部', *SEASONS]
    )
    metrics = '\n'.join(f'| {label} | {all_scores.loc[name,"MAE"]:.2f} | {all_scores.loc[name,"RMSE"]:.2f} | '
                        f'{all_scores.loc[name,"R2"]:.3f} | {all_scores.loc[name,"bias"]:+.2f} |'
                        for name, label in MODEL_LABELS.items())
    report = f'''# 长沙 PM₂.₅ 与臭氧建模结果

在2023年3月至2025年2月留出的{meta['test_records']:,}条记录上，加入同日 O₃ 后，PM₂.₅ 模型的平均绝对误差从{main.loc['全部','baseline']:.2f}降到{main.loc['全部','with_o3']:.2f}，减少{gain_percent:.1f}%。主比较秋季改善最大，春季略有变差，春季差值区间跨0。另把 CO、NO₂、SO₂ 同时纳入两个模型，加入 O₃ 仍使全体误差下降。四季的较高 O₃ 数值分组都对应更偏正的臭氧 SHAP 中位数。

## 化学机制和观测关联

臭氧可氧化某些挥发性有机前体物，形成进入细颗粒物的二次有机气溶胶。反应箱中，α-蒎烯臭氧化的气溶胶产率会随温度和种子颗粒性质变化。[反应箱原始研究，ACP 2021](https://acp.copernicus.org/articles/21/5983/2021/)

排放、传输和气象可同时改变两种污染物的地面浓度。长株潭观测也报告了臭氧和颗粒物的相关性随月份和时间尺度变化。[长株潭观测研究，Atmosphere 2026](https://www.mdpi.com/2073-4433/17/3/316)

本研究估计的是已知同日 O₃ 时提供的附加预测信息。对实际 PM₂.₅ 的因果效应还需要针对排放、反向作用等因素的识别设计。SHAP 值描述模型的预测归因。[SHAP 官方因果解释示例](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html)

## 数据与验证

使用长沙10站的全部35,646条站点日记录。2015年3月1日至2023年2月28日的28,342条用于最终拟合，2023年3月1日至2025年2月28日的7,304条用于测试。同一天所有站点始终进入同一时间划分。两个扩窗验证期分别为2021年3月至2022年2月、2022年3月至2023年2月。

四个 XGBoost 模型采用相同的候选深度、学习率和树数范围。每个模型按两个历史验证期平均 RMSE 选择参数和树数，再用测试期前数据拟合。使用平方误差目标、直方图建树、同一随机种子和全量样本及特征。原生精确 TreeSHAP 在留出记录上计算，已逐条检查各项归因加基准预测等于模型预测。[XGBoost 官方预测说明](https://xgboost.readthedocs.io/en/stable/prediction.html)

气象输入包括合成风速、圆周编码来向、边界层高度、温湿度、气压、辐射、云量、降水和高空风场。时间特征包含年内周期及长期时间趋势，站点用独热编码。K-means 类别用在第一张图的描述分组。模型特征及参数保存在建模元数据，O₃、CPM 及其他污染物保留原表数值。污染物浓度单位、CPM统计时段以及CO3是否为MDA8仍待核实。

| 测试模型 | MAE | RMSE | R² | 平均偏差 |
|---|---:|---:|---:|---:|
{metrics}

平均偏差等于预测减观测的均值。主比较中，加入 O₃ 后平均高估由1.83增至2.90，同时 MAE 下降。

| 季节 | 测试记录数 | 气象基准加入 O₃ 后的 ΔMAE [95%区间] | 另含三种气体时的 ΔMAE [95%区间] |
|---|---:|---:|---:|
{comparisons}

ΔMAE 等于加入前的误差减去加入后的误差。正值表示估计误差减少。每次抽样在研究年与季节内按14日连续日期块抽取，保留同一块内各站记录及两套预测的配对，重复2,000次。区间反映固定模型在本测试时段内的误差差值不确定性。换用7日块后，主比较的总体和秋季区间仍在0以上，夏季和冬季区间跨0。模型的预测误差单位与原表 CPM 相同。

O₃ 在主模型的测试集平均绝对 SHAP 排名为第{int(rank)}。来向、年内周期和站点的多个编码列先合并贡献再计算重要性。依赖图中的黑线为按季节的臭氧分位分组中位数，点的颜色显示同条记录的湿度背景。

## 数据核查和敏感性

1335A站2016年2月24日与25日的 CO3 分别为177和300，明显高于同日其他站，原表行356和357需核查。主结果保留两条。固定已选参数及树数后从训练去掉这两条再估计，主比较的测试 MAE 为{flags.loc['weather','MAE']:.2f}到{flags.loc['weather_o3','MAE']:.2f}。Day_RH 有{meta['RH_above_100_count_retained']}条略高于100，沿用原表值。两个测试研究年的共同气象背景使站点日记录存在相关性，误差区间按日期块处理。

## 文件与复现

PDF 第1页为气象类别污染物分布，第2页为留出误差和 SHAP 贡献排序，第3页为分季 O₃ 依赖图。三张高清PNG可单独引用。CSV提供逐条测试预测、SHAP、类别分布、验证调参、日期块区间及异常值敏感性。模型目录为可载入的 XGBoost UBJ 文件。

在 Python 3.12 环境安装复现目录中的依赖。以先前的 `长沙全部站点_Kmeans聚类结果.csv` 作为输入，将下列路径替换为本机路径。

```powershell
python 复现/model_changsha_pm25_ozone.py --source "长沙全部站点_Kmeans聚类结果.csv" --out "重新建模"
python 复现/report_changsha_pm25_ozone.py --out "重新建模"
```

输入表哈希、软件版本和模型特征顺序记录在 `建模元数据.json` 中。
'''
    (out / '建模结果与方法.md').write_text(report, encoding='utf-8')


def run(out):
    meta = json.loads((out / '建模元数据.json').read_text(encoding='utf-8'))
    source = Path(meta['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != meta['source_sha256']:
        raise ValueError('The labeled source changed after model training.')
    data = pd.read_csv(source, usecols=['Site', 'get_season', 'Kmeans_cluster', 'CPM', 'CO3'])
    predictions = pd.read_csv(out / '测试集逐站逐日预测.csv')
    scores = pd.read_csv(out / '测试集模型指标.csv')
    gains = pd.read_csv(out / '臭氧增量误差与日期块区间.csv')
    importance = pd.read_csv(out / '测试集_SHAP重要性.csv')
    if len(data) != meta['records'] or len(predictions) != meta['test_records']:
        raise ValueError('Results do not match the recorded training and test counts.')
    style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10})
    figures = out / '图件'
    figures.mkdir(exist_ok=True)
    shape, binned = ozone_dependence(predictions)
    pages = [
        ('01_四季气象类别污染物分布', pollutant_figure(data)),
        ('02_臭氧增量与SHAP排序', metrics_figure(scores, gains, importance, meta)),
        ('03_分季臭氧SHAP依赖', shape),
    ]
    with PdfPages(out / PDF, metadata={'Title': '长沙 PM₂.₅ 与臭氧建模汇报', 'Author': ''}) as pdf:
        for stem, fig in pages:
            fig.savefig(figures / f'{stem}.png', dpi=450)
            pdf.savefig(fig, dpi=450)
            plt.close(fig)
    per_regime_summary(data).to_csv(out / '气象类别污染物分布统计.csv', index=False, encoding='utf-8-sig')
    binned.to_csv(out / '分季臭氧SHAP分组中位数.csv', index=False, encoding='utf-8-sig')
    write_report_notes(out, meta, scores, gains, importance)
    print('REPORT_EXPORTED', out / PDF, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    run(parser.parse_args().out)
