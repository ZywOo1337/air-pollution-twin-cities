"""Summarize fixed-parameter date-block bootstrap SHAP zero crossings."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.analysis_libs').is_dir():
    sys.path.insert(0, str(ROOT / '.analysis_libs'))

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from met_benchmark_common import plt, style
from model_changsha_pm25_ozone import OUT as MODEL_DIR, SEASONS, TEST_START, load_records, write_csv
from shap_zero_crossing import zero_crossing_diagnostics

OUT = ROOT / 'outputs' / 'changsha_shap_threshold_bootstrap_20261107'
PDF = '长沙SHAP零交叉阈值与Bootstrap区间.pdf'
FEATURE_NAMES = ('Day_RH', 'CO3', 'ws10', 'Day_BLH')
PLOT_ORDER = ('CO3', 'Day_RH', 'ws10', 'Day_BLH')
LABELS = {'CO3': ('臭氧', '同日 O₃（CO3 原表数值）'), 'Day_RH': ('相对湿度', '相对湿度（原表数值）'),
          'ws10': ('近地面风速', '合成风速（m/s）'), 'Day_BLH': ('边界层高度', '边界层高度（m）')}
EFFECTS = {'main': '对角主效应', 'total': '普通 SHAP'}
DIRECTIONS = {'negative_to_positive': '负转正', 'positive_to_negative': '正转负'}
BLUE, ORANGE, GRAY = '#0072B2', '#D55E00', '#727272'


def read_inputs(out, model_dir, source_override, bootstrap):
    training = json.loads((model_dir / '建模元数据.json').read_text(encoding='utf-8'))
    source = source_override if source_override is not None else Path(training['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != training['source_sha256']:
        raise ValueError('Input records differ from the saved Changsha model data.')
    data = load_records(source)
    holdout = data.Date.ge(TEST_START)
    train = data.loc[~holdout].reset_index(drop=True)
    test = data.loc[holdout].reset_index(drop=True)
    path = out / 'bootstrap_shap.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != bootstrap['output_sha256']:
        raise ValueError('Bootstrap array hash does not match its metadata.')
    if (bootstrap['block_days'], bootstrap['repeats'], bootstrap['rounds']) != (14, 100, training['models']['weather_o3']['selection']['rounds']):
        raise ValueError('The bootstrap settings do not match the report design.')
    with np.load(path, allow_pickle=False) as file:
        arrays = {name: file[name] for name in file.files}
    if tuple(arrays['feature_names']) != FEATURE_NAMES or not np.array_equal(arrays['test_row_ids'], test.source_excel_row):
        raise ValueError('Bootstrap arrays must match the original test rows and feature order.')
    n = len(test)
    for effect in EFFECTS:
        assert arrays['baseline_' + effect].shape == (n, len(FEATURE_NAMES))
        assert arrays['bootstrap_' + effect].shape == (100, n, len(FEATURE_NAMES))
        assert np.isfinite(arrays['bootstrap_' + effect]).all()
    return train, test, arrays, training


def calculate(train, test, arrays):
    knots, thresholds, matches, draws = [], [], [], []
    for effect in EFFECTS:
        for season in ['全部', *SEASONS]:
            mask = np.ones(len(test), dtype=bool) if season == '全部' else test.get_season.eq(season).to_numpy()
            part = test.loc[mask].reset_index(drop=True)
            for index, feature in enumerate(FEATURE_NAMES):
                column = 'Wind_speed' if feature == 'ws10' else feature
                reference = None
                for resolution in ([20, 15, 25] if season == '全部' else [20]):
                    result = zero_crossing_diagnostics(
                        train[column].to_numpy(), part, part[column].to_numpy(),
                        arrays['baseline_' + effect][mask, index], arrays['bootstrap_' + effect][:, mask, index],
                        n_bins=resolution, min_records=30, min_dates=10, min_match_fraction=.8,
                        reference_windows=reference,
                    )
                    if resolution == 20:
                        reference = result[1]
                    labels = {'effect': effect, 'season': season, 'feature': feature, 'n_bins': resolution}
                    for destination, frame in zip([knots, thresholds, matches, draws], result):
                        destination.append(frame.assign(**labels))
    return [pd.concat(frames, ignore_index=True) for frames in [knots, thresholds, matches, draws]]


def sensitivity_table(thresholds):
    pooled = thresholds[thresholds.season.eq('全部') & thresholds.threshold.notna()]
    rows = []
    for _, original in pooled[pooled.n_bins.eq(20)].iterrows():
        for count in [15, 25]:
            same = pooled[pooled.n_bins.eq(count) & pooled.effect.eq(original.effect) & pooled.feature.eq(original.feature)
                          & pooled.anchor_id_20.eq(original.candidate_id)]
            chosen = same.iloc[0] if len(same) == 1 else None
            rows.append({'effect': original.effect, 'feature': original.feature, 'candidate_id_20': original.candidate_id,
                         'direction': original.direction, 'point_20': original.threshold, 'reportable_20': original.reportable,
                         'alternative_bins': count, 'linked_baseline_roots': len(same),
                         'alternative_point': chosen.threshold if chosen is not None else np.nan,
                         'alternative_match_fraction': chosen.match_fraction if chosen is not None else np.nan,
                         'alternative_reportable': bool(chosen.reportable) if chosen is not None else False})
    return pd.DataFrame(rows)


def header(fig, title, subtitle):
    fig.text(.065, .95, title, fontsize=18.6, weight='bold', va='top')
    fig.text(.065, .893, subtitle, fontsize=10.1, color='#454545', va='top')


def plot_curves(knots, candidates, effect, *, sample_role='holdout'):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
    pooled = knots[knots.season.eq('全部') & knots.n_bins.eq(20)]
    records = pooled[pooled.effect.eq(effect) & pooled.feature.eq('CO3')].n_records.sum()
    scope = '全时段站点日' if sample_role == 'full_fit' else '留出记录'
    header(fig, f'长沙{EFFECTS[effect]}的零交叉与重训波动',
           f'同一批 {records:,} 条{scope}样本  |  固定超参数与树数  |  14 日日期块重抽样 100 次')
    fig.subplots_adjust(left=.093, right=.957, top=.823, bottom=.215, hspace=.4, wspace=.25)
    roots = candidates[candidates.season.eq('全部') & candidates.n_bins.eq(20) & candidates.effect.eq(effect)]
    for letter, feature, ax in zip('abcd', PLOT_ORDER, axes.flat):
        common = pooled[pooled.feature.eq(feature) & pooled.supported]
        values = common[['baseline_median', 'bootstrap_lo95', 'bootstrap_hi95']].to_numpy(dtype=float)
        low, high = min(float(np.nanmin(values)), 0), max(float(np.nanmax(values)), 0)
        margin = max((high - low) * .085, .03)
        view = pooled[pooled.effect.eq(effect) & pooled.feature.eq(feature)].sort_values('bin')
        mask = view.supported.to_numpy(dtype=bool)
        x = view.x_median.to_numpy(dtype=float)
        ax.fill_between(x, view.bootstrap_lo95.where(view.supported), view.bootstrap_hi95.where(view.supported),
                        color=BLUE, alpha=.19, linewidth=0)
        ax.plot(x, view.baseline_median.where(view.supported), marker='o', color=BLUE,
                markersize=3.6, linewidth=1.4, markerfacecolor='white', zorder=3)
        ax.axhline(0, color='#696969', linewidth=.8, linestyle='--', zorder=1)
        here = roots[roots.feature.eq(feature)]
        points = here[here.threshold.notna()]
        for _, root in points.iterrows():
            color = ORANGE if root.reportable else GRAY
            if root.reportable:
                ax.hlines(0, root.lo95, root.hi95, color=color, linewidth=2, zorder=4)
            ax.plot(root.threshold, 0, 'D', color=color, markerfacecolor=color if root.reportable else 'white',
                    markersize=4.3, zorder=5)
        for _, plateau in here[here.threshold.isna()].iterrows():
            ax.hlines(0, plateau.zero_left, plateau.zero_right, color=GRAY, linewidth=1.5, linestyle=':', zorder=4)
        stable = int(points.reportable.sum())
        ax.set_title(f'({letter}) {LABELS[feature][0]}  |  达规则 {stable}/{len(points)} 个点', fontsize=10.8, weight='bold', loc='left')
        ax.set_xlabel(LABELS[feature][1], fontsize=9.4)
        ax.set_ylabel('SHAP（CPM 原表量纲）', fontsize=9.1)
        ax.set_ylim(low - margin, high + margin)
        ax.set_xlim(x[mask].min(), x[mask].max())
        ax.tick_params(labelsize=8.7)
        ax.grid(axis='y', linewidth=.6, color='#E7E7E7')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fit_label = '全量模型' if sample_role == 'full_fit' else '原模型'
    handles = [Line2D([], [], color=BLUE, marker='o', markersize=3.5, label=f'{fit_label}分箱中位数'),
               Patch(facecolor=BLUE, alpha=.19, label='重训曲线的逐点95%分位带'),
               Line2D([], [], color=ORANGE, marker='D', markersize=4.4, label='达规则的原零点及条件区间'),
               Line2D([], [], color=GRAY, marker='D', markerfacecolor='white', linestyle='none', markersize=4.4, label='匹配不足的原零点')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.51, .128), ncol=4, frameon=False,
               fontsize=8.6, handlelength=1.7, columnspacing=1.3)
    frame = '全时段记录' if sample_role == 'full_fit' else '留出记录'
    fig.text(.065, .079, f'20箱切点由拟合数据固定。横纵坐标取各箱{frame}的变量和归因中位数，每箱至少30条、10日。', fontsize=9.15)
    fig.text(.065, .041, '原曲线在相邻达标箱之间变号时线性求根。重训时同窗、同方向且唯一的根计为匹配，至少80次才报告区间。', fontsize=9.15)
    return fig


def point_text(feature, rows, with_count=False):
    if rows.empty:
        return '样本曲线无变号点'
    stable = rows[rows.reportable & rows.threshold.notna()]
    if stable.empty:
        return f'匹配不足，最高 {int(rows.matched.max())}/100'
    digits = 2 if feature == 'ws10' else 1
    results = []
    for _, item in stable.iterrows():
        label = f'{item.threshold:.{digits}f} [{item.lo95:.{digits}f}, {item.hi95:.{digits}f}]'
        if with_count:
            label += f'，{int(item.matched)}/100'
        results.append(label)
    return '\n'.join(results)


def table(fig, position, rows, headers, widths):
    ax = fig.add_axes(position)
    ax.set_axis_off()
    result = ax.table(cellText=rows, colLabels=headers, colWidths=widths, bbox=[0, 0, 1, 1], cellLoc='center')
    result.auto_set_font_size(False)
    result.set_fontsize(9.2)
    for (row, col), cell in result.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_linewidth(1)
        cell.set_facecolor('#DCEBF2' if row == 0 else ('#F2F5F6' if row % 2 else '#EAF2F7'))
        cell.get_text().set_weight('bold' if row == 0 else 'normal')
        if col == 0:
            cell.get_text().set_ha('left')
            cell.PAD = .05


def pooled_result_rows(candidates, sensitivity):
    pooled = candidates[candidates.season.eq('全部') & candidates.n_bins.eq(20)]
    rows = []
    for feature in PLOT_ORDER:
        for effect, description in EFFECTS.items():
            view = pooled[pooled.effect.eq(effect) & pooled.feature.eq(feature)]
            stable = view[view.reportable & view.threshold.notna()]
            if stable.empty:
                rows.append([LABELS[feature][0], description, point_text(feature, view), '—', '—'])
                continue
            for index, point in stable.iterrows():
                alt = sensitivity[sensitivity.effect.eq(effect) & sensitivity.feature.eq(feature)
                                  & sensitivity.candidate_id_20.eq(point.candidate_id)].sort_values('alternative_bins')
                checks = [f'{100 * value:.0f}' if np.isfinite(value) else '—' for value in alt.alternative_match_fraction]
                rows.append([LABELS[feature][0], description, point_text(feature, stable.loc[[index]], with_count=True),
                             DIRECTIONS[point.direction], ' / '.join(checks)])
    return rows


def threshold_figure(candidates, sensitivity, *, sample_role='holdout'):
    fig = plt.figure(figsize=(11.7, 8.3))
    fit_label = '全量模型' if sample_role == 'full_fit' else '原模型'
    header(fig, '过零点报告与分箱核查', f'点估计来自{fit_label}。方括号为成功匹配的重训过零点的第2.5至97.5百分位。')
    table(fig, [.067, .447, .868, .388], pooled_result_rows(candidates, sensitivity),
          ['变量', '归因口径', '过零点 [区间]，匹配次数', '方向', '15箱 / 25箱匹配次数'],
          [.15, .15, .40, .12, .18])
    seasonal = candidates[candidates.n_bins.eq(20) & candidates.feature.eq('CO3')]
    rows = [[season, *[point_text('CO3', seasonal[seasonal.season.eq(season) & seasonal.effect.eq(effect)], with_count=True)
                       for effect in EFFECTS]] for season in SEASONS]
    fig.text(.067, .393, '臭氧分季过零点', fontsize=11.6, weight='bold')
    table(fig, [.067, .156, .868, .207], rows, ['季节', '对角主效应', '普通 SHAP'], [.15, .425, .425])
    fig.text(.067, .094, '15箱和25箱沿用20箱的位置窗口。两列核查次数的分母均为100，至少80次匹配才达到报告规则。', fontsize=9.2)
    scope = '该季的全时段记录' if sample_role == 'full_fit' else '该季的留出记录'
    fig.text(.067, .054, f'每季曲线使用{scope}。过零点依赖模型归因口径，臭氧横轴为 CO3 原表数值。', fontsize=9.2)
    return fig


def write_notes(out, candidates, sensitivity, training, bootstrap):
    rows = ['| ' + ' | '.join(row) + ' |' for row in pooled_result_rows(candidates, sensitivity)]
    model = training['models']['weather_o3']
    first, last = training['test_start'], training['test_end']
    text = f'''# 长沙 SHAP 过零点与日期块 Bootstrap

参考老师转发的生态系统服务研究思路，用重训估计零交叉的位置和复现率。该论文的出版者摘要确认了 XGBoost–SHAP 与非线性阈值分析。此处的分箱、匹配和日期块规则针对长沙站点日数据单独确定。[Li 等，Ecological Indicators](https://doi.org/10.1016/j.ecolind.2026.115788)

## 训练与解释样本

沿用气象、时间、站点及同日 O₃ 的长沙主模型。固定最大深度 {model['parameters']['max_depth']}、学习率 {model['parameters']['eta']} 和 {model['selection']['rounds']} 轮树，其他超参数按原建模记录固定。对原训练段的{bootstrap['training_rows']:,}条记录按研究年与季节分层，从每层连续不重叠的{bootstrap['block_days']}日日期块中有放回抽取相同块数，共{bootstrap['repeats']}次。每个选中日期携带当日所有站点。末块和各站缺测使每次训练记录数略有变化。每次重新拟合，在同一批 {first} 至 {last} 的{bootstrap['test_rows']:,}条留出记录上计算精确 TreeSHAP。[日期块重抽样方法](https://doi.org/10.1214/aos/1176347265)

对角主效应取交互矩阵对角项。普通 SHAP 是该行对角项与各配对份额之和。模型归因的基准和已学习结构在各次重训中可随训练样本变化。湿度、臭氧、风速和边界层高度分别计算这两种曲线。[TreeSHAP 交互定义](https://pmc.ncbi.nlm.nih.gov/articles/PMC7326367/) · [XGBoost 接口](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict)

## 过零点、匹配与区间

按训练期固定分位点做20箱。横坐标为箱内变量中位数，纵坐标为归因中位数。每箱至少30条且10日。相邻达标箱归因异号时按线性插值求零点。单个精确零须经两侧异号确认，连续零区间单独记录。每个原曲线点根预先确定邻近匹配窗。重训曲线在该窗中只有一个同方向根时计为匹配。窗外新根、消失或多根均有逐次记录。

100次中至少80次匹配的点，报告成功匹配值的第2.5至97.5百分位。这个条件区间描述固定超参数、固定留出样本与既定分箱下的重训变异。曲线上阴影是每个箱中位数的逐点分位带。总体另外用15箱和25箱核查。两者先在20箱窗口中寻找唯一同向的原曲线过零点，然后继续用同一个物理窗口配对重训过零点。各季以20箱计算。逐次结果保存在CSV和NPZ中，低于报告规则的分位值留作诊断。

| 变量 | 口径 | 原过零点 [条件95%区间]，匹配次数 | 方向 | 15箱 / 25箱匹配次数 |
|---|---|---|---|---|
{chr(10).join(rows)}

## 论文用法

过零点表述为在指定模型与数据下，分箱中位 SHAP 归因从一侧变到另一侧的位置。区间端点是重训统计分位。设立污染预警或管理界线需要结合污染物统计口径、相应判据和独立风险验证。CPM、CO3 和湿度沿用原表数值，臭氧时段和浓度单位仍需核实。对匹配不足、分箱敏感和季节支持有限的结果，报告复现率与数据范围。双城比较需先统一模型输入、测量口径和过零点识别规则。

## 复现与核验

模型来源、抽块种子、每次记录数和 SHAP 可加性核验见 `bootstrap_shap_metadata.json`。`bootstrap_shap.npz` 保存原模型与100次重训的两种逐条贡献。原训练数据指纹保存在原建模元数据中。安装复现目录的依赖后，在解压根目录使用先前的 `长沙全部站点_Kmeans聚类结果.csv`。

```powershell
python 复现/bootstrap_changsha_threshold_refits.py --original 原建模结果 --source "长沙全部站点_Kmeans聚类结果.csv" --out 阈值结果
python 复现/report_changsha_zero_crossings.py --model-dir 原建模结果 --source "长沙全部站点_Kmeans聚类结果.csv" --out 阈值结果
```

使用包内已计算的 NPZ 时，可直接执行第二条命令重新出图。
'''
    (out / '长沙Bootstrap阈值方法与论文表述.md').write_text(text, encoding='utf-8')


def run(out, model_dir, source):
    bootstrap = json.loads((out / 'bootstrap_shap_metadata.json').read_text(encoding='utf-8'))
    train, test, arrays, training = read_inputs(out, model_dir, source, bootstrap)
    knots, candidates, matches, draws = calculate(train, test, arrays)
    sensitivity = sensitivity_table(candidates)
    for filename, frame in [('分箱曲线与重训分位带.csv', knots), ('原曲线过零点与条件区间.csv', candidates),
                            ('逐次过零点匹配.csv', matches), ('逐次过零检测诊断.csv', draws), ('分箱敏感性.csv', sensitivity)]:
        write_csv(frame, out / filename)
    write_notes(out, candidates, sensitivity, training, bootstrap)
    style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10})
    figures = out / '图件'
    figures.mkdir(exist_ok=True)
    pages = [('01_对角主效应零交叉', plot_curves(knots, candidates, 'main')),
             ('02_普通SHAP零交叉', plot_curves(knots, candidates, 'total')),
             ('03_过零点报告与分箱核查', threshold_figure(candidates, sensitivity))]
    with PdfPages(out / PDF, metadata={'Title': '长沙 SHAP 零交叉阈值与 Bootstrap 区间', 'Author': ''}) as pdf:
        for name, fig in pages:
            fig.savefig(figures / (name + '.png'), dpi=450)
            pdf.savefig(fig, dpi=450)
            plt.close(fig)
    print('ZERO_CROSSING_REPORT_EXPORTED', out / PDF, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    run(args.out, args.model_dir, args.source)
