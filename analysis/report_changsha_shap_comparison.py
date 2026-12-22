"""Summarize the existing Changsha model and its exact humidity–ozone interactions."""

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
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from met_benchmark_common import plt, style
from model_changsha_pm25_ozone import OUT as MODEL_DIR, SEASONS, TEST_START, design_matrix, load_records
from plot_changsha_shap_summary import summary_figure

OUT = ROOT / 'outputs' / 'changsha_shap_summary_interactions_20261106'
PDF = '长沙_SHAP摘要与湿度臭氧交互_汇报.pdf'
MODELS = ['weather_o3', 'gases_o3']
KEYS = ['source_excel_row', 'Site', 'Date']
QUANTILES = [.2, .4, .6, .8]
MIN_RECORDS, MIN_DATES = 30, 10
GRID_SIZE = len(QUANTILES) + 1


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.10g')


def verify_sha(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Input does not match its recorded hash: {path}')


def bins(values, cuts):
    # Put records exactly on a cut into the lower bin.
    return np.searchsorted(cuts, values, side='left')


def labels(cuts, decimals):
    text = [f'{value:.{decimals}f}' for value in cuts]
    return [f'≤{text[0]}', *[f'{lower}至{upper}' for lower, upper in zip(text[:-1], text[1:])], f'>{text[-1]}']


def summarize_cells(test, rh_cuts, ozone_cuts, *, models=MODELS):
    cells = test.assign(rh_bin=bins(test.Day_RH, rh_cuts), o3_bin=bins(test.CO3, ozone_cuts))
    rows = []
    for season in ['全部', *SEASONS]:
        subset = cells if season == '全部' else cells[cells.get_season.eq(season)]
        grouped = dict(tuple(subset.groupby(['rh_bin', 'o3_bin'], sort=False)))
        for rh in range(GRID_SIZE):
            for ozone in range(GRID_SIZE):
                part = grouped.get((rh, ozone), subset.iloc[:0])
                n, days = len(part), part.Date.nunique()
                for model in models:
                    values = part[model + '_2Phi_RH_O3']
                    rows.append({
                        'model': model, 'season': season, 'rh_bin': rh + 1, 'o3_bin': ozone + 1,
                        'rh_range': labels(rh_cuts, 2)[rh], 'o3_range': labels(ozone_cuts, 0)[ozone],
                        'n_station_days': n, 'n_dates': days, 'shown_on_heatmap': n >= MIN_RECORDS and days >= MIN_DATES,
                        'mean_pair_SHAP': values.mean(), 'median_pair_SHAP': values.median(),
                        'mean_abs_pair_SHAP': values.abs().mean(), 'positive_share': values.gt(0).mean(),
                    })
    return pd.DataFrame(rows)


def summarize_features(test, features, shap_frames, cuts):
    rank_rows, level_rows = [], []
    for model, shap in shap_frames.items():
        values = shap.drop(columns=[*KEYS, 'get_season', 'CO3', 'Day_RH', '基准预测'])
        for season in ['全部', *SEASONS]:
            mask = pd.Series(True, index=test.index) if season == '全部' else test.get_season.eq(season)
            importance = values.loc[mask].abs().mean().sort_values(ascending=False, kind='stable')
            for rank, (feature, value) in enumerate(importance.items(), start=1):
                rank_rows.append({'model': model, 'season': season, 'rank': rank,
                                  'feature': feature, 'mean_abs_SHAP': value, 'n': int(mask.sum())})
            for feature, column in [('相对湿度', 'Day_RH'), ('近地面风速', 'ws10'), ('O₃', 'CO3')]:
                lower, upper = cuts[column][[0, -1]]
                original = test[column] if column in test else features[column]
                for level, selected in [('训练P20及以下', original.le(lower)), ('训练P80以上', original.gt(upper))]:
                    choice = mask & selected
                    contribution = values.loc[choice, feature]
                    level_rows.append({'model': model, 'season': season, 'feature': feature, 'level': level,
                                       'cutoff': lower if level == '训练P20及以下' else upper,
                                       'n': int(choice.sum()), 'n_dates': test.loc[choice, 'Date'].nunique(),
                                       'median_SHAP': contribution.median(), 'mean_SHAP': contribution.mean(),
                                       'positive_share': contribution.gt(0).mean()})
    return pd.DataFrame(rank_rows), pd.DataFrame(level_rows)


def interaction_figure(cells, rh_cuts, ozone_cuts, meta, *, sample_role='holdout'):
    primary = cells[cells.model.eq('weather_o3') & cells.season.eq('全部')].sort_values(['rh_bin', 'o3_bin'])
    shown = primary.shown_on_heatmap.to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    means = primary.mean_pair_SHAP.to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    records = primary.n_station_days.to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    dates = primary.n_dates.to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    cap = max(.1, np.ceil(np.max(np.abs(means[shown])) * 10) / 10)
    norm = mpl.colors.TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
    cmap = mpl.colormaps['RdBu_r']
    fig = plt.figure(figsize=(11.7, 8.27))
    fig.text(.07, .948, '长沙相对湿度与臭氧的 SHAP 交互', fontsize=19, weight='bold', va='top')
    scope = '全时段拟合解释' if sample_role == 'full_fit' else '留出期'
    fig.text(.07, .892,
             f'{scope}  |  {meta["test_start"]} 至 {meta["test_end"]}  |  {meta["test_records"]:,}条站点日记录',
             fontsize=10.7, color='#444444', va='top')
    left = fig.add_axes([.111, .254, .313, .454])
    right = fig.add_axes([.594, .254, .313, .454])
    for ax, title in [(left, '(a) 湿度与臭氧的平均配对贡献'), (right, '(b) 每格的站点日记录数与日期数')]:
        ax.set_title(title, loc='left', fontsize=12.4, weight='bold', pad=13)
        ax.set_xticks(np.arange(GRID_SIZE) + .5, labels=labels(ozone_cuts, 0), fontsize=9)
        ax.set_yticks(np.arange(GRID_SIZE) + .5, labels=labels(rh_cuts, 2), fontsize=8.2)
        ax.set_xlim(0, GRID_SIZE)
        ax.set_ylim(0, GRID_SIZE)
        ax.set_xlabel('同站同日臭氧（CO3 原表数值）', fontsize=10.1, labelpad=6)
        ax.set_ylabel('相对湿度（原表数值）', fontsize=10.1, labelpad=6)
        ax.tick_params(length=0, pad=4)
        ax.spines[['top', 'right', 'bottom', 'left']].set_visible(False)
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            left_color = cmap(norm(means[row, col])) if shown[row, col] else '#E9E9E9'
            left.add_patch(Rectangle((col, row), 1, 1, facecolor=left_color, edgecolor='white', linewidth=1.4))
            if shown[row, col]:
                text = f'{means[row, col]:+.2f}'
                ink = 'white' if abs(means[row, col]) > .7 * cap else '#202020'
            else:
                text = '样本不足' if records[row, col] else '无记录'
                ink = '#484848'
            left.text(col + .5, row + .5, text, ha='center', va='center', color=ink,
                      fontsize=11 if shown[row, col] else 9.1, weight='bold')

            support = dates[row, col] / max(dates.max(), 1)
            right_color = mpl.colormaps['Blues'](.12 + .53 * support) if shown[row, col] else '#E9E9E9'
            right.add_patch(Rectangle((col, row), 1, 1, facecolor=right_color, edgecolor='white', linewidth=1.4))
            right.text(col + .5, row + .5, f'{records[row, col]:,}条\n{dates[row, col]:,}日', ha='center', va='center',
                       color='#202020', fontsize=9.6, linespacing=1.45)
    for ax in [left, right]:
        ax.add_patch(Rectangle((GRID_SIZE - 1, GRID_SIZE - 1), 1, 1, fill=False,
                               edgecolor='#555555', linewidth=1.2, linestyle='--'))
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.444, .254, .012, .454]))
    colorbar.set_label('配对 SHAP 交互（CPM 原表量纲）', fontsize=9.2)
    colorbar.ax.tick_params(labelsize=8.4)
    fig.text(.07, .153, '红色表示这两个变量的配对贡献使模型预测上调，蓝色表示下调。颜色以零为中心。', fontsize=9.6)
    grid_note = '沿用原时间留出分析的分箱边界，便于比较。' if sample_role == 'full_fit' else '格子按训练期第20、40、60、80百分位划分。'
    fig.text(.07, .114, f'{grid_note}每格至少30条记录、10个日期才显示贡献均值。', fontsize=9.6)
    fig.text(.07, .075, f'右上虚框表示湿度 > {rh_cuts[-1]:.2f}、臭氧 > {ozone_cuts[-1]:.0f}。{scope}共{records[-1, -1]}条、{dates[-1, -1]}日。', fontsize=9.6)
    fig.text(.07, .036, '配对值是交互矩阵中两个对称项之和。格子等宽，坐标标签给出实际原表数值范围。', fontsize=9.6)
    return fig, float(cap)


def write_notes(out, meta, ranks, levels, cells, overall, rh_cuts, ozone_cuts):
    primary = ranks[ranks.model.eq('weather_o3') & ranks.season.eq('全部')].set_index('feature')
    controlled = ranks[ranks.model.eq('gases_o3') & ranks.season.eq('全部')].set_index('feature')
    all_cells = cells[cells.model.eq('weather_o3') & cells.season.eq('全部')]
    shown = all_cells[all_cells.shown_on_heatmap]
    high = all_cells[all_cells.rh_bin.eq(GRID_SIZE) & all_cells.o3_bin.eq(GRID_SIZE)].iloc[0]
    highest = shown.loc[shown.mean_pair_SHAP.idxmax()]
    lowest = shown.loc[shown.mean_pair_SHAP.idxmin()]
    use_levels = levels[levels.model.eq('weather_o3') & levels.season.eq('全部')]
    table = []
    for feature in ['相对湿度', '近地面风速', 'O₃']:
        stats = use_levels[use_levels.feature.eq(feature)].set_index('level')
        low = stats.loc['训练P20及以下']
        upper = stats.loc['训练P80以上']
        table.append(f'| {feature} | {int(primary.loc[feature,"rank"])} | {primary.loc[feature,"mean_abs_SHAP"]:.2f} '
                     f'| {low.median_SHAP:+.2f}（{int(low.n):,}条） | {upper.median_SHAP:+.2f}（{int(upper.n):,}条） |')
    table_text = '\n'.join(table)
    notes = f'''# 长沙 XGBoost 的 SHAP 摘要与湿度–臭氧交互

使用已训练的 PM₂.₅ 模型和独立留出的 {meta['test_records']:,} 条站点日记录，测试期为 {meta['test_start']} 至 {meta['test_end']}。主图对应气象、时间和站点加同日臭氧的模型。CSV 中另保存加入 CO、NO₂、SO₂ 后的同口径结果。

## SHAP 蜂群图

每个点表示一条留出记录的模型归因。横坐标为对该条预测的贡献，右侧为正，左侧为负。按平均绝对 SHAP 值排序。风向、年内周期和站点的编码列先合并归因再排序。具有连续大小顺序的变量按本测试期第5至95百分位归一着色。灰点表示需要作为整体解释的编码组。[SHAP 蜂群图说明](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/beeswarm.html)

年内季节周期排第{int(primary.loc['年内季节周期','rank'])}，平均绝对归因为{primary.loc['年内季节周期','mean_abs_SHAP']:.2f}。相对湿度排第{int(primary.loc['相对湿度','rank'])}。以下对照使用训练期定义的低值和高值组，并报告实际测试记录的 SHAP 中位数。

| 变量 | 全部输入中的排名 | 平均绝对 SHAP | 低值组贡献中位数 | 高值组贡献中位数 |
|---|---:|---:|---:|---:|
{table_text}

高值和低值组分别定义为训练期第80百分位以上、第20百分位及以下。同一组内的日期、气象和共污染物条件仍有差异。逐季和共污染物调整后的排名、分组方向可在CSV中查看。另含 CO、NO₂、SO₂ 的模型里，相对湿度排第{int(controlled.loc['相对湿度','rank'])}，臭氧排第{int(controlled.loc['O₃','rank'])}。

## 湿度和臭氧的交互热力图

对每条记录，用 XGBoost 的精确 `pred_interactions=True` 计算交互矩阵。湿度和臭氧的完整配对贡献是两个对称的非对角元素之和，即 `2 × Φ(RH,O₃)`。矩阵的对角元素为各变量的主效应。各行与列求和回到普通 SHAP，包含基准项的全矩阵求和回到模型预测。所有留出记录的矩阵已核对对称性和可加性。[XGBoost 预测接口](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict) · [TreeSHAP 交互原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7326367/)

用训练期的第20、40、60、80百分位固定5×5分箱。每格等权汇总实际站点日记录。图上的红蓝表示配对贡献的均值，右图给出记录数和日期数。选择每格至少30条且覆盖至少10个日期的展示门槛，{len(shown)}/{GRID_SIZE ** 2}格达标。该门槛是描述性展示规则。所有格的统计、支持标记和分季结果均保存在CSV中。

湿度高于{rh_cuts[-1]:.2f}且臭氧高于{ozone_cuts[-1]:.0f}的右上格只有{int(high.n_station_days)}条记录、{int(high.n_dates)}个日期，标为样本不足。达标格中，最正的格均值是{highest.mean_pair_SHAP:+.2f}，对应湿度{highest.rh_range}、臭氧{highest.o3_range}，共{int(highest.n_station_days)}条、{int(highest.n_dates)}日。最负的格均值是{lowest.mean_pair_SHAP:+.2f}，对应湿度{lowest.rh_range}、臭氧{lowest.o3_range}，共{int(lowest.n_station_days)}条、{int(lowest.n_dates)}日。

全体测试记录的平均绝对配对贡献为{overall.loc['weather_o3','mean_abs_pair_SHAP']:.3f}。另含 CO、NO₂、SO₂ 时为{overall.loc['gases_o3','mean_abs_pair_SHAP']:.3f}，其格内贡献随输入设定变化。两套模型的配对值均沿用 CPM 原表量纲。

## 论文表述与后续双城对照

当前结果支持描述长沙模型怎样利用湿度和臭氧，以及哪些实际组合得到正负配对归因。判断液相反应是否主导还需颗粒物化学组分等机制证据。已有反应箱研究在特定条件下观察到臭氧氧化有机前体物生成二次气溶胶，可作为机制讨论的文献依据。[反应箱原始研究](https://acp.copernicus.org/articles/21/5983/2021/)

北京纳入时先核实两城 CPM、CO3 的统计时段和量纲，再使用同一模型输入、时间验证协议、物理分箱边界、色标、完整配对贡献定义及展示门槛。优先比较两城都有观测支持的格子，并记录两套模型各自的 SHAP 基准。蜂群图颜色表示变量在本城的相对高低，跨城横轴的绝对贡献需要同一目标量纲。

## 复现

结果包附原模型、输入字段及其指纹、留出集普通 SHAP、交互值、分箱统计和绘图脚本。使用先前的 `长沙全部站点_Kmeans聚类结果.csv`。复现时先计算逐条交互，再生成报告。

```powershell
python 复现/compute_changsha_shap_interactions.py --model-dir 原建模结果 --source "长沙全部站点_Kmeans聚类结果.csv" --out 新分析
python 复现/report_changsha_shap_comparison.py --model-dir 原建模结果 --source "长沙全部站点_Kmeans聚类结果.csv" --out 新分析
```
'''
    (out / '长沙SHAP结果与读图说明.md').write_text(notes, encoding='utf-8')


def run(model_dir, out, source_override):
    meta = json.loads((model_dir / '建模元数据.json').read_text(encoding='utf-8'))
    compute = json.loads((out / 'SHAP交互计算元数据.json').read_text(encoding='utf-8'))
    source = source_override if source_override is not None else Path(meta['source'])
    verify_sha(source, meta['source_sha256'])
    if compute['source_sha256'] != meta['source_sha256']:
        raise ValueError('Interaction rows and saved model use different source data.')
    interactions_path = out / compute['output_csv']
    verify_sha(interactions_path, compute['output_csv_sha256'])
    interactions = pd.read_csv(interactions_path, parse_dates=['Date'])
    data = load_records(source)
    features, _, _ = design_matrix(data)
    mask = data.Date.ge(TEST_START)
    test = data.loc[mask].reset_index(drop=True)
    test_features = features.loc[mask].reset_index(drop=True)
    pd.testing.assert_frame_equal(test[KEYS], interactions[KEYS])
    shap_frames = {}
    for model in MODELS:
        path = model_dir / f'测试集_SHAP_{model}.csv'
        verify_sha(path, compute['models'][model]['saved_shap_sha256'])
        frame = pd.read_csv(path, parse_dates=['Date'])
        pd.testing.assert_frame_equal(test[KEYS], frame[KEYS])
        shap_frames[model] = frame

    training = features.loc[~mask, ['Day_RH', 'CO3', 'ws10']]
    cuts = {column: training[column].quantile(QUANTILES).to_numpy(dtype=float) for column in training}
    # Use raw humidity and ozone values for the cutpoints displayed on the heatmap.
    for column in ['Day_RH', 'CO3']:
        cuts[column] = data.loc[~mask, column].quantile(QUANTILES).to_numpy(dtype=float)
    rh_cuts, ozone_cuts = cuts['Day_RH'], cuts['CO3']
    cells = summarize_cells(interactions, rh_cuts, ozone_cuts)
    for model in MODELS:
        whole = cells[cells.model.eq(model) & cells.season.eq('全部')]
        if whole.n_station_days.sum() != len(test):
            raise AssertionError('Heatmap bins must account for every held-out row.')
    ranks, levels = summarize_features(test, test_features, shap_frames, cuts)
    overall = pd.DataFrame([
        {'model': model, 'n': len(test), 'mean_pair_SHAP': interactions[model + '_2Phi_RH_O3'].mean(),
         'median_pair_SHAP': interactions[model + '_2Phi_RH_O3'].median(),
         'mean_abs_pair_SHAP': interactions[model + '_2Phi_RH_O3'].abs().mean(),
         'positive_share': interactions[model + '_2Phi_RH_O3'].gt(0).mean()}
        for model in MODELS
    ]).set_index('model')
    save_csv(cells, out / '湿度臭氧分箱交互与样本支持.csv')
    save_csv(ranks, out / 'SHAP分季与总体排序.csv')
    save_csv(levels, out / '湿度风速臭氧高低组SHAP方向.csv')
    save_csv(overall.reset_index(), out / '湿度臭氧交互总体统计.csv')

    style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10})
    summary = summary_figure(test, shap_frames['weather_o3'], test_features)
    heatmap, color_limit = interaction_figure(cells, rh_cuts, ozone_cuts, meta)
    figures = out / '图件'
    figures.mkdir(exist_ok=True)
    with PdfPages(out / PDF, metadata={'Title': '长沙 SHAP 摘要与湿度臭氧交互', 'Author': ''}) as pdf:
        for stem, fig in [('01_长沙SHAP蜂群摘要', summary), ('02_长沙湿度臭氧SHAP交互与样本支持', heatmap)]:
            fig.savefig(figures / f'{stem}.png', dpi=450)
            pdf.savefig(fig, dpi=450)
            plt.close(fig)
    write_notes(out, meta, ranks, levels, cells, overall, rh_cuts, ozone_cuts)
    details = {'model': 'weather_o3', 'paired_contribution': '2 times the off-diagonal entry',
               'train_cutpoint_quantiles': QUANTILES, 'cuts': {key: value.tolist() for key, value in cuts.items()},
               'min_station_days': MIN_RECORDS, 'min_dates': MIN_DATES, 'heatmap_symmetric_limit': color_limit,
               'test_records': len(test), 'test_dates': test.Date.nunique(), 'test_sites': test.Site.nunique(),
               'source_sha256': meta['source_sha256'], 'interaction_csv_sha256': compute['output_csv_sha256']}
    (out / '分箱与图件元数据.json').write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding='utf-8')
    print('SHAP_REPORT_EXPORTED', out / PDF, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    run(args.model_dir, args.out, args.source)
