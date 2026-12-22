"""Export all-row Changsha XGBoost and SHAP diagnostics."""

import argparse
import json
from pathlib import Path

from bootstrap_changsha_full_data import OUT
from report_changsha_shap_comparison import (
    KEYS, OUT as GRID_DIR, interaction_figure, summarize_cells, summarize_features, verify_sha,
)
from report_changsha_zero_crossings import (
    EFFECTS, FEATURE_NAMES, OUT as PRIOR_DIR, calculate, plot_curves, pooled_result_rows,
    sensitivity_table, threshold_figure,
)
from model_changsha_pm25_ozone import OUT as MODEL_DIR, SOURCE, design_matrix, load_records, write_csv
from plot_changsha_shap_summary import summary_figure
from met_benchmark_common import plt, style

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


PDF = '长沙全量XGBoost_SHAP与Bootstrap阈值.pdf'
MODEL = 'weather_o3'
SHAP_COLUMNS = ['相对湿度', 'O₃', '近地面风速', '边界层高度']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_inputs(out, model_dir, source):
    bootstrap = read_json(out / 'bootstrap_shap_metadata.json')
    model_path = model_dir / '建模元数据.json'
    verify_sha(model_path, bootstrap['original_model_metadata_sha256'])
    model = read_json(model_path)
    verify_sha(source, model['source_sha256'])
    verify_sha(source, bootstrap['source_sha256'])
    original = model['models'][MODEL]
    if (bootstrap['repeats'], bootstrap['block_days'], bootstrap['rounds']) != (100, 14, original['selection']['rounds']):
        raise ValueError('Bootstrap settings do not match the fixed model and reporting design')
    if bootstrap['ordered_model_features'] != original['features'] or any(
        bootstrap['parameters'].get(name) != value for name, value in original['parameters'].items() if name != 'nthread'
    ):
        raise ValueError('Full model parameters do not match the saved specification')
    records = load_records(source)
    n = len(records)
    if n != bootstrap['training_rows'] or n != bootstrap['explained_rows'] or records.duplicated(['Site', 'Date']).any():
        raise ValueError('The full fit and explanation must include every unique station day')
    paths = {key: out / name for key, name in bootstrap['artifacts'].items()}
    for key, path in paths.items():
        verify_sha(path, bootstrap['baseline']['artifact_hashes'][key])
    shap = pd.read_csv(paths['ordinary_shap'], parse_dates=['Date'])
    pairs = pd.read_csv(paths['interaction_csv'], parse_dates=['Date'])
    for frame in [shap, pairs]:
        pd.testing.assert_frame_equal(frame[KEYS], records[KEYS])
    np.testing.assert_allclose(pairs[MODEL + '_2Phi_RH_O3'], 2 * pairs[MODEL + '_Phi_RH_O3'], rtol=1e-8)

    path = out / 'bootstrap_shap.npz'
    verify_sha(path, bootstrap['output_sha256'])
    with np.load(path, allow_pickle=False) as contents:
        arrays = {name: contents[name] for name in contents.files}
    np.testing.assert_array_equal(arrays['feature_names'], FEATURE_NAMES)
    np.testing.assert_array_equal(arrays['row_ids'], records.source_excel_row)
    for effect in EFFECTS:
        if arrays['baseline_' + effect].shape != (n, 4) or arrays['bootstrap_' + effect].shape != (100, n, 4):
            raise ValueError('Incomplete full-sample explanation arrays')
        if not np.isfinite(arrays['bootstrap_' + effect]).all():
            raise ValueError('Bootstrap arrays contain non-finite contributions')
    np.testing.assert_allclose(arrays['baseline_total'], shap[SHAP_COLUMNS], rtol=1e-7, atol=4e-5)
    np.testing.assert_allclose(arrays['baseline_main'][:, :2], pairs[[MODEL + '_main_RH', MODEL + '_main_O3']], rtol=1e-7)
    return records, shap, pairs, arrays, bootstrap


def write_notes(out, bootstrap, ranks, cells, candidates, sensitivity, metrics):
    ranking = ranks[ranks.season.eq('全部')].set_index('feature')
    top = '、'.join(f'{name}（{row.mean_abs_SHAP:.2f}）' for name, row in ranking.head(5).iterrows())
    corner = cells[cells.season.eq('全部') & cells.rh_bin.eq(5) & cells.o3_bin.eq(5)].iloc[0]
    rows = ['| ' + ' | '.join(row) + ' |' for row in pooled_result_rows(candidates, sensitivity)]
    draws = [row['training_rows'] for row in bootstrap['replicate_diagnostics']]
    notes = f'''# 长沙全量 XGBoost、SHAP 与过零点

## 模型和数据

以 PM₂.₅（CPM）为因变量，输入气象、时间、站点及同站同日 O₃（CO3）。保留长沙{bootstrap['sites']}个站点，从 {bootstrap['date_start']} 至 {bootstrap['date_end']} 共{bootstrap['dates']:,}个观测日、{bootstrap['training_rows']:,}条站点日记录，逐站使用。固定原来通过时间验证选定的27个输入列、最大树深3、学习率0.035和{bootstrap['rounds']}轮，使用全部记录重新拟合。原表的 CPM、CO3 和湿度数值直接用于结果，污染物单位及臭氧平均时段仍待核实。

全量模型的归因使用同一批站点日记录。时间外预测精度另引此前的留出试验，原模型用截至2023年2月的28,342条训练、用2023年3月至2025年2月的{int(metrics.n):,}条测试，MAE {metrics.MAE:.2f}，RMSE {metrics.RMSE:.2f}，R² {metrics.R2:.3f}。

## 全量 SHAP 摘要和湿度 × 臭氧交互

平均绝对普通 SHAP 前五项依次为{top}。重要性用贡献幅度排序，正负方向看点位或分箱曲线。同日 O₃ 的归因是模型中的统计关联。

配对热图沿用上一版训练期 P20、P40、P60、P80 边界，数值取交互矩阵两个对称项之和的格内平均。最高湿度和最高 O₃ 的交叉格只有{int(corner.n_station_days)}条、{int(corner.n_dates)}日，低于30条且10日的显示门槛。逐格数值和分季结果见 CSV。

## 过零点与重训区间

全量模型的对角主效应和普通 SHAP 分别做曲线。以全时段变量分位点分20箱，以箱内变量和归因中位数为横纵坐标，在相邻达标箱变号时线性插值。每箱至少30条且10日。按研究年和季节分层，在各层有放回抽取14日日期块，重复100次。每个日期保留该日各站记录，各次训练样本量为{min(draws):,}至{max(draws):,}条。每次固定参数重训，并在同一套全量参考数据上计算精确 TreeSHAP。

当预先确定的窗口内只有一个同方向过零点时计为匹配。至少80/100次匹配才报告条件95%区间，取成功匹配阈值的第2.5和第97.5百分位。15箱和25箱使用20箱确定的匹配窗口。区间端点反映该模型、样本和规则下的重训变异。曲线过零用于描述归因方向切换，污染风险管理界线需要另行定义和验证。

| 变量 | 归因口径 | 过零点 [条件95%区间]，匹配次数 | 方向 | 15箱 / 25箱匹配次数 |
|---|---|---|---|---|
{chr(10).join(rows)}

## 复现

在解压根目录用原始聚类结果 `长沙全部站点_Kmeans聚类结果.csv`，按 `复现/requirements.txt` 安装依赖。

```powershell
python 复现/bootstrap_changsha_full_data.py --original 原建模结果 --source "长沙全部站点_Kmeans聚类结果.csv" --out 全量结果
python 复现/report_changsha_full_data.py --model-dir 原建模结果 --grid-dir 原分箱 --prior-dir 原留出阈值 --source "长沙全部站点_Kmeans聚类结果.csv" --out 全量结果
```

包内的模型、逐条 SHAP、精确配对交互、重训数组和数据指纹可用于直接执行第二条命令。`过零点_全量与原留出并列.csv` 按分析批次列出两次拟合的过零点，便于核对样本期变更后的差异。
'''
    (out / '长沙全量建模与阈值说明.md').write_text(notes, encoding='utf-8')


def run(out, model_dir, grid_dir, prior_dir, source):
    data, shap, pairs, arrays, bootstrap = read_inputs(out, model_dir, source)
    features, _, _ = design_matrix(data)
    cuts = {key: np.asarray(value) for key, value in read_json(grid_dir / '分箱与图件元数据.json')['cuts'].items()}
    ranks, levels = summarize_features(data, features, {MODEL: shap}, cuts)
    cells = summarize_cells(pairs, cuts['Day_RH'], cuts['CO3'], models=[MODEL])
    if cells.loc[cells.season.eq('全部'), 'n_station_days'].sum() != len(data):
        raise ValueError('Heatmap bins must cover all station days')
    print('FULL_INPUTS_VERIFIED', len(data), flush=True)
    knots, candidates, matches, draws = calculate(data, data, arrays)
    sensitivity = sensitivity_table(candidates)
    prior = pd.read_csv(prior_dir / '原曲线过零点与条件区间.csv')
    fields = ['effect', 'feature', 'threshold', 'direction', 'matched', 'lo95', 'hi95', 'reportable']
    comparison = pd.concat([
        frame.loc[frame.season.eq('全部') & frame.n_bins.eq(20), fields].assign(analysis_scope=scope)
        for scope, frame in [('全量拟合和解释', candidates), ('原时间留出解释', prior)]
    ], ignore_index=True)
    for name, table in [
        ('全量SHAP重要性_总体和分季', ranks), ('全量SHAP方向_总体和分季', levels), ('湿度臭氧交互_总体和分季', cells),
        ('分箱曲线与重训分位带', knots), ('原曲线过零点与条件区间', candidates), ('逐次过零点匹配', matches),
        ('逐次过零检测诊断', draws), ('分箱敏感性', sensitivity), ('过零点_全量与原留出并列', comparison),
    ]:
        write_csv(table, out / (name + '.csv'))
    metrics = pd.read_csv(model_dir / '测试集模型指标.csv').query('model == @MODEL and season == "全部"').iloc[0]
    write_notes(out, bootstrap, ranks, cells, candidates, sensitivity, metrics)

    style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10})
    scope = 'full_fit'
    span = {'test_start': bootstrap['date_start'], 'test_end': bootstrap['date_end'], 'test_records': len(data)}
    figures = out / '图件'
    figures.mkdir(exist_ok=True)
    pages = [
        ('01_全量SHAP摘要', summary_figure(data, shap, features, sample_role=scope)),
        ('02_全量湿度臭氧交互', interaction_figure(cells, cuts['Day_RH'], cuts['CO3'], span, sample_role=scope)[0]),
        ('03_对角主效应零交叉', plot_curves(knots, candidates, 'main', sample_role=scope)),
        ('04_普通SHAP零交叉', plot_curves(knots, candidates, 'total', sample_role=scope)),
        ('05_过零点与分箱核查', threshold_figure(candidates, sensitivity, sample_role=scope)),
    ]
    with PdfPages(out / PDF, metadata={'Title': '长沙全量 XGBoost、SHAP 与 Bootstrap 阈值', 'Author': ''}) as pdf:
        for name, figure in pages:
            figure.savefig(figures / (name + '.png'), dpi=450)
            pdf.savefig(figure, dpi=450)
            plt.close(figure)
    print('FULL_REPORT_EXPORTED', out / PDF, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--grid-dir', type=Path, default=GRID_DIR)
    parser.add_argument('--prior-dir', type=Path, default=PRIOR_DIR)
    parser.add_argument('--source', type=Path, default=SOURCE)
    options = parser.parse_args()
    run(options.out, options.model_dir, options.grid_dir, options.prior_dir, options.source)
