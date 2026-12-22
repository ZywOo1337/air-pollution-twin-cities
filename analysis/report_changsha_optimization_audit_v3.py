"""Format completed independent results; no fit, model selection or protocol edit."""
import json
from pathlib import Path

import pandas as pd

from evaluate_changsha_dual_targets_v2 import ROOT, SEASONS, sha, read_json, save_csv, save_json
import diagnose_changsha_boosting_budget_v3 as budget_diagnostic


OUT = ROOT / 'outputs/changsha_optimization_20261112/独立评价'
SUP = OUT / '同输入Ridge49补充'
MODELS = ['v2_history_XGB', 'ridge49_global', 'ridge49_season_gate',
          'main_global', 'main_season_gate', 'catboost_global', 'catboost_season_gate']
ROUTES = ['main_global', 'main_season_gate', 'catboost_global', 'catboost_season_gate']


def verified_outputs(folder, metadata_name):
    metadata = read_json(folder / metadata_name)
    if metadata['status'] != 'complete':
        raise RuntimeError('Wait for independent final completion: ' + metadata_name)
    for name, expected in metadata['output_sha256'].items():
        if sha(folder / name) != expected:
            raise AssertionError('Completed independent output changed: ' + str(folder / name))
    return metadata


def selected_contexts(table):
    return table[((table.scope.eq('pooled') | table.scope.eq('season')) & table.subset.eq('all')) |
                 (table.scope.eq('pooled') & table.subset.eq('training_P90'))].copy()


def run():
    core_meta = verified_outputs(OUT, '独立评价计算元数据_v3.json')
    if core_meta['completion_counts'] != {'main': 14, 'catboost': 14, 'background': 28}:
        raise AssertionError('Core56 unit counts differ.')
    sup_meta = verified_outputs(SUP, 'Ridge49补充评价计算元数据.json')
    if sup_meta['core_metadata_sha256'] != sha(OUT / '独立评价计算元数据_v3.json'):
        raise AssertionError('Supplement bound to another core final.')
    budget_diagnostic.run(partial=False)
    budget = pd.read_csv(OUT/'主模型预算与最后100轮曲线诊断_v3.csv', float_precision='round_trip')
    core = pd.read_csv(OUT / '独立OOF评分_v3.csv', float_precision='round_trip')
    supplement = pd.read_csv(SUP / 'Ridge49同信息补充评分.csv', float_precision='round_trip')
    keys = ['target', 'model', 'scope', 'group', 'subset']
    common = supplement[supplement.model.isin(ROUTES)].merge(
        core[core.model.isin(ROUTES)], on=keys, suffixes=('_sup', '_core'), validate='one_to_one')
    if len(common) != len(supplement[supplement.model.isin(ROUTES)]):
        raise AssertionError('Supplement/core common score contexts differ.')
    for field in ['n_records', 'RMSE', 'MAE', 'R2', 'bias']:
        gap = (common[field+'_sup'] - common[field+'_core']).abs()
        missing_differs = common[field+'_sup'].isna() != common[field+'_core'].isna()
        # The independently exported wide predictions retain12 significant
        # digits. Compare scores to that export's numerical precision.
        tolerance = 1e-9 + 1e-10 * common[field+'_core'].abs()
        if missing_differs.any() or (gap.fillna(0) > tolerance).any():
            raise AssertionError('Supplement/core score differs: ' + field)
    scores = pd.concat([core[core.model.isin(MODELS)],
                        supplement[supplement.model.str.startswith('ridge49_')]], ignore_index=True)
    if scores.duplicated(keys).any():
        raise AssertionError('Duplicate report score context.')
    scores = selected_contexts(scores)
    cis = pd.read_csv(OUT / '日期块配对CI_v3.csv', float_precision='round_trip')
    ridge_ci = pd.read_csv(SUP / 'Ridge49同信息日期块配对CI.csv', float_precision='round_trip')
    chosen = cis[cis.comparison_model.isin(ROUTES) & cis.metric.eq('RMSE') &
                 cis.baseline_model.isin(['v2_history_XGB', 'training_season_median',
                                         'training_site_season_median'])].copy()
    chosen['reference_scope'] = 'older35_weather_history_or_training_median'
    ridge_ci = ridge_ci[ridge_ci.metric.eq('RMSE')].copy()
    ridge_ci['reference_scope'] = 'same49_Ridge_supplement_added_after_early_tree_folds'
    comparisons = pd.concat([chosen, ridge_ci], ignore_index=True)
    comparisons = selected_contexts(comparisons)
    comparisons['relative_RMSE_gain_percent'] = 100 * comparisons.gain_baseline_minus_comparison / comparisons.baseline
    comparisons['interval_relation_to_zero'] = comparisons.apply(
        lambda r: 'unsupported' if not r.CI_supported else
        ('above_zero' if r.gain_lo95 > 0 else ('below_zero' if r.gain_hi95 < 0 else 'includes_zero')), axis=1)
    save_csv(scores, OUT / '最终独立统计汇总_纯气象与Ridge49.csv')
    save_csv(comparisons, OUT / '最终独立统计汇总_参照配对RMSE.csv')

    lines = ['# 完成后独立统计汇总', '',
             '主49列、同49列CatBoost、背景55/56的56个单元均由原冻结评价程序完成独核；下表只列纯气象/日历与线性参照。',
             '同49列Ridge是另行冻结的补充比较，加入时早期树模型折已被检查。core报告中“未新增同49列Ridge”仅对应原core56范围。',
             '每目标为24,974条共同OOF站点日，来自2018—2024研究年；区间以固定OOF预测为条件，未经多重比较校正。', '']
    for target in ['CPM', 'CO3']:
        lines += [target + '：全年及各季原始预测', '', '| 组别/子集 | 模型 | N | RMSE | MAE | R² | 偏差 |',
                  '|---|---|---:|---:|---:|---:|---:|']
        for scope, group, subset in [('pooled', 'ALL', 'all')] + [('season', s, 'all') for s in SEASONS] + [('pooled', 'ALL', 'training_P90')]:
            part = scores[scores.target.eq(target) & scores.scope.eq(scope) & scores['group'].eq(group) & scores.subset.eq(subset)]
            indexed = part.set_index('model')
            for model in MODELS:
                r = indexed.loc[model]
                lines.append(f'| {group}/{subset} | {model} | {int(r.n_records)} | {r.RMSE:.3f} | {r.MAE:.3f} | {r.R2:.3f} | {r.bias:+.3f} |')
        lines += ['', target+'：相同49列Ridge参照的14日日期块RMSE差', '',
                  '正值表示树路线的RMSE较低，负值表示较高；2,000次配对日期块百分位区间。', '',
                  '| 组别/子集 | 路线 | 参照 | RMSE减少 | 减少比例 | 95%区间 | 区间支持 |',
                  '|---|---|---|---:|---:|---|---|']
        part = comparisons[comparisons.target.eq(target) & comparisons.baseline_model.str.startswith('ridge49_') & comparisons.block_days.eq(14)]
        for r in part.itertuples(index=False):
            interval = f'[{r.gain_lo95:+.3f}, {r.gain_hi95:+.3f}]' if r.CI_supported else '支持不足'
            lines.append(f'| {r.group}/{r.subset} | {r.comparison_model} | {r.baseline_model} | {r.gain_baseline_minus_comparison:+.3f} | {r.relative_RMSE_gain_percent:+.2f}% | {interval} | {r.interval_relation_to_zero} |')
        lines.append('')
    lines += ['预算未解决的预定标记', '',
              '所选树路线位于最终轮数预算末50轮时保留budget_unresolved。此为有限搜索预算诊断，原路线与原评分均保留。', '',
              '| 目标/外年 | 路线/选择器 | 候选/轮数/预算 | 最后100轮最佳改善 | 端点RMSE减少 | 描述斜率/100轮 |',
              '|---|---|---|---:|---:|---:|']
    flagged = budget[budget.budget_unresolved]
    for r in flagged.itertuples(index=False):
        lines.append(f'| {r.target}/{r.outer_year} | {r.route}/{r.selector} | {r.candidate_id}/{r.selected_round}/{r.final_budget} | {r.mean_last100_best_improvement:+.6f} | {r.mean_last100_endpoint_reduction:+.6f} | {r.mean_last100_descriptive_slope_per100:+.6f} |')
    if flagged.empty:
        lines.append('| 无 | — | — | — | — | — |')
    lines += ['', '最后100轮的曲线点存在相关性；改善与斜率只作数值描述，不把这些轮次当作独立样本做显著性检验。各内年单独变化见预算诊断CSV。', '',
              '完整CSV另保留与v2前期天气XGBoost、训练季节/站点×季节中位数的14日及7/28日敏感性比较。',
              'P90阈值仅由各外年之前的训练记录确定，同日全站同块；空尾部块保留。背景55/56使用更丰富污染信息，正式分数见core结果，未混入此处纯气象表。']
    report = OUT / '最终独立统计汇总_含Ridge49.md'
    report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    files = [report, OUT/'最终独立统计汇总_纯气象与Ridge49.csv', OUT/'最终独立统计汇总_参照配对RMSE.csv']
    save_json({'status': 'complete', 'reporter_sha256': sha(__file__),
               'core_metadata_sha256': sha(OUT/'独立评价计算元数据_v3.json'),
               'supplement_metadata_sha256': sha(SUP/'Ridge49补充评价计算元数据.json'),
               'main_budget_diagnostic_metadata_sha256': sha(OUT/'主模型预算诊断元数据_v3.json'),
               'no_fits_no_selection': True, 'output_sha256': {p.name: sha(p) for p in files}},
              OUT/'最终独立统计汇总_元数据.json')
    print('FINAL_INDEPENDENT_SUMMARY_COMPLETE', len(scores), len(comparisons), flush=True)


if __name__ == '__main__':
    run()
