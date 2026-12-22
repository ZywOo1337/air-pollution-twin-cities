"""Finite post-fit robustness checks for the fixed nested Changsha OOF predictions.

No model is fitted, selected, or changed.  Source flags are removed from scoring
only, while the original validation tables and predictions remain untouched.
"""

import argparse
import json
from pathlib import Path

from validate_changsha_models_extended import (
    OUT, ROOT, metrics, paired_date_block_intervals, sha256, write_csv,
)

import numpy as np
import pandas as pd


FLAGS = ROOT / 'outputs/changsha_episode_analysis_20261108/质控/需核查的原始站点记录.csv'


def pooled(frame):
    return frame.loc[frame.scope.eq('pooled') & frame.group_type.eq('overall')].copy()


def run(out=OUT, flags_path=FLAGS, repeats=2000):
    prediction_path = out / '年度时间外OOF_全部站点日预测.csv'
    complete_path = out / '全部原始站点日及OOF状态.csv'
    existing_path = out / 'OOF_臭氧增量配对日期块置信区间.csv'
    original_hashes = {path.name: sha256(path) for path in [prediction_path, complete_path, existing_path]}
    oof = pd.read_csv(prediction_path, parse_dates=['Date'], float_precision='round_trip')
    complete = pd.read_csv(complete_path, parse_dates=['Date'], float_precision='round_trip')
    flags = pd.read_csv(flags_path, parse_dates=['Date'], float_precision='round_trip')
    existing = pd.read_csv(existing_path, float_precision='round_trip')
    if len(oof) != 24974 or len(complete) != 35646 or len(flags) != 27:
        raise ValueError('The verified OOF, source, or 27-row source-flag table has changed.')
    keys = ['source_excel_row', 'Date', 'Site']
    for name, frame in [('OOF', oof), ('full source', complete), ('source flags', flags)]:
        if frame.duplicated(keys).any() or frame.source_excel_row.duplicated().any():
            raise ValueError(f'Duplicate source keys in {name}.')
    check = flags.merge(complete, on=keys, how='left', validate='one_to_one',
                        suffixes=('_flag', '_source'), indicator=True)
    if not check['_merge'].eq('both').all():
        raise ValueError('Some source flags do not match the complete station-day prediction table.')
    for column in ['CPM', 'CO3', 'Day_RH']:
        np.testing.assert_allclose(check[column + '_flag'], check[column + '_source'], rtol=1e-8, atol=1e-5)
    flag_match = flags.merge(complete[keys + ['outer_year', 'prediction_status']], on=keys,
                             how='left', validate='one_to_one')
    flag_match['included_in_OOF'] = flag_match.outer_year.notna()
    flag_match['removed_from_sensitivity_scoring'] = flag_match.included_in_OOF
    flag_match['model_refitted'] = False
    if int(flag_match.included_in_OOF.sum()) != 25:
        raise ValueError('Expected 25 OOF flags and two warmup-only flags.')
    drop = oof.source_excel_row.isin(flags.source_excel_row)
    cleaned = oof.loc[~drop].copy()
    if int(drop.sum()) != 25 or len(cleaned) != 24949:
        raise AssertionError('Incorrect number of flagged OOF scoring rows.')

    tables = []
    for block_days in [7, 14, 28]:
        if block_days == 14:
            table = pooled(existing)
            if not table.block_days.eq(14).all() or not table.repeats.eq(repeats).all():
                raise ValueError('The preserved original 14-day interval configuration differs.')
            table['calculation_source'] = '原14天结果原样保留'
        else:
            intervals, _ = paired_date_block_intervals(oof, block_days=block_days, repeats=repeats)
            table = pooled(intervals)
            table['calculation_source'] = '固定OOF预测重抽日期块，无模型重拟合'
        table['sample'] = 'primary_all_OOF'
        tables.append(table)
    lengths = pd.concat(tables, ignore_index=True).sort_values(['comparison', 'metric', 'block_days'])
    if len(lengths) != 18:
        raise AssertionError('Expected three model pairs × two metrics × three block lengths.')
    for (_, metric), group in lengths.groupby(['comparison', 'metric']):
        if np.ptp(group['gain_baseline_minus_added'].to_numpy()) > 1e-7:
            raise AssertionError(f'The point gain should not depend on block length: {metric}.')

    clean_intervals, _ = paired_date_block_intervals(cleaned, block_days=14, repeats=repeats)
    clean_primary = pooled(clean_intervals)
    clean_primary = clean_primary.loc[clean_primary.comparison.eq('主比较')].copy()
    clean_primary['sample'] = 'sensitivity_exclude_source_flags_from_scoring_only'
    original_primary = lengths.loc[lengths.block_days.eq(14) & lengths.comparison.eq('主比较')].copy()
    flag_intervals = pd.concat([original_primary, clean_primary], ignore_index=True)
    flag_intervals['source_flags_total'] = len(flags)
    flag_intervals['flags_in_OOF'] = int(drop.sum())
    flag_intervals['flags_in_warmup_only'] = len(flags) - int(drop.sum())
    flag_intervals['model_refitted'] = False

    score_rows = []
    for sample, part in [('primary_all_OOF', oof),
                         ('sensitivity_exclude_source_flags_from_scoring_only', cleaned)]:
        for model in ['weather', 'weather_o3']:
            score_rows.append({'sample': sample, 'model': model, 'n_records': len(part),
                               'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                               'model_refitted': False,
                               **metrics(part.CPM.to_numpy(), part['pred_' + model].to_numpy())})
    scores = pd.DataFrame(score_rows)
    outputs = {
        'OOF_块长度敏感性.csv': lengths,
        'OOF_源flag剔除敏感性指标.csv': scores,
        'OOF_源flag剔除敏感性配对区间.csv': flag_intervals,
        'OOF_源flag行匹配.csv': flag_match,
    }
    for name, frame in outputs.items():
        write_csv(frame, out / name)
    for path in [prediction_path, complete_path, existing_path]:
        if sha256(path) != original_hashes[path.name]:
            raise AssertionError('An original fixed-OOF result was modified.')
    notes = '''# 固定OOF预测的有限稳健性核查

全部计算直接复用既有严格嵌套年度OOF预测，不重新训练、重新选参或修改原结果。
块长7、14、28天均在研究年×季节内按非重叠日历块联合抽样，每次保留同日所有现有站点记录。
14天结果直接取原输出；7/28天各抽样2000次；季节末不足整块的尾块保留。
gain=未加O3误差减去加入O3误差，正值表示误差改善；delta的定义与gain相反。
三个块长的点估计相同，只有抽样分布和区间变化。

27条需核查源记录均通过source_excel_row、Date、Site与原记录一对一匹配，并核对CPM、CO3、RH数值。
其中25条在2018—2024 OOF评分期内，另两条2016年O3待核查记录位于训练预热期，本来就没有OOF预测。
剔除敏感性因此从24,974条评分记录中只移除25条，剩余24,949条；没有丢弃整日其他未标记站点。
这仅是评分样本敏感性：既有预测固定，训练阶段曾使用的flag记录没有被反向移除。
不能将其解释为“清洗27条记录后重训模型”的结果；全量原始样本仍是主分析。
日期块区间条件于已经得到的OOF预测，不包含模型重新拟合和调参不确定性。
'''
    (out / 'OOF有限稳健性说明.md').write_text(notes, encoding='utf-8')
    metadata = {
        'script': str(Path(__file__).resolve()), 'script_sha256': sha256(__file__),
        'original_input_sha256': original_hashes, 'flags_path': str(flags_path.resolve()),
        'flags_sha256': sha256(flags_path), 'source_flags': len(flags),
        'flags_matched': len(flag_match), 'flags_in_OOF': int(drop.sum()),
        'flags_in_training_warmup_only': len(flags) - int(drop.sum()),
        'primary_OOF_records': len(oof), 'sensitivity_scoring_records': len(cleaned),
        'models_refitted': False, 'test_predictions_modified': False,
        'block_days': [7, 14, 28], 'repeats': repeats,
        '14_day_results_reused_without_recalculation': True,
        'output_sha256': {name: sha256(out / name) for name in outputs},
    }
    (out / 'OOF有限稳健性元数据.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    columns = ['comparison', 'metric', 'block_days', 'gain_baseline_minus_added', 'gain_lo95', 'gain_hi95']
    print(lengths[columns].to_string(index=False), flush=True)
    print('FLAG_MATCH', len(flag_match), 'OOF_REMOVED', int(drop.sum()), 'WARMUP_ONLY', len(flags)-int(drop.sum()), flush=True)
    print(scores.to_string(index=False), flush=True)
    print(flag_intervals[['sample', *columns]].to_string(index=False), flush=True)
    return lengths, scores, flag_intervals, flag_match


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--flags', type=Path, default=FLAGS)
    parser.add_argument('--repeats', type=int, default=2000)
    args = parser.parse_args()
    run(args.out, args.flags, args.repeats)
