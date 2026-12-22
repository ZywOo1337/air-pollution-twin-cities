"""Independent read-only checks of the 100 Beijing refit checkpoints.

Also emits a complete sensitivity ledger, including anchor windows where a
15/25-bin original curve has no unique root. Missing roots must stay visible.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import beijing_bootstrap_thresholds as b
import numpy as np
import pandas as pd


def run():
    out=b.OUT
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    signature=protocol['signature']
    assert b.sha(b.m.SOURCE)==protocol['source_sha256']
    assert b.sha(b.m.OUT/'protocol.json')==protocol['parent_model_protocol_sha256']
    assert b.sha(b.m.OUT/'outer/2024/CPM__conditional_O3/selection.json')==protocol['selection_sha256']
    complete=json.loads((out/'bootstrap_complete.json').read_text(encoding='utf-8'))
    assert complete['signature']==signature and complete['repeats']==100
    frame=pd.read_parquet(out/'fixed_reference_rows.parquet')
    assert len(frame)==115891 and frame.source_row.is_unique
    assert hashlib.sha256(frame.source_row.to_numpy(dtype=np.int64).tobytes()).hexdigest()==protocol['reference_source_rows_sha256']
    strata,catalog=b.blocks(frame)
    assert catalog==protocol['strata']
    model_hashes=[];index_hashes=[];records=[]
    for rep in range(1,101):
        dest=out/'replicates'/f'{rep:03d}'
        fit=json.loads((dest/'fitted.json').read_text(encoding='utf-8'))
        seal=json.loads((dest/'complete.json').read_text(encoding='utf-8'))
        assert fit['signature']==signature==seal['signature']
        assert fit['model_sha256']==b.sha(dest/'model.ubj')==seal['model_sha256']
        assert seal['effects_sha256']==b.sha(dest/'effects.npz')
        indices,draws=b.draw_indices(strata,rep)
        index_hash=hashlib.sha256(indices.astype(np.int64).tobytes()).hexdigest()
        assert draws==fit['draws_by_stratum']
        assert index_hash==fit['sample_source_rows_sha256']
        assert len(indices)==fit['sample_rows'] and len(np.unique(indices))==fit['unique_rows']
        # Native checkpoint metadata proves all original reference rows, all
        # 110 columns and all 190 trees were passed to each exact explanation.
        qa=seal['explanation']
        assert qa['n_rows']==115891 and qa['n_features']==110 and qa['n_trees']==190
        assert not qa['whole_N_tensor_allocated']
        assert qa['max_pair_symmetry_error']<.003 and qa['max_native_additivity_error']<.005
        with np.load(dest/'effects.npz') as values:
            for name,shape in [('main',(115891,2)),('ordinary',(115891,2)),('pair_2phi',(115891,))]:
                assert values[name].shape==shape and np.isfinite(values[name]).all()
        model_hashes.append(fit['model_sha256']);index_hashes.append(index_hash)
        records.append({'replicate':rep,'sample_rows':len(indices),'unique_rows':fit['unique_rows'],
            'fit_seconds':fit['fit_seconds'],'exact_explanation_seconds':qa['seconds'],
            'max_additivity_error':qa['max_native_additivity_error'],
            'model_sha256':fit['model_sha256'],'sample_reference_indices_sha256':index_hash,
            'sample_actual_source_rows_sha256':hashlib.sha256(frame.source_row.to_numpy(dtype=np.int64)[indices].tobytes()).hexdigest()})
    assert len(set(model_hashes))==len(set(index_hashes))==100
    checks=pd.DataFrame(records)
    checks.to_csv(out/'replicate_audit.csv',index=False,encoding='utf-8-sig')
    with np.load(out/'bootstrap_exact_shap.npz') as values:
        assert np.array_equal(values['source_rows'],frame.source_row.to_numpy())
        for name in ['bootstrap_main','bootstrap_ordinary']:
            assert values[name].shape==(100,115891,2) and np.isfinite(values[name]).all()
    roots=pd.read_csv(out/'thresholds.csv')
    matches=pd.read_csv(out/'root_matching_all_draws.csv')
    curves=pd.read_csv(out/'main_effect_curves.csv')
    bin_support=[]
    for (feature,bins),group in curves.groupby(['feature','n_bins_requested']):
        assert group.n_records.sum()==115891
        valid=group.supported.astype(bool)
        assert valid.equals((group.n_records>=30)&(group.n_dates>=10))
        assert (group.loc[valid,'bootstrap_valid_draws']==100).all()
        assert np.isfinite(group.loc[valid,['x_median','baseline_median','bootstrap_lo95','bootstrap_hi95']]).all().all()
        bin_support.append({'feature':feature,'requested_bins':int(bins),'effective_bins':len(group),
            'supported_bins':int(valid.sum()),'minimum_bin_records':int(group.n_records.min()),
            'minimum_bin_independent_dates':int(group.n_dates.min())})
    for root in roots.itertuples(index=False):
        matched=matches.loc[(matches.feature==root.feature)&(matches.n_bins_requested==root.n_bins_requested)&
                            (matches.candidate_id==root.candidate_id)]
        assert len(matched)==100
        valid=matched.loc[matched.reason=='matched','matched_value'].to_numpy()
        assert len(valid)==root.matched and np.isclose(len(valid)/100,root.match_fraction)
        assert bool(root.reportable)==(len(valid)>=80)
        if len(valid):
            expected=np.quantile(valid,[.025,.5,.975])
            assert np.allclose(expected,[root.lo95,root.bootstrap_median,root.hi95])
    ledger=[]
    for anchor in roots.loc[roots.n_bins_requested==20].itertuples(index=False):
        for bins in [20,15,25]:
            if bins==20:
                row=roots.loc[(roots.feature==anchor.feature)&(roots.n_bins_requested==20)&(roots.candidate_id==anchor.candidate_id)]
            else:
                row=roots.loc[(roots.feature==anchor.feature)&(roots.n_bins_requested==bins)&(roots.anchor_id_20==anchor.candidate_id)]
            assert len(row)<=1
            present=bool(len(row))
            result={'feature':anchor.feature,'n_bins_requested':bins,'anchor_id_20':anchor.candidate_id,
                'original20_threshold':anchor.threshold,'direction':anchor.direction,
                'anchor_window_left':anchor.window_left,'anchor_window_right':anchor.window_right,
                'unique_original_root_in_anchor':present,
                'status':'eligible' if present else 'no_unique_same_direction_original_root_in_anchor',
                'threshold':np.nan,'matched':0,'total':100,'match_fraction':0.,'lo95':np.nan,'hi95':np.nan,'reportable':False}
            if present:
                for field in ['threshold','matched','total','match_fraction','lo95','hi95','reportable']:
                    result[field]=row.iloc[0][field]
                result['status']='stable_root' if result['reportable'] else 'unstable_root'
            ledger.append(result)
    ledger=pd.DataFrame(ledger)
    ledger.to_csv(out/'threshold_sensitivity_complete.csv',index=False,encoding='utf-8-sig')
    original=roots.loc[roots.n_bins_requested==20].copy()
    b.save(out/'threshold_summary.json',{'signature':signature,'status':'completed_and_audited',
        'actual_refits':100,'full_reference_rows':115891,'fixed_depth':6,'fixed_child_weight':30,'fixed_rounds':190,
        'units':{'Day_RH':'%','CO3':'micrograms per cubic metre; daily maximum8-hour ozone'},
        'main_effect':'Native exact interaction-matrix diagonal; separate from ordinarySHAP.',
        'roots20':original.astype(object).where(pd.notna(original),None).to_dict('records'),
        'bin_sensitivity':ledger.astype(object).where(pd.notna(ledger),None).to_dict('records')})
    summary={'status':'passed','signature':signature,'actual_refits':100,'distinct_model_hashes':100,
        'distinct_block_draw_hashes':100,'fixed_full_reference_rows_per_draw':115891,
        'sample_rows_range':[int(checks.sample_rows.min()),int(checks.sample_rows.max())],
        'unique_rows_range':[int(checks.unique_rows.min()),int(checks.unique_rows.max())],
        'total_CPU_fit_seconds':float(checks.fit_seconds.sum()),
        'median_CPU_fit_seconds':float(checks.fit_seconds.median()),
        'total_GPU_explanation_seconds':float(checks.exact_explanation_seconds.sum()),
        'median_GPU_explanation_seconds':float(checks.exact_explanation_seconds.median()),
        'max_native_additivity_error':float(checks.max_additivity_error.max()),
        'bin_support':bin_support,
        'recorded_sample_source_rows_sha256_field_scope':'Legacy key stores positions in fixed paired reference, not source row IDs; replicate_audit.csv includes both correctly named hashes.',
        'root_intervals':'Checked against exact2.5/97.5 percentiles of matched draws; denominator100 includes all unmatched draws.',
        'interpretation':'Exact main-effect zero crossings in full-data conditional XGBoost; date-block resampling uncertainty. Model-relative associations, not regulatory or causal cutoffs.',
        'script_sha256':{path.name:b.sha(path) for path in [Path(__file__),b.ROOT/'analysis/beijing_bootstrap_thresholds.py',b.ROOT/'analysis/beijing_exact_pair_shap.py',b.ROOT/'analysis/shap_zero_crossing.py']},
        'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    b.save(out/'bootstrap_audit.json',summary)
    caption=(
        '图 北京PM₂.₅条件模型中相对湿度与O₃的精确SHAP主效应及零交叉区间。'
        '蓝线为全量拟合模型在固定20个分位数箱内的SHAP交互矩阵对角元素中位数，'
        '蓝色带为100次固定参数日期块重拟合所得逐箱中位数的2.5%–97.5%分位数；'
        '各箱均满足至少30条记录和10个独立日期。'
        '菱形为全量曲线的全部零交叉点，横线为原始匹配窗内唯一同向零点的百分位95%区间，'
        '匹配率以全部100次重拟合为分母；不足80%的根标为不稳定。'
        '研究年和季节内按14个日历日组成日期块并有放回抽样，同一日期的全部站点记录一起抽取；'
        '每次重新拟合后均解释相同的115891条原始站点日记录。'
        '参数固定为最大深度6、最小子节点权重30和190轮，其余参数见protocol.json。'
        '零点表示该条件模型中的相对贡献换向，浓度单位为μg·m⁻³；O₃为日最大8小时浓度。'
        '阴影为逐点区间，不是整条曲线的同时置信带。'
    )
    (out/'figure_caption.txt').write_text(caption,encoding='utf-8')
    text=[
        '# 北京固定参数全量日期块Bootstrap：已完成结果',
        '',
        f'- 原始联合有效站点日记录：{len(frame):,}；100次真实重新拟合，模型与抽样哈希均100个不同。',
        '- 冻结参数：纯XGBoost D06（最大深度6，min_child_weight=30），190轮；其选择只使用末外折之前的2022/2023内层验证。',
        '- 研究年×季节内按季初锚定14日历日非重叠块；每层抽取相同块数，保留全部站点及被重复抽中的块。末块长短和缺测使每次总行数略有变化。',
        f'- 每次训练行数范围：{summary["sample_rows_range"]}；每次解释固定全部115891条原始联合有效记录。',
        '- 主效应是官方精确TreeSHAP交互矩阵的对角项；普通SHAP和2Φ(RH,O₃)另行保存，各重拟合使用自己的树路径覆盖统计。',
        '- 每个原始20箱零点固定匹配窗口，只接纳窗口内唯一同方向点根；所有未检出、多根或反向根均保留在分母100中。',
        '- 15/25箱按同一20箱物理窗口做敏感性检验，缺少原始同向唯一根的组合明确列为缺失。',
        '',
        '|变量|方向|分箱数|全量零点|95%区间（匹配根）|匹配数/100|稳定性|',
        '|---|---|---:|---:|---|---:|---|',
    ]
    for row in ledger.itertuples(index=False):
        label='相对湿度 / %' if row.feature=='Day_RH' else 'O₃ / μg·m⁻³'
        direction='负→正' if row.direction=='negative_to_positive' else '正→负'
        point=f'{row.threshold:.3f}' if np.isfinite(row.threshold) else '未检出'
        interval=f'[{row.lo95:.3f}, {row.hi95:.3f}]' if np.isfinite(row.lo95) else '无'
        stability='稳定' if row.reportable else ('不稳定' if row.unique_original_root_in_anchor else '原始曲线无唯一同向根')
        text.append(f'|{label}|{direction}|{row.n_bins_requested}|{point}|{interval}|{row.matched}/100|{stability}|')
    text.extend(['','图注：'+caption,'',
        '数据文件：thresholds.csv、threshold_sensitivity_complete.csv、main_effect_curves.csv、root_matching_all_draws.csv；复现与核验文件：protocol.json、bootstrap_audit.json、replicate_audit.csv。'])
    (out/'方法与结果说明.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(ledger.to_string(index=False))


if __name__=='__main__':run()
