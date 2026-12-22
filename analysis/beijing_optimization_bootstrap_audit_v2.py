"""Independent weight, sample, dynamic-tree and threshold audit for v2."""
from pathlib import Path
import sys,json,hashlib,time,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_bootstrap_v2 as b
import beijing_model_training as source
from beijing_exact_pair_shap import exact_pair_shap
import numpy as np
import pandas as pd
import xgboost as xgb

def arrsha(values):return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()
def bools(values):return values.astype(str).str.lower().isin(['true','1'])

def run():
    out=b.OUT;protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    signature=protocol['signature'];rounds=int(protocol['rounds']);choice=protocol['choice']
    assert rounds==int(choice['rounds']) and protocol['parameters']['seed']==20261116
    assert protocol['parameters']['device']=='cuda:0' and protocol['parameters']['objective']=='reg:squarederror'
    assert b.sha(source.SOURCE)==protocol['source_sha256']
    assert b.sha(protocol['selection_path'])==protocol['selection_sha256']
    selection=json.loads(Path(protocol['selection_path']).read_text(encoding='utf-8'))
    assert selection['choices']['selected']==choice
    complete=json.loads((out/'bootstrap_complete.json').read_text(encoding='utf-8'))
    assert complete['signature']==signature and complete['repeats']==100
    assert complete['threshold_sha256']==b.sha(out/'thresholds.csv')
    assert complete['effects_sha256']==b.sha(out/'bootstrap_exact_shap.npz')
    frame=pd.read_parquet(out/'fixed_reference_rows.parquet')
    assert len(frame)==115891 and frame.source_row.is_unique
    assert arrsha(frame.source_row.to_numpy(dtype=np.int64))==protocol['reference_source_rows_sha256']
    # Reconstruct the exact original110 columns from raw39 plus station codes,
    # without calling weighted-bootstrap preparation or any fit function.
    original,x,settings=source.prepare();paired=original.CPM.notna()&original.CO3.notna()
    pd.testing.assert_frame_equal(original.loc[paired,frame.columns].reset_index(drop=True),frame,check_exact=True)
    values=x.loc[paired,protocol['features']].to_numpy(dtype=np.float32)
    assert values.shape==(115891,110) and arrsha(values)==protocol['feature_values_sha256']
    cutoff=pd.Timestamp(protocol['age_cutoff']);age=(cutoff-frame.Date).dt.days.to_numpy()/365.25
    policy=protocol['time_policy']
    if policy=='uniform':raw=np.ones(len(frame),dtype=np.float64)
    else:
        assert policy in ['half1','half2'];raw=np.exp2(-age/float(policy[4:]))
    stored_raw=np.load(out/'fixed_raw_time_weights.npy')
    np.testing.assert_allclose(stored_raw,raw,rtol=1e-14,atol=0)
    assert arrsha(stored_raw)==protocol['raw_time_weights_sha256']
    np.testing.assert_allclose(np.load(out/'baseline_training_weights.npy'),raw/raw.mean(),rtol=1e-14,atol=0)
    strata,catalog=b.legacy.blocks(frame);assert catalog==protocol['strata']
    model_hashes=[];draw_hashes=[];rows=[]
    sample=np.linspace(0,len(frame)-1,12,dtype=int)
    sample_values=pd.DataFrame(values[sample],columns=protocol['features'])
    # Baseline is also a true weighted CUDA model with dynamic tree count.
    baseline=json.loads((out/'baseline/complete.json').read_text(encoding='utf-8'))
    assert baseline['signature']==signature and baseline['rounds']==rounds and baseline['policy']==policy
    for name,expected in baseline['sha256'].items():assert b.sha(out/'baseline'/name)==expected
    for rep in range(1,101):
        dest=out/'replicates'/f'{rep:03d}'
        fitted=json.loads((dest/'fitted.json').read_text(encoding='utf-8'))
        seal=json.loads((dest/'complete.json').read_text(encoding='utf-8'))
        assert fitted['signature']==signature==seal['signature']
        assert fitted['fit_seed']==20261116 and fitted['draw_seed']==20261117+rep
        assert fitted['rounds']==rounds and fitted['policy']==policy
        assert fitted['parameters']==protocol['parameters']
        assert fitted['backend']=='CUDA hist weighted real refit'
        for name,expected in fitted['sha256'].items():assert b.sha(dest/name)==expected
        assert b.sha(dest/'effects.npz')==seal['effects_sha256']
        assert b.sha(dest/'real_model_cpu_gpu_validation.json')==seal['cpu_gpu_validation_sha256']
        # Independent replay of RNG and stratum selections, rather than trusting
        # the producer's sample index file or its draw_indices helper.
        rng=np.random.default_rng(20261117+rep)
        draws=[rng.integers(len(s),size=len(s)).tolist() for s in strata]
        indices=np.concatenate([s[k] for s,picks in zip(strata,draws) for k in picks]).astype(np.int64)
        assert fitted['draws_by_stratum']==draws
        np.testing.assert_array_equal(indices,np.load(dest/'sample_reference_indices.npy'))
        assert arrsha(indices)==fitted['sample_reference_indices_sha256']
        assert arrsha(frame.source_row.to_numpy(dtype=np.int64)[indices])==fitted['sample_source_rows_sha256']
        assert len(indices)==fitted['sample_rows'] and len(np.unique(indices))==fitted['unique_rows']
        weights=np.load(dest/'training_weights.npy')
        np.testing.assert_allclose(weights,raw[indices]/raw[indices].mean(),rtol=1e-14,atol=0)
        assert weights.min()>0 and abs(weights.mean()-1)<1e-12
        assert arrsha(weights)==fitted['weight_values_sha256']
        qa=seal['explanation']
        assert qa['n_rows']==115891 and qa['n_features']==110 and qa['n_trees']==rounds
        assert not qa['whole_N_tensor_allocated'] and qa['max_native_additivity_error']<.005
        assert qa['max_pair_symmetry_error']<.003
        cpu_gpu=json.loads((dest/'real_model_cpu_gpu_validation.json').read_text(encoding='utf-8'))
        assert cpu_gpu['passed'] and cpu_gpu['n_rows']==8
        booster=xgb.Booster();booster.load_model(dest/'model.ubj');booster.set_param({'device':'cpu','nthread':2})
        assert booster.num_boosted_rounds()==rounds and booster.feature_names==protocol['features']
        replay=exact_pair_shap(booster,sample_values,'Day_RH','CO3',backend='native',device='cpu',n_jobs=2,batch_rows=32)
        with np.load(dest/'effects.npz') as effects:
            for name,shape in [('main',(115891,2)),('ordinary',(115891,2)),('pair_2phi',(115891,))]:
                assert effects[name].shape==shape and np.isfinite(effects[name]).all()
            errors={
                'main':float(np.max(np.abs(effects['main'][sample]-np.c_[replay['main_i'],replay['main_j']]))),
                'ordinary':float(np.max(np.abs(effects['ordinary'][sample]-np.c_[replay['ordinary_i'],replay['ordinary_j']]))),
                'pair':float(np.max(np.abs(effects['pair_2phi'][sample]-replay['pair_2phi'])))}
        assert max(errors.values())<.003,errors
        model_hashes.append(fitted['model_sha256']);draw_hashes.append(fitted['sample_reference_indices_sha256'])
        rows.append({'replicate':rep,'sample_rows':len(indices),'unique_rows':len(np.unique(indices)),
            'rounds':rounds,'policy':policy,'weight_min':float(weights.min()),'weight_max':float(weights.max()),
            'weight_mean':float(weights.mean()),'effective_weight_n':float(weights.sum()**2/np.sum(weights**2)),
            'fit_seconds':fitted['fit_seconds'],'exact_explanation_seconds':qa['seconds'],
            'max_additivity_error':qa['max_native_additivity_error'],
            'CPU_main_error':errors['main'],'CPU_ordinary_error':errors['ordinary'],'CPU_pair_error':errors['pair'],
            'model_sha256':fitted['model_sha256'],'sample_reference_indices_sha256':arrsha(indices),
            'sample_source_rows_sha256':fitted['sample_source_rows_sha256'],'weight_values_sha256':arrsha(weights)})
        del booster,replay,weights,indices;gc.collect()
    assert len(rows)==100 and len(set(draw_hashes))==100
    checks=pd.DataFrame(rows);trainer=b.trainer
    trainer.csv(checks,out/'replicate_audit.csv')
    with np.load(out/'bootstrap_exact_shap.npz') as effects:
        np.testing.assert_array_equal(effects['source_rows'],frame.source_row.to_numpy())
        for name in ['bootstrap_main','bootstrap_ordinary']:
            assert effects[name].shape==(100,115891,2) and np.isfinite(effects[name]).all()
    roots=pd.read_csv(out/'thresholds.csv');matches=pd.read_csv(out/'root_matching_all_draws.csv')
    curves=pd.read_csv(out/'main_effect_curves.csv');support=[]
    for (feature,bins),part in curves.groupby(['feature','n_bins_requested']):
        assert part.n_records.sum()==115891
        good=bools(part.supported)
        assert np.array_equal(good.to_numpy(),((part.n_records>=30)&(part.n_dates>=10)).to_numpy())
        assert (part.loc[good,'bootstrap_valid_draws']==100).all()
        assert np.isfinite(part.loc[good,['x_median','baseline_median','bootstrap_lo95','bootstrap_hi95']]).all().all()
        support.append({'feature':feature,'requested_bins':int(bins),'effective_bins':len(part),
            'supported_bins':int(good.sum()),'minimum_bin_records':int(part.n_records.min()),
            'minimum_bin_independent_dates':int(part.n_dates.min())})
    for row in roots.itertuples(index=False):
        part=matches[(matches.feature==row.feature)&(matches.n_bins_requested==row.n_bins_requested)&(matches.candidate_id==row.candidate_id)]
        assert len(part)==100
        values_root=part.loc[part.reason.eq('matched'),'matched_value'].to_numpy()
        assert len(values_root)==row.matched and np.isclose(row.match_fraction,len(values_root)/100)
        assert bool(row.reportable)==(len(values_root)>=80)
        if len(values_root):np.testing.assert_allclose(np.quantile(values_root,[.025,.5,.975]),[row.lo95,row.bootstrap_median,row.hi95])
    ledger=[]
    for anchor in roots[roots.n_bins_requested.eq(20)].itertuples(index=False):
        for bins in [20,15,25]:
            part=roots[(roots.feature==anchor.feature)&(roots.n_bins_requested==bins)]
            if bins==20:part=part[part.candidate_id.eq(anchor.candidate_id)]
            else:part=part[part.anchor_id_20.eq(anchor.candidate_id)]
            assert len(part)<=1
            row={'feature':anchor.feature,'n_bins_requested':bins,'anchor_id_20':anchor.candidate_id,
                'original20_threshold':anchor.threshold,'direction':anchor.direction,
                'anchor_window_left':anchor.window_left,'anchor_window_right':anchor.window_right,
                'unique_original_root_in_anchor':bool(len(part)),
                'status':'no_unique_same_direction_original_root_in_anchor','threshold':np.nan,
                'matched':0,'total':100,'match_fraction':0.,'lo95':np.nan,'hi95':np.nan,'reportable':False}
            if len(part):
                for field in ['threshold','matched','total','match_fraction','lo95','hi95','reportable']:row[field]=part.iloc[0][field]
                row['status']='stable_root' if row['reportable'] else 'unstable_root'
            ledger.append(row)
    columns=['feature','n_bins_requested','anchor_id_20','original20_threshold','direction','anchor_window_left',
        'anchor_window_right','unique_original_root_in_anchor','status','threshold','matched','total','match_fraction','lo95','hi95','reportable']
    ledger=pd.DataFrame(ledger,columns=columns);trainer.csv(ledger,out/'threshold_sensitivity_complete.csv')
    roots20=roots[roots.n_bins_requested.eq(20)].astype(object).where(pd.notna(roots[roots.n_bins_requested.eq(20)]),None)
    b.save(out/'threshold_summary.json',{'status':'completed_and_audited','signature':signature,
        'actual_refits':100,'full_reference_rows':115891,'fixed_depth':choice['depth'],
        'fixed_child_weight':choice['child'],'fixed_rounds':rounds,'fixed_policy':policy,
        'fit_backend':'CUDA weighted hist; same as new primary training','age_cutoff':protocol['age_cutoff'],
        'roots20':roots20.to_dict('records'),'bin_sensitivity':ledger.astype(object).where(pd.notna(ledger),None).to_dict('records')})
    summary={'status':'passed','signature':signature,'actual_refits':100,
        'distinct_model_hashes':len(set(model_hashes)),'distinct_block_draw_hashes':len(set(draw_hashes)),
        'fixed_full_reference_rows_per_draw':115891,'fixed_rounds':rounds,'fixed_depth':choice['depth'],
        'fixed_child_weight':choice['child'],'fixed_policy':policy,'fit_backend':'CUDA hist with positive normalized time weights',
        'sample_rows_range':[int(checks.sample_rows.min()),int(checks.sample_rows.max())],
        'total_GPU_fit_seconds':float(checks.fit_seconds.sum()),
        'total_GPU_explanation_seconds':float(checks.exact_explanation_seconds.sum()),
        'independent_CPU_rows_per_replicate':12,'independent_CPU_max_error':float(checks[['CPU_main_error','CPU_ordinary_error','CPU_pair_error']].to_numpy().max()),
        'max_native_additivity_error':float(checks.max_additivity_error.max()),'bin_support':support,
        'interval_scope':'Percentiles of unique same-direction matched roots; all unmatched draws remain in denominator100.',
        'auditor_sha256':b.sha(__file__),'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    b.save(out/'bootstrap_audit.json',summary)
    caption=(f'北京PM2.5条件模型的RH与O3精确主效应及100次日期块重拟合区间。'
        f'参数取新2024外折此前内层选定的深度{choice["depth"]}、min_child_weight={choice["child"]}、{rounds}轮和{policy}时间策略；'
        '全部100次重新使用CUDA hist训练，拟合随机种子固定20261116，日期块抽样种子为20261117加重拟合序号。'
        '时间权重年龄截止2025年3月1日，每次重复抽中的日期块保留全部站点并将样本权重重新归一为均值1。'
        '每次解释相同的115891条完整参考记录，主效应为精确交互矩阵对角项。'
        '蓝色带为20个固定分位箱内中位主效应的逐点百分位95%区间；菱形与横线为零点及匹配根区间。'
        '匹配窗口固定于原20箱曲线，接纳唯一同向根，匹配率分母100，低于80%标为不稳定；15/25箱另作敏感性。'
        '阴影不是整条曲线同时置信带，零点是模型基准下贡献换向。')
    (out/'figure_caption.txt').write_text(caption,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
