"""Model-selection JSON adapter for a separate, source-bound SHAP bootstrap.

The forward-v2 implementation and registration remain intact. This adapter
snapshots a completed selection interface and uses a new output namespace.
"""
from __future__ import annotations
from pathlib import Path
import sys,json,hashlib,argparse,types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_bootstrap_v2 as core
import beijing_optimization_bootstrap_audit_v2 as audit_core
import numpy as np
import pandas as pd

DEFAULT_OUT=ROOT/'outputs/beijing_optimization_20261117/retrospective_bootstrap'

def digest(value):return core.digest(value)
def save(path,value):core.save(path,value)
def bind(function,**values):
    namespace=dict(function.__globals__);namespace.update(values)
    return types.FunctionType(function.__code__,namespace,function.__name__)

def register(out):
    out=out.resolve()
    for protected in [core.OUT.resolve(),core.legacy.OUT.resolve()]:
        assert out!=protected and not out.is_relative_to(protected),'Preserve registered forward and old result directories'
    files=[Path(__file__),Path(core.__file__),Path(audit_core.__file__),
        ROOT/'analysis/beijing_bootstrap_thresholds.py',ROOT/'analysis/beijing_exact_pair_shap.py',
        ROOT/'analysis/shap_zero_crossing.py']
    body={'version':'beijing-full-fit-selection-bootstrap-adapter-v3-20261117',
        'registration_state':'Added after forward development weaknesses were reviewed, before retrospective blocked OOF performance or threshold results were inspected.',
        'selection_interface':'full_fit_selection.json: context,target,spec,features,groups,choice(depth,child,rounds,policy,seed),parameters,parent_protocol_path,parent_protocol_sha256,selection_origin,source_sha256',
        'scope':'PM target with same-day O3, exact original110 shared predictors and all115891 observed paired station-days',
        'selection_rule':'Use supplied fixed selection and its documented inner-validation origin; do not read outer errors to choose parameters.',
        'fitting':'Actual CUDA hist full fit and100 date-block refits, original-concentration squarederror, fixed fitting seed20261116',
        'weights':'Inherited supplied uniform/half1/half2 policy at2025-03-01; repeated sample weights renormalized to mean1 per draw. Uniform remains identically1.',
        'blocks':'14-day calendar blocks within researchyear-season; same-day all-station rows retained; draw RNG20261117+rep',
        'explanation':'All115891 fixed reference rows, exact native RH/O3 main diagonals, ordinary effects and2Phi per model',
        'threshold':'20 primary and15/25 sensitivity quantile bins; median main effect; unique same-direction anchored matching;80/100 reporting rule; keep all failures',
        'lineage':'Snapshot origin selection, full parent protocol and their hashes before first full fit; old forward registration/model results never relabelled.',
        'auditing':'Independent v2 audit core reconstructs all sample draws/weights, checks actual dynamic tree counts and CPU effect replays; adapter additionally verifies supplied-selection and parent-protocol lineage.',
        'execution':'Default registers only;--selection-json resolves source without GPU;--run is required for fitting.',
        'dependencies_sha256':{p.name:core.sha(p) for p in files}}
    body['signature']=digest(body);out.mkdir(parents=True,exist_ok=True)
    path=out/'adapter_registration.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==body,'Frozen adapter registration changed'
    else:save(path,body)
    return body

def absolute_path(value,relative_to=None):
    path=Path(value)
    if path.is_absolute():return path.resolve()
    if relative_to and (relative_to/path).exists():return (relative_to/path).resolve()
    return (ROOT/path).resolve()

def resolve(selection_path,out,registration):
    selection_path=selection_path.resolve();selected=json.loads(selection_path.read_text(encoding='utf-8'))
    assert selected['target']=='CPM' and selected['choice']['policy'] in ['uniform','half1','half2']
    choice=selected['choice'];assert int(choice['seed'])==20261116 and int(choice['rounds'])>0
    features=selected['features'];assert len(features)==110 and len(set(features))==110 and 'CPM' not in features and 'CO3' in features
    assert sorted(features)==sorted(c for group in selected['groups'].values() for c in group)
    parent_path=absolute_path(selected['parent_protocol_path'],selection_path.parent)
    parent_sha=selected.get('parent_protocol_sha256',selected.get('parent_protocol_hash'))
    assert parent_sha and core.sha(parent_path)==parent_sha
    parent=json.loads(parent_path.read_text(encoding='utf-8'))
    if 'source_sha256' in selected:assert selected['source_sha256']==core.sha(core.trainer.base.SOURCE)
    if 'source_sha256' in parent:assert parent['source_sha256']==core.sha(core.trainer.base.SOURCE)
    parameters=selected['parameters']
    assert parameters['objective']=='reg:squarederror' and int(parameters['seed'])==20261116
    assert parameters['device'].startswith('cuda')
    assert int(parameters['max_depth'])==int(choice['depth']) and float(parameters['min_child_weight'])==float(choice['child'])
    assert int(parameters.get('num_parallel_tree',1))==1
    data,x,original=core.trainer.base.prepare()
    assert sorted(features)==sorted(original[2]['features'])
    mask=data.CPM.notna()&data.CO3.notna();frame=data.loc[mask].copy().reset_index(drop=True)
    values=x.loc[mask,features].to_numpy(dtype=np.float32);target=frame.CPM.to_numpy(dtype=np.float32)
    assert len(frame)==115891 and values.shape==(115891,110) and np.isfinite(values).all()
    setting={'target':selected['target'],'spec':selected['spec'],'context':selected['context'],
        'features':features,'groups':selected['groups']}
    raw=core.raw_time_weights(frame,choice['policy']);weights=raw/raw.mean()
    strata,catalog=core.legacy.blocks(frame)
    normalized={'context':selected['context'],'target':'CPM','spec':selected['spec'],
        'features':features,'groups':selected['groups'],'choices':{'selected':choice},'parameters':parameters,
        'origin_selection_path':str(selection_path),'origin_selection_sha256':core.sha(selection_path),
        'parent_protocol_path':str(parent_path),'parent_protocol_sha256':parent_sha,
        'selection_origin':selected['selection_origin']}
    normalized['signature']=digest(normalized)
    normalized_path=out/'resolved_selection.json'
    if normalized_path.exists():assert json.loads(normalized_path.read_text(encoding='utf-8'))==normalized
    else:save(normalized_path,normalized)
    body={'version':'beijing-generic-source-bound-full-fit-bootstrap-v3',
        'adapter_registration_signature':registration['signature'],
        'context':selected['context'],'target':'CPM','spec':selected['spec'],
        'source_sha256':core.sha(core.trainer.base.SOURCE),
        'parent_model_protocol_path':str(parent_path),'parent_model_protocol_sha256':parent_sha,
        'selection_origin':selected['selection_origin'],'origin_selection_path':str(selection_path),
        'origin_selection_sha256':core.sha(selection_path),
        'selection_path':str(normalized_path),'selection_sha256':core.sha(normalized_path),
        'choice':choice,'parameters':parameters,'rounds':int(choice['rounds']),'time_policy':choice['policy'],
        'fit_seed':20261116,'draw_seed_base':20261117,'age_cutoff':'2025-03-01',
        'features':features,'groups':selected['groups'],'threshold_features':['Day_RH','CO3'],
        'reference_rows':len(frame),'reference_source_rows_sha256':core.array_sha(frame.source_row.to_numpy(dtype=np.int64)),
        'feature_values_sha256':core.array_sha(values),'raw_time_weights_sha256':core.array_sha(raw),
        'baseline_weights_sha256':core.array_sha(weights),'repeats':100,'block_days':14,'strata':catalog,
        'model_fit_backend':'CUDA hist with source-selected sample weights and original-concentration squarederror',
        'binning':[20,15,25],'minimum_bin_records':30,'minimum_bin_dates':10,
        'root_matching':'unique same-direction baseline20-bin anchored root,>=80/100 matched, all failures retained',
        'dependencies_sha256':registration['dependencies_sha256']}
    body['signature']=digest(body);path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==body,'Resolved selected model changed'
    else:save(path,body)
    ref=frame[['source_row','Date','Site','custom_year','get_season','CPM','CO3','Day_RH']]
    if (out/'fixed_reference_rows.parquet').exists():pd.testing.assert_frame_equal(ref,pd.read_parquet(out/'fixed_reference_rows.parquet'),check_exact=True)
    else:ref.to_parquet(out/'fixed_reference_rows.parquet',index=False)
    for name,array in [('fixed_raw_time_weights.npy',raw),('baseline_training_weights.npy',weights)]:
        if (out/name).exists():np.testing.assert_array_equal(array,np.load(out/name))
        else:np.save(out/name,array)
    return frame,values,target,setting,choice,parameters,raw,strata,body

def audit(out):
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    origin=json.loads(Path(protocol['origin_selection_path']).read_text(encoding='utf-8'))
    assert core.sha(protocol['origin_selection_path'])==protocol['origin_selection_sha256']
    assert origin['choice']==protocol['choice'] and origin['features']==protocol['features'] and origin['groups']==protocol['groups']
    assert origin['parameters']==protocol['parameters'] and origin['selection_origin']==protocol['selection_origin']
    assert core.sha(protocol['parent_model_protocol_path'])==protocol['parent_model_protocol_sha256']
    # The independent core checks new checkpoints, indices, weights, CPU effects
    # and dynamic rounds; its only output folder is redirected in a new namespace.
    namespace=types.SimpleNamespace(**dict(vars(core),OUT=out))
    bind(audit_core.run,b=namespace)()
    for name in ['bootstrap_audit.json','threshold_summary.json']:
        path=out/name;record=json.loads(path.read_text(encoding='utf-8'))
        record.update(context=protocol['context'],selection_origin=protocol['selection_origin'],
            origin_selection_sha256=protocol['origin_selection_sha256'],
            parent_protocol_sha256=protocol['parent_model_protocol_sha256'],
            adapter_sha256=core.sha(__file__),independent_audit_core_sha256=core.sha(audit_core.__file__))
        save(path,record)
    c=protocol['choice'];policy=c['policy']
    weight_text='均匀权重下所有重复样本权重均为1。' if policy=='uniform' else '按固定2025年3月1日年龄与所选半衰期计算时间权重，重复日期块抽样后重新归一为均值1。'
    caption=(f'北京PM2.5条件模型的RH与O3精确主效应和100次日期块重拟合区间。'
        f'模型参数按full_fit_selection.json记载的内层验证汇总规则固定：深度{c["depth"]}、min_child_weight={c["child"]}、{c["rounds"]}轮，策略{policy}。'
        '全部100次重新进行CUDA hist拟合，拟合种子固定20261116；14日历日块在研究年与季节内抽样，同日全部站点一起保留。'
        +weight_text+'每次解释同一组115891条联合有效参考记录。主效应取精确SHAP交互矩阵对角线，20箱为主、15/25箱作敏感性。'
        '匹配根区间条件于固定锚窗内唯一同向零点，未匹配仍计入100次分母，少于80次匹配标为不稳定。'
        '曲线阴影是逐箱点位95%百分位区间，不是同时置信带；零点是模型基准下贡献换向。')
    (out/'figure_caption.txt').write_text(caption,encoding='utf-8')
    save(out/'selection_adapter_audit.json',{'status':'passed','origin_selection_sha256':protocol['origin_selection_sha256'],
        'parent_protocol_sha256':protocol['parent_model_protocol_sha256'],'choice':c,
        'reference_n':115891,'policy':policy,'core_audit':'passed','adapter_sha256':core.sha(__file__)})

def main(selection_json=None,output_dir=DEFAULT_OUT,run=False,stage='all'):
    out=output_dir.resolve();registration=register(out)
    if selection_json is None:
        assert not run,'--selection-json is required before fitting'
        print('GENERIC_BOOTSTRAP_ADAPTER_REGISTERED; no selection or GPU read',flush=True);return
    items=resolve(selection_json,out,registration)
    if not run:
        print('FULL_FIT_SELECTION_SNAPSHOTTED; no model fitting or GPU',flush=True);return
    frame,values,target,setting,choice,parameters,raw,strata,protocol=items
    if stage in ['all','baseline']:bind(core.baseline,OUT=out)(frame,values,target,setting,choice,parameters,raw,protocol)
    if stage=='baseline':return
    if stage in ['all','replicates']:
        for rep in range(1,101):
            bind(core.replicate,OUT=out)(rep,frame,values,target,setting,choice,parameters,raw,strata,protocol)
            save(out/'progress.json',{'stage':'selected_model_CUDA_refit_and_full_exact_explanation','completed':rep,'total':100})
    if stage=='replicates':return
    if stage in ['all','finish']:bind(core.finish,OUT=out)(frame,protocol['signature'])
    if stage in ['all','audit']:audit(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--selection-json',type=Path)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUT);parser.add_argument('--run',action='store_true')
    parser.add_argument('--stage',choices=['all','baseline','replicates','finish','audit'],default='all')
    args=parser.parse_args();main(args.selection_json,args.output_dir,args.run,args.stage)
