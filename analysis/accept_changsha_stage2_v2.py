"""Final scoped scientific acceptance after independent numerical audit and ALE."""
from pathlib import Path
import hashlib
import json

from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, write_csv
import numpy as np
import pandas as pd

BASE=ROOT/'outputs/changsha_stage2_stage3_20261111'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def native(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v).__name__)


def run():
    if (BASE/'第二步验收gate.json').exists():
        raise ValueError('Acceptance already committed; do not silently replace the final gate.')
    evaluation=BASE/'第二步验收'; models=BASE/'双目标验证'; ale=BASE/'ALE与解释核查'
    audit=read(evaluation/'42模型独立审核.json')
    metadata=read(evaluation/'独立评价计算元数据.json')
    advisory=read(evaluation/'proposed_gate.json')
    modelmeta=read(models/'双目标验证计算元数据.json')
    alemeta=read(ale/'ALE检查完成元数据.json')
    assert not audit['partial_audit'] and audit['completed_descriptors']==42 and audit['all_audited_completed_PASS']
    assert advisory['42_models_hash_replay_chronology_feature_inner_SHAP_PASS'] is True
    assert sha(SOURCE)==metadata['source_sha256']==advisory['verified_source_sha256']
    assert modelmeta['source_records']==35646 and modelmeta['OOF_records_per_configuration']==24974
    assert not modelmeta['round_budget_unresolved_configuration_years']
    for folder, meta in [(evaluation,metadata),(models,modelmeta),(ale,alemeta)]:
        for name, expected in meta['output_sha256'].items():
            assert sha(folder/name)==expected
    assert alemeta['status']=='complete' and alemeta['fold_models']==28 and alemeta['model_fits']==0
    checks=pd.read_csv(ale/'全部ALE_范围与支持审计.csv')
    assert len(checks)==154 and checks.prediction_replay_max_error.le(1e-6).all()
    assert checks.n_OOF.eq(checks.n_within_training_range+checks.n_outside_training_range).all()
    source=load_records(SOURCE); expected=source[source.custom_year.between(2018,2024)]
    keys=pd.read_csv(evaluation/'已核双目标OOF键.csv',parse_dates=['Date'])
    names=['source_excel_row','Site','Date']
    pd.testing.assert_frame_equal(keys[names].sort_values(names).reset_index(drop=True),
                                  expected[names].sort_values(names).reset_index(drop=True),check_dtype=False)
    assert keys.OOF_CPM_all3spec_finite.all() and keys.OOF_CO3_all3spec_finite.all()
    accepted=BASE/'第二步已核验OOF源键.csv'
    write_csv(keys[names],accepted)
    score=pd.read_csv(evaluation/'独立OOF评分.csv')
    ci=pd.read_csv(evaluation/'日期块配对CI.csv')
    pooled=score[(score.scope=='pooled') & score.model.eq('XGB')]
    main=ci[(ci.scope=='pooled') & ci.subset.eq('all') & ci.metric.eq('RMSE') & ci.block_days.eq(14)]
    evidence=[]
    for row in main.to_dict('records'):
        row['interpretation']='改善证据' if row['gain_lo95']>0 else '退步证据' if row['gain_hi95']<0 else '区间跨零，增益未证实'
        evidence.append(row)
    gate={
        'version':'stage2-scoped-acceptance-v2-20261111',
        'allow_observational_screening':True,
        'source_sha256':sha(SOURCE),'oof_keys_path':str(accepted.resolve()),'oof_keys_sha256':sha(accepted),
        'source_records':len(source),'source_sites':source.Site.nunique(),'verified_common_OOF_keys':len(keys),
        'accepted_scope':'Observation-defined relative case/control screening with separately qualified, same-version OOF model overlays.',
        'second_stage_computational_reproducibility':'PASS',
        'second_stage_prediction_claim':'Target/specification-specific evidence below; no universal successful-model label.',
        'model_protocol_signature':modelmeta['signature'],
        'model_counts':modelmeta['counts'],'round_budget_unresolved':[],
        'ALE_model_count':28,'ALE_range_and_replay_checks':'PASS; unsupported regions stay masked, no extrapolated threshold.',
        'pooled_RMSE_comparisons_14day_CI':evidence,
        'pooled_XGB_all_and_tail_metrics':pooled.to_dict('records'),
        'case_selection_must_not_use_SHAP_or_errors':True,
        'chemical_causality_accepted':False,'regulatory_exceedance_accepted':False,'WRF_simulation_ready':False,
        'unresolved_scientific_limits':[
            'Native predictions and high-tail/year-specific failures retained; no outer winner selection.',
            'Concentration units/O3 MDA8/Day timing and radiation units await provenance confirmation.',
            '9 sites share one meteorological sequence; date-block uncertainty is conditional on fixed OOF fits.',
            'Post-review retrospective development on previously inspected years is not a new blind validation.',
            'No new refit-bootstrap threshold interval; old full-fit intervals do not explain these models.',
            'SHAP and ALE describe models, not chemical reaction pathways; emissions/transport/precursors remain alternatives.',
            'No hourly observation, emissions or chemical/meteorological input package has been verified for actual WRF-Chem runs.'
        ],
        'read_only_evidence_sha256':{
            str(p.relative_to(BASE)):sha(p) for p in [evaluation/'42模型独立审核.json',evaluation/'独立评价计算元数据.json',
              evaluation/'proposed_gate.json',evaluation/'独立OOF评分.csv',evaluation/'日期块配对CI.csv',
              models/'双目标验证计算元数据.json',ale/'ALE检查完成元数据.json',ale/'全部ALE_范围与支持审计.csv']},
    }
    (BASE/'第二步验收gate.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2,default=native),encoding='utf-8')
    print('SCOPED_ACCEPTANCE_COMMITTED',len(keys),'only observational screening; WRF ready=False',flush=True)
    print(main[['target','comparison','gain_baseline_minus_comparison','gain_lo95','gain_hi95']].to_string(index=False))


if __name__=='__main__':run()
