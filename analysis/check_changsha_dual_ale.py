"""Fold-specific ALE checks on strictly OOF reference records.

Training quantiles define the local intervals. Values outside training support
are counted, not extrapolated. No pooled zero-crossing threshold is inferred.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import train_changsha_dual_targets_v2 as experiment
from model_changsha_pm25_ozone import ROOT,write_csv
from validate_changsha_models_extended import period
import numpy as np
import pandas as pd
import xgboost as xgb

PARENT=ROOT/'outputs/changsha_stage2_stage3_20261111'
MODELS=PARENT/'双目标验证'
OUT=PARENT/'ALE与解释核查'
FIELDS=['Day_RH','Day_BLH','Day_T2m','Day_SSR','ws10']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(value,path):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)


def compute(setting,data,features):
    folder=Path(setting['checkpoint_path']).parent
    checkpoint=json.loads(Path(setting['checkpoint_path']).read_text(encoding='utf-8'))
    recorded=checkpoint.get('artifact_sha256',checkpoint.get('output_sha256',{}))
    if not recorded:
        raise ValueError('A completed fold must enumerate immutable artifact fingerprints.')
    for name,digest in recorded.items():
        assert sha(folder/name)==digest,name
    model=xgb.Booster();model.load_model(setting['model_path']);model.set_param({'nthread':2})
    year=setting['outer_year'];target=setting['target'];spec=setting['spec']
    columns=setting['columns'];start,stop=period(year)
    train=data.Date.lt(start);valid=data.Date.ge(start)&data.Date.lt(stop)
    observed=features.loc[valid,columns].reset_index(drop=True)
    validation=data.loc[valid].reset_index(drop=True)
    reference=pd.read_csv(setting['prediction_path'],parse_dates=['Date'],float_precision='round_trip')
    keys=experiment.KEYS
    pd.testing.assert_frame_equal(reference[keys],validation[keys])
    predicted=model.predict(xgb.DMatrix(observed,nthread=2)).astype(float)
    np.testing.assert_allclose(predicted,reference.pred_XGB,rtol=0,atol=1e-6)
    fields=[*FIELDS]
    if spec=='conditional_current':fields.append('CO3' if target=='CPM' else 'CPM')
    all_rows=[];audits=[]
    for field in fields:
        values=observed[field].to_numpy(dtype=float)
        training=features.loc[train,field].to_numpy(dtype=float)
        training=training[np.isfinite(training)]
        edges=np.unique(np.quantile(training,np.linspace(0,1,21)))
        assert len(edges)>=3
        inside=np.isfinite(values)&(values>=edges[0])&(values<=edges[-1])
        bins=np.clip(np.searchsorted(edges,values,side='right')-1,0,len(edges)-2)
        records=[]
        for i,(lower,upper) in enumerate(zip(edges[:-1],edges[1:])):
            mask=inside&(bins==i)
            count=int(mask.sum());dates=validation.loc[mask,'Date'].nunique()
            if count:
                low=observed.loc[mask].copy();high=low.copy()
                low[field]=np.float32(lower);high[field]=np.float32(upper)
                p_low=model.predict(xgb.DMatrix(low,feature_names=columns,nthread=2)).astype(float)
                p_high=model.predict(xgb.DMatrix(high,feature_names=columns,nthread=2)).astype(float)
                delta=float(np.mean(p_high-p_low))
            else:delta=np.nan
            records.append({'target':target,'spec':spec,'outer_year':year,'feature':field,'bin':i+1,
                            'lower_train_quantile_edge':lower,'upper_train_quantile_edge':upper,
                            'n_records':count,'n_dates':dates,'supported':count>=30 and dates>=10,
                            'x_reference_median':float(np.median(values[mask])) if count else np.nan,
                            'local_prediction_difference':delta,'ALE_at_bin_upper_centered':np.nan,
                            'segment':-1})
        # An empty interval prevents identification of the accumulated difference
        # between the separated supports. Center each observed segment separately.
        records=pd.DataFrame(records)
        nonempty=records.n_records.gt(0)
        segment=(nonempty&~nonempty.shift(fill_value=False)).cumsum()
        for segment_id,part in records[nonempty].groupby(segment[nonempty]):
            cumulative=part.local_prediction_difference.cumsum()
            centered=cumulative-np.average(cumulative,weights=part.n_records)
            records.loc[part.index,'ALE_at_bin_upper_centered']=centered
            records.loc[part.index,'segment']=int(segment_id)
        all_rows.append(records)
        audits.append({'target':target,'spec':spec,'outer_year':year,'feature':field,
                       'n_OOF':len(values),'n_within_training_range':int(inside.sum()),
                       'n_outside_training_range':int((~inside).sum()),
                       'n_supported_bins':int(records.supported.sum()),
                       'n_nonempty_segments':int(records.loc[records.segment.ge(0),'segment'].nunique()),
                       'training_first':str(data.loc[train,'Date'].min().date()),
                       'training_last':str(data.loc[train,'Date'].max().date()),
                       'OOF_first':str(validation.Date.min().date()),'OOF_last':str(validation.Date.max().date()),
                       'prediction_replay_max_error':float(np.max(np.abs(predicted-reference.pred_XGB))),
                       'model_sha256':sha(setting['model_path'])})
    return pd.concat(all_rows,ignore_index=True),pd.DataFrame(audits)


def run(wait=False):
    OUT.mkdir(exist_ok=True)
    data,features,config,_,_=experiment.prepare()
    protocol=json.loads((MODELS/'运行协议.json').read_text(encoding='utf-8'))
    descriptor_file=json.loads((MODELS/'输出schema与模型描述.json').read_text(encoding='utf-8'))
    descriptors=descriptor_file['descriptors']
    selected=[x for x in descriptors if x['spec'] in ['weather','conditional_current']]
    rules={'script_sha256':sha(__file__),'source_sha256':experiment.sha(experiment.SOURCE),
           'training_protocol_signature':descriptor_file['protocol_signature'],
           'training_protocol_sha256':sha(MODELS/'运行协议.json'),
           'models':28,'features':FIELDS,'additional_conditional_feature':'Same-day other pollutant',
           'intervals':'20 equal-quantile training intervals; duplicate edges collapsed.',
           'reference':'Every finite OOF feature value within its own historical training min/max.',
           'extrapolation':'Outside-range OOF reference counts reported; not forced into terminal ALE bins.',
           'support':'At least30 station-day records and10 actual dates for plotting; all estimates retained.',
           'centering':'Cumulative local differences at bin upper boundaries, weighted OOF count centered within each connected nonempty segment.',
           'interpretation':'Explains model function locally, not causal effect or independently measured chemical threshold.',
           'new_model_fits':0,'pooled_zero_threshold':False}
    rule_path=OUT/'ALE检查协议.json'
    if rule_path.exists():
        assert json.loads(rule_path.read_text(encoding='utf-8'))==rules
    else:save_json(rules,rule_path)
    pending=list(selected);completed=[]
    while pending:
        progress=False
        for setting in list(pending):
            if not Path(setting['checkpoint_path']).exists():continue
            prefix=f"{setting['outer_year']}_{setting['target']}__{setting['spec']}"
            curves=OUT/(prefix+'_ALE.csv');audit=OUT/(prefix+'_audit.csv');seal=OUT/(prefix+'_done.json')
            expected={'rules_sha256':sha(rule_path),'fold_checkpoint_sha256':sha(setting['checkpoint_path'])}
            if seal.exists():
                saved=json.loads(seal.read_text(encoding='utf-8'))
                assert all(saved[k]==v for k,v in expected.items())
                assert saved['curves_sha256']==sha(curves) and saved['audit_sha256']==sha(audit)
            else:
                values,checks=compute(setting,data,features)
                write_csv(values,curves);write_csv(checks,audit)
                save_json({**expected,'curves_sha256':sha(curves),'audit_sha256':sha(audit)},seal)
            completed.append((curves,audit));pending.remove(setting);progress=True
            print('ALE_OOF_COMPLETE',prefix,'remaining',len(pending),flush=True)
        if pending:
            if not wait:break
            if not progress:print('ALE_WAITING_FOR_FOLDS',len(pending),flush=True)
            time.sleep(15)
    if pending:
        print('ALE_PARTIAL_NO_FINAL_COMPLETION',len(completed),'of',len(selected),flush=True)
        return
    values=pd.concat([pd.read_csv(a,float_precision='round_trip') for a,_ in completed],ignore_index=True)
    checks=pd.concat([pd.read_csv(b,float_precision='round_trip') for _,b in completed],ignore_index=True)
    write_csv(values,OUT/'全部OOF折_训练边界ALE曲线.csv')
    write_csv(checks,OUT/'全部ALE_范围与支持审计.csv')
    save_json({'status':'complete','fold_models':len(completed),'model_fits':0,'curves_rows':len(values),
               'checks_rows':len(checks),'rules_sha256':sha(rule_path),
               'output_sha256':{p.name:sha(p) for p in [OUT/'全部OOF折_训练边界ALE曲线.csv',OUT/'全部ALE_范围与支持审计.csv']}},
              OUT/'ALE检查完成元数据.json')
    print('ALL_ALE_CHECKS_COMPLETE',len(completed),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true')
    run(parser.parse_args().wait)
