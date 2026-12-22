"""Exact RH-other-pollutant pair from the NEW conditional56 global OOF models."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
from pathlib import Path
import argparse
import hashlib
import json
import time
from model_changsha_pm25_ozone import ROOT,SOURCE,write_csv
import train_changsha_pollution_background_v3 as experiment
import numpy as np
import pandas as pd
import xgboost as xgb

BASE=ROOT/'outputs/changsha_optimization_20261112'
MODELS=BASE/'污染背景参照'
OUT=BASE/'条件交互_v3'
KEYS=['source_excel_row','Site','Date']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def save(value,path):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)


def run(wait=False,protocol_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'script_sha256':sha(__file__),'source_sha256':sha(SOURCE),
        'producer_protocol_sha256':sha(MODELS/'运行协议.json'),'producer_script_sha256':sha(experiment.__file__),
        'scope':'conditional56 global selected raw XGBoost models only, each model on own fixed OOF source rows',
        'targets':['CPM','CO3'],'years':list(range(2018,2025)),'batch_rows':128,
        'pair':'2Phi=Phi_RH_other+Phi_other_RH; exact native SHAP interactions, no approximate interactions',
        'QA':'whole matrix sum, both row sums, symmetry, ordinary SHAP reconstruction and saved prediction replay',
        'model_training_fits':0,'temperature_humidity_ventilation_deterministic_proxies_retained':True,
        'information':'Includes6 earlier-pollution covariates plus current other pollutant; not the weather49 model.',
        'binned_plot_support':'At least30 station-days and10 dates per cell; all bin data retained.',
        'no_refit_CI':True,'selection_or_case_ranking_changed':False}
    frozen=OUT/'精确交互预定义协议.json'
    if frozen.exists():assert read(frozen)==protocol
    else:save(protocol,frozen)
    if protocol_only:return
    data,x,settings,_,reference=experiment.prepare()
    pending=[(y,t) for y in range(2018,2025) for t in ['CPM','CO3']]
    completed=[]
    while pending:
        progress=False
        for year,target in list(pending):
            folder=MODELS/'逐外年'/str(year)/(target+'__conditional56')
            checkpoint=folder/'完成校验.json'
            if not checkpoint.exists():continue
            seal=read(checkpoint)
            for name,expected in seal['artifact_sha256'].items():assert sha(folder/name)==expected
            prefix=f'{year}_{target}';output=OUT/(prefix+'_精确交互.csv');done=OUT/(prefix+'_完成.json')
            rule_hash=sha(frozen);check_hash=sha(checkpoint)
            if done.exists():
                meta=read(done);assert meta['rule_sha256']==rule_hash and meta['checkpoint_sha256']==check_hash and meta['output_sha256']==sha(output)
            else:
                started=time.perf_counter();metadata=read(folder/'模型与选择.json');setting=settings[target+'__conditional56']
                choice=metadata['selected']['global'];key=str((choice['candidate'],choice['rounds']))
                modelpath=folder/metadata['models'][key];model=xgb.Booster();model.load_model(modelpath);model.set_param({'nthread':1})
                columns=setting['columns'];assert model.feature_names==columns
                other='CO3' if target=='CPM' else 'CPM';irh=columns.index('Day_RH');io=columns.index(other)
                saved=pd.read_csv(folder/'OOF预测.csv',parse_dates=['Date'])
                take=data.custom_year.eq(year);part=data.loc[take].copy();xx=x.loc[take,columns]
                pd.testing.assert_frame_equal(part[KEYS].reset_index(drop=True),saved[KEYS],check_dtype=False)
                rows=[];maximum={k:0. for k in ['matrix_sum','RH_row','other_row','symmetry','prediction_replay']}
                for start in range(0,len(xx),128):
                    stop=min(len(xx),start+128);dm=xgb.DMatrix(xx.iloc[start:stop],nthread=1)
                    pred=model.predict(dm).astype(float);ordinary=model.predict(dm,pred_contribs=True,approx_contribs=False).astype(float)
                    interaction=model.predict(dm,pred_interactions=True,approx_contribs=False).astype(float)
                    assert interaction.shape==(stop-start,len(columns)+1,len(columns)+1)
                    maximum['matrix_sum']=max(maximum['matrix_sum'],float(np.max(np.abs(interaction.sum(axis=(1,2))-pred))))
                    maximum['RH_row']=max(maximum['RH_row'],float(np.max(np.abs(interaction[:,irh,:].sum(axis=1)-ordinary[:,irh]))))
                    maximum['other_row']=max(maximum['other_row'],float(np.max(np.abs(interaction[:,io,:].sum(axis=1)-ordinary[:,io]))))
                    maximum['symmetry']=max(maximum['symmetry'],float(np.max(np.abs(interaction[:,irh,io]-interaction[:,io,irh]))))
                    maximum['prediction_replay']=max(maximum['prediction_replay'],float(np.max(np.abs(pred-saved.pred_global.iloc[start:stop].to_numpy()))))
                    block=part[[*KEYS,'custom_year','get_season','Regime_code','Day_RH','CPM','CO3']].iloc[start:stop].copy()
                    block['target']=target;block['spec']='conditional56';block['strategy']='global';block['prediction']=pred
                    block['Phi_RH_other']=interaction[:,irh,io];block['Phi_other_RH']=interaction[:,io,irh]
                    block['pair2Phi']=interaction[:,irh,io]+interaction[:,io,irh]
                    block['ordinary_RH']=ordinary[:,irh];block['main_RH']=interaction[:,irh,irh]
                    block['ordinary_other']=ordinary[:,io];block['main_other']=interaction[:,io,io]
                    block['model_bias']=ordinary[:,-1];block['model_path']=str(modelpath.resolve());rows.append(block)
                assert maximum['prediction_replay']<1e-5 and max(maximum[k] for k in maximum if k!='prediction_replay')<.005
                result=pd.concat(rows,ignore_index=True);assert len(result)==len(saved)
                write_csv(result,output)
                save({'rule_sha256':rule_hash,'checkpoint_sha256':check_hash,'model_sha256':sha(modelpath),
                      'n_records':len(result),'QA_max_errors':maximum,'output_sha256':sha(output),
                      'elapsed_seconds':time.perf_counter()-started},done)
            completed.append((year,target,output));pending.remove((year,target));progress=True
            print('NEW_CONDITIONAL_INTERACTION_COMPLETE',year,target,'remaining',len(pending),flush=True)
        if pending:
            if not wait:raise RuntimeError('Incomplete producer folds; rerun with --wait or after training.')
            if not progress:time.sleep(30)
    result=pd.concat([pd.read_csv(path,parse_dates=['Date']) for _,_,path in completed],ignore_index=True)
    assert len(result)==24974*2
    for _,part in result.groupby('target'):
        pd.testing.assert_frame_equal(part[KEYS].sort_values(KEYS).reset_index(drop=True),reference[KEYS].sort_values(KEYS).reset_index(drop=True),check_dtype=False)
    write_csv(result,OUT/'双目标条件56_全OOF精确交互.csv')
    save({'status':'complete','n_models':14,'n_rows':len(result),'source_sha256':sha(SOURCE),'model_refits':0,
          'rule_sha256':sha(frozen),'output_sha256':{'双目标条件56_全OOF精确交互.csv':sha(OUT/'双目标条件56_全OOF精确交互.csv')}},
         OUT/'精确交互完成元数据.json')
    print('NEW_CONDITIONAL_INTERACTIONS_ALL_COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');parser.add_argument('--protocol-only',action='store_true')
    args=parser.parse_args();run(args.wait,args.protocol_only)
