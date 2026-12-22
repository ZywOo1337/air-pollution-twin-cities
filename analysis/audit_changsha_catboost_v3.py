"""Read-only numerical replay of frozen CatBoost annual comparison artifacts.

Writes only independent audit artifacts, never fits or edits a training model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS
sys.path.insert(0,str(ROOT/'.optimization_libs_20261112'))
from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd
from train_changsha_weather_optimization_v3 import prepare
from validate_changsha_models_extended import period, metrics

OUT=ROOT/'outputs/changsha_optimization_20261112/CatBoost对照'
KEYS=['source_excel_row','Site','Date']
SCOPES=['global',*SEASONS]
TARGETS=['CPM','CO3']
YEARS=list(range(2018,2025))


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    frame=pd.read_csv(path,float_precision='round_trip')
    if 'Date' in frame:frame['Date']=pd.to_datetime(frame.Date)
    return frame


def load_model(path):
    model=CatBoostRegressor();model.load_model(str(path));return model


def audit_fold(data,x,setting,target,year,signature,protocol):
    folder=OUT/'完成折'/target/str(year)
    checkpoint=json.loads((folder/'checkpoint.json').read_text(encoding='utf-8'))
    assert checkpoint['protocol_sha256']==signature
    for name,h in checkpoint['output_sha256'].items():assert sha(folder/name)==h
    stages=[];inner_checkpoints=[];curves={};max_raw_curve_error=0.
    for budget in [1600,3200]:
        best={}
        for candidate in protocol['grid']:
            cid=candidate['candidate'];pair=[]
            for inner_year in [year-2,year-1]:
                cache=OUT/'内层缓存'/target/str(year)/str(budget)/f'C{cid}'/str(inner_year)
                cp=json.loads((cache/'inner_checkpoint.json').read_text(encoding='utf-8'))
                assert cp['protocol_sha256']==signature
                for n,h in cp['output_sha256'].items():assert sha(cache/n)==h
                start,end=period(inner_year)
                train=data.Date.lt(start);valid=data.Date.ge(start)&data.Date.lt(end)
                assert cp['n_train']==int(train.sum())
                assert pd.Timestamp(cp['train_last'])==data.loc[train,'Date'].max()<start
                for scope in SCOPES:
                    mask=valid if scope=='global' else valid&data.get_season.eq(scope)
                    assert cp['n_validation_by_scope'][scope]==int(mask.sum())
                curve=read(cache/'逐轮RMSE.csv')
                np.testing.assert_array_equal(curve['round'],np.arange(1,budget+1))
                assert np.isfinite(curve[[f'{s}_RMSE' for s in SCOPES]]).all().all()
                pair.append(curve);curves[(budget,cid,inner_year)]=(curve,cache)
                inner_checkpoints.append(cp)
            for scope in SCOPES:
                mean=(pair[0][f'{scope}_RMSE'].to_numpy()+pair[1][f'{scope}_RMSE'].to_numpy())/2
                i=int(np.argmin(mean))
                item={'candidate':cid,'depth':candidate['depth'],'l2_leaf_reg':candidate['l2_leaf_reg'],
                      'round':i+1,'mean':float(mean[i]),'near_limit':i+1>=int(budget*.95)}
                if scope not in best or item['mean']<best[scope]['mean']:best[scope]=item
        stages.append({'budget':budget,'winners':best})
        trigger=any(v['near_limit'] for v in best.values())
        if budget==3200 or not trigger:break
    assert len(stages)==checkpoint['stage_count']
    assert stages[-1]['budget']==checkpoint['final_budget']
    assert len(inner_checkpoints)==checkpoint['n_inner_fits']==12*len(stages)
    winners=stages[-1]['winners'];budget=stages[-1]['budget']
    for scope,chosen in winners.items():
        actual=checkpoint['route_choices'][scope]
        assert chosen['candidate']==actual['candidate'] and chosen['round']==actual['selected_round']
        np.testing.assert_allclose(chosen['mean'],actual['joint_inner_RMSE'],rtol=0,atol=1e-12)
        assert chosen['near_limit']==actual['budget_unresolved']
        # Independent native re-prediction at the selected common round in both
        # inner years, not merely a second argmin over saved scalar summaries.
        for inner_year in [year-2,year-1]:
            curve,cache=curves[(budget,chosen['candidate'],inner_year)]
            start,end=period(inner_year)
            valid=data.Date.ge(start)&data.Date.lt(end)
            if scope!='global':valid&=data.get_season.eq(scope)
            model=load_model(cache/'model.cbm')
            assert model.tree_count_==budget and model.feature_names_==list(x.columns)
            pred=model.predict(Pool(x.loc[valid]),ntree_end=chosen['round'],thread_count=1)
            rmse=metrics(data.loc[valid,target],pred)['RMSE']
            delta=abs(rmse-curve.loc[chosen['round']-1,f'{scope}_RMSE'])
            max_raw_curve_error=max(max_raw_curve_error,delta)
            assert delta<=.0001
    start,end=period(year)
    train=data.Date.lt(start);test=data.Date.ge(start)&data.Date.lt(end)
    part=data.loc[test].reset_index(drop=True);xtest=x.loc[test].reset_index(drop=True)
    assert checkpoint['n_train']==int(train.sum()) and checkpoint['n_test']==len(part)
    assert pd.Timestamp(checkpoint['train_last'])==data.loc[train,'Date'].max()<part.Date.min()
    output=read(folder/'OOF逐站日预测.csv')
    pd.testing.assert_frame_equal(output[KEYS],part[KEYS])
    np.testing.assert_array_equal(output.target_value,part[target])
    assert output.target.eq(target).all() and output.outer_year.eq(year).all()
    wanted={f'C{v["candidate"]}_R{v["round"]}' for v in winners.values()}
    assert len(wanted)==checkpoint['n_outer_fits']==len(checkpoint['models'])
    assert wanted=={v['model_id'] for v in checkpoint['models']}
    raw=np.load(folder/'原生精确SHAP.npz',allow_pickle=False)
    np.testing.assert_array_equal(raw['source_excel_row'],part.source_excel_row)
    np.testing.assert_array_equal(raw['Site'],part.Site.to_numpy(dtype=str))
    np.testing.assert_array_equal(raw['Date'],part.Date.dt.strftime('%Y-%m-%d').to_numpy(dtype=str))
    np.testing.assert_array_equal(raw['feature_names'],np.asarray(x.columns,dtype=str))
    assert raw['global_values'].shape==raw['season_gate_values'].shape==(len(part),50)
    assert np.isfinite(raw['global_values']).all() and np.isfinite(raw['season_gate_values']).all()
    native_predictions={};max_outer_error=0.;max_shap_replay_error=0.;shap_check_n=0
    for descriptor in checkpoint['models']:
        model_id=descriptor['model_id'];path=folder/f'{model_id}.cbm'
        assert sha(path)==descriptor['model_sha256']
        model=load_model(path)
        assert model.tree_count_==descriptor['rounds'] and model.feature_names_==list(x.columns)
        pred=np.asarray(model.predict(Pool(xtest),thread_count=1),dtype=float)
        native_predictions[model_id]=pred
        valid=np.ones(len(part),dtype=bool) if 'global' in descriptor['scopes'] else part.get_season.isin(descriptor['scopes']).to_numpy()
        indices=np.flatnonzero(valid)
        # Deterministic five-position recomputation is QA only. The delivered
        # original arrays retain exact SHAP for every single OOF record.
        selected=np.unique(indices[np.linspace(0,len(indices)-1,min(5,len(indices)),dtype=int)])
        exact=model.get_feature_importance(Pool(xtest.iloc[selected]),type='ShapValues',
                                           shap_calc_type='Exact',thread_count=1,verbose=False)
        for scope in descriptor['scopes']:
            which=np.ones(len(selected),dtype=bool) if scope=='global' else part.iloc[selected].get_season.eq(scope).to_numpy()
            if not which.any():continue
            saved=raw['global_values'] if scope=='global' else raw['season_gate_values']
            delta=float(np.max(np.abs(exact[which]-saved[selected[which]])))
            max_shap_replay_error=max(max_shap_replay_error,delta);shap_check_n+=int(which.sum())
            assert delta<1e-8
    global_key=f'C{winners["global"]["candidate"]}_R{winners["global"]["round"]}'
    assert output.global_model_id.eq(global_key).all()
    expected_global=native_predictions[global_key];expected_season=np.full(len(part),np.nan)
    for season in SEASONS:
        v=winners[season];key=f'C{v["candidate"]}_R{v["round"]}'
        mask=part.get_season.eq(season).to_numpy();expected_season[mask]=native_predictions[key][mask]
        assert output.loc[mask,'season_model_id'].eq(key).all()
    for route,pred in [('global',expected_global),('season_gate',expected_season)]:
        delta=float(np.max(np.abs(output[f'pred_cb_{route}']-pred)))
        max_outer_error=max(max_outer_error,delta);assert delta<1e-9
        values=raw[f'{route}_values'];assert np.max(np.abs(values.sum(axis=1)-pred))<.003
    grouped=read(folder/'分组SHAP.csv')
    for route in ['global','season_gate']:
        g=grouped[grouped.route.eq(route)].reset_index(drop=True)
        pd.testing.assert_frame_equal(g[KEYS],part[KEYS])
        values=raw[f'{route}_values']
        for group,members in setting['groups'].items():
            expected=values[:,[x.columns.get_loc(c) for c in members]].sum(axis=1)
            np.testing.assert_allclose(g[group],expected,rtol=0,atol=1e-10)
        np.testing.assert_allclose(g.bias_term,values[:,-1],rtol=0,atol=1e-10)
    return {'target':target,'outer_year':year,'n_test':len(part),'n_inner_fits':len(inner_checkpoints),
            'n_outer_fits':len(wanted),'final_budget':budget,'route_choices_reconstructed':True,
            'max_raw_target_curve_replay_error':max_raw_curve_error,
            'max_outer_model_replay_error':max_outer_error,'max_native_exact_SHAP_replay_error':max_shap_replay_error,
            'native_exact_SHAP_recomputed_QA_records':shap_check_n,
            'all_49_SHAP_and_26_signed_groups_checked':True,'all_source_keys_and_labels_match':True,
            'checkpoint_sha256':sha(folder/'checkpoint.json')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    started=perf_counter();protocol_path=OUT/'CatBoost实验协议.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'));signature=sha(protocol_path)
    assert sha(ROOT/'analysis/train_changsha_catboost_comparison_v3.py')==protocol['comparison_script_sha256']
    assert sha(protocol['shared_prepare_module'])==protocol['shared_prepare_module_sha256']
    assert sha(SOURCE)==protocol['source_sha256']
    for filename,h in protocol['helper_sha256'].items():assert sha(ROOT/'analysis'/filename)==h
    data,x,config,_,reference=prepare()
    assert len(data)==35646 and len(x.columns)==49 and len(reference)==24974
    assert hashlib.sha256(pd.util.hash_pandas_object(x,index=True).to_numpy().tobytes()).hexdigest()==protocol['feature_matrix_sha256']
    settings={v['target']:v for v in config.values()};rows=[]
    available=[(t,y) for t in TARGETS for y in YEARS if (OUT/'完成折'/t/str(y)/'checkpoint.json').exists()]
    if not args.partial:assert len(available)==14,'All14 folds required for final audit.'
    for target,year in available:
        rows.append(audit_fold(data,x,settings[target],target,year,signature,protocol))
        print('CB_INDEPENDENT_FOLD_QA_PASS',target,year,flush=True)
    complete=len(rows)==14
    if complete:
        saved=read(OUT/'CatBoost年度时间外OOF预测.csv')
        assert len(saved)==49948
        for target in TARGETS:
            one=saved[saved.target.eq(target)].reset_index(drop=True)
            pd.testing.assert_frame_equal(one[KEYS],reference[KEYS])
            combined=pd.concat([read(OUT/'完成折'/target/str(y)/'OOF逐站日预测.csv') for y in YEARS],ignore_index=True).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
            pd.testing.assert_frame_equal(one,combined)
    report={'status':'PASS_complete' if complete else 'PASS_completed_folds_only',
            'audit_script_sha256':sha(__file__),'protocol_sha256':signature,
            'n_completed_folds_audited':len(rows),'source_records':35646,'OOF_rows_per_target_when_complete':24974,
            'fits_performed_by_audit':0,'frozen_training_outputs_modified':False,'folds':rows,
            'elapsed_seconds':perf_counter()-started}
    path=OUT/('独立数值核验.json' if complete else '独立数值核验_阶段.json')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('CB_INDEPENDENT_AUDIT_PASS',len(rows),f'seconds={perf_counter()-started:.1f}',flush=True)


if __name__=='__main__':main()
