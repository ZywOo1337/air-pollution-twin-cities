"""Independent no-fit audit and supplementary same49-column Ridge comparison.

This addition does not revise the core56 scientific protocol or its evaluator.
The Ridge comparator was frozen after early tree folds had been inspected.
"""
import argparse
import os
from pathlib import Path
import sys
import time

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS
import joblib
import numpy as np
import pandas as pd
import evaluate_changsha_optimization_v3 as core
from evaluate_changsha_dual_targets_v2 import sha, read_json, save_json, save_csv, assert_keys, period, thresholds

BASE=core.BASE
RIDGE=BASE/'同输入Ridge49'
OUT=core.OUT/'同输入Ridge49补充'
KEYS=core.KEYS
TARGETS=core.TARGETS
YEARS=core.YEARS
EVALUATION_PROTOCOL=OUT/'补充评价协议_v3_原生批次核验.json'


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=read_json(RIDGE/'补充线性参照协议.json')
    if protocol['script_sha256']!=sha(ROOT/'analysis/train_changsha_matched_ridge49_v3.py'):
        raise AssertionError('Supplementary producer code changed.')
    if protocol['source_sha256']!=sha(SOURCE) or protocol['main_helper_sha256']!=sha(ROOT/'analysis/train_changsha_weather_optimization_v3.py'):
        raise AssertionError('Supplementary source/helper fingerprint differs.')
    if protocol['main_protocol_sha256']!=sha(core.MAIN/'运行协议.json'):
        raise AssertionError('Supplement bound to a different weather protocol.')
    body={'version':'supplementary-same49-Ridge-audit-v1','producer_protocol_sha256':sha(RIDGE/'补充线性参照协议.json'),
          'core_scientific_protocol_sha256':sha(core.OUT/'评价科学协议.json'),'core_evaluator_sha256':sha(core.__file__),
          'supplement_evaluator_sha256':sha(__file__),'source_sha256':sha(SOURCE),
          'audit_scope':'All14 saved outer folds; training-only imputation/scaling independently rebuilt; all alpha/selector means independently chosen; all outer predictions replayed.',
          'inner_model_limit':'Inner pipelines are not saved; scores/selection are audited, inner preprocessing implementation is read-only inspected, not independently refitted.',
          'manual_float32_replay_atol':.0001,
          'manual_float32_note':'Matrix memory order may change float32 BLAS accumulation by a few ULP. Preprocessing statistics checked independently; native pipeline vs saved predictions remains1e-5.',
          'comparisons':'main_global/season_gate and catboost_global/season_gate vs Ridge49 corresponding route; identical24974 keys',
          'bootstrap':{'days':14,'draws':2000,'contexts':['pooled',*SEASONS],'subsets':['all','training_P90'],
                       'rule':'Unchanged core science paired-date-block implementation; retain empty P90 blocks.'},
          'supplement_added_after_early_tree_folds':True,'new_blind_test':False,'fits_performed_by_evaluator':0}
    path=EVALUATION_PROTOCOL
    if path.exists() and read_json(path)!=body:raise AssertionError('Supplement evaluation binding changed.')
    if not path.exists():save_json(body,path)
    return protocol


def audit(protocol):
    main,cb,bg=core.freeze_bindings()[0]
    data,x,_,ref,_=core.rebuild_features(main,cb,bg)
    if protocol['features']!=list(x):raise AssertionError('Ridge49 column order differs.')
    import hashlib
    if protocol['feature_sha256']!=hashlib.sha256(np.ascontiguousarray(x.to_numpy(np.float32)).tobytes()).hexdigest():
        raise AssertionError('Independent same49 input fingerprint differs.')
    if not (RIDGE/'Ridge49计算元数据.json').exists():raise RuntimeError('Wait for all14 supplementary folds.')
    meta=read_json(RIDGE/'Ridge49计算元数据.json')
    if meta['protocol_sha256']!=sha(RIDGE/'补充线性参照协议.json') or meta['inner_fits']!=140:raise AssertionError('Supplement completion differs.')
    for name,expected in meta['output_sha256'].items():
        if sha(RIDGE/name)!=expected:raise AssertionError('Supplement aggregate changed.')
    evidence=[];parts=[];outer_count=0
    for target in TARGETS:
        for year in YEARS:
            folder=RIDGE/str(year)/target;cp=read_json(folder/'完成校验.json')
            for name,expected in cp['artifact_sha256'].items():
                if sha(folder/name)!=expected:raise AssertionError('Supplement fold artifact changed.')
            part=core.csv(folder/'OOF预测.csv');train,test=core.check_rows(part,data,year,target)
            if cp['n_train']!=int(train.sum()) or cp['n_test']!=int(test.sum()) or pd.Timestamp(cp['train_last'])!=data.loc[train,'Date'].max() or pd.Timestamp(cp['test_first'])!=part.Date.min():
                raise AssertionError('Ridge outer chronology/count mismatch.')
            scores=core.csv(folder/'两内年全部候选.csv')
            if len(scores)!=50 or set(scores.alpha)!=set(protocol['alphas']) or set(scores.inner_year)!={year-2,year-1} or set(scores.selector)!={'global',*SEASONS}:
                raise AssertionError('Ridge inner candidate table incomplete.')
            if scores.duplicated(['alpha','inner_year','selector']).any():raise AssertionError('Duplicate Ridge candidate score.')
            for row in scores.itertuples(index=False):
                start,stop=period(row.inner_year);valid=data.Date.ge(start)&data.Date.lt(stop)
                if stop>period(year)[0]:raise AssertionError('Inner/outer overlap.')
                if row.selector!='global':valid &= data.get_season.eq(row.selector)
                variance=np.var(data.loc[valid,target].to_numpy(float))
                core.close([row.R2],[1-row.RMSE**2/variance],3e-8)
                if row.MAE>row.RMSE+1e-7 or abs(row.bias)>row.MAE+1e-7:raise AssertionError('Inner metric consistency failure.')
            means=scores.groupby(['selector','alpha'],as_index=False).RMSE.mean()
            chosen=means.sort_values(['selector','RMSE','alpha'],kind='stable').groupby('selector',sort=False).head(1)
            selected=chosen.set_index('selector').alpha.to_dict()
            if selected!=cp['selection']:raise AssertionError('Ridge49 independently selected alpha differs.')
            saved=core.csv(folder/'选择与路线.csv').set_index('selector')
            for selector in selected:
                if saved.loc[selector,'alpha']!=selected[selector]:raise AssertionError('Ridge49 route table differs.')
                core.close([saved.loc[selector,'RMSE']],[chosen[chosen.selector.eq(selector)].RMSE.iloc[0]],1e-7)
            raw=x.loc[train].to_numpy(np.float32);statistics=np.nanmedian(raw,axis=0)
            statistics=np.where(np.isnan(statistics),0.,statistics).astype(np.float32)
            imputed=np.where(np.isnan(raw),statistics,raw).astype(np.float32)
            mean=imputed.mean(axis=0,dtype=np.float64)
            variance=imputed.astype(np.float64).var(axis=0)
            expected_scale=np.sqrt(variance);expected_scale[expected_scale==0]=1.
            preds={};models={};max_replay=0.;manual_error=0.;preprocess_error=0.
            for alpha in sorted(set(selected.values())):
                model=joblib.load(folder/f'Ridge_alpha{alpha:g}.joblib');outer_count+=1
                if list(model.feature_names_in_)!=list(x) or list(model.named_steps)!=['impute','scale','ridge']:
                    raise AssertionError('Ridge49 pipeline definition differs.')
                impute,scale,ridge=(model.named_steps[k] for k in ['impute','scale','ridge'])
                if impute.strategy!='median' or not impute.keep_empty_features or ridge.alpha!=alpha or ridge.solver!='svd' or not ridge.fit_intercept:
                    raise AssertionError('Unplanned Ridge49 parameters.')
                preprocess_error=max(preprocess_error,core.close(impute.statistics_,statistics,1e-7),core.close(scale.mean_,mean,1e-8))
                np.testing.assert_allclose(scale.var_,variance,rtol=1e-12,atol=1e-7)
                np.testing.assert_allclose(scale.scale_,expected_scale,rtol=1e-12,atol=1e-9)
                if scale.n_samples_seen_!=int(train.sum()):raise AssertionError('Ridge49 scale fitted sample count differs.')
                design=x.loc[test].to_numpy(np.float32);filled=np.where(np.isnan(design),statistics,design).astype(np.float32)
                scaled=filled.copy();scaled-=scale.mean_;scaled/=scale.scale_
                manual=scaled@ridge.coef_+ridge.intercept_
                prediction=model.predict(x.loc[test]);manual_error=max(manual_error,core.close(prediction,manual,.0001))
                if not np.isfinite(prediction).all():raise AssertionError('Nonfinite raw Ridge prediction.')
                preds[alpha]=prediction
                models[alpha]=model
            for route in ['global','season_gate']:
                prediction=preds[selected['global']].copy()
                if route=='season_gate':
                    # Match the producer's per-season native prediction batches:
                    # float32 BLAS accumulation can depend on matrix shape/order.
                    for season in SEASONS:
                        take=test&data.get_season.eq(season)
                        prediction[part.get_season.eq(season).to_numpy()]=models[selected[season]].predict(x.loc[take])
                max_replay=max(max_replay,core.close(part['pred_ridge49_'+route],prediction,1e-5))
            evidence.append({'target':target,'outer_year':year,'n_train':int(train.sum()),'n_test':len(part),
                             'n_selected_alphas':len(preds),'preprocessing_max_abs':preprocess_error,
                             'native_replay_max_abs':max_replay,'manual_matrix_replay_max_abs':manual_error,
                             'status':'PASS','checkpoint_sha256':sha(folder/'完成校验.json')})
            parts.append(part)
            print('RIDGE49_INDEPENDENT_AUDIT_PASS',target,year,flush=True)
    if outer_count!=meta['outer_fits']:raise AssertionError('Ridge49 outer fit count differs.')
    combined=pd.concat(parts,ignore_index=True)
    published=core.csv(RIDGE/'Ridge49完整OOF预测.csv')
    for target in TARGETS:
        a=combined[combined.target.eq(target)].sort_values(['Date','Site']).reset_index(drop=True)
        b=published[published.target.eq(target)].sort_values(['Date','Site']).reset_index(drop=True)
        assert_keys(a,ref);assert_keys(b,ref)
        core.close(a[['pred_ridge49_global','pred_ridge49_season_gate']],b[['pred_ridge49_global','pred_ridge49_season_gate']],1e-8)
    save_csv(pd.DataFrame(evidence),OUT/'Ridge49十四折独立审核.csv')
    save_json({'status':'PASS','folds':14,'inner_candidate_fits_reported':140,'saved_outer_models_replayed':outer_count,
               'inner_models_not_saved_not_refitted':True,'fits_performed_by_evaluator':0,'evidence':evidence,
               'protocol_sha256':sha(EVALUATION_PROTOCOL),'evaluator_sha256':sha(__file__)},OUT/'Ridge49十四折独立审核.json')
    return data,ref,combined,evidence


def scores_and_ci(data,ref,ridge,evidence):
    metadata=core.OUT/'独立评价计算元数据_v3.json'
    if not metadata.exists():raise RuntimeError('Supplement tree comparisons wait for core56 final evaluation.')
    completion=read_json(metadata)
    if completion['completion_counts']!={'main':14,'catboost':14,'background':28}:raise AssertionError('Core56 evaluation incomplete.')
    if sha(core.OUT/'已核同键全部预测_v3.csv')!=completion['output_sha256']['已核同键全部预测_v3.csv']:raise AssertionError('Core verified predictions changed.')
    wide=core.csv(core.OUT/'已核同键全部预测_v3.csv');cuts=thresholds(data);scores=[];intervals=[];blocks=[];catalogs=[]
    for target in TARGETS:
        frame=wide[wide.target.eq(target)].sort_values(['Date','Site']).reset_index(drop=True);assert_keys(frame,ref)
        r=ridge[ridge.target.eq(target)].sort_values(['Date','Site']).reset_index(drop=True);assert_keys(r,ref)
        for route in ['global','season_gate']:frame['ridge49_'+route]=r['pred_ridge49_'+route].to_numpy()
        frame=frame.merge(cuts[cuts.target.eq(target)].drop(columns='target'),on='outer_year',validate='many_to_one')
        persistence=core.science.build_persistence(data,frame,target)
        models=['ridge49_global','ridge49_season_gate','main_global','main_season_gate','catboost_global','catboost_season_gate']
        for model in models:scores.append(core.science.score_model(frame,target,model,frame[model],persistence.lag1_available.to_numpy()))
        catalog=pd.DataFrame([{'comparison':producer+'_'+route+'__vs__ridge49_'+route,
                               'baseline_model':'ridge49_'+route,'comparison_model':producer+'_'+route,
                               'information':'identical49 raw inputs, separately inner-tuned; Ridge comparator added after early tree folds'}
                              for producer in ['main','catboost'] for route in ['global','season_gate']])
        catalog['target']=target;catalogs.append(catalog)
        for subset in ['all','training_P90']:
            for scope,group in [('pooled','ALL')]+[('season',s) for s in SEASONS]:
                ci,b=core.science.paired_context_ci(frame,target,{k:k for k in models},catalog,14,scope,group,subset)
                intervals.append(ci)
                if scope=='pooled':b['target']=target;b['subset']=subset;b['block_days']=14;blocks.append(b)
    outputs={'Ridge49同信息补充评分.csv':pd.concat(scores,ignore_index=True),
             'Ridge49同信息日期块配对CI.csv':pd.concat(intervals,ignore_index=True),
             'Ridge49补充比较目录.csv':pd.concat(catalogs,ignore_index=True),
             'Ridge49补充日期块支持.csv':pd.concat(blocks,ignore_index=True)}
    for name,table in outputs.items():save_csv(table,OUT/name)
    save_json({'status':'complete','folds':14,'same_keys_each_target':24974,'CI_rows':len(outputs['Ridge49同信息日期块配对CI.csv']),
               'CI_days':14,'CI_draws':2000,'P90_empty_blocks_retained':True,'new_blind_test':False,
               'supplement_added_after_early_tree_folds':True,'core56_protocol_unchanged':True,
               'core_metadata_sha256':sha(metadata),'supplement_protocol_sha256':sha(EVALUATION_PROTOCOL),
               'output_sha256':{name:sha(OUT/name) for name in outputs}},OUT/'Ridge49补充评价计算元数据.json')
    print('RIDGE49_SUPPLEMENT_FINAL_COMPLETE',flush=True)


def run(audit_only=False,watch=False):
    protocol=freeze();data,ref,ridge,evidence=audit(protocol)
    if audit_only:return
    if watch:
        save_json({'process_id':os.getpid(),'status':'waiting_for_core56_final','Ridge49_audit':'PASS'},OUT/'补充评价运行状态.json')
        while not (core.OUT/'独立评价计算元数据_v3.json').exists():time.sleep(60)
    scores_and_ci(data,ref,ridge,evidence)
    save_json({'process_id':os.getpid(),'status':'complete'},OUT/'补充评价运行状态.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true');parser.add_argument('--watch-complete',action='store_true')
    args=parser.parse_args();run(args.audit_only,args.watch_complete)
