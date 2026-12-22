"""Cross-validated Beijing TreeSHAP, explicitly separated by model information set."""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(k,'1')
import argparse
from pathlib import Path
import json
import hashlib
import gc
import time
import sys
from contextlib import contextmanager, nullcontext

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
sys.path.insert(0,str(ROOT/'.analysis_libs'))
sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
import numpy as np
import pandas as pd
import xgboost as xgb
import beijing_model_training as model

OUT=ROOT/'outputs/beijing_analysis_20261116/explanations'
CLUSTERS=ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
SEED=20261116
STRATEGIES={'weather':['xgb_global','xgb_season_gate','season_gate'],
            'conditional_O3':['xgb_global']}
CONTROLS={'站点','长期时间趋势','年内季节周期','春节相位','周内周期'}
POLLUTANTS={'同日O₃'}
PRIMARY_CLASS='xgb_global'
PRIMARY_SUMMARY='xgb_global'
KEYS=['source_row','Date','Site']


@contextmanager
def gpu_lock():
    import msvcrt
    path=ROOT/'tmp/beijing_gpu.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0,2)
        if handle.tell()==0:handle.write(b'0');handle.flush()
        while True:
            try:
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:time.sleep(.5)
        try:yield
        finally:
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def save(path,value):
    model.save_json(path,value)


def csv(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.10g')


def accelerator(booster,device):
    if booster is None:return None
    b=booster.copy();b.set_param({'device':device,'nthread':2})
    return b


def feature_contributions(booster,linear,x,descriptor,all_columns,device='cuda:0',batch=2048):
    """Exact native TreeSHAP and additive linear terms on the same model rows."""
    n=len(x);values=np.zeros((n,len(all_columns)),dtype=np.float64)
    bias=np.zeros(n,dtype=np.float64);columns=pd.Index(all_columns)
    errors={}
    if linear is not None:
        term,expected=model.linear_attribution(linear,x)
        values[:,columns.get_indexer(descriptor['linear_features'])]+=term
        bias+=expected
    if booster is not None:
        treecols=descriptor['tree_features'];where=columns.get_indexer(treecols)
        assert (where>=0).all()
        b=accelerator(booster,device)
        for begin in range(0,n,batch):
            stop=min(begin+batch,n)
            dm=xgb.DMatrix(x.iloc[begin:stop][treecols],nthread=2)
            shap=b.predict(dm,pred_contribs=True,approx_contribs=False)
            assert shap.shape==(stop-begin,len(treecols)+1)
            values[begin:stop,where]+=shap[:,:-1]
            bias[begin:stop]+=shap[:,-1]
        # Independent CPU checks keep GPU interpretation an execution change only.
        sample=np.linspace(0,n-1,min(32,n),dtype=int)
        dm=xgb.DMatrix(x.iloc[sample][treecols],nthread=2)
        cpu=booster.predict(dm,pred_contribs=True,approx_contribs=False)
        gpu=b.predict(dm,pred_contribs=True,approx_contribs=False)
        errors['gpu_cpu_contrib_max_error']=float(np.max(np.abs(cpu-gpu)))
        assert errors['gpu_cpu_contrib_max_error']<.003,errors
        del b
    predicted=model.route_predict(booster,linear,x,descriptor,threads=2)
    errors['additivity_max_error']=float(np.max(np.abs(values.sum(axis=1)+bias-predicted)))
    assert errors['additivity_max_error']<.005,errors
    return values,bias,predicted,errors


def explain_fold(data,x,setting,year,device='cuda:0'):
    key=model.config_key(setting);folder=model.OUT/'outer'/str(year)/key
    if not (folder/'complete.json').exists():return False
    meta=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    output=pd.read_parquet(folder/'OOF_predictions.parquet')
    assert not output.duplicated(KEYS).any()
    positions=output.source_row.to_numpy(dtype=int)
    pd.testing.assert_frame_equal(data.loc[positions,KEYS].reset_index(drop=True),output[KEYS],check_exact=True)
    labels=pd.read_parquet(CLUSTERS,columns=['Date','Site','Regime_code'])
    labels['Date']=pd.to_datetime(labels.Date).dt.as_unit('ns')
    records=output[['source_row','Date','Site','station_name','network_epoch','custom_year','get_season','CPM','CO3']].merge(
        labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert records.Regime_code.notna().all()
    for strategy in STRATEGIES[setting['spec']]:
        dest=OUT/'folds'/str(year)/key/strategy;dest.mkdir(parents=True,exist_ok=True)
        sealfile=dest/'complete.json'
        identity={'model_selection_sha256':model.sha(folder/'selection.json'),
                  'cluster_sha256':model.sha(CLUSTERS),'strategy':strategy,'device':device}
        if sealfile.exists():
            old=json.loads(sealfile.read_text(encoding='utf-8'))
            assert old['identity']==identity
            for name,digest in old['files'].items():assert model.sha(dest/name)==digest
            continue
        started=time.perf_counter()
        contributions=np.zeros((len(output),len(setting['features'])),dtype=np.float64)
        baselines=np.full(len(output),np.nan);predictions=np.full(len(output),np.nan)
        all_errors={};components=[]
        for modelkey in output['model_'+strategy].unique():
            rows=np.flatnonzero(output['model_'+strategy].eq(modelkey).to_numpy())
            descriptor,booster,linear=model.load_outer_model(folder,modelkey)
            sub=x.iloc[positions[rows]]
            with gpu_lock() if booster is not None and device.startswith('cuda') else nullcontext():
                v,b,p,errors=feature_contributions(booster,linear,sub,descriptor,setting['features'],device=device)
            contributions[rows]=v;baselines[rows]=b;predictions[rows]=p
            components.append({'model_key':modelkey,'family':descriptor['family'],'rows':len(rows),**errors})
            for k,v in errors.items():all_errors[k]=max(all_errors.get(k,0),v)
            del booster,linear,v,b,p
        errors=np.abs(predictions-output['pred_'+strategy].to_numpy())
        assert errors.max()<.003
        frame=records.copy();frame['prediction']=predictions;frame['baseline_prediction']=baselines
        frame['model_key']=output['model_'+strategy].to_numpy()
        for name,features in setting['groups'].items():
            frame[name]=contributions[:,pd.Index(setting['features']).get_indexer(features)].sum(axis=1)
        group_sum=frame[list(setting['groups'])].sum(axis=1).to_numpy()
        assert np.max(np.abs(group_sum+baselines-predictions))<.005
        frame.to_parquet(dest/'grouped_shap.parquet',index=False)
        files=['grouped_shap.parquet']
        if strategy==PRIMARY_SUMMARY:
            raw=pd.concat([records[KEYS],pd.DataFrame(contributions,
                columns=['SHAP__'+name for name in setting['features']],index=records.index)],axis=1)
            raw.to_parquet(dest/'feature_shap.parquet',index=False);files.append('feature_shap.parquet')
        seal={'identity':identity,'target':setting['target'],'spec':setting['spec'],'outer_year':year,
              'strategy':strategy,'n':len(frame),'components':components,'max_errors':all_errors,
              'saved_prediction_max_error':float(errors.max()),'seconds':time.perf_counter()-started,
              'files':{name:model.sha(dest/name) for name in files}}
        save(sealfile,seal)
        print('SHAP_DONE',year,key,strategy,len(frame),round(seal['seconds'],1),flush=True)
        del contributions,frame
        gc.collect()
    return True


def aggregate(settings,data,x):
    result=[];class_result=[];draw_rows=[];highlow=[]
    all_frames={}
    for setting in settings:
        key=model.config_key(setting);groups=setting['groups']
        for strategy in STRATEGIES[setting['spec']]:
            pieces=[]
            for year in model.YEARS:
                dest=OUT/'folds'/str(year)/key/strategy
                assert (dest/'complete.json').exists()
                pieces.append(pd.read_parquet(dest/'grouped_shap.parquet'))
            frame=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
            assert frame.source_row.is_unique
            all_frames[(key,strategy)]=frame
            frame.to_parquet(OUT/f'OOF_grouped_SHAP_{key}_{strategy}.parquet',index=False)
            for season,part in [('全部',frame),*list(frame.groupby('get_season',sort=False))]:
                values=part[list(groups)].to_numpy(dtype=float)
                absolute=np.abs(values).mean(axis=0);total=absolute.sum()
                for i,g in enumerate(groups):
                    result.append({'target':setting['target'],'spec':setting['spec'],'strategy':strategy,
                        'season':season,'feature_group':g,'mean_abs_SHAP':absolute[i],
                        'mean_signed_SHAP':values[:,i].mean(),'contribution_pct':100*absolute[i]/total,
                        'n':len(part),'n_dates':part.Date.nunique(),'is_weather':g not in CONTROLS|POLLUTANTS})
            if strategy==PRIMARY_CLASS and setting['spec']=='weather':
                cohorts=[('all_target_valid',frame),('paired_targets',frame.loc[frame.CPM.notna()&frame.CO3.notna()])]
                for cohort,cohort_frame in cohorts:
                    for regime,part in cohort_frame.groupby('Regime_code',sort=True):
                        a=np.abs(part[list(groups)].to_numpy(dtype=float)).mean(axis=0)
                        order=pd.Series(a,index=list(groups)).rank(method='min',ascending=False)
                        weather_order=pd.Series(a,index=list(groups)).drop(labels=list(CONTROLS)).rank(method='min',ascending=False)
                        for i,g in enumerate(groups):
                            class_result.append({'target':setting['target'],'strategy':strategy,'cohort':cohort,
                                'Regime_code':regime,'season':part.get_season.iloc[0],'feature_group':g,
                                'mean_abs_SHAP':a[i],'contribution_pct':100*a[i]/a.sum(),
                                'mean_signed_SHAP':part[g].mean(),'rank_all_groups':int(order[g]),
                                'weather_rank':int(weather_order[g]) if g in weather_order else None,
                                'n':len(part),'n_dates':part.Date.nunique(),'is_weather':g not in CONTROLS})
            if strategy==PRIMARY_SUMMARY:
                # Scatter is a deterministic display sample; every ranking uses all OOF rows.
                rng=np.random.default_rng(SEED)
                selected=[]
                for _,part in frame.groupby(['custom_year','get_season'],sort=True):
                    selected.extend(rng.choice(part.index.to_numpy(),size=min(180,len(part)),replace=False))
                display=frame.loc[np.sort(selected)]
                representatives={g:fs[-1] for g,fs in groups.items()}
                representatives.update({'近地面风向':None,'高空风向':None,'站点':None})
                means=np.abs(frame[list(groups)].to_numpy(dtype=float)).mean(axis=0)
                weather=[g for g in groups if g not in CONTROLS]
                ordering=sorted(weather,key=lambda g:-means[list(groups).index(g)])
                for rank,g in enumerate(ordering,1):
                    representative=representatives[g]
                    vals=(x.loc[frame.source_row,representative].to_numpy(dtype=float) if representative else None)
                    if vals is not None:
                        qlow,qhigh=np.quantile(vals,[.25,.75])
                        sign=frame[g].to_numpy(dtype=float)
                        highlow.append({'target':setting['target'],'spec':setting['spec'],'group':g,
                            'representative':representative,'low_cut':qlow,'high_cut':qhigh,
                            'low_mean_SHAP':sign[vals<=qlow].mean(),'high_mean_SHAP':sign[vals>=qhigh].mean(),
                            'n_low':int((vals<=qlow).sum()),'n_high':int((vals>=qhigh).sum())})
                    if rank>14:continue
                    display_shap=display[g].to_numpy(dtype=float)
                    display_ids=display.source_row.to_numpy(dtype=int)
                    color_values=x.loc[display_ids,representative].to_numpy(dtype=float) if representative else [None]*len(display_ids)
                    for idx,shap_value,color_value in zip(display_ids,display_shap,color_values):
                        draw_rows.append({'target':setting['target'],'spec':setting['spec'],'strategy':strategy,
                            'source_row':idx,'feature_group':g,'rank':rank,
                            'SHAP':float(shap_value),
                            'color_value':color_value,'color_representative':representative,
                            'mean_abs_all_OOF':float(means[list(groups).index(g)])})
    rankings=pd.DataFrame(result)
    rankings['rank_all']=rankings.groupby(['target','spec','strategy','season']).mean_abs_SHAP.rank(ascending=False,method='min')
    csv(rankings,OUT/'总体与分季SHAP排序.csv')
    csv(pd.DataFrame(class_result),OUT/'各气象类别内双目标贡献.csv')
    csv(pd.DataFrame(draw_rows),OUT/'SHAP摘要_散点绘图数据.csv')
    csv(pd.DataFrame(highlow),OUT/'变量高低组归因方向.csv')
    save(OUT/'explanations_complete.json',{'status':'complete','source_sha256':model.sha(model.SOURCE),
        'primary_summary':PRIMARY_SUMMARY,'primary_within_regime':PRIMARY_CLASS,
        'ranking_uses_all_oof':True,'scatter_display':'fixed-seed <=180 per researchyear-season, plotting only',
        'class_comparison_primary_cohort':'paired_targets','n_grouped_contexts':len(all_frames),
        'grouping':'sum signed feature SHAP within each predeclared group before taking mean absolute value',
        'mixed_routes':'season_gate is separately labelled exact tree plus additive linear contribution, not called a single pure XGBoost model'})


def run(device='cuda:0',watch=False):
    OUT.mkdir(parents=True,exist_ok=True)
    data,x,settings=model.prepare()
    save(OUT/'explanation_protocol.json',{'source_sha256':model.sha(model.SOURCE),
        'model_protocol_sha256':model.sha(model.OUT/'protocol.json'),'cluster_sha256':model.sha(CLUSTERS),
        'strategies':STRATEGIES,'primary_summary':PRIMARY_SUMMARY,'primary_within_regime':PRIMARY_CLASS,
        'device':device,'exact':True,'gpu_CPU_model_spotcheck':True,'batch':2048,
        'scatter_is_display_only':True,'season_own_models_are_not_pollution_clusters':True})
    while True:
        done=0
        for year in model.YEARS:
            for setting in settings:
                done+=int(explain_fold(data,x,setting,year,device))
        save(OUT/'progress.json',{'completed_outer_specs':done,'total':21,'updated_utc':pd.Timestamp.now(tz='UTC').isoformat()})
        if done==21:break
        if not watch:return
        time.sleep(20)
    aggregate(settings,data,x)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:0');parser.add_argument('--watch',action='store_true')
    args=parser.parse_args();run(args.device,args.watch)
