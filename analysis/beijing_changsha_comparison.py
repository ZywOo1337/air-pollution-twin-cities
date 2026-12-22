"""Recover verified Changsha pure-XGBoost OOF attribution for two-city comparison.

Primary strategy is xgb_expanding (pure tree, all preceding years), matching
Beijing xgb_global. Archived direct additionally selects a training-age policy
and remains a named sensitivity. This script trains no models.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import hashlib,json,sys,gc
ROOT=Path(__file__).resolve().parents[1]
for directory in ['analysis','.analysis_libs','.beijing_data_libs']:
    sys.path.insert(0,str(ROOT/directory))
import numpy as np
import pandas as pd
import xgboost as xgb
import train_changsha_weather_optimization_v3 as cs

OUT=ROOT/'outputs/beijing_analysis_20261116/comparison'
CONTROLS={'站点','长期时间趋势','年内季节周期','春节相位','周内周期'}
PRIMARY='xgb_expanding'
STRATEGIES=['xgb_expanding','direct']
KEYS=['source_excel_row','Site','Date']
SEED=20261117


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_csv(path):return pd.read_csv(path,parse_dates=['Date'],float_precision='round_trip',dtype={'Site':str})
def csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d')
def jsave(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def prepare_changsha():
    """Return original source rows, X49 and immutable per-target group mapping."""
    data,x,config,audit,reference=cs.prepare()
    protocol=json.loads((cs.OUT/'运行协议.json').read_text(encoding='utf-8'))
    assert sha(cs.SOURCE)==protocol['source_sha256']
    assert hashlib.sha256(pd.util.hash_pandas_object(x,index=True).to_numpy().tobytes()).hexdigest()==protocol['feature_matrix_sha256']
    fields=json.loads((ROOT/'analysis/beijing_preprocessing_protocol.json').read_text(encoding='utf-8'))['non_site_weather_predictors']
    assert sorted(c for c in x if not c.startswith('site_'))==sorted(fields)
    assert len(data)==35646 and x.shape==(35646,49)
    assert len({c for c in x if c.startswith('site_')})==10
    return data,x,config,protocol


def load_changsha_pure(year,target,strategy=PRIMARY):
    """Load archived CPU tree and descriptor; never load mixed global as pure.

    Returns (booster, descriptor, per-fold OOF, signed-group attribution).
    All four used artifacts are checked against the original completion seal.
    """
    assert strategy in STRATEGIES
    folder=cs.OUT/'逐外年'/str(year)/target
    meta=json.loads((folder/'模型与训练参数.json').read_text(encoding='utf-8'))
    seal=json.loads((folder/'完成校验.json').read_text(encoding='utf-8'))
    route=meta['routes'][strategy];desc=meta['pipelines'][route]
    assert desc['family']=='direct' and desc['ridge_model_path'] is None and desc['factor']==1
    if strategy==PRIMARY:assert desc['policy']=='expanding'
    modelpath=Path(desc['model_path'])
    for p in [folder/'模型与训练参数.json',folder/'OOF预测.csv',folder/f'OOF_可加解释_{strategy}.csv',modelpath]:
        assert sha(p)==seal['artifact_sha256'][str(p.relative_to(folder))],str(p)
    booster=xgb.Booster();booster.load_model(modelpath);booster.set_param({'device':'cpu','nthread':2})
    assert booster.feature_names==desc['features']==desc['tree_features']
    pred=read_csv(folder/'OOF预测.csv');attribution=read_csv(folder/f'OOF_可加解释_{strategy}.csv')
    pd.testing.assert_frame_equal(pred[KEYS],attribution[KEYS],check_exact=True)
    assert pred['route_'+strategy].eq(route).all() and attribution.pipeline_id.eq(route).all()
    return booster,desc,pred,attribution


def metrics(y,p):
    e=p-y
    return {'n':len(y),'RMSE':float(np.sqrt(np.mean(e**2))),'MAE':float(np.mean(np.abs(e))),
        'R2':float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),'bias':float(e.mean())}


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data,x,config,protocol=prepare_changsha()
    indexed=data.reset_index().set_index(KEYS)['index']
    parts=[];checks=[];route_records=[];score=[];ranking=[];scatter=[];directions=[]
    for target in ['CPM','CO3']:
        setting=config[target+'__'+cs.SPEC];groups=setting['groups']
        assert len(groups)==26 and len([g for g in groups if g not in CONTROLS])==21
        for strategy in STRATEGIES:
            pieces=[]
            for year in cs.YEARS:
                booster,desc,pred,a=load_changsha_pure(year,target,strategy)
                rows=indexed.reindex(pd.MultiIndex.from_frame(pred[KEYS])).to_numpy(dtype=int)
                design=x.iloc[rows]
                raw=booster.predict(xgb.DMatrix(design[desc['tree_features']],nthread=2)).astype(float)
                replay_error=float(np.max(np.abs(raw-pred['pred_'+strategy].to_numpy())))
                assert replay_error<.003
                assert (a[[f'linear::{g}' for g in groups]].to_numpy()==0).all()
                assert (a.linear_prediction.to_numpy()==0).all() and (a.linear_bias.to_numpy()==0).all()
                grouped=np.column_stack([a['group::'+g].to_numpy() for g in groups])
                add_error=float(np.max(np.abs(grouped.sum(axis=1)+a.tree_bias.to_numpy()-raw)))
                assert add_error<.005
                sample=[]
                for _,g in pred.groupby('get_season'):
                    sample.extend(g.index.to_numpy()[np.linspace(0,len(g)-1,min(12,len(g)),dtype=int)])
                sample=np.asarray(sample,dtype=int)
                native=booster.predict(xgb.DMatrix(design.iloc[sample][desc['tree_features']],nthread=2),pred_contribs=True,approx_contribs=False)
                native_group=np.column_stack([native[:,:-1][:,pd.Index(desc['tree_features']).get_indexer(members)].sum(axis=1,dtype=float) for members in groups.values()])
                exact_error=float(np.max(np.abs(native_group-grouped[sample])))
                assert exact_error<.003
                frame=pred[[*KEYS,'custom_year','get_season','Regime_code','outer_year','CPM','CO3']].copy()
                frame['target']=target;frame['strategy']=strategy;frame['prediction']=raw
                frame['baseline_prediction']=a.tree_bias.to_numpy();frame['source_row']=rows
                for i,g in enumerate(groups):frame[g]=grouped[:,i]
                pieces.append(frame)
                checks.append({'target':target,'strategy':strategy,'outer_year':year,'n':len(frame),
                    'cpu_replayed_n':len(frame),'native_SHAP_checked_n':len(sample),'max_prediction_error':replay_error,
                    'max_grouped_additivity_error':add_error,'max_native_group_SHAP_error':exact_error})
                route_records.append({'target':target,'strategy':strategy,'outer_year':year,'policy':desc['policy'],
                    'rounds':desc['rounds'],'family':desc['family'],'model_path':desc['model_path'],
                    'route':desc['pipeline_id'],'features':len(desc['features'])})
                print('CS_PURE_VERIFIED',target,strategy,year,len(frame),flush=True)
                del booster,native;gc.collect()
            frame=pd.concat(pieces,ignore_index=True)
            assert len(frame)==24974 and not frame.duplicated(KEYS).any()
            frame.to_parquet(OUT/f'长沙_OOF纯XGB分组SHAP_{target}_{strategy}.parquet',index=False)
            parts.append(frame)
            score.append({'city':'长沙','target':target,'strategy':strategy,**metrics(frame[target].to_numpy(),frame.prediction.to_numpy())})
            for season,part in [('全部',frame),*list(frame.groupby('get_season',sort=False))]:
                mean=np.abs(part[list(groups)].to_numpy()).mean(axis=0)
                weather_total=sum(mean[i] for i,g in enumerate(groups) if g not in CONTROLS)
                all_order=pd.Series(mean,index=list(groups)).rank(ascending=False,method='min')
                wx_order=pd.Series(mean,index=list(groups)).drop(labels=list(CONTROLS)).rank(ascending=False,method='min')
                for i,g in enumerate(groups):
                    ranking.append({'city':'长沙','target':target,'strategy':strategy,'season':season,
                        'feature_group':g,'mean_abs_SHAP':mean[i],'mean_signed_SHAP':part[g].mean(),
                        'contribution_pct_all':100*mean[i]/mean.sum(),
                        'contribution_pct_weather':100*mean[i]/weather_total if g not in CONTROLS else None,
                        'rank_all':int(all_order[g]),'rank_weather':int(wx_order[g]) if g in wx_order else None,
                        'is_weather':g not in CONTROLS,'n':len(part),'n_dates':part.Date.nunique()})
            if strategy!=PRIMARY:continue
            rng=np.random.default_rng(SEED);chosen=[]
            for _,part in frame.groupby(['custom_year','get_season'],sort=True):
                chosen.extend(rng.choice(part.index.to_numpy(),min(180,len(part)),replace=False))
            display=frame.iloc[np.sort(chosen)]
            representatives={g:fs[-1] for g,fs in groups.items()}
            representatives.update({'近地面风向':None,'高空风向':None,'站点':None})
            mean=np.abs(frame[list(groups)].to_numpy()).mean(axis=0)
            ordering=sorted([g for g in groups if g not in CONTROLS],key=lambda g:-mean[list(groups).index(g)])
            for rank,g in enumerate(ordering,1):
                representative=representatives[g]
                if representative:
                    vals=x.iloc[frame.source_row.to_numpy()][representative].to_numpy(dtype=float)
                    lo,hi=np.nanquantile(vals,[.25,.75]);ss=frame[g].to_numpy()
                    directions.append({'city':'长沙','target':target,'strategy':strategy,'feature_group':g,'representative':representative,
                        'low_cut':lo,'high_cut':hi,'low_mean_SHAP':np.mean(ss[vals<=lo]),'high_mean_SHAP':np.mean(ss[vals>=hi])})
                if rank>14:continue
                color=x.iloc[display.source_row.to_numpy()][representative].to_numpy() if representative else np.full(len(display),np.nan)
                for row,val,c in zip(display.source_row,display[g],color):
                    scatter.append({'city':'长沙','target':target,'spec':'weather','strategy':'xgb_global',
                        'original_strategy':strategy,'source_row':int(row),'feature_group':g,'rank':rank,'SHAP':val,
                        'color_value':c,'color_representative':representative,'mean_abs_all_OOF':mean[list(groups).index(g)]})
    csv(pd.DataFrame(checks),OUT/'长沙纯XGB重放与归因核查.csv')
    csv(pd.DataFrame(route_records),OUT/'长沙纯XGB逐年模型索引.csv')
    csv(pd.DataFrame(score),OUT/'长沙纯XGB整体OOF性能.csv')
    csv(pd.DataFrame(ranking),OUT/'长沙总体与分季_纯XGB全量贡献排序.csv')
    csv(pd.DataFrame(scatter),OUT/'长沙SHAP摘要_固定展示抽样.csv')
    csv(pd.DataFrame(directions),OUT/'长沙变量高低组归因方向.csv')
    jsave(OUT/'双城同信息集对照协议与核查.json',{'status':'passed','primary_changsha':PRIMARY,
        'primary_beijing':'xgb_global','secondary_changsha':'direct','model_type':'pure tree only; no ridge terms',
        'same_non_site_predictors':39,'changsha_site_indicators':10,'beijing_site_name_version_indicators':70,
        'groups':26,'weather_groups':21,'control_groups':sorted(CONTROLS),'OOF_per_target':24974,
        'changsha_source_sha256':protocol['source_sha256'],'changsha_feature_matrix_sha256':protocol['feature_matrix_sha256'],
        'group_attribution_source':'archived exact native TreeSHAP; all grouped values recovered; native CPU spotcheck and full-row prediction replay',
        'grouping':'signed sum within predeclared group before absolute value and averaging',
        'ranking_uses_all_OOF':True,'scatter_only_display':'fixedseed <=180 per outer researchyear-season',
        'no_retraining':True,'crosscity_scope':'contribution structure and ordering; no assumed harmonization of unknown original Changsha SSR or clock convention',
        'checks':checks})
    print('CHANGSHA_PURE_COMPARISON_READY',flush=True)


if __name__=='__main__':run()
