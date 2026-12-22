"""Independent verification and block-paired evaluation of frozen Beijing models."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'1')
from pathlib import Path
import hashlib
import json
import sys
import gc
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_libs'))
sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
import numpy as np
import pandas as pd
import xgboost as xgb

MODELS=ROOT/'outputs/beijing_analysis_20261116/modeling'
OUT=ROOT/'outputs/beijing_analysis_20261116/evaluation'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
SEASONS=['春季','夏季','秋季','冬季']
SEED=20261117
REPEATS=2000


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')


def csv(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.12g')


def metrics(y,p):
    y,p=np.asarray(y,dtype=float),np.asarray(p,dtype=float)
    good=np.isfinite(y)&np.isfinite(p);y,p=y[good],p[good]
    assert len(y)>0
    sq=np.sum((p-y)**2);var=np.sum((y-y.mean())**2)
    return {'n':len(y),'RMSE':float(np.sqrt(sq/len(y))),'MAE':float(np.mean(np.abs(p-y))),
        'R2':float(1-sq/var) if var>0 else np.nan,'bias':float(np.mean(p-y)),
        'nonpositive_predictions':int((p<=0).sum())}


def setting_key(setting):return setting['target']+'__'+setting['spec']


def initial_data(protocol):
    fields=json.loads((ROOT/'analysis/beijing_preprocessing_protocol.json').read_text(encoding='utf-8'))['non_site_weather_predictors']
    source=pd.read_parquet(SOURCE,columns=list(dict.fromkeys(['Date','Site','station_name','network_epoch',
        'custom_year','get_season','CPM','CO3','source_ozone_extreme_review',*fields])))
    source=source.sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    source['Date']=pd.to_datetime(source.Date).dt.as_unit('ns')
    source.insert(0,'source_row',np.arange(len(source),dtype=np.int64))
    x=pd.concat([source[fields].astype(np.float32),pd.get_dummies(source.Site,prefix='site',dtype=np.float32)],axis=1)
    x['CO3']=source.CO3.astype(np.float32)
    assert len(source)==127225 and len(fields)==39 and not source.duplicated(['Date','Site']).any()
    assert len(x.columns)==110
    assert hashlib.sha256(x.to_numpy(dtype=np.float32).tobytes(order='C')).hexdigest()==protocol['feature_matrix_sha256']
    return source,x


def valid(data,setting):
    out=data[setting['target']].notna()
    if setting['spec']=='conditional_O3':out &= data.CO3.notna()
    return out


def replay_route(folder,descriptor,x):
    prediction=np.zeros(len(x),dtype=float)
    if descriptor['linear_raw_path']:
        raw=json.loads((folder/descriptor['linear_raw_path']).read_text(encoding='utf-8'))
        prediction+=x[raw['features']].to_numpy(dtype=float)@np.asarray(raw['coef'],dtype=float)+float(raw['intercept'])
    if descriptor['tree_path']:
        booster=xgb.Booster();booster.load_model(folder/descriptor['tree_path'])
        booster.set_param({'device':'cpu','nthread':2})
        names=descriptor['tree_features']
        assert booster.feature_names==names
        prediction+=booster.predict(xgb.DMatrix(x[names],nthread=2)).astype(float)
        del booster
    return prediction


def training_thresholds(source,setting,year):
    cut=pd.Timestamp(year,3,1);past=source.loc[valid(source,setting)&source.Date.lt(cut)]
    name=setting['target']
    by_site=past.groupby(['Site','get_season'])[name].quantile(.75)
    by_season=past.groupby('get_season')[name].quantile(.75)
    return by_site,by_season


def block_ids(frame):
    dates=pd.to_datetime(frame.Date)
    month=dates.dt.month.to_numpy();season=((month-3)%12)//3
    year=dates.dt.year.to_numpy()-(month<=2).astype(int)
    start_year=year+(season==3).astype(int)
    # winter starts in December of the research year, not January of the next year.
    start_year=year
    start_month=np.asarray([3,6,9,12])[season]
    starts=pd.to_datetime({'year':start_year,'month':start_month,'day':1})
    block=(dates.dt.normalize().reset_index(drop=True)-starts).dt.days.to_numpy()//14
    assert (block>=0).all()
    keys=pd.DataFrame({'research_year':year,'season':season,'block':block})
    idx=keys.groupby(['research_year','season','block'],sort=True).ngroup().to_numpy()
    catalog=keys.groupby(['research_year','season','block'],sort=True).size().reset_index(name='n')
    assert idx.max()+1==len(catalog)
    return idx,catalog


def paired_ci(frame,ycol,refcol,newcol,label,cohort):
    sub=frame.dropna(subset=[ycol,refcol,newcol]).reset_index(drop=True)
    indices,catalog=block_ids(sub)
    nblock=len(catalog)
    counts=np.bincount(indices,minlength=nblock).astype(float)
    y=sub[ycol].to_numpy(dtype=float);a=sub[refcol].to_numpy(dtype=float);b=sub[newcol].to_numpy(dtype=float)
    quantities=np.c_[np.ones(len(sub)),(a-y)**2,(b-y)**2,np.abs(a-y),np.abs(b-y)]
    sums=np.zeros((nblock,quantities.shape[1]),dtype=float);np.add.at(sums,indices,quantities)
    rng=np.random.default_rng(SEED)
    weights=np.zeros((REPEATS,nblock),dtype=np.int32)
    for _,group in catalog.groupby(['research_year','season'],sort=True):
        cols=group.index.to_numpy()
        weights[:,cols]=rng.multinomial(len(cols),np.full(len(cols),1/len(cols)),size=REPEATS)
    drawn=weights@sums
    rmse_gain=np.sqrt(drawn[:,1]/drawn[:,0])-np.sqrt(drawn[:,2]/drawn[:,0])
    mae_gain=(drawn[:,3]-drawn[:,4])/drawn[:,0]
    low,high=np.quantile(rmse_gain,[.025,.975])
    ml,mh=np.quantile(mae_gain,[.025,.975])
    return {'contrast':label,'cohort':cohort,'n':len(sub),'n_dates':sub.Date.nunique(),
        'n_calendar_blocks':nblock,'block_days':14,'resampling_repeats':REPEATS,
        'RMSE_reference':metrics(y,a)['RMSE'],'RMSE_new':metrics(y,b)['RMSE'],
        'RMSE_gain_reference_minus_new':metrics(y,a)['RMSE']-metrics(y,b)['RMSE'],
        'RMSE_gain_lo95':float(low),'RMSE_gain_hi95':float(high),
        'MAE_gain_reference_minus_new':float(np.mean(np.abs(a-y))-np.mean(np.abs(b-y))),
        'MAE_gain_lo95':float(ml),'MAE_gain_hi95':float(mh),
        'definition':'paired fixed-prediction uncertainty; whole14dayblocks sampled within researchyear/season; no model refits'}


def main():
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((MODELS/'protocol.json').read_text(encoding='utf-8'))
    body={k:v for k,v in protocol.items() if k!='signature'}
    signature=hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    assert signature==protocol['signature']
    source_sha=sha(SOURCE);assert source_sha==protocol['source_sha256']
    script_sha=sha(ROOT/'analysis/beijing_model_training.py')
    script_matches=script_sha==protocol.get('producer_script_sha256')
    source,x=initial_data(protocol)
    folds=[];replay=[];inner_check=[];all_predictions=[];high_rows=[];epoch_rows=[];extreme_rows=[];hashes=0
    for setting in protocol['settings']:
        target,spec=setting['target'],setting['spec'];key=setting_key(setting)
        assert target not in setting['features']
        assert not {'Regime_code','Kmeans_cluster','source_ozone_extreme_review'}.intersection(setting['features'])
        for year in protocol['outer_research_years']:
            folder=MODELS/'outer'/str(year)/key
            meta=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
            seal=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
            assert seal['signature']==meta['signature']==signature
            for name,digest in seal['artifact_sha256'].items():
                assert sha(folder/name)==digest,(year,key,name);hashes+=1
            pred=pd.read_parquet(folder/'OOF_predictions.parquet')
            pred['Date']=pd.to_datetime(pred.Date).dt.as_unit('ns')
            assert pred.source_row.is_unique and not pred.duplicated(['Date','Site']).any()
            start=pd.Timestamp(year,3,1);stop=pd.Timestamp(year+1,3,1)
            train_mask=valid(source,setting)&source.Date.lt(start)
            test_mask=valid(source,setting)&source.Date.ge(start)&source.Date.lt(stop)
            expected=source.loc[test_mask,['source_row','Date','Site']].reset_index(drop=True)
            pd.testing.assert_frame_equal(pred[['source_row','Date','Site']],expected,check_exact=True)
            assert len(pred)==meta['n_test']==seal['n_test']==int(test_mask.sum())
            assert meta['n_train']==seal['n_train']==int(train_mask.sum())
            assert source.loc[train_mask,'Date'].max()<pred.Date.min()
            splits=pd.read_parquet(folder/'split_rows.parquet')
            assert not splits.duplicated(['source_row','Date','Site']).any()
            assert set(splits.loc[splits.role.eq('train'),'source_row'])==set(source.loc[train_mask,'source_row'])
            assert set(splits.loc[splits.role.eq('outer_test'),'source_row'])==set(source.loc[test_mask,'source_row'])
            assert splits.groupby('Date').role.nunique().le(1).all()
            for t in ['CPM','CO3']:
                assert np.allclose(pred[t],source.loc[pred.source_row,t],equal_nan=True)
            # Recompute two-inner-year parameter selection from stored curve files.
            table=pd.read_csv(folder/'inner_candidate_summary.csv')
            for row in table.itertuples(index=False):
                vals=[]
                for inner_year in [year-2,year-1]:
                    budget=1000 if row.family=='ridge' else meta['final_budget']
                    cache=MODELS/'inner_cache'/key/str(inner_year)/(row.candidate_id+f'_b{budget}')
                    record=json.loads((cache/'complete.json').read_text(encoding='utf-8'))
                    curvesfile=cache/'curves.npz'
                    assert record['signature']==signature and sha(curvesfile)==record['curves_sha256']
                    assert pd.Timestamp(record['train_max'])<pd.Timestamp(record['validation_min'])
                    curves=np.load(curvesfile)['curves']
                    index=['pooled',*SEASONS].index(row.selector)
                    vals.append(curves[index])
                mean=(vals[0]+vals[1])/2;best=int(np.argmin(mean))
                assert int(row.rounds)==(0 if row.family=='ridge' else best+1)
                assert abs(float(row.mean_inner_RMSE)-mean[best])<1e-8
            for strategy,choice in meta['choices'].items():
                selections={'pooled':choice} if 'family' in choice else choice
                family=('direct' if strategy.startswith('xgb_') else 'hybrid' if strategy.startswith('hybrid_') else 'ridge' if strategy=='ridge' else None)
                for selector,item in selections.items():
                    eligible=table.loc[table.selector.eq(selector)]
                    if family:eligible=eligible.loc[eligible.family.eq(family)]
                    winner=eligible.sort_values(['mean_inner_RMSE','order','rounds'],kind='stable').iloc[0]
                    assert item['candidate_id']==winner.candidate_id and item['rounds']==winner.rounds
            inner_check.append({'target':target,'spec':spec,'outer_year':year,'candidate_selector_rows_verified':len(table),
                'budget':meta['final_budget'],'extended':meta['extended'],'at_budget_edge':len(meta['round_budget_edge_choices'])})
            sample=np.concatenate([np.linspace(0,len(g)-1,min(12,len(g)),dtype=int)+0 for _,g in []]) if False else []
            for _,g in pred.groupby('get_season',sort=True):
                sample.extend(g.index.to_numpy()[np.linspace(0,len(g)-1,min(12,len(g)),dtype=int)])
            sample=np.asarray(sample,dtype=int)
            chosen=pred.iloc[sample]
            for strategy in meta['choices']:
                recovered=np.full(len(chosen),np.nan)
                for modelkey in chosen['model_'+strategy].unique():
                    mask=chosen['model_'+strategy].eq(modelkey).to_numpy()
                    rows=chosen.loc[mask,'source_row'].to_numpy(dtype=int)
                    desc=meta['models'][modelkey]
                    recovered[mask]=replay_route(folder,desc,x.iloc[rows])
                error=float(np.max(np.abs(recovered-chosen['pred_'+strategy].to_numpy(dtype=float))))
                assert error<1e-4,(key,year,strategy,error)
                replay.append({'target':target,'spec':spec,'outer_year':year,'strategy':strategy,'sample_n':len(chosen),'max_absolute_replay_error':error})
            # Every source row remains in the OOF status catalogue, even invalid responses.
            folds.append({'target':target,'spec':spec,'outer_year':year,'n_train':int(train_mask.sum()),'n_test':len(pred),
                'train_date_max':source.loc[train_mask,'Date'].max(),'test_date_min':pred.Date.min(),'test_date_max':pred.Date.max(),
                'n_test_dates':pred.Date.nunique(),'n_test_site_versions':pred.Site.nunique()})
            siteq,seasonq=training_thresholds(source,setting,year)
            highcuts=[];seen=[];seen_sites=set(source.loc[train_mask,'Site'])
            for r in pred.itertuples(index=False):
                highcuts.append(siteq.get((r.Site,r.get_season),seasonq[r.get_season]))
                seen.append(r.Site in seen_sites)
            pred['train_site_season_P75']=np.asarray(highcuts,dtype=float)
            pred['high_training_P75']=pred[target].to_numpy()>pred.train_site_season_P75.to_numpy()
            pred['station_seen_in_training']=seen
            for strategy in ['xgb_global','xgb_season_gate','global','season_gate','ridge']:
                for label,part in pred.groupby('high_training_P75'):
                    high_rows.append({'target':target,'spec':spec,'outer_year':year,'strategy':strategy,
                        'state':'above_training_site_season_P75' if label else 'at_or_below_training_P75',
                        **metrics(part[target],part['pred_'+strategy])})
                for (epoch,seen_before),part in pred.groupby(['network_epoch','station_seen_in_training']):
                    epoch_rows.append({'target':target,'spec':spec,'outer_year':year,'strategy':strategy,'network_epoch':epoch,
                        'station_seen_in_training':bool(seen_before),**metrics(part[target],part['pred_'+strategy])})
                for name,part in [('all_source_values',pred),('source_ozone_flag_excluded_for_evaluation_only',pred.loc[~pred.source_ozone_extreme_review])]:
                    extreme_rows.append({'target':target,'spec':spec,'outer_year':year,'strategy':strategy,'evaluation_cohort':name,
                        'n_flagged_original':int(pred.source_ozone_extreme_review.sum()),**metrics(part[target],part['pred_'+strategy])})
            all_predictions.append(pred)
            print('AUDITED',year,key,len(pred),'replay routes',len(meta['choices']),flush=True)
            gc.collect()
    oof=pd.concat(all_predictions,ignore_index=True)
    expected_counts={('CPM','weather'):84367,('CO3','weather'):83893,('CPM','conditional_O3'):82991}
    actual=oof.groupby(['target','spec']).size().to_dict();assert actual==expected_counts
    totals=[]
    for (target,spec),frame in oof.groupby(['target','spec'],sort=False):
        for strategy in [c[5:] for c in frame if c.startswith('pred_') and frame[c].notna().all()]:
            for scope,group,part in [('all','all',frame),*[( 'season',s,g) for s,g in frame.groupby('get_season',sort=True)],
                                     *[('outer_year',int(y),g) for y,g in frame.groupby('outer_year',sort=True)]]:
                totals.append({'target':target,'spec':spec,'scope':scope,'group':group,'strategy':strategy,**metrics(part[target],part['pred_'+strategy])})
    metrics_table=pd.DataFrame(totals)
    original=pd.read_csv(MODELS/'metrics_pooled_and_season.csv')
    checked=metrics_table.loc[metrics_table.scope.ne('outer_year')].merge(original,on=['target','spec','scope','group','strategy'],validate='one_to_one',suffixes=('_new','_stored'))
    assert len(checked)==len(original)==125
    for col in ['RMSE','MAE','R2','bias']:
        assert np.allclose(checked[col+'_new'],checked[col+'_stored'],rtol=1e-12,atol=1e-10)
    contrasts=[]
    for target in ['CPM','CO3']:
        f=oof.loc[oof.target.eq(target)&oof.spec.eq('weather')].reset_index(drop=True)
        for label,ref,new in [('pure_XGB_global_vs_Ridge','pred_ridge','pred_xgb_global'),
            ('pure_XGB_season_gate_vs_Ridge','pred_ridge','pred_xgb_season_gate'),
            ('mixed_season_gate_vs_Ridge','pred_ridge','pred_season_gate'),
            ('pure_XGB_season_gate_vs_pure_global','pred_xgb_global','pred_xgb_season_gate')]:
            result=paired_ci(f,target,ref,new,label,'all_target_valid_OOF');result.update(target=target,spec='weather');contrasts.append(result)
    weather=oof.loc[oof.target.eq('CPM')&oof.spec.eq('weather')]
    cond=oof.loc[oof.spec.eq('conditional_O3')]
    paired=cond[['source_row','Date','Site','custom_year','get_season','CPM','pred_xgb_global','pred_xgb_season_gate']].merge(
        weather[['source_row','Date','Site','pred_xgb_global','pred_xgb_season_gate']],on=['source_row','Date','Site'],validate='one_to_one',suffixes=('_conditional','_weather'))
    assert len(paired)==82991
    for strategy in ['xgb_global','xgb_season_gate']:
        result=paired_ci(paired,'CPM','pred_'+strategy+'_weather','pred_'+strategy+'_conditional','same_day_O3_conditional_increment_'+strategy,'exactly_paired_valid_targets_OOF')
        result.update(target='CPM',spec='conditional_O3_vs_weather');contrasts.append(result)
    csv(metrics_table,OUT/'模型整体分季逐年独立复算指标.csv')
    csv(pd.DataFrame(folds),OUT/'逐外年训练测试时序核查.csv')
    csv(pd.DataFrame(replay),OUT/'原模型逐路线CPU重放核查.csv')
    csv(pd.DataFrame(inner_check),OUT/'内层选择独立复算.csv')
    csv(pd.DataFrame(high_rows),OUT/'训练期阈值定义的高值预测误差.csv')
    csv(pd.DataFrame(epoch_rows),OUT/'站网版本与新站迁移预测误差.csv')
    csv(pd.DataFrame(extreme_rows),OUT/'源臭氧高值标记的评估敏感性.csv')
    csv(pd.DataFrame(contrasts),OUT/'日期块配对模型增益95区间.csv')
    plot=oof[['source_row','Date','Site','get_season','custom_year','outer_year','target','spec','CPM','CO3',
        'pred_xgb_global','pred_xgb_season_gate','pred_global','pred_season_gate','pred_ridge',
        'train_site_season_P75','high_training_P75','network_epoch','station_seen_in_training']]
    plot.to_parquet(OUT/'OOF观测预测及高值标签_完整作图数据.parquet',index=False)
    csv(plot,OUT/'OOF观测预测及高值标签_完整作图数据.csv.gz')
    # Finite density-grid counts preserve every record while avoiding overdrawn scatter.
    density=[]
    for target in ['CPM','CO3']:
        part=oof.loc[oof.target.eq(target)&oof.spec.eq('weather')]
        for strategy in ['xgb_global','xgb_season_gate']:
            yy=part[target].to_numpy(dtype=float);pp=part['pred_'+strategy].to_numpy(dtype=float)
            lo=float(np.floor(min(0,pp.min(),yy.min())/10)*10);hi=float(np.ceil(max(pp.max(),yy.max())/10)*10)
            edges=np.linspace(lo,hi,101)
            hist,xe,ye=np.histogram2d(yy,pp,bins=[edges,edges]);assert int(hist.sum())==len(part)
            for i,j in zip(*np.where(hist>0)):
                density.append({'target':target,'strategy':strategy,'observed_left':xe[i],'observed_right':xe[i+1],
                    'predicted_left':ye[j],'predicted_right':ye[j+1],'n':int(hist[i,j]),'axis_min':lo,'axis_max':hi})
    csv(pd.DataFrame(density),OUT/'观测预测密度图_全量分箱计数.csv')
    source_status=pd.read_parquet(MODELS/'all_original_rows_OOF_status.parquet')
    assert len(source_status)==len(source)*3
    status_counts=source_status.groupby(['target','spec','status']).size().reset_index(name='n')
    csv(status_counts,OUT/'全部原始行用途与有效性.csv')
    record={'status':'passed','source_sha256':source_sha,'frozen_protocol_signature':signature,
        'producer_script_matches_frozen_hash':script_matches,'producer_script_current_sha256':script_sha,
        'producer_script_frozen_sha256':protocol.get('producer_script_sha256'),
        'outer_fold_count':len(folds),'verified_artifact_files':hashes,'source_rows':len(source),
        'OOF_counts':{str(k):v for k,v in actual.items()},'replayed_route_count':len(replay),
        'replayed_predictions':int(sum(r['sample_n'] for r in replay)),
        'max_replay_error':max(r['max_absolute_replay_error'] for r in replay),
        'all_target_aliases_unchanged':True,'all_test_keys_unique':True,'all_dates_temporally_separated':True,
        'stored_pooled_season_metric_rows_reproduced':125,'paired_gain_bootstrap_repeats':REPEATS,
        'paired_gain_resampling':'14daycalendarblocks,researchyear-seasonstratified;allstationrowsperdatekepttogether',
        'evaluation_not_model_selection':True,'all_original_rows_status_saved':True,
        'seconds':time.perf_counter()-started,'contrasts':contrasts}
    write_json(OUT/'独立模型与评估核验.json',record)
    print(json.dumps(record,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
