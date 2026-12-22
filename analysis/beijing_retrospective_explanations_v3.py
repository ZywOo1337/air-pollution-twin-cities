"""Exact held-month-block SHAP for historical reconstruction, with date support."""
from pathlib import Path
import sys,json,hashlib,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_training_v2 as source
import beijing_explanations as core
from beijing_optimization_explanations_v2 import summaries,feature_kind,CONTROLS,CHEMICAL
from beijing_exact_pair_shap import exact_pair_shap,validate_device_against_cpu
import numpy as np
import pandas as pd
import xgboost as xgb

PARENT=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation'
OUT=ROOT/'outputs/beijing_optimization_20261117/retrospective_explanations'
LABELS=ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'

def canonical_index(value):
    if isinstance(value,list):return value
    for key in ['models','entries','model_index']:
        if key in value:return value[key]
    raise ValueError('Expected a model-index list or a models/entries wrapper')

def one(entry,data,x,labels):
    s={key:entry[key] for key in ['context','target','spec','information_set','features','groups']}
    fold=int(entry['fold_id']);folder=OUT/'folds'/str(fold)/s['context'];folder.mkdir(parents=True,exist_ok=True)
    identity={'model_sha256':source.base.sha(entry['model_path']),
        'selection_sha256':source.base.sha(entry['selection_path']),
        'prediction_sha256':source.base.sha(entry['prediction_path']),
        'parent_protocol_sha256':source.base.sha(PARENT/'protocol.json'),
        'clustering_sha256':source.base.sha(LABELS)}
    seal=folder/'complete.json'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'));assert old['identity']==identity
        for name,digest in old['files'].items():assert source.base.sha(folder/name)==digest
        return pd.read_parquet(folder/'grouped_shap.parquet')
    oof=pd.read_parquet(entry['prediction_path'])
    ids=oof.source_row.to_numpy(dtype=np.int64)
    pd.testing.assert_frame_equal(data.loc[ids,source.base.KEYS].reset_index(drop=True),oof[source.base.KEYS],check_exact=True)
    b=xgb.Booster();b.load_model(entry['model_path']);b.set_param({'device':'cpu','nthread':2})
    with core.gpu_lock():
        terms,bias,pred,qa=core.feature_contributions(b,None,x.iloc[ids],{'tree_features':s['features']},s['features'],device='cuda:0')
    pred_error=float(np.max(np.abs(pred-oof.prediction.to_numpy())))
    assert pred_error<.005,pred_error
    records=data.loc[ids,source.base.KEYS+['custom_year','get_season','CPM','CO3']].reset_index(drop=True).merge(
        labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert records.Regime_code.notna().all()
    frame=records.copy();frame['fold_id']=fold;frame['prediction']=pred;frame['baseline_prediction']=bias
    frame['context']=s['context'];where=pd.Index(s['features'])
    for group,cols in s['groups'].items():frame[group]=terms[:,where.get_indexer(cols)].sum(axis=1)
    err=float(np.max(np.abs(frame[list(s['groups'])].sum(axis=1).to_numpy()+bias-pred)))
    assert err<.005
    frame.to_parquet(folder/'grouped_shap.parquet',index=False)
    raw=pd.concat([records,pd.DataFrame(terms,columns=['SHAP__'+c for c in s['features']])],axis=1)
    raw.to_parquet(folder/'feature_shap.parquet',index=False)
    source.save(seal,{'identity':identity,'n':len(frame),'context':s['context'],'fold_id':fold,
        'QA':qa,'saved_prediction_max_error':pred_error,'group_additivity_max_error':err,
        'files':{name:source.base.sha(folder/name) for name in ['grouped_shap.parquet','feature_shap.parquet']}})
    print('BLOCK_SHAP',fold,s['context'],len(frame),flush=True)
    del terms,raw,b;gc.collect();return frame

def exact_interactions(entries,x):
    folder=OUT/'interactions';folder.mkdir(exist_ok=True);all_frames=[];checks=[]
    for e in entries:
        fold=int(e['fold_id']);dest=folder/str(fold);dest.mkdir(exist_ok=True);seal=dest/'complete.json'
        identity={'model_sha256':source.base.sha(e['model_path']),
            'prediction_sha256':source.base.sha(e['prediction_path'])}
        if seal.exists():
            old=json.loads(seal.read_text(encoding='utf-8'));assert old['identity']==identity
            assert source.base.sha(dest/'pair.parquet')==old['sha256']
            all_frames.append(pd.read_parquet(dest/'pair.parquet'));checks.append(old);continue
        oof=pd.read_parquet(e['prediction_path']);xx=x.loc[oof.source_row,e['features']]
        b=xgb.Booster();b.load_model(e['model_path']);b.set_param({'device':'cpu','nthread':2})
        with core.gpu_lock():
            qa=validate_device_against_cpu(b,xx.iloc[np.linspace(0,len(xx)-1,48,dtype=int)],
                'Day_RH','CO3',device='cuda:0',n_jobs=2,tolerance=.0003)
            assert qa['passed'],qa
            result=exact_pair_shap(b,xx,'Day_RH','CO3',backend='native',device='cuda:0',batch_rows=1024,n_jobs=2)
        assert result['metadata']['max_native_additivity_error']<.005
        raw=pd.read_parquet(OUT/'folds'/str(fold)/e['context']/'feature_shap.parquet',
            columns=['SHAP__Day_RH','SHAP__CO3'])
        err=float(np.max(np.abs(raw.to_numpy()-np.column_stack([result['ordinary_i'],result['ordinary_j']]))))
        assert err<.005
        frame=oof[source.base.KEYS+['custom_year','get_season','CPM','CO3','prediction']].copy()
        frame['fold_id']=fold;frame['Day_RH']=xx.Day_RH.to_numpy()
        for key in ['main_i','main_j','ordinary_i','ordinary_j','pair_2phi']:frame[key]=result[key]
        frame.to_parquet(dest/'pair.parquet',index=False)
        info={'identity':identity,'n':len(frame),'sha256':source.base.sha(dest/'pair.parquet'),
            'native_QA':result['metadata'],'real_model_CPU_GPU_QA':qa,'ordinary_error':err}
        source.save(seal,info);checks.append(info);all_frames.append(frame)
        print('BLOCK_PAIR',fold,len(frame),flush=True)
    f=pd.concat(all_frames,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    assert len(f)==115891 and f.source_row.is_unique
    f.to_parquet(folder/'all_OOF_exact_pair.parquet',index=False)
    fixed_bin_summary(f,folder)
    source.save(folder/'complete.json',{'status':'complete','context':entries[0]['context'],
        'n_all_OOF':len(f),'all_rows_explained':True,'folds':checks,'pair_convention':'2Phi symmetric sum, concentration ug/m3',
        'validation_task':'historical held-calendar-month reconstruction with14-day buffers, not forward-year forecasting'})

def fixed_bin_summary(f,folder):
    # pd.cut uses right-closed bins: the last category keeps EVERY value >300.
    # The display width25 is
    # explicitly categorical overflow, not extrapolated physical width.
    rh_edges=np.arange(0,101,10,dtype=float);o3_edges=np.r_[np.arange(0,301,25,dtype=float),np.inf]
    f=f.copy();f['rh_bin']=pd.cut(f.Day_RH,rh_edges,include_lowest=True,labels=False)
    f['o3_bin']=pd.cut(f.CO3,o3_edges,include_lowest=True,labels=False)
    assert f[['rh_bin','o3_bin']].notna().all().all()
    f['cell']=f.rh_bin.astype(int)*13+f.o3_bin.astype(int)
    months=f.get_season.map(dict(zip(source.SEASONS,[3,6,9,12])))
    starts=pd.to_datetime({'year':f.custom_year,'month':months,'day':1})
    f['block_number']=((f.Date-starts).dt.days//14).astype(int)
    keys=pd.MultiIndex.from_frame(f[['custom_year','get_season','block_number']])
    block_id,uniques=pd.factorize(keys,sort=True);nblock=len(uniques)
    rng=np.random.default_rng(20261119);multiplicity=np.zeros((2000,nblock),dtype=float)
    catalog=pd.DataFrame(list(uniques),columns=['year','season','block'])
    for _,part in catalog.groupby(['year','season']):
        ids=part.index.to_numpy();multiplicity[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=2000)
    labels=pd.read_parquet(LABELS,columns=['Date','Site','Regime_code'])
    labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    keyed=f[source.base.KEYS].merge(labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert keyed.Regime_code.notna().all() and np.array_equal(keyed.source_row,f.source_row)
    f['Regime_code']=keyed.Regime_code.to_numpy()
    regimes=[]
    for code,part in f.groupby('Regime_code'):
        ids=block_id[part.index.to_numpy()]
        count=np.bincount(ids,minlength=nblock);total=np.bincount(ids,weights=part.pair_2phi,minlength=nblock)
        absolute=np.bincount(ids,weights=np.abs(part.pair_2phi),minlength=nblock)
        denominator=multiplicity@count
        averages=(multiplicity@total)/denominator;abs_averages=(multiplicity@absolute)/denominator
        regimes.append({'Regime_code':code,'n':len(part),'n_dates':part.Date.nunique(),
            'n_date_blocks':int((count>0).sum()),'mean_pair_2phi':part.pair_2phi.mean(),
            'mean_abs_pair_2phi':part.pair_2phi.abs().mean(),'positive_fraction':part.pair_2phi.gt(0).mean(),
            'mean_pair_lo95':np.quantile(averages,.025),'mean_pair_hi95':np.quantile(averages,.975),
            'mean_abs_pair_lo95':np.quantile(abs_averages,.025),'mean_abs_pair_hi95':np.quantile(abs_averages,.975),
            'mean_abs_RH_main':part.main_i.abs().mean(),'mean_abs_O3_main':part.main_j.abs().mean(),
            'fixed_joint_high_PM75_O3160_fraction':((part.CPM>75)&(part.CO3>160)).mean()})
    source.csv(pd.DataFrame(regimes),folder/'各气象类别交互与主效应_完整共同队列.csv')
    rows=[]
    for season,part in [('全部',f),*list(f.groupby('get_season'))]:
        pos=part.index.to_numpy();flat=block_id[pos]*130+part.cell.to_numpy(dtype=int)
        n=np.bincount(flat,minlength=nblock*130).reshape(nblock,130)
        totals=np.bincount(flat,weights=part.pair_2phi,minlength=nblock*130).reshape(nblock,130)
        draw_n=multiplicity@n;draw_s=multiplicity@totals
        draw_mean=np.divide(draw_s,draw_n,out=np.full(draw_s.shape,np.nan),where=draw_n>0)
        for i in range(10):
            for j in range(13):
                cell=i*13+j;p=part.loc[part.cell==cell];good=np.isfinite(draw_mean[:,cell])
                nc=int((n[:,cell]>0).sum());supported=len(p)>=30 and p.Date.nunique()>=10
                ci_ok=supported and nc>=5 and good.sum()>=1900
                lo,hi=np.quantile(draw_mean[good,cell],[.025,.975]) if ci_ok else [np.nan,np.nan]
                rows.append({'season':season,'rh_bin':i+1,'o3_bin':j+1,'rh_low':rh_edges[i],'rh_high':rh_edges[i+1],
                    'o3_low':o3_edges[j],'o3_high':o3_edges[j+1],
                    'display_o3_low':o3_edges[j],'display_o3_high':o3_edges[j+1] if j<12 else 325.,
                    'ozone_overflow':j==12,'n':len(p),'n_dates':p.Date.nunique(),'n_date_blocks':nc,
                    'supported':supported,'pair_2phi_mean':p.pair_2phi.mean(),'pair_2phi_median':p.pair_2phi.median(),
                    'fixed_OOF_mean_lo95':lo,'fixed_OOF_mean_hi95':hi,'CI_supported':ci_ok,
                    'resamples_with_data':int(good.sum()),'CI_does_not_cross_zero':ci_ok and (lo>0 or hi<0)})
    table=pd.DataFrame(rows);source.csv(table,folder/'物理分箱交互与样本支持.csv')
    assert table.loc[table.season=='全部','n'].sum()==115891
    source.save(folder/'binning_and_uncertainty.json',{'rh_edges':rh_edges.tolist(),'ozone_edges':[*o3_edges[:-1].tolist(),'>300 overflow (right-closed finite bins)'],
        'display_overflow_width_only':25,'color_support':{'minimum_rows':30,'minimum_dates':10},
        'fixed_prediction_mean_uncertainty':{'repeats':2000,'block_days':14,'stratified':'researchyear-season',
            'all_same_date_stations_together':True,'no_model_refits':True,'minimum_distinct_blocks':5,'minimum_nonempty_repeats':1900},
        'distinct_from_threshold_bootstrap':'100 genuinely retrained models quantify full-fit main-effect zero-crossing variability, a different experiment'})

def run():
    assert (PARENT/'complete.json').exists(),'Finish historical blocked validation first'
    OUT.mkdir(parents=True,exist_ok=True);data,x,_=source.prepare()
    entries=canonical_index(json.loads((PARENT/'model_index.json').read_text(encoding='utf-8')))
    selected=[e for e in entries if any(feature_kind(g)=='weather' for g in e['groups'])]
    labels=pd.read_parquet(LABELS,columns=['Date','Site','Regime_code']);labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    contexts={};frames={}
    for e in selected:
        contexts[e['context']]={k:e[k] for k in ['context','target','spec','information_set','features','groups']}
        frames.setdefault(e['context'],[]).append(one(e,data,x,labels))
    ranks=[];classes=[];draw=[];feature_rows=[]
    for context,pieces in frames.items():
        s=contexts[context];f=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert f.source_row.is_unique
        f.to_parquet(OUT/('OOF_grouped_'+context+'.parquet'),index=False)
        tables=summaries(f,s,x);ranks+=tables[0];classes+=tables[1];draw+=tables[2]
        columns=['SHAP__'+v for v in s['features']];a=np.zeros(len(columns));sign=a.copy();n=0
        for e in [v for v in selected if v['context']==context]:
            raw=pd.read_parquet(OUT/'folds'/str(int(e['fold_id']))/context/'feature_shap.parquet',columns=columns).to_numpy(dtype=float)
            a+=np.abs(raw).sum(axis=0);sign+=raw.sum(axis=0);n+=len(raw)
        group_of={v:g for g,values in s['groups'].items() for v in values}
        for j,v in enumerate(s['features']):feature_rows.append({'context':context,'target':s['target'],'feature':v,
            'group':group_of[v],'kind':feature_kind(group_of[v]),'n':n,'mean_abs_SHAP':a[j]/n,'mean_signed_SHAP':sign[j]/n})
    source.csv(pd.DataFrame(ranks),OUT/'全OOF总体与分季贡献.csv')
    source.csv(pd.DataFrame(classes),OUT/'各气象类别内贡献_完整与共同队列.csv')
    source.csv(pd.DataFrame(draw),OUT/'SHAP摘要绘图_完整OOF排名与颜色分位.csv')
    source.csv(pd.DataFrame(feature_rows),OUT/'逐特征原始SHAP贡献_完整OOF.csv')
    conditional=[e for e in selected if e['spec']=='conditional_O3' and e['information_set']=='shared39']
    assert len(conditional)==5,{(e['context'],e['spec'],e['information_set']) for e in selected}
    exact_interactions(conditional,x)
    source.save(OUT/'complete.json',{'status':'complete','producer_sha256':source.base.sha(__file__),
        'parent_protocol_sha256':source.base.sha(PARENT/'protocol.json'),'model_index_sha256':source.base.sha(PARENT/'model_index.json'),
        'n_contexts':len(contexts),'full_OOF_statistics':True,'scatter_only_subsampled':True,
        'validation_task':'historical reconstruction, purged held-month blocks',
        'weather_denominator':'predefined meteorological groups only, chemical and control groups explicitly separate'})

if __name__=='__main__':run()
