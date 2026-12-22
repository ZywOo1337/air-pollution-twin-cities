"""Exact all-OOF explanations for the frozen Beijing optimization models."""
from pathlib import Path
import sys,json,gc,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_training_v2 as train
import beijing_explanations as old_explain
from beijing_exact_pair_shap import exact_pair_shap,validate_device_against_cpu
import numpy as np
import pandas as pd
import xgboost as xgb

OUT=ROOT/'outputs/beijing_optimization_20261117/explanations'
LABELS=ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
CONTROLS={'站点','长期时间趋势','年内季节周期','春节相位','周内周期'}
CHEMICAL={'同日O₃','CO协变量','NO2协变量','SO2协变量'}

def feature_kind(g):return 'control' if g in CONTROLS else ('chemical' if g in CHEMICAL else 'weather')
def csv(frame,path):train.csv(frame,path)

def fold(data,x,s,year,labels):
    route,choice,folder=train.read_route(s,year)
    dest=OUT/'folds'/str(year)/s['context'];dest.mkdir(parents=True,exist_ok=True)
    identity={'source_sha256':train.base.sha(train.base.SOURCE),'selection_sha256':train.base.sha(folder.parent.parent/'selection.json'),
        'model_sha256':train.base.sha(folder/'model.ubj'),'cluster_labels_sha256':train.base.sha(LABELS)}
    seal=dest/'complete.json'
    if seal.exists():
        old=json.loads(seal.read_text(encoding='utf-8'));assert old['identity']==identity
        for name,digest in old['files'].items():assert train.base.sha(dest/name)==digest
        return pd.read_parquet(dest/'grouped_shap.parquet')
    ids=route.source_row.to_numpy(dtype=np.int64)
    pd.testing.assert_frame_equal(data.loc[ids,train.base.KEYS].reset_index(drop=True),route[train.base.KEYS],check_exact=True)
    b=xgb.Booster();b.load_model(folder/'model.ubj');b.set_param({'device':'cpu','nthread':2})
    descriptor={'tree_features':s['features']}
    with old_explain.gpu_lock():
        terms,bias,prediction,qa=old_explain.feature_contributions(b,None,x.iloc[ids],descriptor,s['features'],device='cuda:0')
    error=float(np.max(np.abs(prediction-route.prediction.to_numpy())))
    assert error<.005,error
    records=route[train.base.KEYS+['custom_year','get_season','CPM','CO3']].copy()
    records=records.merge(labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert records.Regime_code.notna().all()
    frame=records.copy();frame['prediction']=prediction;frame['baseline_prediction']=bias
    frame['model_key']=train.model_key(choice);frame['context']=s['context']
    idx=pd.Index(s['features'])
    for group,columns in s['groups'].items():frame[group]=terms[:,idx.get_indexer(columns)].sum(axis=1)
    assert np.max(np.abs(frame[list(s['groups'])].sum(axis=1)+bias-prediction))<.005
    frame.to_parquet(dest/'grouped_shap.parquet',index=False)
    raw=pd.concat([records,pd.DataFrame(terms,columns=['SHAP__'+c for c in s['features']])],axis=1)
    raw.to_parquet(dest/'feature_shap.parquet',index=False)
    train.save(seal,{'identity':identity,'context':s['context'],'year':year,'n':len(frame),'QA':qa,
        'saved_prediction_max_error':error,'kind_schema':{g:feature_kind(g) for g in s['groups']},
        'files':{name:train.base.sha(dest/name) for name in ['grouped_shap.parquet','feature_shap.parquet']}})
    print('SHAP_V2',year,s['context'],len(frame),flush=True)
    del b,terms,raw;gc.collect();return frame

def summaries(frame,s,x):
    groups=list(s['groups']);weather=[g for g in groups if feature_kind(g)=='weather']
    ranking=[];classes=[];draw=[];raw_ranking=[]
    for scope,label,part in [('all','全部',frame),*[('season',k,v) for k,v in frame.groupby('get_season')]]:
        values=part[groups].to_numpy(dtype=np.float64);a=np.abs(values).mean(axis=0)
        den=a.sum();weather_den=sum(a[groups.index(g)] for g in weather)
        for j,g in enumerate(groups):ranking.append({'context':s['context'],'target':s['target'],'spec':s['spec'],
            'information_set':s['information_set'],'scope':scope,'season':label,'feature_group':g,'kind':feature_kind(g),
            'mean_abs_SHAP':a[j],'mean_signed_SHAP':values[:,j].mean(),'contribution_pct_all':100*a[j]/den,
            'contribution_pct_weather':100*a[j]/weather_den if g in weather else None,'n':len(part),'n_dates':part.Date.nunique()})
    for cohort,whole in [('all_target_valid',frame),('paired_targets',frame.loc[frame.CPM.notna()&frame.CO3.notna()])]:
        for code,part in whole.groupby('Regime_code'):
            a=part[groups].abs().mean();wrank=a[weather].rank(method='min',ascending=False);den=a[weather].sum()
            for g in groups:classes.append({'context':s['context'],'target':s['target'],'spec':s['spec'],
                'information_set':s['information_set'],'cohort':cohort,'Regime_code':code,'feature_group':g,'kind':feature_kind(g),
                'mean_abs_SHAP':a[g],'mean_signed_SHAP':part[g].mean(),
                'contribution_pct_all':100*a[g]/a.sum(),'contribution_pct_weather':100*a[g]/den if g in weather else None,
                'weather_rank':wrank[g] if g in weather else None,'n':len(part),'n_dates':part.Date.nunique()})
    rng=np.random.default_rng(train.SEED);selected=[]
    for _,part in frame.groupby(['custom_year','get_season']):
        selected.extend(rng.choice(part.index.to_numpy(),min(50,len(part)),replace=False))
    selected=np.sort(selected);display=frame.loc[selected]
    mean=frame[groups].abs().mean();ordering=mean.drop(labels=list(CONTROLS)).sort_values(ascending=False).index
    for rank,g in enumerate(ordering[:14],1):
        representative=s['groups'][g][-1]
        if g in ['近地面风向','高空风向']:representative=None
        elif g=='边界层高度':representative='phys_blh_night_mean' if 'phys_blh_night_mean' in s['features'] else 'Day_BLH'
        elif g=='近地面风速':representative='phys_ws10_scalar_mean' if 'phys_ws10_scalar_mean' in s['features'] else 'ws10'
        elif g=='相对湿度':representative='Day_RH'
        elif g=='气温':representative='Day_T2m'
        if representative:
            values=x.loc[frame.source_row,representative].to_numpy(dtype=float)
            full_color=pd.Series(values,index=frame.index).rank(method='average',pct=True)
            color=full_color.loc[display.index].to_numpy()
            raw_values=x.loc[display.source_row,representative].to_numpy(dtype=float)
        else:color=np.full(len(display),np.nan);raw_values=color.copy()
        for source,phi,c,v in zip(display.source_row,display[g],color,raw_values):
            draw.append({'context':s['context'],'target':s['target'],'spec':s['spec'],'information_set':s['information_set'],
                'source_row':source,'feature_group':g,'kind':feature_kind(g),'rank':rank,'SHAP':phi,
                'color_value':v,'color_percentile_full_OOF':c,'representative':representative,'mean_abs_all_OOF':mean[g]})
    return ranking,classes,draw

def interactions(data,x,s):
    dest=OUT/'interactions';dest.mkdir(exist_ok=True);parts=[];checks=[]
    for year in train.YEARS:
        route,choice,folder=train.read_route(s,year);p=dest/str(year);p.mkdir(exist_ok=True)
        seal=p/'complete.json';identity={'model_sha256':train.base.sha(folder/'model.ubj'),
            'selection_sha256':train.base.sha(folder.parent.parent/'selection.json')}
        if seal.exists():
            old=json.loads(seal.read_text(encoding='utf-8'));assert old['identity']==identity
            assert train.base.sha(p/'exact_pair.parquet')==old['sha256']
            checks.append(old);parts.append(pd.read_parquet(p/'exact_pair.parquet'));continue
        b=xgb.Booster();b.load_model(folder/'model.ubj');b.set_param({'device':'cpu','nthread':2})
        values=x.loc[route.source_row,s['features']]
        with old_explain.gpu_lock():
            qa=validate_device_against_cpu(b,values.iloc[np.linspace(0,len(values)-1,48,dtype=int)],
                'Day_RH','CO3',device='cuda:0',tolerance=.0003,n_jobs=2)
            assert qa['passed'],qa
            result=exact_pair_shap(b,values,'Day_RH','CO3',backend='native',device='cuda:0',batch_rows=1024,n_jobs=2)
        assert result['metadata']['max_native_additivity_error']<.005
        f=route[train.base.KEYS+['custom_year','get_season','CPM','CO3','prediction']].copy()
        f['Day_RH']=values.Day_RH.to_numpy()
        for key in ['pair_2phi','main_i','main_j','ordinary_i','ordinary_j']:f[key]=result[key]
        raw=pd.read_parquet(OUT/'folds'/str(year)/s['context']/'feature_shap.parquet')
        err=float(np.max(np.abs(raw[['SHAP__Day_RH','SHAP__CO3']].to_numpy()-f[['ordinary_i','ordinary_j']].to_numpy())))
        assert err<.005,err
        f.to_parquet(p/'exact_pair.parquet',index=False)
        info={'identity':identity,'n':len(f),'sha256':train.base.sha(p/'exact_pair.parquet'),
            'CPU_GPU_validation':qa,'ordinary_match_max_error':err,'QA':result['metadata']}
        train.save(seal,info);checks.append(info);parts.append(f);print('PAIR_V2',year,len(f),flush=True)
    frame=pd.concat(parts,ignore_index=True).sort_values('source_row');assert len(frame)==82991
    frame.to_parquet(dest/'all_OOF_exact_pair.parquet',index=False)
    edges={key:np.unique(np.quantile(frame[key],np.linspace(0,1,11))) for key in ['Day_RH','CO3']}
    for key in edges:frame['bin_'+key]=pd.cut(frame[key],edges[key],include_lowest=True,labels=False)
    rows=[]
    for season,part in [('全部',frame),*list(frame.groupby('get_season'))]:
        for i in range(10):
            for j in range(10):
                f=part.loc[(part.bin_Day_RH==i)&(part.bin_CO3==j)]
                rows.append({'season':season,'rh_bin':i+1,'o3_bin':j+1,
                    'rh_low':edges['Day_RH'][i],'rh_high':edges['Day_RH'][i+1],
                    'o3_low':edges['CO3'][j],'o3_high':edges['CO3'][j+1],
                    'n':len(f),'n_dates':f.Date.nunique(),'supported':len(f)>=30 and f.Date.nunique()>=10,
                    'pair_2phi_mean':f.pair_2phi.mean(),'pair_2phi_median':f.pair_2phi.median()})
    csv(pd.DataFrame(rows),dest/'全OOF交互热力图_物理边界与支持.csv')
    train.save(dest/'complete.json',{'status':'complete','n_all_OOF':len(frame),'context':s['context'],
        'all_rows_explained':True,'folds':checks,'pair_convention':'Phi_ij+Phi_ji=2Phi_ij, raw concentration units'})

def run():
    assert (train.OUT/'complete.json').exists(),'Finish frozen modeling before explanations'
    OUT.mkdir(parents=True,exist_ok=True);data,x,contexts=train.prepare()
    labels=pd.read_parquet(LABELS,columns=['Date','Site','Regime_code']);labels['Date']=pd.to_datetime(labels.Date).dt.as_unit('ns')
    selected=[s for s in contexts if s['information_set']!='shared39_recent3_ablation']
    all_rank=[];all_class=[];all_draw=[];all_features=[];season_frames=[];season_setting=None
    for s in selected:
        frame=pd.concat([fold(data,x,s,year,labels) for year in train.YEARS],ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert frame.source_row.is_unique
        frame.to_parquet(OUT/('OOF_grouped_'+s['context']+'.parquet'),index=False)
        tables=summaries(frame,s,x)
        all_rank+=tables[0];all_class+=tables[1];all_draw+=tables[2]
        columns=['SHAP__'+f for f in s['features']]
        absolute=np.zeros(len(columns));signed=absolute.copy();count=0
        for year in train.YEARS:
            raw=pd.read_parquet(OUT/'folds'/str(year)/s['context']/'feature_shap.parquet',columns=columns).to_numpy(dtype=float)
            absolute+=np.abs(raw).sum(axis=0);signed+=raw.sum(axis=0);count+=len(raw)
        group_of={f:g for g,fs in s['groups'].items() for f in fs}
        for j,f in enumerate(s['features']):
            all_features.append({'context':s['context'],'target':s['target'],'feature':f,
                'group':group_of[f],'kind':feature_kind(group_of[f]),'n':count,
                'mean_abs_SHAP':absolute[j]/count,'mean_signed_SHAP':signed[j]/count})
        if s['scope']=='same_season':season_frames.append(frame);season_setting=s
    s=deepcopy(season_setting);s['context']='CPM__weather__four_season_models'
    frame=pd.concat(season_frames,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    assert len(frame)==84367 and frame.source_row.is_unique
    frame.to_parquet(OUT/('OOF_grouped_'+s['context']+'.parquet'),index=False)
    tables=summaries(frame,s,x);all_rank+=tables[0];all_class+=tables[1];all_draw+=tables[2]
    csv(pd.DataFrame(all_rank),OUT/'全OOF总体与分季贡献.csv')
    csv(pd.DataFrame(all_class),OUT/'各气象类别内贡献_完整与共同队列.csv')
    csv(pd.DataFrame(all_draw),OUT/'SHAP摘要绘图_完整OOF排名与颜色分位.csv')
    csv(pd.DataFrame(all_features),OUT/'逐特征原始SHAP贡献_完整OOF.csv')
    conditional=next(s for s in contexts if s['context']=='CPM__conditional_O3__shared39')
    interactions(data,x,conditional)
    train.save(OUT/'complete.json',{'status':'complete','model_protocol_sha256':train.base.sha(train.OUT/'protocol.json'),
        'clustering_labels_sha256':train.base.sha(LABELS),'n_contexts':len(selected)+1,
        'all_OOF_used_for_statistics':True,'max_display_per_research_year_season':50,
        'chemical_groups_explicit':sorted(CHEMICAL),'controls_explicit':sorted(CONTROLS),
        'color_percentiles':'midranks on complete corresponding OOF values; missing/circular directions grey',
        'grouping':'signed sums inside predefined group before mean abs; weather percent excludes controls and chemical groups'})

from copy import deepcopy
if __name__=='__main__':run()
