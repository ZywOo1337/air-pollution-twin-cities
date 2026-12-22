"""Read-only diagnosis of frozen Beijing models; no new model fitting."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'analysis'),str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import numpy as np
import pandas as pd
import xgboost as xgb
import beijing_model_training as model
OUT=ROOT/'outputs/beijing_optimization_20261117/diagnostics'
OUT.mkdir(parents=True,exist_ok=True)
def csv(frame,name):frame.to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.12g')
def j(path):return json.loads(path.read_text(encoding='utf-8'))

data,x,settings=model.prepare();setting=settings[0]
valid=data.CPM.notna()
annual=[]
for (year,season),z in data[valid].groupby(['custom_year','get_season']):
    y=z.CPM
    annual.append({'research_year':year,'season':season,'n':len(z),'dates':z.Date.nunique(),'site_versions':z.Site.nunique(),
        'mean_PM':y.mean(),'median_PM':y.median(),'q25_PM':y.quantile(.25),'q75_PM':y.quantile(.75),'sd_PM':y.std(ddof=0),
        'mean_T':z.Day_T2m.mean(),'mean_RH':z.Day_RH.mean(),'mean_BLH':z.Day_BLH.mean(),'mean_ws':z.Wind_speed.mean()})
csv(pd.DataFrame(annual),'分研究年季节_PM观测与气象分布.csv')
annual=pd.DataFrame([{'research_year':int(yr),'n':len(z),'mean_PM':z.CPM.mean(),'median_PM':z.CPM.median(),
    'sd_PM':z.CPM.std(ddof=0),'q75_PM':z.CPM.quantile(.75),'site_versions':z.Site.nunique()}
    for yr,z in data[valid].groupby('custom_year')])
csv(annual,'分研究年_PM观测分布.csv')

all_metrics=[];drift=[];choice_rows=[];cache_checks=[];clamp=[];slope=[]
oof=[]
for year in model.YEARS:
    folder=model.OUT/'outer'/str(year)/'CPM__weather';meta=j(folder/'selection.json')
    f=pd.read_parquet(folder/'OOF_predictions.parquet');oof.append(f)
    train,test=model.split_masks(data,setting,year)
    for season,sub in [('全部',f),*list(f.groupby('get_season'))]:
        mask=train if season=='全部' else train & data.get_season.eq(season)
        recent1=mask & data.custom_year.eq(year-1)
        recent3=mask & data.custom_year.ge(year-3)
        drift.append({'research_year':year,'season':season,'n_test':len(sub),
            'train_all_mean':data.loc[mask,'CPM'].mean(),'train_recent1_mean':data.loc[recent1,'CPM'].mean(),
            'train_recent3_mean':data.loc[recent3,'CPM'].mean(),'test_mean':sub.CPM.mean(),'test_sd':sub.CPM.std(ddof=0),
            'xgb_pred_mean':sub.pred_xgb_global.mean(),'xgb_bias':(sub.pred_xgb_global-sub.CPM).mean(),
            'full_history_minus_test':data.loc[mask,'CPM'].mean()-sub.CPM.mean(),
            'recent1_minus_test':data.loc[recent1,'CPM'].mean()-sub.CPM.mean()})
        for col in [c for c in f if c.startswith('pred_')]:
            all_metrics.append({'year':year,'season':season,'strategy':col[5:],**model.metrics(sub.CPM,sub[col])})
    for strategy,season,c in model.flatten_choices(meta['choices']):
        choice_rows.append({'year':year,'strategy':strategy,'selector':season,**c,
            'final_budget':meta['final_budget'],'final_budget_near_edge':c['family']!='ridge' and c['rounds']>=meta['final_budget']-50})
    # Independently re-select the primary pure tree solely from frozen curves.
    records=[]
    for candidate in model.catalog(setting):
        if candidate['family']!='direct':continue
        curves=[]
        for inner in [year-2,year-1]:
            p=model.inner_path(setting,inner,candidate,meta['final_budget'])
            seal=j(p/'complete.json');assert model.sha(p/'curves.npz')==seal['curves_sha256']
            arr=np.load(p/'curves.npz')['curves'];assert arr.shape==(5,meta['final_budget'])
            curves.append(arr)
        mean=(curves[0]+curves[1])/2;it=int(np.argmin(mean[0]))
        records.append({'candidate_id':candidate['candidate_id'],'order':candidate['order'],
            'rounds':it+1,'mean_inner_RMSE':mean[0,it]})
    chosen=min(records,key=lambda r:(r['mean_inner_RMSE'],r['order'],r['rounds']))
    old=meta['choices']['xgb_global']
    assert chosen['candidate_id']==old['candidate_id'] and chosen['rounds']==old['rounds']
    assert abs(chosen['mean_inner_RMSE']-old['mean_inner_RMSE'])<1e-10
    cache_checks.append({'year':year,'budget':meta['final_budget'],'reselected':chosen,'status':'passed'})
    # An identity check: raw tree time extrapolation saturates above train max.
    key=model.model_key(old);descriptor,b,linear=model.load_outer_model(folder,key);assert linear is None
    rows=f.source_row.to_numpy();sub=x.iloc[rows].copy()
    maximum=float(x.loc[train,'elapsed_years'].max());minimum=float(sub.elapsed_years.min())
    assert minimum>maximum
    sub['elapsed_years']=np.float32(maximum)
    counter=b.predict(xgb.DMatrix(sub[descriptor['tree_features']],nthread=2)).astype(float)
    error=float(np.max(np.abs(counter-f.pred_xgb_global)))
    assert error<.0001
    clamp.append({'year':year,'n':len(f),'training_elapsed_max':maximum,'test_elapsed_min':minimum,
        'all_test_above_time_training_support':True,'max_prediction_change_when_time_clipped_to_train_max':error})
    # Read original hybrid linear slopes; no new regressions are fitted.
    for key,desc in meta['models'].items():
        if desc['family']!='hybrid':continue
        raw=j(folder/desc['linear_raw_path']);index=raw['features'].index('elapsed_years')
        slope.append({'year':year,'model_key':key,'linear_annual_PM_slope':raw['coef'][index],
            'family':'hybrid','alpha':raw['alpha']})
csv(pd.DataFrame(drift),'训练与外层测试分布漂移_完整分季.csv')
csv(pd.DataFrame(all_metrics),'全部原策略_逐年季节误差.csv')
csv(pd.DataFrame(choice_rows),'原内层选择与预算上界.csv')
csv(pd.DataFrame(clamp),'纯树时间外推上界路径_无重训练核查.csv')
csv(pd.DataFrame(slope),'原混合模型长期线性斜率.csv')

f=pd.concat(oof,ignore_index=True)
rows=[]
for scope,col in [('season','get_season'),('year','custom_year'),('network','network_epoch')]:
    for value,z in f.groupby(col):
        for c in [c for c in f if c.startswith('pred_')]:rows.append({'scope':scope,'group':value,'strategy':c[5:],**model.metrics(z.CPM,z[c])})
for c in [c for c in f if c.startswith('pred_')]:rows.append({'scope':'all','group':'all','strategy':c[5:],**model.metrics(f.CPM,f[c])})
csv(pd.DataFrame(rows),'全部原策略_总体与分组误差.csv')
# Decompose SSE into mean bias and centered error on fixed genuine OOF.
rows=[]
for season,z in [('全部',f),*list(f.groupby('get_season'))]:
    err=z.pred_xgb_global-z.CPM;variance=np.var(z.CPM)
    rows.append({'season':season,'n':len(z),'MSE':np.mean(err**2),'bias':err.mean(),
        'bias_squared':err.mean()**2,'bias_SSE_share':err.mean()**2/np.mean(err**2),
        'centered_error_MSE':np.mean((err-err.mean())**2),'target_variance':variance,
        'R2':1-np.mean(err**2)/variance,
        'diagnostic_R2_if_test_bias_removed_NOT_A_VALID_MODEL':1-np.mean((err-err.mean())**2)/variance})
csv(pd.DataFrame(rows),'纯树误差分解_偏差仅作诊断非校正结果.csv')
labels=pd.read_parquet(ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet',
    columns=['Date','Site','Regime_code'])
labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
joined=f.merge(labels,on=['Date','Site'],how='left',validate='one_to_one');assert joined.Regime_code.notna().all()
regimes=[]
for code,z in joined.groupby('Regime_code'):
    regimes.append({'regime':code,'n_dates':z.Date.nunique(),'observed_mean':z.CPM.mean(),
        'predicted_mean':z.pred_xgb_global.mean(),'observed_sd':z.CPM.std(ddof=0),
        **model.metrics(z.CPM,z.pred_xgb_global)})
csv(pd.DataFrame(regimes),'气象类别内_PM误差与偏差.csv')
stations=[]
for (site,epoch),z in joined.groupby(['Site','network_epoch']):
    stations.append({'Site':site,'network_epoch':epoch,'observed_mean':z.CPM.mean(),
        'observed_sd':z.CPM.std(ddof=0),**model.metrics(z.CPM,z.pred_xgb_global)})
csv(pd.DataFrame(stations),'各站点版本_PM误差与偏差.csv')
result={'status':'complete','source_sha256':model.sha(model.SOURCE),'fitting_performed':False,
    'outer_cache_selections_reproduced':cache_checks,'time_saturation_check':clamp,
    'diagnostic_outputs_only':True,'no_outcome_test_correction_used':True}
model.save_json(OUT/'只读诊断核验.json',result)
print(annual.to_string(index=False))
print(pd.DataFrame(drift).query("season=='全部'").to_string(index=False))
print(pd.DataFrame(rows).to_string(index=False))
print(pd.DataFrame(slope).groupby('year').linear_annual_PM_slope.agg(['min','max']).to_string())
print(pd.DataFrame(all_metrics).query("season=='全部'").pivot(index='year',columns='strategy',values='RMSE').to_string())
print(pd.DataFrame(regimes).to_string(index=False))
