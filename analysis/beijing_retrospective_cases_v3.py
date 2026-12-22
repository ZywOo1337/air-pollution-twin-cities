"""Attach historical held-month predictions/explanations to observation-locked cases."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_training_v2 as model
import pandas as pd
import numpy as np

PARENT=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation'
SHAP=ROOT/'outputs/beijing_optimization_20261117/retrospective_explanations'
OUT=ROOT/'outputs/beijing_optimization_20261117/cases'
OLD=ROOT/'outputs/beijing_analysis_20261116/cases'
DATES=pd.to_datetime(['2015-07-12','2018-07-31','2023-06-15','2023-09-04'])
KINDS={'2015-07-12':'固定浓度联合高值WRF-Chem单日候选',
       '2018-07-31':'固定阈值部分站点联合高值的相对双高备选',
       '2023-06-15':'强臭氧背景的同站同季P75相对双高参照',
       '2023-09-04':'强臭氧背景的同站同季P75相对双高参照'}

def run():
    assert (PARENT/'complete.json').exists() and (SHAP/'complete.json').exists()
    OUT.mkdir(parents=True,exist_ok=True);data,x,contexts=model.prepare()
    settings={s['context']:s for s in contexts}
    labels=pd.read_parquet(ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet',
        columns=['Date','Site','Regime_code'])
    labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    # All original paired station-days, never a city-mean input or good-fit subset.
    selected=data.loc[data.Date.isin(DATES)&data.CPM.notna()&data.CO3.notna()].copy()
    selected=selected.merge(labels,on=['Date','Site'],how='left',validate='one_to_one')
    n_by_day=selected.groupby('Date').size().to_dict()
    assert [n_by_day[d] for d in DATES]==[32,32,34,31]
    selected['case_role']=selected.Date.dt.strftime('%Y-%m-%d').map(KINDS)
    selected['PM_gt75']=selected.CPM.gt(75);selected['O3_gt160']=selected.CO3.gt(160)
    selected['fixed_joint_high']=selected.PM_gt75&selected.O3_gt160
    assert [selected.loc[selected.Date.eq(d),'fixed_joint_high'].sum() for d in DATES]==[31,5,0,0]
    index=json.loads((PARENT/'model_index.json').read_text(encoding='utf-8'))
    pred=[];scores=[];effects=[]
    for context in sorted({e['context'] for e in index}):
        entries=[e for e in index if e['context']==context]
        pieces=[pd.read_parquet(e['prediction_path']) for e in entries]
        full=pd.concat(pieces,ignore_index=True);assert full.source_row.is_unique
        one=full.loc[full.source_row.isin(selected.source_row)].copy()
        assert len(one)==len(selected),context
        target=entries[0]['target']
        one=one.merge(selected[['source_row','Regime_code','case_role','fixed_joint_high']],on='source_row',validate='one_to_one')
        one['target']=target;one['context']=context
        one['validation_task']='historical buffered held-calendar-month reconstruction'
        pred.append(one)
        for day,part in one.groupby('Date'):
            y=part[target].to_numpy();p=part.prediction.to_numpy()
            scores.append({'Date':day,'context':context,'target':target,'n_paired_sites':len(part),
                'observed_median':float(np.median(y)),'predicted_median':float(np.median(p)),
                'RMSE':float(np.sqrt(np.mean((p-y)**2))),'MAE':float(np.mean(np.abs(p-y))),
                'bias':float(np.mean(p-y)),'fixed_joint_high_sites':int(part.fixed_joint_high.sum()),
                'case_role':KINDS[day.strftime('%Y-%m-%d')],
                'fold_id':int(part.fold_id.iloc[0])})
        shap_file=SHAP/f'OOF_grouped_{context}.parquet'
        if not shap_file.exists():continue # Time/site-only models are performance controls.
        s=settings.get(context)
        # Physics44 is the original physics47 schema with only the selected5 fields.
        groups=entries[0]['groups']
        full=pd.read_parquet(shap_file)
        one=full.loc[full.source_row.isin(selected.source_row)].copy()
        assert len(one)==len(selected)
        for day,part in one.groupby('Date'):
            assert np.max(np.abs(part[list(groups)].sum(axis=1)+part.baseline_prediction-part.prediction))<.005
            for g in groups:
                value=part[g].to_numpy()
                effects.append({'Date':day,'context':context,'target':target,'feature_group':g,
                    'n_paired_sites':len(part),'mean_signed_SHAP':value.mean(),'median_signed_SHAP':np.median(value),
                    'q25_signed_SHAP':np.quantile(value,.25),'q75_signed_SHAP':np.quantile(value,.75),
                    'mean_abs_SHAP':np.abs(value).mean(),'kind':'chemical' if g in ['同日O₃','CO协变量','NO2协变量','SO2协变量']
                    else ('control' if g in ['站点','长期时间趋势','年内季节周期','春节相位','周内周期'] else 'weather')})
    model.csv(pd.concat(pred,ignore_index=True),OUT/'观测锁定个例_全站真实留月块预测.csv')
    model.csv(pd.DataFrame(scores),OUT/'个例历史预测误差_共同有效站.csv')
    model.csv(pd.DataFrame(effects),OUT/'个例分组模型贡献_共同有效站.csv')
    model.csv(selected,OUT/'个例原始共同有效站与固定阈值旗标.csv')
    pair_source=SHAP/'interactions/all_OOF_exact_pair.parquet'
    pair=pd.read_parquet(pair_source)
    case_pair=selected[model.base.KEYS+['Regime_code','case_role','fixed_joint_high']].merge(
        pair[model.base.KEYS+['fold_id','Day_RH','main_i','main_j','pair_2phi']],
        on=model.base.KEYS,how='left',validate='one_to_one')
    assert len(case_pair)==129 and case_pair[['main_i','main_j','pair_2phi']].notna().all().all()
    model.csv(case_pair,OUT/'个例湿度臭氧精确主效应与交互_逐站.csv')
    pair_rows=[]
    for day,part in case_pair.groupby('Date'):
        for name,label in [('main_i','RH对角主效应'),('main_j','O3对角主效应'),('pair_2phi','RH与O3对称交互2Phi')]:
            value=part[name]
            pair_rows.append({'Date':day,'case_role':KINDS[day.strftime('%Y-%m-%d')],
                'component':label,'n_paired_sites':len(part),'mean_contribution':value.mean(),
                'median_contribution':value.median(),'q25_contribution':value.quantile(.25),
                'q75_contribution':value.quantile(.75),'positive_sites':int(value.gt(0).sum()),
                'positive_fraction':value.gt(0).mean(),'fixed_joint_high_sites':int(part.fixed_joint_high.sum()),
                'task':'historical buffered held-month OOF','unit':'ug/m3'})
    model.csv(pd.DataFrame(pair_rows),OUT/'个例湿度臭氧精确贡献_站点分布.csv')
    # Keep the original observation-defined simulation window and recommendation.
    fixed=OLD/'fixed_threshold_supplement/固定阈值WRF-Chem候选模拟清单_BJT与UTC.csv'
    windows=pd.read_csv(fixed)
    windows['validation_added']='historical purged held-month predictions; original forward OOF for2015 remains absent'
    model.csv(windows,OUT/'WRF-Chem固定候选日期清单_补充历史验证标识.csv')
    model.save(OUT/'complete.json',{'status':'complete','observation_locked_dates':[d.strftime('%Y-%m-%d') for d in DATES],
        'no_outcome_fit_based_date_reselection':True,'paired_site_counts':[32,32,34,31],
        'fixed_joint_high_counts':[31,5,0,0],
        'historical_OOF_source_sha256':model.base.sha(PARENT/'model_index.json'),
        'source_observation_selection_sha256':model.base.sha(fixed),
        'exact_OOF_pair_source_sha256':model.base.sha(pair_source),
        'original_forward2015_OOF':False,'new_historical_held_month2015_OOF':True,
        'station_summaries':'median and IQR for display only; every station retained in modelling',
        'WRF_Chem_simulations_performed':False})

if __name__=='__main__':run()
