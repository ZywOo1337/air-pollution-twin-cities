"""Reproduce the Changsha holdout design for Beijing; retain comparable conditional explanations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from model_changsha_pm25_ozone import design_matrix, tune_and_fit, grouped_shap, error_metrics, TEST_START, SOURCE

root=Path(__file__).resolve().parents[1]
out=root/'outputs/汇报材料_20261119/同方案对照'
out.mkdir(parents=True,exist_ok=True)
old=root/'outputs/changsha_pm25_ozone_model_20261106'
groups_show=['近地面风速','近地面风向','高空风速','高空风向','气温','边界层高度','相对湿度','海平面气压','太阳辐射','总云量','降水','年内季节周期','长期时间趋势','站点','O₃']
key=['Date','Site']
scores={}
for city in ['长沙','北京']:
    if city=='长沙':
        data=pd.read_csv(SOURCE)
    else:
        data=pd.read_parquet(next((root/'outputs/beijing_preprocessing_20261116').glob('*全量.parquet')))
        labs=pd.read_parquet(next((root/'outputs/beijing_analysis_20261116/clustering').glob('*Kmeans*.parquet')))
        assert not labs.duplicated(key).any()
        for obj in [data,labs]:obj['Date']=pd.to_datetime(obj.Date)
        data=data.merge(labs[key+['Regime_code']],on=key,validate='1:1')
        data=data[data.CPM.notna() & data.CO3.notna()].copy()
    data.Date=pd.to_datetime(data.Date)
    data=data.sort_values(key).reset_index(drop=True)
    assert not data.duplicated(key).any() and data.Date.max()==pd.Timestamp('2025-02-28')
    feat,specs,groups=design_matrix(data)
    hold=data.Date>=TEST_START
    test=data.loc[hold,key+['CPM','CO3','Day_RH','Regime_code','custom_year','get_season']].reset_index(drop=True)
    for label,cols in groups.items():
        if len(cols)==1 and label in groups_show:
            test['value_'+label]=feat.loc[hold,cols[0]].values
    scores[city]={'n':len(test),'ntrain':int((~hold).sum()),'days':test.Date.nunique()}
    if city=='长沙':
        shp=pd.read_csv(old/'测试集_SHAP_weather_o3.csv',parse_dates=['Date'])
        pair=pd.read_csv(root/'outputs/changsha_shap_summary_interactions_20261106/测试集_湿度臭氧SHAP交互.csv',parse_dates=['Date'])
        pred=pd.read_csv(old/'测试集逐站逐日预测.csv',parse_dates=['Date'])
        for tab in [shp,pair,pred]:
            pd.testing.assert_frame_equal(test[key],tab[key],check_dtype=False,check_index_type=False)
        for route in ['weather','weather_o3']:
            test['pred_'+route]=pred['pred_'+route].values
        np.testing.assert_allclose(shp[groups_show].sum(axis=1)+shp['基准预测'],test.pred_weather_o3,atol=.005)
        test['pair']=pair.weather_o3_2Phi_RH_O3
        np.testing.assert_allclose(shp['O₃'],pair.weather_o3_SHAP_O3,atol=.004)
    else:
        for route in ['weather','weather_o3']:
            cols=specs[route]
            assert np.isfinite(feat[cols].to_numpy()).all()
            model,params,chosen,candidates=tune_and_fit(data,feat,cols,route,6)
            model.save_model(out/(route+'.ubj'))
            pd.DataFrame(candidates).to_csv(out/(route+'_validation.csv'),index=False)
            print(route,chosen,flush=True)
            mat=xgb.DMatrix(feat.loc[hold,cols],nthread=6)
            test['pred_'+route]=model.predict(mat)
        shp,err=grouped_shap(model,mat,test.pred_weather_o3.values,cols,groups)
        scores[city]['additivity_max']=err
        ir,io=cols.index('Day_RH'),cols.index('CO3')
        parts=[]
        for i in range(0,len(test),256):
            sl=slice(i,i+256)
            block=xgb.DMatrix(feat.loc[hold,cols].iloc[sl],nthread=6)
            a=model.predict(block,pred_interactions=True)
            np.testing.assert_allclose(a[:,io,:].sum(axis=1),shp['O₃'].iloc[sl],atol=.004)
            np.testing.assert_allclose(a[:,ir,io],a[:,io,ir],atol=.004)
            parts.extend((a[:,ir,io]+a[:,io,ir]).tolist())
        test['pair']=parts
    for route in ['weather','weather_o3']:
        scores[city][route]=error_metrics(test.CPM.to_numpy(),test['pred_'+route])
    for g in groups_show:test['sh_'+g]=shp[g].values
    test.to_parquet(out/(city+'.parquet'),index=False)
    print(city,scores[city],flush=True)
(out/'metrics.json').write_text(json.dumps(scores,ensure_ascii=False,indent=2),encoding='utf8')
