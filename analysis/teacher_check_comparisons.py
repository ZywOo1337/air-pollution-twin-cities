from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from model_changsha_pm25_ozone import SOURCE, OUT, design_matrix, error_metrics

root=Path(__file__).resolve().parents[1];dest=root/'outputs/导师方案核对_20261119'
shared=root/'outputs/汇报材料_20261119/同方案对照'
cs=pd.read_csv(SOURCE,parse_dates=['Date'])
bj=pd.read_parquet(next((root/'outputs/beijing_analysis_20261116/clustering').glob('*Kmeans*.parquet')))
bj.Date=pd.to_datetime(bj.Date)
seasons=['春季','夏季','秋季','冬季']; cols=['Wind_speed','Day_BLH','Day_RH']
def balanced_quant(g,col,q):
    a=g[[col,'city']].dropna().sort_values(col);w=1/a.groupby('city').city.transform('size')
    return a[col].iloc[np.searchsorted(w.cumsum().to_numpy(),q*w.sum())]
both=pd.concat([cs.assign(city='长沙'),bj.assign(city='北京')],ignore_index=True)
freq=[]
for season,g in both.groupby('get_season'):
    for q in [.20,.25,.30]:
        lo=[balanced_quant(g,c,q) for c in cols];hi=[balanced_quant(g,c,1-q) for c in cols]
        for city,f in g.groupby('city'):
            for period in [10,8]:
                a=f[f.Date>=pd.Timestamp(2025-period,3,1)]
                for kind,k in [('静稳高湿',(a.Wind_speed<=lo[0])&(a.Day_BLH<=lo[1])&(a.Day_RH>=hi[2])),
                               ('强风干燥',(a.Wind_speed>=hi[0])&(a.Day_RH<=lo[2]))]:
                    freq.append(dict(season=season,q=q,city=city,period=period,kind=kind,n=len(a),count=int(k.sum()),pct=100*k.mean(),
                                     ws_lo=lo[0],ws_hi=hi[0],blh_lo=lo[1],rh_hi=hi[2],rh_lo=lo[2]))
pd.DataFrame(freq).to_csv(dest/'两市共同气象条件频率.csv',index=False,encoding='utf-8-sig')
valid=[];score=[];errors=[];classrank=[]
for city in ['长沙','北京']:
    data=cs.copy() if city=='长沙' else pd.read_parquet(next((root/'outputs/beijing_preprocessing_20261116').glob('*全量.parquet')))
    data=data.dropna(subset=['CPM','CO3']).copy();data.Date=pd.to_datetime(data.Date)
    data=data.sort_values(['Date','Site']).reset_index(drop=True)
    obs=pd.read_parquet(shared/(city+'.parquet'))
    for s,g in obs.groupby('get_season'):
        errors.append(dict(city=city,season=s,**error_metrics(g.CPM.to_numpy(),g.pred_weather_o3.to_numpy())))
    for typ,g in obs.groupby('Regime_code'):
        a=g.filter(regex='^sh_').abs().mean().sort_values(ascending=False)
        met=a.drop(['sh_O₃','sh_站点','sh_年内季节周期','sh_长期时间趋势'])
        classrank.append(dict(city=city,regime=typ,n=len(g),weather1=met.index[0][3:],weather2=met.index[1][3:],o3rank=1+a.index.get_loc('sh_O₃'),ozmed=g['sh_O₃'].median()))
    X,spec,_=design_matrix(data);t=data.Date
    for route in ['weather','weather_o3']:
        original=json.loads((OUT/'建模元数据.json').read_text(encoding='utf8'))['models'][route]
        par=original['parameters'].copy();rounds=original['selection']['rounds']
        if city=='北京':
            best=pd.read_csv(shared/(route+'_validation.csv')).query('selected==True').iloc[0]
            par.update(max_depth=int(best.depth),eta=float(best.learning_rate));rounds=int(best.rounds)
        par['nthread']=4;xx=X[spec[route]]
        def prediction(y,span):
            cut=pd.Timestamp(y,3,1);train=t.lt(cut)
            if span:train &= t.ge(pd.Timestamp(y-span,3,1))
            test=t.ge(cut)&t.lt(pd.Timestamp(y+1,3,1))
            mod=xgb.train(par,xgb.DMatrix(xx[train],label=data.CPM[train],nthread=4),num_boost_round=rounds)
            return mod.predict(xgb.DMatrix(xx[test],nthread=4)),data[test]
        hist={}
        for span in [0,3,5]:
            losses=[]
            for year in [2021,2022]:
                f,g=prediction(year,span)
                m=error_metrics(g.CPM.to_numpy(),f);losses.append(m['RMSE'])
                valid.append(dict(city=city,route=route,train_years=span,year=year,**m))
            hist[span]=np.mean(losses)
        selected=min(hist,key=hist.get)
        fits=[];parts=[]
        for year in [2023,2024]:
            f,g=prediction(year,selected);fits.extend(f);parts.append(g)
        g=pd.concat(parts)
        assert list(zip(g.Site,g.Date))==list(zip(obs.Site,obs.Date))
        for tag,p in [('固定',obs['pred_'+route].values),('逐年更新',np.array(fits))]:
            score.append(dict(city=city,route=route,method=tag,train_years=selected if tag=='逐年更新' else -1,**error_metrics(g.CPM.to_numpy(),p)))
pd.DataFrame(score).to_csv(dest/'末两年固定与逐年更新.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(valid).to_csv(dest/'训练窗历史验证.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(errors).to_csv(dest/'固定模型分季误差.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(classrank).to_csv(dest/'条件模型类别内排序.csv',index=False,encoding='utf-8-sig')
