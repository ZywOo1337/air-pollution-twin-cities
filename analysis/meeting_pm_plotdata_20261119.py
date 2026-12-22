from pathlib import Path
import json
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parents[1]/'outputs/汇报材料_20261119/同方案对照'
stats=json.loads((out/'metrics.json').read_text(encoding='utf8'))
points=[];cells=[];rankings=[];regimes=[]
for idx,city in enumerate(['长沙','北京'],1):
    d=pd.read_parquet(out/(city+'.parquet'))
    ranks=d.filter(regex='^sh_').abs().mean().sort_values(ascending=False)
    sample=np.random.default_rng(211).choice(len(d),min(len(d),4000),replace=False)
    for i,(col,score) in enumerate(ranks.items(),1):
        g=col[3:]; rid='value_'+g
        c=d[rid].rank(pct=True).to_numpy()[sample] if rid in d else np.full(len(sample),np.nan)
        points.append(pd.DataFrame(dict(city=idx,rank=i,feature=g,sh=d[col].values[sample],color=c)))
        rankings.append(dict(city=city,rank=i,feature=g,meanabs=score))
    d['rhbin']=np.searchsorted(d.Day_RH.quantile([.2,.4,.6,.8]),d.Day_RH,side='left')+1
    d['ozbin']=np.searchsorted(d.CO3.quantile([.2,.4,.6,.8]),d.CO3,side='left')+1
    for (rh,oz),v in d.groupby(['rhbin','ozbin']):
        cells.append(dict(city=idx,rh=rh,oz=oz,n=len(v),avg=v.pair.mean(),days=v.Date.nunique()))
    assert sum(x['n'] for x in cells if x['city']==idx)==len(d)
    high=(d.rhbin==5)&(d.ozbin==5)
    # Non-overlapping fortnight blocks within meteorological seasons; all stations of each date travel together.
    month=d.get_season.map({'春季':3,'夏季':6,'秋季':9,'冬季':12})
    start=pd.to_datetime(dict(year=d.custom_year,month=month,day=1))
    z=d.assign(blk=(d.Date-start).dt.days//14,hi_sum=d.pair.where(high,0),hi_count=high.astype(int),
               sq0=(d.pred_weather-d.CPM)**2,sq1=(d.pred_weather_o3-d.CPM)**2,n=1)
    tbl=z.groupby(['custom_year','get_season','blk'])[['hi_sum','hi_count','sq0','sq1','n']].sum()
    rng=np.random.default_rng(20261119)
    tot=np.zeros((2000,5))
    for _,b in tbl.groupby(level=[0,1]):
        v=b.to_numpy(); ix=rng.integers(len(v),size=(len(tot),len(v)));tot+=v[ix].sum(axis=1)
    diff=np.sqrt(tot[:,2]/tot[:,4])-np.sqrt(tot[:,3]/tot[:,4])
    hm=tot[:,1]>0
    stats[city].update(hi_n=int(high.sum()),hi_days=int(d.Date[high].nunique()),hi_mean=d.pair[high].mean(),
       hi_ci=np.quantile(tot[hm,0]/tot[hm,1],[.025,.975]).tolist(),rmse_gain_ci=np.quantile(diff,[.025,.975]).tolist(),
       o3rank=int(ranks.index.get_loc('sh_O₃')+1),rhrank=int(ranks.index.get_loc('sh_相对湿度')+1),
       ws_rank=int(ranks.index.get_loc('sh_近地面风速')+1),hi_oz=d.loc[d.ozbin.eq(5),'sh_O₃'].median(),
       lo_oz=d.loc[d.ozbin.eq(1),'sh_O₃'].median(),rh80=d.Day_RH.quantile(.8),oz80=d.CO3.quantile(.8))
    for code,g in d.groupby('Regime_code'):
        s=g.filter(regex='^sh_').abs().mean().sort_values(ascending=False)
        regimes.append(dict(city=city,regime=code,n=len(g),top=s.index[0][3:],o3rank=s.index.get_loc('sh_O₃')+1,ozabs=s['sh_O₃']))
pd.concat(points).to_csv(out/'swarm.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(cells).to_csv(out/'heat.csv',index=False)
pd.DataFrame(rankings).to_csv(out/'排序.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(regimes).to_csv(out/'类别.csv',index=False,encoding='utf-8-sig')
(out/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
