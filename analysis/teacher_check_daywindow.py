"""Examine alternative local hour windows on the same sampled archive dates, with split-period confirmation."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1];out=root/'outputs/导师方案核对_20261119'
sample=pd.read_csv(out/'长沙公开资料同站同日复算.csv',parse_dates=['date'])
rows=[]
for d,g in sample.groupby('date'):
    arrays=[]
    for k in (0,1):
        date=d+pd.Timedelta(days=k);t=pd.read_csv(out/'公开站点抽核'/('china_sites_'+date.strftime('%Y%m%d')+'.csv'))
        t=t[t.type.eq('PM2.5')].drop_duplicates('hour').set_index('hour').reindex(range(24))
        arrays.append(t[g.site].astype(float).to_numpy())
    vals=np.vstack(arrays);vals[vals<0]=np.nan
    for start in [0,1,8,9,20]:
        a=vals[start:start+24];n=np.isfinite(a).sum(axis=0)
        est=np.nansum(a,axis=0)/np.maximum(n,1)
        for i,r in enumerate(g.itertuples()):
            if n[i]>=20:rows.append([d,r.site,start,r.CPM,est[i],abs(r.CPM-est[i])])
z=pd.DataFrame(rows,columns=['date','site','start','obs','estimate','err'])
z['phase']=np.where(z.date<'2020-03-01','前五年','后五年')
# Use identical station-date keys for every clock hypothesis within a phase.
z=z[z.groupby(['date','site']).start.transform('count')==5]
z.groupby(['phase','start']).err.agg(n='count',mae='mean',within05=lambda x:(x<=.500001).mean()).to_csv(out/'PM日界线敏感性.csv',encoding='utf-8-sig')
