"""Contrast workbook station-days with calendar-day and local endpoint-day definitions."""
import hashlib, io, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
out=root/'outputs/导师方案核对_20261119';out.mkdir(exist_ok=True)
source=next((root/'outputs/changsha_kmeans_for_advisor_annotated_20261106').glob('*聚类结果.csv'))
cs=pd.read_csv(source,parse_dates=['Date'])
sites=sorted(cs.Site.unique())
days=pd.date_range('2015-03-01',periods=40,freq='3MS')+pd.Timedelta(days=14)
raw=out/'公开站点抽核';raw.mkdir(exist_ok=True)
def get(d):
    name='china_sites_'+d.strftime('%Y%m%d')+'.csv'
    url='https://quotsoft.net/air/data/'+name
    path=raw/name
    for attempt in range(3):
        try:
            if path.exists():return
            with urllib.request.urlopen(url,timeout=30) as res:payload=res.read()
            f=pd.read_csv(io.BytesIO(payload),usecols=lambda k:k in sites+['date','hour','type'])
            assert len(f)>0 and (f.date==int(d.strftime('%Y%m%d'))).all() and set(sites)&set(f.columns)
            f.to_csv(path,index=False)
            (raw/(name+'.sha256')).write_text(hashlib.sha256(payload).hexdigest())
            return
        except Exception as exc:
            if attempt==2:print(name,str(exc),flush=True)
            else:time.sleep(1)
with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(get,sorted(set(days)|set(days+pd.Timedelta(days=1)))))
records=[]
for d in days:
    dates=[d,d+pd.Timedelta(days=1)]
    paths=[raw/('china_sites_'+a.strftime('%Y%m%d')+'.csv') for a in dates]
    if not all(p.is_file() for p in paths):continue
    chunks=[]
    for j,p in enumerate(paths):
        t=pd.read_csv(p);t['hour']=t.hour+24*j;chunks.append(t)
    t=pd.concat(chunks)
    for _,r in cs[cs.Date.eq(d)].iterrows():
        if r.Site not in t:continue
        h=t.pivot_table(index='hour',columns='type',values=r.Site,aggfunc='first').reindex(range(25))
        row=dict(date=str(d.date()),site=r.Site,CPM=r.CPM,CO3=r.CO3)
        for start,key in [(0,'calendar'),(1,'endpoint')]:
            v=h.iloc[start:start+24]
            pm=v['PM2.5'].where(v['PM2.5']>=0)
            oz=v.O3.where(v.O3>=0)
            windows=oz.rolling(8,min_periods=6).mean().iloc[7:]
            row['PM_'+key]=pm.mean() if pm.count()>=20 else np.nan
            row['MDA8_'+key]=windows.max() if windows.count()>=14 else np.nan
            row['O3mean_'+key]=oz.mean() if oz.count()>=20 else np.nan
            row['O3max_'+key]=oz.max() if oz.count()>=20 else np.nan
            for typ in ['PM2.5_24h','O3_8h_24h']:
                row[typ+'_'+key]=h[typ].get(23+start,np.nan) if typ in h else np.nan
        records.append(row)
df=pd.DataFrame(records);df.to_csv(out/'长沙公开资料同站同日复算.csv',index=False,encoding='utf-8-sig')
summary=[]
for c in df.columns[4:]:
    y='CPM' if c.startswith('PM') else 'CO3'
    err=(df[c]-df[y]).dropna().abs()
    summary.append(dict(variable=c,n=len(err),within_05=int((err<=.50001).sum()),within_1=int((err<=1.00001).sum()),mae=err.mean(),median=err.median()))
pd.DataFrame(summary).to_csv(out/'字段抽核汇总.csv',index=False,encoding='utf-8-sig')
print(df.date.nunique(),len(df),pd.DataFrame(summary).to_string(index=False),flush=True)
