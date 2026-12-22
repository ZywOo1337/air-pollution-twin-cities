from pathlib import Path
import pandas as pd
import numpy as np
from model_changsha_pm25_ozone import SOURCE,TEST_START

root=Path(__file__).resolve().parents[1];out=root/'outputs/导师方案核对_20261119'
rows=[]
for city in ['长沙','北京']:
    source=pd.read_csv(SOURCE) if city=='长沙' else pd.read_parquet(next((root/'outputs/beijing_preprocessing_20261116').glob('*全量.parquet')))
    test=pd.read_parquet(root/f'outputs/汇报材料_20261119/同方案对照/{city}.parquet')
    source.Date=pd.to_datetime(source.Date);train=source.loc[source.Date.lt(TEST_START)].dropna(subset=['CPM','CO3'])
    key=['Site','get_season'];cut=train.groupby(key)[['CPM','CO3']].quantile(.75).add_suffix('_p75')
    cut['history_n']=train.groupby(key).size()
    v=test.merge(cut.reset_index(),on=key,how='left',validate='m:1')
    assert len(v)==len(test)
    keep=v.history_n.ge(30)
    v['joint']=(v.CPM>v.CPM_p75)&(v.CO3>v.CO3_p75)
    for label,g in [('全部',v)]+list(v.groupby('Regime_code')):
        k=g[g.history_n.ge(30)];rows.append(dict(city=city,regime=label,all_n=len(g),eligible=len(k),joint=int(k.joint.sum()),days=k.loc[k.joint,'Date'].nunique(),pct=100*k.joint.mean()))
pd.DataFrame(rows).to_csv(out/'训练期同站同季双高.csv',encoding='utf-8-sig',index=False)
