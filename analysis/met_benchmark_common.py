"""Shared helpers for WS / circular wind-direction / BLH benchmarking.

U/V are source fields only. The clustering coordinates are derived wind speed,
boundary-layer height, and two circular encodings of meteorological wind-from.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

SEASONS=['春季','夏季','秋季','冬季']
SEED=20261105
MARKERS=['o','s','^','D','v','P']

def encode(ws,wd,blh,direction_weight=1.0):
    ws=np.asarray(ws,float);wd=np.asarray(wd,float);blh=np.asarray(blh,float)
    valid=np.isfinite(wd)
    angles=np.deg2rad(np.where(valid,wd,0))
    circular=np.column_stack([np.sin(angles),np.cos(angles)])
    circular[~valid]=0
    cm=circular[valid].mean(axis=0)
    q=float(np.sqrt(circular[valid].var(axis=0,ddof=0).sum()))
    assert q>0 and ws.std()>0 and blh.std()>0
    direction=(circular-cm)/q*np.sqrt(direction_weight)
    direction[~valid]=0
    return np.column_stack([(ws-ws.mean())/ws.std(),(blh-blh.mean())/blh.std(),direction]),{
        'WS_mean':float(ws.mean()),'WS_sd':float(ws.std()),'BLH_mean':float(blh.mean()),'BLH_sd':float(blh.std()),
        'direction_sin_cos_mean':cm.tolist(),'direction_common_divisor':q,'direction_weight':direction_weight}

def day_blocks(frame):
    packs=[]
    for y,group in frame.groupby('custom_year',sort=True):
        y=int(y);season=group.get_season.iloc[0]
        if season=='春季':start,end=pd.Timestamp(y,3,1),pd.Timestamp(y,5,31)
        elif season=='夏季':start,end=pd.Timestamp(y,6,1),pd.Timestamp(y,8,31)
        elif season=='秋季':start,end=pd.Timestamp(y,9,1),pd.Timestamp(y,11,30)
        else:start,end=pd.Timestamp(y,12,1),pd.Timestamp(y+1,3,1)-pd.Timedelta(days=1)
        bydate={d:np.array(ix,dtype=int) for d,ix in group.groupby('Date').groups.items()}
        packs.append([bydate.get(d,np.array([],dtype=int)) for d in pd.date_range(start,end)])
    return packs

def style():
    for f in [r'C:\Windows\Fonts\times.ttf',r'C:\Windows\Fonts\msyh.ttc']:
        if Path(f).exists():font_manager.fontManager.addfont(f)
    plt.rcParams.update({'font.family':['Times New Roman','Microsoft YaHei','DejaVu Sans'],
                         'font.size':9,'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,
                         'svg.fonttype':'none','mathtext.fontset':'stix','savefig.facecolor':'white','figure.facecolor':'white',
                         'axes.linewidth':.6,'lines.linewidth':1.15})
