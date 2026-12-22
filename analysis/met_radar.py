"""Seasonal meteorological clustering and monochrome publication figures.

All station-day records enter the primary fit with equal row weights.
Only U10, V10 and BLH enter clustering; wind magnitude is a display descriptor.
"""
from pathlib import Path
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(name,'1')
import sys
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.analysis_libs').exists(): sys.path.insert(0,str(ROOT/'.analysis_libs'))
import argparse
import json
import hashlib
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

SOURCE=Path(r'E:\Wechatfiles\xwechat_files\LOCAL_USER\msg\file\2026-11\CS_airmet_new_PMMDA8CONO2SO2.xlsx')
OUT=ROOT/'outputs'/'changsha_met_radar_01a1a94b_20261105'
FEATURES=['Day_U10','Day_V10','Day_BLH']
DISPLAY=['Wind_vector_magnitude','Day_BLH','Day_U10','Day_V10']
SEASONS=['春季','夏季','秋季','冬季']
ENGLISH=['Spring','Summer','Autumn','Winter']
CODES=['SPR','SUM','AUT','WIN']
SEED=20261105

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

def resample_days(packs,rng,length=7):
    pieces=[]
    for rows_by_day in packs:
        n=len(rows_by_day)
        starts=rng.integers(0,n-length+1,size=int(np.ceil(n/length)))
        positions=np.concatenate([np.arange(s,s+length) for s in starts])[:n]
        pieces.extend(rows_by_day[i] for i in positions)
    return np.concatenate(pieces)

class ExactSilhouette:
    """Exact Euclidean silhouette, compressing duplicate feature rows only in evaluation."""
    def __init__(self,z):
        self.unique,self.inverse,self.counts=np.unique(z,axis=0,return_inverse=True,return_counts=True)
        self.distance=cdist(self.unique,self.unique)

    def score(self,labels,weights=None):
        labels=np.asarray(labels,dtype=int)
        weights=self.counts.astype(float) if weights is None else np.asarray(weights,dtype=float)
        classes=np.unique(labels[weights>0])
        if len(classes)<2: return -1.0
        sums=np.column_stack([self.distance@(weights*(labels==c)) for c in classes])
        sizes=np.array([weights[labels==c].sum() for c in classes])
        lookup={int(c):i for i,c in enumerate(classes)}
        ix=np.flatnonzero(weights>0)
        own=np.array([lookup[int(c)] for c in labels[ix]])
        own_n=sizes[own]
        a=sums[ix,own]/np.maximum(own_n-1,1)
        means=sums[ix]/sizes
        means[np.arange(len(ix)),own]=np.inf
        b=means.min(axis=1)
        s=(b-a)/np.maximum(a,b)
        s[own_n<=1]=0
        return float(np.average(s,weights=weights[ix]))

def choose_k(z,cache,n_init=50,seed=SEED,weights=None):
    candidates=[];models={}
    for k in range(2,7):
        m=KMeans(n_clusters=k,n_init=n_init,max_iter=500,tol=1e-4,random_state=int(seed)).fit(z)
        ulab=m.predict(cache.unique)
        score=cache.score(ulab,weights)
        counts=np.bincount(m.predict(z),minlength=k)
        candidates.append({'K':k,'silhouette':score,'inertia':float(m.inertia_),
                           'min_cluster_n':int(counts.min()),'min_cluster_fraction':float(counts.min()/len(z)),
                           'n_init':n_init})
        models[k]=m
    selected=max(candidates,key=lambda r:r['silhouette'])
    for r in candidates:r['selected']=r is selected
    return models[selected['K']],candidates

def rank_labels(model,z,blh):
    labels=model.predict(z)
    means=[float(blh[labels==c].mean()) for c in range(model.n_clusters)]
    rank=np.empty(model.n_clusters,dtype=int)
    rank[np.argsort(means)]=np.arange(1,model.n_clusters+1)
    return rank[labels]

def season_fit(item):
    season,frame,n_boot=item
    with threadpool_limits(limits=1):
        frame=frame.reset_index(drop=True)
        raw=frame[FEATURES].to_numpy(float)
        mu,sd=raw.mean(axis=0),raw.std(axis=0,ddof=0)
        z=(raw-mu)/sd
        cache=ExactSilhouette(z)
        model,candidates=choose_k(z,cache)
        labels=rank_labels(model,z,raw[:,2])
        selected=next(r for r in candidates if r['selected'])
        ordered_scores=sorted((r['silhouette'] for r in candidates),reverse=True)
        summary={'season':season,'n':len(frame),'stations':int(frame.Site.nunique()),
                 'dates':int(frame.Date.nunique()),'K':model.n_clusters,
                 'silhouette':selected['silhouette'],'silhouette_gap':ordered_scores[0]-ordered_scores[1],
                 'unique_feature_vectors':len(cache.unique),'min_cluster_fraction':selected['min_cluster_fraction'],
                 'scale_mean':mu.tolist(),'scale_sd':sd.tolist()}
        print('MAIN',json.dumps(summary,ensure_ascii=False),flush=True)
        # Time-block stability, retaining all same-day station records together.
        packs=day_blocks(frame)
        rng=np.random.default_rng(SEED+1000*SEASONS.index(season))
        boots=[]
        for b in range(n_boot):
            idx=resample_days(packs,rng,7)
            w=np.bincount(cache.inverse[idx],minlength=len(cache.unique))
            bm,rows=choose_k(z[idx],cache,n_init=20,seed=SEED+100+b,weights=w)
            boots.append({'season':season,'replicate':b+1,'block_days':7,'sample_n':len(idx),
                          'K':bm.n_clusters,'same_K':bm.n_clusters==model.n_clusters,
                          'ARI':float(adjusted_rand_score(labels,bm.predict(z)))})
        bdf=pd.DataFrame(boots)
        summary.update({'bootstrap_n':len(boots),'bootstrap_same_K_fraction':float(bdf.same_K.mean()),
                        'bootstrap_ARI_median':float(bdf.ARI.median()),'bootstrap_ARI_p10':float(bdf.ARI.quantile(.1)),
                        'bootstrap_K_counts':{str(k):int(v) for k,v in bdf.K.value_counts().sort_index().items()}})
        multi=[]
        for i in range(5):
            m=KMeans(n_clusters=model.n_clusters,n_init=50,max_iter=500,random_state=SEED+500+i).fit(z)
            multi.append({'season':season,'seed':SEED+500+i,'n_init':50,
                          'ARI':float(adjusted_rand_score(labels,m.predict(z)))})
        # Sensitivity to skewed BLH and to the implicit weighting of two wind dimensions.
        sensitivities=[]
        for tag,xx in [('log_BLH',np.column_stack([raw[:,:2],np.log(raw[:,2])])),
                       ('wind_block_equal_weight',z*np.array([1/np.sqrt(2),1/np.sqrt(2),1]))]:
            zz=(xx-xx.mean(axis=0))/xx.std(axis=0) if tag=='log_BLH' else xx
            cc=ExactSilhouette(zz)
            alt,rows=choose_k(zz,cc)
            sensitivities.append({'season':season,'test':tag,'K':alt.n_clusters,
                                  'silhouette':next(r['silhouette'] for r in rows if r['selected']),
                                  'ARI_on_all_records':float(adjusted_rand_score(labels,alt.predict(zz)))})
        # Diagnostic only; the primary fit above continues to include every station record.
        dedup_idx=frame.drop_duplicates(['Date',*FEATURES]).index.to_numpy()
        dedup_w=np.bincount(cache.inverse[dedup_idx],minlength=len(cache.unique))
        alt,rows=choose_k(z[dedup_idx],cache,weights=dedup_w)
        sensitivities.append({'season':season,'test':'shared_meteorology_equal_record',
                              'K':alt.n_clusters,'silhouette':next(r['silhouette'] for r in rows if r['selected']),
                              'ARI_on_all_records':float(adjusted_rand_score(labels,alt.predict(z)))})
        print('DONE',season,'K',model.n_clusters,'ARI',summary['bootstrap_ARI_median'],flush=True)
        return season,frame.source_excel_row.tolist(),labels.tolist(),summary,candidates,boots,multi,sensitivities

def validate_metric():
    rng=np.random.default_rng(9)
    x=np.r_[rng.normal(-1,.2,(25,3)),rng.normal(1,.2,(25,3))]
    x=np.repeat(x,3,axis=0)
    c=ExactSilhouette(x)
    m=KMeans(n_clusters=2,n_init=10,random_state=1).fit(x)
    assert np.isclose(c.score(m.predict(c.unique)),silhouette_score(x,m.predict(x)),atol=1e-12)
    # Also test arbitrary bootstrap multiplicities and omitted observations.
    idx=rng.integers(0,len(x),size=200)
    w=np.bincount(c.inverse[idx],minlength=len(c.unique))
    assert np.isclose(c.score(m.predict(c.unique),w),silhouette_score(x[idx],m.predict(x[idx])),atol=1e-12)

def fit(source,out,n_boot):
    out.mkdir(parents=True,exist_ok=True)
    df=pd.read_excel(source)
    df['Date']=pd.to_datetime(df.Date)
    assert len(df)==35646 and df.Site.nunique()==10
    assert not df.duplicated(['Site','Date']).any()
    assert np.isfinite(df[FEATURES].to_numpy(float)).all() and (df.Day_BLH>0).all()
    expected=df.Date.dt.month.map({3:'春季',4:'春季',5:'春季',6:'夏季',7:'夏季',8:'夏季',9:'秋季',10:'秋季',11:'秋季',12:'冬季',1:'冬季',2:'冬季'})
    assert (df.get_season==expected).all()
    validate_metric()
    df.insert(0,'source_excel_row',np.arange(2,len(df)+2))
    df['Wind_vector_magnitude']=np.hypot(df.Day_U10,df.Day_V10)
    df['Wind_from_deg']=np.degrees(np.arctan2(-df.Day_U10,-df.Day_V10))%360
    df.loc[df.Wind_vector_magnitude==0,'Wind_from_deg']=np.nan
    df['Met_cluster_within_season']=0
    df['Met_cluster']=''
    cols=['source_excel_row','Date','Site','get_season','custom_year',*FEATURES]
    payloads=[(s,df.loc[df.get_season==s,cols].copy(),n_boot) for s in SEASONS]
    summaries=[];candidates=[];boots=[];multi=[];sensitivity=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(season_fit,p) for p in payloads]
        for f in as_completed(futures):
            season,ids,labels,summary,rows,b,m,ss=f.result()
            positions=np.array(ids)-2
            df.loc[positions,'Met_cluster_within_season']=labels
            code=CODES[SEASONS.index(season)]
            df.loc[positions,'Met_cluster']=[f'{code}-C{c}' for c in labels]
            summaries.append(summary)
            candidates.extend(dict(season=season,**r) for r in rows)
            boots.extend(b);multi.extend(m);sensitivity.extend(ss)
    summaries.sort(key=lambda x:SEASONS.index(x['season']))
    global_mean=df[DISPLAY].mean();global_sd=df[DISPLAY].std(ddof=0)
    profiles=[]
    for season in SEASONS:
        part=df[df.get_season==season]
        for cl,group in part.groupby('Met_cluster_within_season'):
            mu=group[DISPLAY].mean()
            u,v=mu.Day_U10,mu.Day_V10
            resultant=float(np.hypot(u,v))
            direction=float(np.degrees(np.arctan2(-u,-v))%360) if resultant>0 else None
            profiles.append({'season':season,'cluster':int(cl),'n':len(group),'fraction':len(group)/len(part),
                             'mean_u10':float(u),'mean_v10':float(v),
                             'mean_wind_vector_magnitude':float(mu.Wind_vector_magnitude),
                             'mean_blh':float(mu.Day_BLH),'wind_from_of_cluster_mean_deg':direction,
                             'wind_vector_coherence':resultant/float(mu.Wind_vector_magnitude),
                             'display_z':((mu-global_mean)/global_sd).tolist(),
                             'n_sites':int(group.Site.nunique())})
    for season in SEASONS:
        for site in df.Site.unique():
            assert len(df[(df.get_season==season)&(df.Site==site)])>0
    assert df.Met_cluster.ne('').all()
    df.to_csv(out/'长沙全部站点_气象聚类逐条结果.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.17g')
    profile_table=pd.DataFrame([{k:v for k,v in p.items() if k!='display_z'} for p in profiles])
    profile_table.to_csv(out/'气象类别中心与占比.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(candidates).to_csv(out/'类别数比较.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(boots).to_csv(out/'日期块稳定性.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(multi).to_csv(out/'初始化稳定性.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sensitivity).to_csv(out/'敏感性比较.csv',index=False,encoding='utf-8-sig')
    station=df.groupby(['get_season','Site','Met_cluster']).size().rename('n').reset_index()
    station['station_season_n']=station.groupby(['get_season','Site'])['n'].transform('sum')
    station['fraction']=station['n']/station['station_season_n']
    station.to_csv(out/'各站点纳入记录与类别占比.csv',index=False,encoding='utf-8-sig')
    df.groupby(['get_season','Site']).size().rename('n').to_csv(out/'站点纳入核对.csv',encoding='utf-8-sig')
    metadata={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'record_n':len(df),'station_n':int(df.Site.nunique()),'date_min':str(df.Date.min().date()),'date_max':str(df.Date.max().date()),
              'features':FEATURES,'display_features':DISPLAY,'fitting_scale':'within-season population z scores',
              'display_scale':'full-period population z scores, shared by all seasonal panels; radial origin shifted',
              'display_mean':global_mean.to_dict(),'display_sd':global_sd.to_dict(),
              'algorithm':'K-means++','n_init':50,'candidate_K':list(range(2,7)),
              'selection':'maximum exact full-record Euclidean silhouette, within season',
              'random_seed':SEED,'bootstrap_n':n_boot,'bootstrap_block_days':7,'bootstrap_n_init':20,
              'sample_weight':'each station-day record has equal weight; no station averaging or deduplication in the primary fit',
              'shared_meteorology':{'sequence_A_sites':['1335A','1336A','1337A','1338A','1339A','1340A','1341A','1343A','1344A'],
                                     'sequence_B_sites':['1342A'],'unique_date_feature_combinations':int(len(df.drop_duplicates(['Date',*FEATURES])))},
              'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,
                          'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__},
              'summaries':summaries,'profiles':profiles,'sensitivity':sensitivity}
    (out/'气象聚类元数据.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FIT_COMPLETE',str(out),flush=True)

def style():
    for f in [r'C:\Windows\Fonts\times.ttf',r'C:\Windows\Fonts\msyh.ttc']:
        if Path(f).exists():font_manager.fontManager.addfont(f)
    plt.rcParams.update({'font.family':['Times New Roman','Microsoft YaHei','DejaVu Sans'],
                         'font.size':9,'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,
                         'svg.fonttype':'none','mathtext.fontset':'stix','savefig.facecolor':'white','figure.facecolor':'white',
                         'axes.linewidth':.6,'lines.linewidth':1.15})

LINESTYLES=['solid',(0,(5,2)),(0,(1,1.5)),(0,(5,1.7,1,1.7)),(0,(7,2,2,2)),(0,(2,2,6,2))]
MARKERS=['o','s','^','D','v','P']

def panel(ax,season,meta,zlow,zhigh,ticks,lang,letter=None,single=False):
    rows=[p for p in meta['profiles'] if p['season']==season]
    shift=-zlow
    theta=np.linspace(0,2*np.pi,4,endpoint=False)
    closed=np.r_[theta,theta[0]]
    ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
    ax.set_ylim(0,zhigh-zlow)
    ax.set_xticks(theta,labels=[r'$|V_{10}|$',r'$H_{\mathrm{BL}}$',r'$u_{10}$',r'$v_{10}$'])
    ax.tick_params(axis='x',pad=9,labelsize=12)
    shown=[t for t in ticks if t>zlow+1e-9]
    ax.set_yticks(np.array(shown)+shift,labels=[f'{t:g}' for t in shown])
    ax.set_rlabel_position(35)
    ax.tick_params(axis='y',labelsize=7.5,pad=1,colors='0.32')
    ax.grid(color='0.82',linewidth=.55)
    ax.spines['polar'].set_color('0.55');ax.spines['polar'].set_linewidth(.65)
    tt=np.linspace(0,2*np.pi,361)
    ax.plot(tt,np.full_like(tt,shift),color='0.38',linewidth=.8,linestyle=(0,(3,3)),zorder=1)
    for i,p in enumerate(rows):
        zz=np.asarray(p['display_z']);rr=zz+shift
        assert (rr>=0).all() and (rr<=zhigh-zlow).all()
        ax.plot(closed,np.r_[rr,rr[0]],color='black',linestyle=LINESTYLES[i],marker=MARKERS[i],
                markerfacecolor='white',markeredgecolor='black',markeredgewidth=.8,markersize=4.2,
                label=f'C{p["cluster"]}  ({p["fraction"]:.1%})',zorder=3+i)
    summary=next(s for s in meta['summaries'] if s['season']==season)
    title=season if lang=='cn' else ENGLISH[SEASONS.index(season)]
    lead=f'({letter})  ' if letter else ''
    ax.text(-.16,1.18,lead+title,transform=ax.transAxes,fontsize=11.5,fontweight='bold',ha='left',va='bottom')
    ax.text(-.16,1.08,f'n = {summary["n"]:,}; K = {summary["K"]}',transform=ax.transAxes,fontsize=8.5,ha='left',va='bottom',color='0.2')
    handles,legend_labels=ax.get_legend_handles_labels()
    order=list(range(0,len(rows),2))+list(range(1,len(rows),2)) if len(rows)>2 else list(range(len(rows)))
    ax.legend([handles[i] for i in order],[legend_labels[i] for i in order],loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2 if len(rows)>2 else len(rows),
              frameon=False,fontsize=8,handlelength=2.2,columnspacing=1.4,labelspacing=.7)

def save(fig,stem,tiff=False):
    fig.savefig(str(stem)+'.png',dpi=600)
    fig.savefig(str(stem)+'.pdf',metadata={'Title':stem.name,'Author':'','Subject':'All-station seasonal meteorological clustering'})
    fig.savefig(str(stem)+'.svg')
    if tiff:
        fig.canvas.draw()
        rgba=np.asarray(fig.canvas.buffer_rgba())
        # Render the TIFF directly at 600 dpi, preserving grayscale and LZW compression.
        from io import BytesIO
        buf=BytesIO();fig.savefig(buf,format='png',dpi=600);buf.seek(0)
        with Image.open(buf) as im: im.convert('L').save(str(stem)+'.tif',compression='tiff_lzw',dpi=(600,600))

def render(out):
    meta=json.loads((out/'气象聚类元数据.json').read_text(encoding='utf-8'))
    figures=out/'图件';figures.mkdir(exist_ok=True)
    single=figures/'单季图';single.mkdir(exist_ok=True)
    style()
    values=np.array([p['display_z'] for p in meta['profiles']])
    zlow=min(-1.5,np.floor(values.min()*2)/2-.0)
    zhigh=max(1.5,np.ceil(values.max()*2)/2)
    ticks=np.arange(zlow,zhigh+.01,.5)
    for lang in ['cn','en']:
        fig,axes=plt.subplots(2,2,figsize=(7.4,8.2),subplot_kw={'projection':'polar'})
        fig.subplots_adjust(left=.13,right=.88,top=.86,bottom=.17,hspace=.83,wspace=.55)
        for ax,season,letter in zip(axes.flat,SEASONS,'abcd'):panel(ax,season,meta,zlow,zhigh,ticks,lang,letter)
        if lang=='cn':
            fig.suptitle('长沙四季气象扩散条件聚类',x=.5,y=.982,fontsize=13,fontweight='bold')
            fig.text(.5,.948,'2015.03-2025.02  |  10个站点  |  35,646条站点日记录',ha='center',fontsize=9)
            lines=['全时段统一 Z 分数；虚线圈表示全时段均值（Z = 0）。',
                   '|V10|：风矢量模；HBL：边界层高度；u10 / v10：东西 / 南北风分量。',
                   'C编号仅在本季节内有效，按边界层高度均值递增排列；括号为记录占比。']
        else:
            fig.suptitle('Seasonal meteorological regimes in Changsha',x=.5,y=.982,fontsize=12.5,fontweight='bold')
            fig.text(.5,.948,'March 2015-February 2025  |  10 sites  |  35,646 station-day records',ha='center',fontsize=9)
            lines=['Shared full-period z scores; dashed reference circle: z = 0.',
                   r'$|V_{10}|$: vector magnitude; $H_{\mathrm{BL}}$: boundary-layer height; $u_{10}$ / $v_{10}$: wind components.',
                   'Clusters are ordered by mean BLH within each season; parentheses show record fractions.']
        for y,line in zip([.077,.050,.023],lines):fig.text(.5,y,line,ha='center',va='center',fontsize=7.8)
        stem=figures/('长沙_分季节气象聚类雷达图_黑白' if lang=='cn' else 'Changsha_seasonal_meteorological_radar_BW')
        save(fig,stem,tiff=lang=='cn');plt.close(fig)
    for season in SEASONS:
        fig,ax=plt.subplots(figsize=(3.65,4.05),subplot_kw={'projection':'polar'})
        fig.subplots_adjust(left=.21,right=.80,top=.81,bottom=.28)
        panel(ax,season,meta,zlow,zhigh,ticks,'cn',single=True)
        fig.text(.5,.035,'全时段统一 Z 分数；虚线圈：Z = 0',ha='center',fontsize=7.5)
        save(fig,single/f'长沙_{season}_气象聚类雷达图');plt.close(fig)
    # Export the exact plotted values separately from the fitting transforms.
    plot_rows=[]
    for p in meta['profiles']:
        plot_rows.append({'season':p['season'],'cluster':p['cluster'],'n':p['n'],'fraction':p['fraction'],
                          **dict(zip([f'z_{c}' for c in DISPLAY],p['display_z']))})
    pd.DataFrame(plot_rows).to_csv(out/'雷达图作图数值.csv',index=False,encoding='utf-8-sig')
    meta['radar_axis_z_min']=float(zlow);meta['radar_axis_z_max']=float(zhigh)
    meta['radar_radius_shift']=float(-zlow)
    (out/'气象聚类元数据.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('RENDER_COMPLETE',str(figures),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['fit','render','all'],default='all')
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--bootstrap',type=int,default=30)
    a=parser.parse_args()
    if a.stage in ['fit','all']:fit(a.source,a.out,a.bootstrap)
    if a.stage in ['render','all']:render(a.out)

if __name__=='__main__':main()
