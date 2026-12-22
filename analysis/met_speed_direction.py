"""Corrected analysis: convert U/V first, then cluster WS, circular WD and BLH.

U/V are retained only as original source fields. They are not clustering inputs
and do not appear on any corrected figure axis.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import sys
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.analysis_libs').exists():sys.path.insert(0,str(ROOT/'.analysis_libs'))
import argparse,json,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.stats import circmean
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
from met_radar import ExactSilhouette,choose_k,day_blocks,resample_days,style,LINESTYLES,MARKERS,SEASONS,SEED,SOURCE

OUT=ROOT/'outputs'/'changsha_speed_direction_corrected_20261105'
SECTORS=['N','NE','E','SE','S','SW','W','NW']
SECTORS_CN=['北','东北','东','东南','南','西南','西','西北']
EN=['Spring','Summer','Autumn','Winter']

def encode(ws,wd,blh,direction_weight=1.0):
    ws=np.asarray(ws,float);wd=np.asarray(wd,float);blh=np.asarray(blh,float)
    valid=np.isfinite(wd)
    angles=np.deg2rad(np.where(valid,wd,0))
    circular=np.column_stack([np.sin(angles),np.cos(angles)])
    circular[~valid]=0
    cm=circular[valid].mean(axis=0)
    q=float(np.sqrt(circular[valid].var(axis=0,ddof=0).sum()))
    assert q>0 and ws.std()>0 and blh.std()>0
    # One common divisor preserves the unit-circle geometry. Each physical block
    # (WS, BLH, WD) has unit total variance in the reference sample.
    direction=(circular-cm)/q*np.sqrt(direction_weight)
    direction[~valid]=0
    return np.column_stack([(ws-ws.mean())/ws.std(),(blh-blh.mean())/blh.std(),direction]),{
        'WS_mean':float(ws.mean()),'WS_sd':float(ws.std()),'BLH_mean':float(blh.mean()),'BLH_sd':float(blh.std()),
        'direction_sin_cos_mean':cm.tolist(),'direction_common_divisor':q,'direction_weight':direction_weight}

def work(item):
    season,frame,repetitions=item
    with threadpool_limits(limits=1):
        frame=frame.reset_index(drop=True)
        x,scaling=encode(frame.Wind_speed,frame.Wind_from_deg,frame.Day_BLH)
        cache=ExactSilhouette(x)
        model,candidates=choose_k(x,cache,n_init=50)
        raw=model.predict(x)
        # Labels follow increasing BLH only within each season.
        order=np.argsort([frame.loc[raw==i,'Day_BLH'].mean() for i in range(model.n_clusters)])
        rank=np.empty(model.n_clusters,dtype=int);rank[order]=np.arange(1,model.n_clusters+1)
        labels=rank[raw]
        packs=day_blocks(frame);rng=np.random.default_rng(SEED+SEASONS.index(season)*1000)
        boots=[]
        for b in range(repetitions):
            ix=resample_days(packs,rng,7)
            counts=np.bincount(cache.inverse[ix],minlength=len(cache.unique))
            alt,rows=choose_k(x[ix],cache,n_init=20,seed=SEED+100+b,weights=counts)
            boots.append({'season':season,'replicate':b+1,'K':alt.n_clusters,'same_K':alt.n_clusters==model.n_clusters,
                          'ARI':float(adjusted_rand_score(labels,alt.predict(x))),'sample_n':len(ix)})
        sensitivity=[]
        for weight in [.5,2.0]:
            xx,sc=encode(frame.Wind_speed,frame.Wind_from_deg,frame.Day_BLH,weight)
            cc=ExactSilhouette(xx);alt,rows=choose_k(xx,cc,n_init=50)
            sensitivity.append({'season':season,'direction_weight':weight,'K':alt.n_clusters,
                                'ARI':float(adjusted_rand_score(labels,alt.predict(xx)))})
        bdf=pd.DataFrame(boots)
        summary={'season':season,'n':len(frame),'sites':int(frame.Site.nunique()),'K':model.n_clusters,
                 'silhouette':next(r['silhouette'] for r in candidates if r['selected']),
                 'same_K_fraction':float(bdf.same_K.mean()),'ARI_median':float(bdf.ARI.median()),
                 'ARI_p10':float(bdf.ARI.quantile(.1)),'scaling':scaling}
        print('SEASON_COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)
        return season,frame.source_excel_row.tolist(),labels.tolist(),summary,candidates,boots,sensitivity

def fit(source,out,repetitions):
    out.mkdir(parents=True,exist_ok=True)
    df=pd.read_excel(source);df.Date=pd.to_datetime(df.Date)
    assert len(df)==35646 and df.Site.nunique()==10 and not df.duplicated(['Site','Date']).any()
    assert np.isfinite(df[['Day_U10','Day_V10','Day_BLH']]).all().all() and df.Day_BLH.gt(0).all()
    df.insert(0,'source_excel_row',np.arange(2,len(df)+2))
    df['Wind_speed']=np.hypot(df.Day_U10,df.Day_V10)
    df['Wind_from_deg']=np.degrees(np.arctan2(-df.Day_U10,-df.Day_V10))%360
    df.loc[df.Wind_speed==0,'Wind_from_deg']=np.nan
    sectors=(np.floor(((df.Wind_from_deg+22.5)%360)/45)).astype('Int64')
    df['Wind_from_sector']=[SECTORS[int(x)] if pd.notna(x) else 'undefined' for x in sectors]
    # Confirm cardinal signs and wrap-around before any clustering.
    assert np.allclose(np.degrees(np.arctan2(-np.array([0,-1,0,1]),-np.array([-1,0,1,0])))%360,[0,90,180,270])
    xx,_=encode(np.array([1,2,3,4.]),np.array([359,1,179,181.]),np.array([100,200,300,400.]))
    assert np.linalg.norm(xx[0,2:]-xx[1,2:])<np.linalg.norm(xx[0,2:]-xx[2,2:])
    df['Met_cluster']=0
    columns=['source_excel_row','Date','Site','custom_year','get_season','Wind_speed','Wind_from_deg','Day_BLH']
    summaries=[];candidates=[];boots=[];sensitivity=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        fs=[pool.submit(work,(s,df.loc[df.get_season==s,columns].copy(),repetitions)) for s in SEASONS]
        for f in as_completed(fs):
            season,ids,labels,summary,c,b,ss=f.result()
            df.loc[np.asarray(ids)-2,'Met_cluster']=labels
            summaries.append(summary);candidates.extend(dict(season=season,**r) for r in c)
            boots.extend(b);sensitivity.extend(ss)
    summaries.sort(key=lambda r:SEASONS.index(r['season']))
    profiles=[]
    for season in SEASONS:
        part=df[df.get_season==season]
        for c,g in part.groupby('Met_cluster'):
            radians=np.deg2rad(g.Wind_from_deg.dropna().to_numpy())
            wd=float(np.rad2deg(circmean(radians))%360)
            resultant=float(np.hypot(np.sin(radians).mean(),np.cos(radians).mean()))
            freq=g.Wind_from_sector.value_counts(normalize=True)
            profiles.append({'season':season,'cluster':int(c),'n':len(g),'fraction':len(g)/len(part),
                             'WS_mean':float(g.Wind_speed.mean()),'WD_circular_mean':wd,
                             'BLH_mean':float(g.Day_BLH.mean()),'direction_resultant_length':resultant,
                             'dominant_direction':freq.reindex(SECTORS,fill_value=0).idxmax(),
                             'n_sites':int(g.Site.nunique()),
                             **{f'p_{s}':float(freq.get(s,0)) for s in SECTORS}})
    assert df.Met_cluster.gt(0).all() and len(df)==35646
    df.to_csv(out/'长沙全部站点_风速风向转换及聚类.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.17g')
    pd.DataFrame(profiles).to_csv(out/'类别中心_实际风速方位及边界层.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(candidates).to_csv(out/'类别数比较.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(boots).to_csv(out/'日期块稳定性.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sensitivity).to_csv(out/'风向权重敏感性.csv',index=False,encoding='utf-8-sig')
    df.groupby(['get_season','Site','Met_cluster']).size().rename('n').to_csv(out/'全部站点纳入核对.csv',encoding='utf-8-sig')
    meta={'city':'长沙','record_n':len(df),'station_n':int(df.Site.nunique()),'source':str(source),
          'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'physical_inputs':['Wind_speed','Wind_from_deg','Day_BLH'],
          'numerical_encoding':['z(WS)','z(BLH)','centered sin(WD)/q','centered cos(WD)/q'],
          'encoding_note':'WD is encoded on a circle with a common scalar q; these are unit-direction encodings, not U/V wind components.',
          'direction_weight':1,'WS_scale':float(df.Wind_speed.max()),'BLH_scale':float(df.Day_BLH.max()),
          'bootstrap_n':repetitions,'bootstrap_block_days':7,'main_n_init':50,'bootstrap_n_init':20,
          'zero_vector_n':int(df.Wind_speed.eq(0).sum()),'summaries':summaries,'profiles':profiles,'sensitivity':sensitivity}
    (out/'修正版分析元数据.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FIT_COMPLETE',str(out),flush=True)

def save(fig,stem,tiff=False):
    fig.savefig(str(stem)+'.png',dpi=600)
    fig.savefig(str(stem)+'.pdf',metadata={'Title':stem.name,'Author':''})
    fig.savefig(str(stem)+'.svg')
    if tiff:
        from PIL import Image
        with Image.open(str(stem)+'.png') as im:im.convert('L').save(str(stem)+'.tif',compression='tiff_lzw',dpi=(600,600))

def polar_panel(ax,season,meta,lang,letter):
    rows=[r for r in meta['profiles'] if r['season']==season]
    summary=next(r for r in meta['summaries'] if r['season']==season)
    radius=meta['polar_radius_max']
    ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
    ax.set_xticks(np.arange(8)*np.pi/4,labels=SECTORS_CN if lang=='cn' else SECTORS,fontsize=9)
    ax.set_ylim(0,radius);ax.set_yticks(np.arange(1,radius+.01,1))
    ax.set_rlabel_position(67.5);ax.tick_params(axis='y',labelsize=7,colors='0.4')
    ax.grid(color='0.82',linewidth=.55);ax.spines['polar'].set_color('0.6')
    for i,r in enumerate(rows):
        if r['direction_resultant_length']<.2:
            # Do not turn an unrepresentative circular mean into a single bearing.
            message=(f'C{r["cluster"]}：来向分散\nR = {r["direction_resultant_length"]:.2f}' if lang=='cn'
                     else f'C{r["cluster"]}: dispersed directions\nR = {r["direction_resultant_length"]:.2f}')
            ax.text(.5,.58,message,transform=ax.transAxes,ha='center',va='center',fontsize=7.8,
                    bbox={'facecolor':'white','edgecolor':'0.65','linewidth':.5,'pad':3},zorder=10)
            continue
        angle=np.deg2rad(r['WD_circular_mean']);ws=r['WS_mean']
        ax.plot([angle,angle],[0,ws],color='black',linestyle=LINESTYLES[i],linewidth=1.15)
        ax.plot(angle,ws,marker=MARKERS[i],markerfacecolor='white',markeredgecolor='black',markersize=5)
        ax.annotate(f'C{r["cluster"]}',xy=(angle,ws),xytext=(6,6),textcoords='offset points',fontsize=8)
    # Original physical values, rather than additional encoded axes, explain BLH.
    texts=[f'C{r["cluster"]}  {r["fraction"]:.1%} | WS {r["WS_mean"]:.2f} | BLH {r["BLH_mean"]:.0f} m | R {r["direction_resultant_length"]:.2f}' for r in rows]
    y=-.18
    for i,t in enumerate(texts):
        ax.text(.5,y-i*.09,t,transform=ax.transAxes,ha='center',va='top',fontsize=8)
    title=season if lang=='cn' else EN[SEASONS.index(season)]
    ax.text(-.14,1.18,f'({letter})  {title}',transform=ax.transAxes,fontweight='bold',fontsize=11)
    ax.text(-.14,1.08,f'n = {summary["n"]:,}; K = {summary["K"]}',transform=ax.transAxes,fontsize=8)

def radar_panel(ax,season,meta,lang,letter):
    rows=[r for r in meta['profiles'] if r['season']==season]
    angles=np.arange(10)*2*np.pi/10;closed=np.r_[angles,angles[0]]
    ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
    ax.set_ylim(0,1);ax.set_yticks([.2,.4,.6,.8,1.0],labels=['0.2','0.4','0.6','0.8','1.0'])
    ax.set_rlabel_position(83);ax.tick_params(axis='y',labelsize=6.5,colors='0.4')
    names=([f'合成风速\n/ {meta["WS_scale"]:.2f} m/s',f'边界层高度\n/ {meta["BLH_scale"]:.0f} m']+SECTORS_CN) if lang=='cn' else ([f'Wind speed\n/ {meta["WS_scale"]:.2f} m/s',f'BLH\n/ {meta["BLH_scale"]:.0f} m']+SECTORS)
    ax.set_xticks(angles,labels=names,fontsize=8);ax.tick_params(axis='x',pad=7)
    ax.grid(color='0.82',linewidth=.55);ax.spines['polar'].set_color('0.6')
    for i,r in enumerate(rows):
        values=np.r_[r['WS_mean']/meta['WS_scale'],r['BLH_mean']/meta['BLH_scale'],[r[f'p_{s}'] for s in SECTORS]]
        ax.plot(closed,np.r_[values,values[0]],color='black',linestyle=LINESTYLES[i],marker=MARKERS[i],
                markerfacecolor='white',markersize=3.3,markeredgewidth=.7,label=f'C{r["cluster"]} ({r["fraction"]:.1%})')
    handles,labels=ax.get_legend_handles_labels();n=len(rows)
    order=list(range(0,n,2))+list(range(1,n,2)) if n>2 else list(range(n))
    ax.legend([handles[i] for i in order],[labels[i] for i in order],loc='upper center',bbox_to_anchor=(.5,-.18),
              ncol=2 if n>2 else n,frameon=False,fontsize=7.5,handlelength=2)
    title=season if lang=='cn' else EN[SEASONS.index(season)]
    ax.text(-.14,1.2,f'({letter})  {title}',transform=ax.transAxes,fontweight='bold',fontsize=11)

def render(out):
    meta=json.loads((out/'修正版分析元数据.json').read_text(encoding='utf-8'))
    meta['polar_radius_max']=max(4,float(np.ceil(max(r['WS_mean'] for r in meta['profiles'])+.2)))
    style();figures=out/'修正版图件';figures.mkdir(exist_ok=True)
    for lang in ['cn','en']:
        for kind in ['polar','radar']:
            fig,axes=plt.subplots(2,2,figsize=(7.6,8.8),subplot_kw={'projection':'polar'})
            fig.subplots_adjust(left=.12,right=.89,top=.86,bottom=.17,wspace=.55,hspace=.98 if kind=='polar' else .83)
            for ax,season,letter in zip(axes.flat,SEASONS,'abcd'):
                (polar_panel if kind=='polar' else radar_panel)(ax,season,meta,lang,letter)
            if lang=='cn':
                title='长沙四季气象聚类：实际风向与风速' if kind=='polar' else '长沙四季气象聚类：风速、边界层与来向分布'
                subtitle='方位为来向，半径为合成风速（m/s）；BLH为边界层高度；R较低的类不画单一风向。' if kind=='polar' else '前两轴按全时段最大值归一化；八方位轴表示各类中的来向记录比例。'
                footer='仅使用转换后的风速、圆周风向及BLH聚类；长沙10站全部35,646条记录参与。'
                stem='长沙_实际方位风速_气象聚类图' if kind=='polar' else '长沙_风速风向边界层_特征雷达图'
            else:
                title='Changsha seasonal regimes: wind direction and speed' if kind=='polar' else 'Changsha seasonal regimes: speed, BLH and wind sectors'
                subtitle='Bearing: FROM direction; radius: wind speed (m/s); no single bearing is plotted for low-R clusters.' if kind=='polar' else 'WS and BLH: normalized by full-period maxima; eight wind-sector axes: within-cluster frequencies.'
                footer='Clustering uses converted speed, circular direction and BLH; all 35,646 records from 10 sites are retained.'
                stem='Changsha_wind_direction_speed_regimes' if kind=='polar' else 'Changsha_WS_WD_BLH_feature_radar'
            fig.suptitle(title,y=.98,fontsize=12,fontweight='bold')
            fig.text(.5,.942,subtitle,ha='center',fontsize=7.8)
            fig.text(.5,.055,footer,ha='center',fontsize=7.5)
            note='C编号按季节内平均BLH递增排列；各季同编号不代表同一类别。' if lang=='cn' else 'Cluster numbers are season-specific and ordered by mean BLH; labels are not matched across seasons.'
            fig.text(.5,.027,note,ha='center',fontsize=7.4)
            save(fig,figures/stem,tiff=lang=='cn');plt.close(fig)
    meta['polar_display_rule']='A single circular-mean bearing is not drawn when resultant length R < 0.2; speed, BLH and R remain listed. This is a display rule, not data exclusion.'
    (out/'修正版分析元数据.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('RENDER_COMPLETE',str(figures),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['fit','render','all'],default='all')
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--bootstrap',type=int,default=30)
    a=p.parse_args()
    if a.stage in ['fit','all']:fit(a.source,a.out,a.bootstrap)
    if a.stage in ['render','all']:render(a.out)
if __name__=='__main__':main()
