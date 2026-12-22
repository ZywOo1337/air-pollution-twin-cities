"""Publish verified Changsha K-means labels without refitting or averaging sites."""
from pathlib import Path
import argparse,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.analysis_libs').exists():sys.path.insert(0,str(ROOT/'.analysis_libs'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from PIL import Image
from met_benchmark_common import style,SEASONS,MARKERS

BASE=ROOT/'outputs'/'changsha_clustering_benchmark_20261105'
OUT=ROOT/'outputs'/'changsha_kmeans_for_advisor_annotated_20261106'
PDF_NAME='长沙_Kmeans分季节聚类_导师汇报_标注版.pdf'
DATA_FILE=BASE/'长沙全部站点_三方法逐条结果.csv'
META_FILE=BASE/'比较分析元数据.json'
PROFILE_FILE=BASE/'原尺度类别中心与占比.csv'
SECTORS=['N','NE','E','SE','S','SW','W','NW']
BEARINGS=['北','东北','东','东南','南','西南','西','西北']
FILLS=['white','0.78','0.48']
OVERVIEW_COLORS=('#0072B2','#D55E00','#008267')
LINES=['solid','--',':']
HATCHES=['','///','..']
CODES=dict(zip(SEASONS,['SPR','SUM','AUT','WIN']))
DESCRIPTIONS={
    ('春季',1):'偏北来向、较弱风、较低BLH',
    ('春季',2):'东南至南来向、较弱风、中等BLH',
    ('春季',3):'较强风、较高BLH，北向为主并含南向',
    ('夏季',1):'来向分散、较弱风、较低BLH',
    ('夏季',2):'南向为主、较强风、较高BLH',
    ('秋季',1):'偏北来向、较弱风、较低BLH',
    ('秋季',2):'东至东南来向为主、较弱风、中等BLH',
    ('秋季',3):'北向集中、较强风、较高BLH',
    ('冬季',1):'东南来向为主、较弱风、较低BLH',
    ('冬季',2):'偏北来向、较弱风、较低BLH',
    ('冬季',3):'北向集中、较强风、较高BLH',
}
SHORT_NAMES={
    '春季':['偏北较弱风','东南至南较弱风','较强风、较高边界层'],
    '夏季':['较弱风、来向分散','偏南较强风'],
    '秋季':['偏北较弱风','东至东南较弱风','偏北较强风'],
    '冬季':['东南较弱风','偏北较弱风','偏北较强风'],
}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def legend_handles(colors=None):
    colors=colors if colors is not None else ('black',)*3
    return [Line2D([0],[0],color=colors[i],marker=MARKERS[i],markerfacecolor='white',
                   linestyle=LINES[i],markersize=4.5,label=f'C{i+1} 第{i+1}类') for i in range(3)]

def class_legend(ax,season,rows,where='below'):
    handles=[]
    for _,r in rows.iterrows():
        c=int(r.cluster)
        handles.append(Line2D([0],[0],color='black',marker=MARKERS[c-1],markerfacecolor='white',
                       linestyle=LINES[c-1],markersize=3.8,
                       label=f'C{c} {SHORT_NAMES[season][c-1]}  {r.fraction:.1%}'))
    options={'handles':handles,'ncol':1,'fontsize':7.4,'handlelength':2.2,'labelspacing':.42,
             'title':'气象类别（占本季记录比例）','title_fontsize':7.3}
    if where=='below':
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,**options)
    else:
        ax.legend(loc='upper left',frameon=True,facecolor='white',framealpha=.95,edgecolor='none',borderpad=.45,**options)

def footer(fig,lines,ys=None):
    if ys is None:ys=np.linspace(.132,.027,len(lines))
    for y,line in zip(ys,lines):fig.text(.5,y,line,ha='center',fontsize=7.3)

def top(fig,title,subtitle,colors=None):
    fig.suptitle(title,x=.5,y=.987,fontsize=13,fontweight='bold')
    height=fig.get_size_inches()[1]
    fig.text(.5,.987-.32/height,subtitle,ha='center',fontsize=8,color='0.28')
    fig.legend(handles=legend_handles(colors),loc='upper center',bbox_to_anchor=(.5,.987-.52/height),
               ncol=3,frameon=False,handlelength=2.5,columnspacing=2.4,fontsize=8.5)

def finish(fig,pdf,stem):
    folder=OUT/'图件';folder.mkdir(exist_ok=True)
    path=folder/stem
    fig.savefig(str(path)+'.png',dpi=600)
    fig.savefig(str(path)+'.svg')
    with Image.open(str(path)+'.png') as im:
        im.convert('L').save(str(path)+'.tif',compression='tiff_lzw',dpi=(600,600))
    pdf.savefig(fig)
    plt.close(fig)

def no_top_right(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=7,length=3,width=.6)

def data_and_profiles():
    meta=json.loads(META_FILE.read_text(encoding='utf-8'))
    source=Path(meta['source'])
    data=pd.read_csv(DATA_FILE,float_precision='round_trip')
    if source.exists():
        assert digest(source)==meta['source_sha256']
        raw=pd.read_excel(source)
        view=data[raw.columns].copy();view.Date=pd.to_datetime(view.Date)
        pd.testing.assert_frame_equal(raw,view,check_dtype=False,rtol=1e-12,atol=1e-12)
    else:
        print('Original Excel unavailable: drawing supplied labeled snapshot; original-field verification skipped.',flush=True)
    assert len(data)==35646 and data.Site.nunique()==10
    assert data.source_excel_row.tolist()==list(range(2,35648))
    assert not data.duplicated(['Site','Date']).any()
    assert (data['K-means_label']==data.Met_cluster).all()
    np.testing.assert_allclose(data.Wind_speed,np.hypot(data.Day_U10,data.Day_V10),rtol=1e-12)
    np.testing.assert_allclose(data.Wind_from_deg,np.degrees(np.arctan2(-data.Day_U10,-data.Day_V10))%360,rtol=1e-12)
    result=data.drop(columns=['Met_cluster','CLASSIX_label','HDBSCAN_label'],errors='ignore').rename(columns={'K-means_label':'Kmeans_cluster'})
    result['Regime_code']=[f'{CODES[s]}-C{int(c)}' for s,c in zip(result.get_season,result.Kmeans_cluster)]
    result['Regime_description']=[DESCRIPTIONS[(s,int(c))] for s,c in zip(result.get_season,result.Kmeans_cluster)]
    derived_sector=np.asarray(SECTORS)[np.floor(((result.Wind_from_deg.to_numpy()+22.5)%360)/45).astype(int)]
    assert np.array_equal(derived_sector,result.Wind_from_sector.to_numpy())
    result.to_csv(OUT/'长沙全部站点_Kmeans聚类结果.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    profiles=[]
    for season in SEASONS:
        part=result[result.get_season==season]
        for c,g in part.groupby('Kmeans_cluster'):
            a=np.deg2rad(g.Wind_from_deg.to_numpy());sn=np.sin(a).mean();cs=np.cos(a).mean()
            row={'season':season,'cluster':int(c),'code':f'{CODES[season]}-C{c}','description':DESCRIPTIONS[(season,int(c))],
                 'n':len(g),'fraction':len(g)/len(part),'site_n':int(g.Site.nunique()),'date_n':int(g.Date.nunique()),
                 'WS_mean':float(g.Wind_speed.mean()),'BLH_mean':float(g.Day_BLH.mean()),
                 'WD_circular_mean_deg':float(np.degrees(np.arctan2(sn,cs))%360),'direction_R':float(np.hypot(sn,cs))}
            for col,prefix in [('Wind_speed','WS'),('Day_BLH','BLH')]:
                for q,name in [(0,'min'),(.25,'q25'),(.5,'median'),(.75,'q75'),(1,'max')]:row[f'{prefix}_{name}']=float(g[col].quantile(q))
            for sector in SECTORS:row['p_'+sector]=float(g.Wind_from_sector.eq(sector).mean())
            assert np.isclose(sum(row['p_'+s] for s in SECTORS),1)
            profiles.append(row)
    profiles=pd.DataFrame(profiles)
    profiles.to_csv(OUT/'类别特征与占比.csv',index=False,encoding='utf-8-sig')
    expected=pd.read_csv(PROFILE_FILE)
    expected=expected[expected.method=='K-means'].reset_index(drop=True)
    for col in ['n','fraction','WS_mean','BLH_mean','direction_R']:
        np.testing.assert_allclose(profiles[col],expected[col],rtol=1e-12)
    counts=result.groupby(['get_season','Site','Kmeans_cluster'],sort=False).size().rename('n').reset_index()
    counts.to_csv(OUT/'全部站点纳入与类别计数.csv',index=False,encoding='utf-8-sig')
    assert counts.n.sum()==len(result)
    chosen=[{k:v for k,v in r.items() if k not in ['common_coverage','silhouette_common','label_column','stability_same_K_fraction']}
            for r in meta['selected'] if r['method']=='K-means']
    for row in chosen:
        p=result[result.get_season==row['season']]
        assert p.Kmeans_cluster.nunique()==row['K'] and (p.Kmeans_cluster>=1).all()
        assert p.Site.nunique()==10
    pd.DataFrame(chosen).to_csv(OUT/'季节模型指标.csv',index=False,encoding='utf-8-sig')
    for filename in ['全部候选参数.csv','日期块子抽样稳定性.csv']:
        candidate=DATA_FILE.parent/filename
        if candidate.exists():
            frame=pd.read_csv(candidate)
            frame[frame.method=='K-means'].to_csv(OUT/('Kmeans_'+filename),index=False,encoding='utf-8-sig')
    meta2={'source':str(source),'source_sha256':meta['source_sha256'],'date_start':result.Date.min(),'date_end':result.Date.max(),
           'n_records':len(result),'n_sites':int(result.Site.nunique()),'physical_inputs':meta['physical_inputs'],
           'all_station_records_retained':True,'no_station_averaging':True,'labels_reused_without_refit':True,
           'selected_models':chosen,'season_scaling':meta['season_scaling'],'versions':meta['versions'],
           'wind_speed_max':float(result.Wind_speed.max()),'BLH_max':float(result.Day_BLH.max()),
           'figures':{'profile_box_whiskers':'min/max; box Q1/Q3; line median; diamond mean',
                      'wind_frequencies_denominator':'all station-day records in each cluster',
                      'scatter_each_figure_n':len(result),'scatter_jitter':False,
                      'radar':'cluster means/full-period maxima for WS/BLH; eight within-cluster sector fractions'}}
    (OUT/'分析与制图元数据.json').write_text(json.dumps(meta2,ensure_ascii=False,indent=2),encoding='utf-8')
    return result,profiles,meta2

def overview_figure(data,profiles,palette=None):
    colors=palette if palette is not None else ('black',)*3
    bar_fills=FILLS
    box_fills=FILLS
    if palette is not None:
        rgb=[matplotlib.colors.to_rgb(color) for color in palette]
        bar_fills=[tuple(.27+.73*channel for channel in color) for color in rgb]
        box_fills=[tuple(.74+.26*channel for channel in color) for color in rgb]
    fig=plt.figure(figsize=(8.27,11.7))
    top(fig,'长沙分季节气象聚类：类别特征与占比','K-means（K均值聚类）| 气象分型，非污染等级 | 2015.03-2025.02',colors=colors)
    grid=fig.add_gridspec(4,4,left=.09,right=.97,top=.851,bottom=.17,hspace=.68,wspace=.52,width_ratios=[1.25,1.85,1.85,1.7])
    headers=['各类占本季的比例','合成风速 / (m/s)','边界层高度 / m','各方位占本类的比例']
    for si,season in enumerate(SEASONS):
        part=data[data.get_season==season];rows=profiles[profiles.season==season];k=len(rows)
        axes=[fig.add_subplot(grid[si,j],projection='polar' if j==3 else None) for j in range(4)]
        for j,ax in enumerate(axes):
            if si==0:fig.text((ax.get_position().x0+ax.get_position().x1)/2,.887,headers[j],ha='center',fontsize=8.5,fontweight='bold')
        fig.text(.09,axes[0].get_position().y1+.017,f'({"abcd"[si]}) {season}   {len(part):,}条站点日记录   分{k}类',fontsize=9.2,fontweight='bold')
        ax=axes[0]
        for _,r in rows.iterrows():
            c=int(r.cluster);ax.barh(c,r.fraction,height=.48,color=bar_fills[c-1],edgecolor=colors[c-1],hatch=HATCHES[c-1],linewidth=.7)
            ax.text(r.fraction+.035,c,f'{r.fraction:.1%}',va='center',fontsize=7.3)
            ax.text(.015,c-.35,SHORT_NAMES[season][c-1],va='bottom',fontsize=6.2)
        ax.set_xlim(0,1.03);ax.set_xticks([0,.5,1]);ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_yticks(range(1,k+1),labels=[f'C{i}' for i in range(1,k+1)])
        ax.set_ylim(k+.6,.4);no_top_right(ax);ax.grid(axis='x',color='0.91',linewidth=.5);ax.set_axisbelow(True)
        for j,(col,xmax,ticks) in enumerate([('Wind_speed',9,[0,3,6,9]),('Day_BLH',1400,[0,600,1200])],1):
            ax=axes[j]
            series=[part.loc[part.Kmeans_cluster==c,col].to_numpy() for c in range(1,k+1)]
            box=ax.boxplot(series,orientation='horizontal',positions=range(1,k+1),widths=.48,whis=(0,100),showfliers=False,
                           patch_artist=True,showmeans=True,manage_ticks=False,
                           medianprops={'color':'black','linewidth':1.1},whiskerprops={'color':'black','linewidth':.65},
                           capprops={'color':'black','linewidth':.65},meanprops={'marker':'D','markerfacecolor':'white','markeredgecolor':'black','markersize':3})
            for c,patch in enumerate(box['boxes']):patch.set(facecolor=box_fills[c],edgecolor=colors[c],linewidth=.7)
            ax.set_xlim(0,xmax);ax.set_xticks(ticks);ax.set_yticks([]);ax.set_ylim(k+.6,.4)
            no_top_right(ax);ax.grid(axis='x',color='0.91',linewidth=.5);ax.set_axisbelow(True)
        ax=axes[3];theta=np.arange(8)*np.pi/4;closed=np.r_[theta,theta[0]]
        ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
        ax.set_xticks(theta,labels=BEARINGS,fontsize=6.9);ax.tick_params(axis='x',pad=1)
        ax.set_ylim(0,1);ax.set_yticks([.5,1],labels=['50%','100%']);ax.tick_params(axis='y',labelsize=5.4,colors='0.4')
        ax.set_rlabel_position(67.5);ax.grid(color='0.83',linewidth=.45);ax.spines['polar'].set_color('0.6')
        for _,r in rows.iterrows():
            c=int(r.cluster);values=np.array([r['p_'+s] for s in SECTORS])
            ax.plot(closed,np.r_[values,values[0]],color=colors[c-1],linestyle=LINES[c-1],marker=MARKERS[c-1],
                    markerfacecolor='white',markeredgewidth=.6,markersize=2.5,linewidth=1.15 if palette is not None else .9)
    footer(fig,[
        'C1/C2/C3为本季气象类别编号，跨季不直接对应；强弱、高低均为本季内相对描述。',
        '一条站点日记录 = 一个站点一天的数据；全部10站、35,646条记录纳入，未做站点平均。',
        '箱体 = 中间50%记录（第25%-75%）；箱内线 = 中位数；菱形 = 均值；须端点 = 最小/最大值。',
        '条形百分比 = 该类记录数 / 本季记录数；方位百分比 = 该方位记录数 / 本类记录数。',
        '方位表示风从哪里吹来；例如“北”表示从北方吹来的风；每类的八方位比例合计100%。'])
    return fig

def feature_figure(data,profiles,pdf):
    finish(overview_figure(data,profiles),pdf,'01_四季类别特征与占比')

def polar_figure(data,profiles,pdf):
    fig,axes=plt.subplots(2,2,figsize=(8.27,11.7),subplot_kw={'projection':'polar'})
    top(fig,'长沙分季节气象聚类：风向与风速分布','角度：风从哪里吹来；离圆心越远，合成风速越大（m/s）')
    fig.subplots_adjust(left=.10,right=.90,top=.83,bottom=.25,wspace=.48,hspace=.80)
    plotted=0
    for ax,season,letter in zip(axes.flat,SEASONS,'abcd'):
        part=data[data.get_season==season];rows=profiles[profiles.season==season]
        ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
        ax.set_xticks(np.arange(8)*np.pi/4,labels=BEARINGS,fontsize=8)
        ax.set_ylim(0,9);ax.set_yticks([3,6,9]);ax.set_rlabel_position(67.5);ax.tick_params(axis='y',labelsize=7,colors='0.35')
        ax.grid(color='0.82',linewidth=.5);ax.spines['polar'].set_color('0.6')
        for c,g in part.groupby('Kmeans_cluster'):
            ax.scatter(np.deg2rad(g.Wind_from_deg),g.Wind_speed,s=7,marker=MARKERS[int(c)-1],facecolors='none',
                       edgecolors='black',linewidths=.3,alpha=.13,rasterized=True);plotted+=len(g)
        ax.text(-.13,1.15,f'({letter}) {season}   {len(part):,}条记录，{len(rows)}类',transform=ax.transAxes,fontsize=9,fontweight='bold')
        class_legend(ax,season,rows)
    assert plotted==len(data)
    footer(fig,[
        '小符号 = 一条站点日记录（某站某天）；图例百分比 = 该类记录数 / 本季全部记录数。',
        'C为气象类别编号，非污染等级，各季独立编号；“北”表示风从北方吹来，不是吹向北方。',
        '聚类同时使用风速、风向和边界层高度；本图只显示风速与风向，未显示边界层高度。',
        '全部35,646条记录绘出，重合点不抖动；墨色深浅受重叠影响，不表示概率密度。',
        '夏季第1类来向分散；春季第3类以北向为主，同时含南向记录；强弱均为季节内相对描述。'])
    finish(fig,pdf,'02_全部站点风速风向极坐标分布')

def scatter_figure(data,profiles,pdf):
    fig,axes=plt.subplots(2,2,figsize=(8.27,10.5),sharex=True,sharey=True)
    top(fig,'长沙分季节气象聚类：风速与边界层高度','小符号：某站某天的一条记录 | 大符号：该类别的平均风速与平均边界层高度')
    fig.subplots_adjust(left=.10,right=.97,top=.84,bottom=.20,wspace=.20,hspace=.35)
    plotted=0
    for ax,season,letter in zip(axes.flat,SEASONS,'abcd'):
        part=data[data.get_season==season];rows=profiles[profiles.season==season]
        for c,g in part.groupby('Kmeans_cluster'):
            ci=int(c)-1
            ax.scatter(g.Wind_speed,g.Day_BLH,s=8,facecolors='none',edgecolors='black',marker=MARKERS[ci],
                       linewidths=.3,alpha=.14,rasterized=True);plotted+=len(g)
            wx,bh=g.Wind_speed.mean(),g.Day_BLH.mean()
            ax.plot(wx,bh,marker=MARKERS[ci],markerfacecolor='white',markeredgecolor='black',markersize=6)
            ax.annotate(f'C{c}',(wx,bh),xytext=(-6,-12) if ci==0 else (5,8+ci*2),textcoords='offset points',
                        ha='right' if ci==0 else 'left',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','pad':.5})
        ax.set_title(f'({letter}) {season}   {len(part):,}条记录，{len(rows)}类',loc='left',fontsize=9.2,fontweight='bold',pad=7)
        class_legend(ax,season,rows,where='inside')
        ax.set_xlim(0,9);ax.set_ylim(0,1400);ax.set_xticks([0,3,6,9]);ax.set_yticks([0,400,800,1200])
        ax.set_xlabel('合成风速 / (m/s)',fontsize=9)
        no_top_right(ax);ax.grid(color='0.90',linewidth=.5);ax.set_axisbelow(True)
        ax.tick_params(labelbottom=True)
    for ax in axes[:,0]:ax.set_ylabel('边界层高度 / m',fontsize=9)
    assert plotted==len(data)
    footer(fig,[
        'C1/C2/C3是本季气象类别，非污染等级；图例百分比 = 该类记录数 / 本季全部记录数。',
        '聚类同时使用风速、风向和边界层高度；本图只显示风速与边界层高度，未显示风向。',
        '两类在这张图上重叠，仍可能有不同风向；不能只凭本图判断聚类是否合理。',
        '全部10站、35,646条记录绘出，未平均、未去重、未抖动；较强/较弱均为季节内相对描述。',
        '各季独立编号；大符号为类别均值，小符号保留各类内部差异；气象分型不直接证明污染成因。'])
    finish(fig,pdf,'03_全部站点风速与边界层高度分布')

def radar_figure(data,profiles,meta,pdf):
    fig,axes=plt.subplots(2,2,figsize=(8.27,11.7),subplot_kw={'projection':'polar'})
    top(fig,'长沙分季节气象聚类：特征雷达图','附图 | 风速、边界层高度为相对值；八方位为各类内部的来向比例')
    fig.subplots_adjust(left=.12,right=.88,top=.81,bottom=.27,wspace=.56,hspace=.80)
    theta=np.arange(10)*2*np.pi/10;closed=np.r_[theta,theta[0]]
    names=['合成风速\n相对值','边界层高度\n相对值']+[b+'向比例' for b in BEARINGS]
    for ax,season,letter in zip(axes.flat,SEASONS,'abcd'):
        rows=profiles[profiles.season==season]
        ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
        ax.set_xticks(theta,labels=names,fontsize=7.3);ax.tick_params(axis='x',pad=6)
        ax.set_ylim(0,1);ax.set_yticks([.25,.5,.75,1],labels=['0.25','0.50','0.75','1.00']);ax.set_rlabel_position(86)
        ax.tick_params(axis='y',labelsize=6,colors='0.4');ax.grid(color='0.82',linewidth=.5);ax.spines['polar'].set_color('0.6')
        for _,r in rows.iterrows():
            c=int(r.cluster);v=np.r_[r.WS_mean/meta['wind_speed_max'],r.BLH_mean/meta['BLH_max'],[r['p_'+s] for s in SECTORS]]
            ax.plot(closed,np.r_[v,v[0]],color='black',linestyle=LINES[c-1],marker=MARKERS[c-1],markerfacecolor='white',
                    markeredgewidth=.7,markersize=3,linewidth=1,label=f'C{c} ({r.fraction:.1%})')
        part=data[data.get_season==season]
        ax.text(-.18,1.27,f'({letter}) {season}   {len(part):,}条，{len(rows)}类',transform=ax.transAxes,fontsize=9,fontweight='bold')
        class_legend(ax,season,rows)
    footer(fig,[
        'C为本季气象类别编号；图例百分比为该类占本季的记录比例，各季同编号不直接对应。',
        f'风速/边界层相对值 = 该类均值 / 全时段最大值（分别为{meta["wind_speed_max"]:.2f} m/s、{meta["BLH_max"]:.0f} m）。',
        '前两轴的0.5 = 全时段最大值的一半；方位轴的0.5 = 本类50%的记录来自该方位。',
        '例如北向比例表示风从北方吹来的记录比例；每类八方位比例之和为1（即100%）。',
        '轴位置不是真实罗盘角度，轮廓面积不代表扩散能力；真实方位见第2页，原尺度分布见第1、3页。'])
    finish(fig,pdf,'04_四季气象类别特征雷达图')

def notes(profiles,meta):
    summary=meta['selected_models']
    table='\n'.join(f'| {r["season"]} | {int(profiles[profiles.season==r["season"]].n.sum()):,} | {r["K"]} | {r["silhouette_assigned"]:.3f} | {r["stability_ARI_median"]:.3f} |' for r in summary)
    centers='\n'.join(f'| {r.season} | C{int(r.cluster)} | {r.fraction:.1%} | {r.WS_mean:.2f} | {r.BLH_mean:.0f} | {r.description} |' for _,r in profiles.iterrows())
    text=f'''# 长沙K-means分季节气象聚类：方法与图注

长沙2015年3月1日至2025年2月28日的10站全部35,646条站点日记录均纳入，每条记录等权，不进行站点平均。输出是此前已核对的K-means结果的可视化，未重新改变标签。每季独立聚类，类别编号按该季平均边界层高度（BLH）从低到高排列；跨季同编号不代表同一气象型。

## 方法

先由东西向分量u=Day_U10和南北向分量v=Day_V10转换：WS=sqrt(u²+v²)；气象来向WD=atan2(-u,-v)换算为度并映射至0-360°。0°为北，90°为东，180°为南，270°为西。当前数据没有零风矢量。若Day字段是时间平均分量，WS为该平均风矢量的模，不等于逐小时标量风速的均值，时间统计口径仍需确认。

输入物理量为WS、WD、BLH，不直接使用原u/v分量作为聚类输入。风向使用sin/cos圆周编码以处理0°与360°相邻关系。季节内将WS、BLH分别标准化；sin/cos共同中心化并除以同一q=sqrt(var(sin WD)+var(cos WD))，使方向块总方差为1，与WS和BLH各自的参考方差相当。最终用四个数值坐标表示三个物理量。

采用K-means++初始化，随机种子20261105，每个K进行50次初始化，最大迭代500，tol=1e-4。候选K=2-8，以全体站点日记录上的精确平均轮廓系数选择K。评价保留重复记录频数。类别数不因本次出图而调整。

| 季节 | 记录数 | K | 平均轮廓系数 | 固定K子抽样ARI中位数 |
|---|---:|---:|---:|---:|
{table}

稳定性采用每季30次约80%的七日日历块无放回子抽样，同一天全部站点联合取样，限制在各研究年季节内部；保持原季节编码与已选K重新拟合。ARI是主模型与子样本模型对相同被抽中原始记录的划分一致性，四季30次均有效。K固定，因此不能将同K率100%解释为自动选择K的确定性。本轮口径不与此前有放回且重新选择K的试验混用。

## 类别的描述性特征

风速与BLH为原尺度算术均值。“较强/较弱”“较高/较低”均为季节内相对描述，没有用绝对风力等级命名。

| 季节 | 类别 | 占比 | WS / (m/s) | BLH / m | 描述 |
|---|---|---:|---:|---:|---|
{centers}

夏季C1来向圆集中度R约0.11，不能仅根据圆均值将其命名为偏东风型。春季C3北向约73%、南向约20%，不宜称为稳定单一北风型。其余方向描述结合完整八方位频率与R判读。圆均值不用于低R类别的单一方向箭头。

## 可直接使用的图注

**图1 长沙四季气象类别的组成、合成风速、边界层高度和来向分布。** 各季分别采用K-means聚类，全部10站记录按站点日等权纳入。条形表示各类占该季记录的比例；箱体为第25-75百分位数，中线为中位数，菱形为均值，须线为最小值和最大值，未进行离群值剔除。极坐标折线表示各类别内部八个来向扇区的频率，分母为该类记录数。北向扇区跨越0°，各扇区宽45°。类别编号仅在季节内有效。

**图2 长沙四季气象类别在来向-合成风速空间中的分布。** 方位为气象来向，径向坐标为WS，不同符号区分类别。全部35,646条站点日记录均绘出，重合点保持原位，无去重、抽样或随机抖动。该图为同一WS、圆周WD、BLH聚类的二维投影，不是重新在两个变量上聚类。墨色浓度受重合和极坐标面积影响，不表示概率密度。

**图3 长沙四季气象类别在合成风速-边界层高度平面中的分布。** 全部记录均绘出；较大符号为等记录权重的类别均值。风向也参与聚类但未显示为坐标轴，因此二维重叠不能单独判定聚类失败。该图保留季节之间相同的原尺度坐标范围。

**图4 长沙四季气象类别的特征雷达图。** WS和BLH轴为类均值分别除以全时段观测最大值（{meta['wind_speed_max']:.2f} m/s与{meta['BLH_max']:.0f} m），八方位轴为该类别内部来向频率。径向范围统一为0-1，轴排列为类别特征，不代表真实罗盘角度；雷达面积不用于定量判断扩散能力。

## 范围与限制

九个站点共享一组气象序列，1342A使用另一组。按研究要求保留全部站点记录，重复频数是站点日权重，35,646条不等于同等数量的独立天气样本，单站缺测也会影响日期权重。结果属于季节内气象分型，当前轮廓系数约0.35-0.41，仍存在连续过渡；不能据此宣称天然类别、最佳算法或已证实污染机制。仅凭WS、WD、BLH不能命名为“高湿”或“干燥”型。

PM₂.₅、O₃及其他污染物不参与本轮聚类或调参。后续可在固定气象类别内比较PM₂.₅/O₃的分布和联合变化，再进入按时间验证的XGBoost与SHAP分析。O₃的统计口径、单位和相关污染阈值仍需确认后再用于超标及复合污染定义。

## 文件与复现

导师汇报PDF共4页；图件文件夹含600 dpi PNG、600 dpi灰度LZW TIFF及SVG，PDF字体已嵌入。散点云在PDF中高分辨率栅格化，文字与坐标保留矢量。所有图为黑白。CSV含全部原始字段及转换变量、Kmeans_cluster、Regime_code和描述；类别编号采用1开始，无未分配记录。模型指标、候选K与日期块稳定性记录单独提供。软件版本与参考缩放量见分析与制图元数据。

本次仅复用并可视化已验证标签，未重新拟合。完整包的复现目录包括共享模块、绘图脚本、依赖和带标签输入快照，可独立重画图组，见README。完整参数候选与固定K日期块稳定性数值也单独保留；此前方法比较结果包另含模型拟合代码。
'''
    (OUT/'方法与图注.md').write_text(text,encoding='utf-8')
    message='''老师您好，我已完成长沙数据的分季节气象聚类，采用K-means。全部10个站点共35,646条站点日记录均纳入，未做站点平均；先将U/V转换为合成风速和气象来向，再结合边界层高度进行聚类。

春、夏、秋、冬分别选择3、2、3、3类。图组依次展示类别特征及占比、全部记录的风速-来向分布、风速-BLH分布，以及补充雷达图。夏季弱风类的来向分散，春季强风类同时含北向和南向，因此暂用描述性气象名称。

目前结果是气象分型，下一步可比较各类PM₂.₅和O₃的分布及联合变化，再开展可解释预测分析。附件同时整理了类别统计、方法和图注，便于核对。
'''
    (OUT/'给导师的结果说明.txt').write_text(message,encoding='utf-8')

def main():
    global OUT,DATA_FILE,META_FILE,PROFILE_FILE
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    parser.add_argument('--color-overview',type=Path,metavar='LABELED_RESULTS',
                        help='Draw only the color overview from an existing labeled results directory.')
    parser.add_argument('--data',type=Path,default=DATA_FILE)
    parser.add_argument('--metadata',type=Path,default=META_FILE)
    parser.add_argument('--profile-reference',type=Path,default=PROFILE_FILE)
    args=parser.parse_args()
    style();plt.rcParams.update({'font.size':8,'hatch.linewidth':.5,'svg.fonttype':'path','pdf.fonttype':42})
    if args.color_overview is not None:
        source=args.color_overview
        data=pd.read_csv(source/'长沙全部站点_Kmeans聚类结果.csv',float_precision='round_trip',
                         usecols=['Site','get_season','Kmeans_cluster','Wind_speed','Day_BLH'])
        profiles=pd.read_csv(source/'类别特征与占比.csv',float_precision='round_trip')
        counts=data.groupby(['get_season','Kmeans_cluster']).size().to_dict()
        if len(data)!=35646 or data.Site.nunique()!=10 or counts!=profiles.set_index(['season','cluster']).n.to_dict():
            raise ValueError('The labeled records and seasonal cluster profiles do not match the Changsha overview.')
        destination=args.out if args.out is not None else source/'彩色图件'
        destination.mkdir(parents=True,exist_ok=True)
        stem=destination/'长沙_四季气象类别特征与占比_彩色版'
        fig=overview_figure(data,profiles,palette=OVERVIEW_COLORS)
        fig.savefig(stem.with_suffix('.png'),dpi=600)
        fig.savefig(stem.with_suffix('.pdf'),metadata={'Title':'长沙四季气象类别特征与占比（彩色版）'})
        plt.close(fig)
        print('COLOR_OVERVIEW_COMPLETE',destination,flush=True)
        return
    OUT=args.out if args.out is not None else OUT
    DATA_FILE=args.data;META_FILE=args.metadata;PROFILE_FILE=args.profile_reference
    OUT.mkdir(parents=True,exist_ok=True)
    data,profiles,meta=data_and_profiles()
    with PdfPages(OUT/PDF_NAME,metadata={'Title':'长沙K-means分季节气象聚类（图内释义标注版）','Author':'','Subject':'全部10站记录；风速、圆周风向和边界层高度'}) as pdf:
        feature_figure(data,profiles,pdf)
        polar_figure(data,profiles,pdf)
        scatter_figure(data,profiles,pdf)
        radar_figure(data,profiles,meta,pdf)
    notes(profiles,meta)
    print('ADVISOR_FIGURES_COMPLETE',str(OUT),flush=True)

if __name__=='__main__':main()
