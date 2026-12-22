from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.analysis_libs').exists():sys.path.insert(0,str(ROOT/'.analysis_libs'))
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.stats import circmean
from PIL import Image
from met_benchmark_common import style,SEASONS,MARKERS

OUT=ROOT/'outputs'/'changsha_clustering_benchmark_20261105'
METHODS=['K-means','CLASSIX','HDBSCAN']
FILLS=['white','0.72','0.4']
M_MARKERS=['o','s','^']
M_LINES=['solid','--',':']
SECTORS=['N','NE','E','SE','S','SW','W','NW']

def save(fig,stem,tiff=False):
    fig.savefig(str(stem)+'.png',dpi=600)
    fig.savefig(str(stem)+'.pdf',metadata={'Title':stem.name,'Author':''})
    fig.savefig(str(stem)+'.svg')
    if tiff:
        with Image.open(str(stem)+'.png') as im:im.convert('L').save(str(stem)+'.tif',compression='tiff_lzw',dpi=(600,600))
    plt.close(fig)

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    OUT=parser.parse_args().out
    meta=json.loads((OUT/'比较分析元数据.json').read_text(encoding='utf-8'))
    summary=pd.DataFrame(meta['selected'])
    data=pd.read_csv(OUT/'长沙全部站点_三方法逐条结果.csv',float_precision='round_trip')
    profiles=[]
    for season in SEASONS:
        part=data[data.get_season==season]
        for method in METHODS:
            for c,g in part.groupby(f'{method}_label'):
                radians=np.deg2rad(g.Wind_from_deg.to_numpy())
                frequencies=g.Wind_from_sector.value_counts(normalize=True)
                profiles.append({'season':season,'method':method,'cluster':int(c),'n':len(g),'fraction':len(g)/len(part),
                                 'WS_mean':float(g.Wind_speed.mean()),'BLH_mean':float(g.Day_BLH.mean()),
                                 'WD_circular_mean':float(np.rad2deg(circmean(radians))%360),
                                 'direction_R':float(np.hypot(np.sin(radians).mean(),np.cos(radians).mean())),
                                 'site_n':int(g.Site.nunique()),**{f'p_{s}':float(frequencies.get(s,0)) for s in SECTORS}})
    pd.DataFrame(profiles).to_csv(OUT/'原尺度类别中心与占比.csv',index=False,encoding='utf-8-sig')
    figs=OUT/'图件';figs.mkdir(exist_ok=True)
    style();plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
    x=np.arange(4)
    fig,axes=plt.subplots(2,2,figsize=(8.0,7.2))
    for mi,method in enumerate(METHODS):
        s=summary[summary.method==method].set_index('season').loc[SEASONS]
        off=(mi-1)*.23
        axes[0,0].bar(x+off,s.coverage,width=.21,color=FILLS[mi],edgecolor='black',linewidth=.65,
                      hatch=['','//','..'][mi],label=method)
        axes[0,1].plot(x,s.silhouette_assigned,color='black',linestyle=M_LINES[mi],marker=M_MARKERS[mi],
                       markerfacecolor=FILLS[mi],markeredgecolor='black',markersize=4.7,label=method)
        axes[1,0].plot(x+off*.55,s.K,color='black',linestyle=M_LINES[mi],marker=M_MARKERS[mi],
                       markerfacecolor=FILLS[mi],markersize=4.7,label=method)
        values=s.stability_ARI_median.to_numpy(float)
        q1=s.stability_ARI_q25.to_numpy(float);q3=s.stability_ARI_q75.to_numpy(float)
        axes[1,1].errorbar(x+off*.7,values,yerr=[values-q1,q3-values],color='black',linestyle=M_LINES[mi],
                          marker=M_MARKERS[mi],markerfacecolor=FILLS[mi],markersize=4.7,capsize=3,linewidth=.9,label=method)
        for i,(_,r) in enumerate(s.iterrows()):
            if mi==1 and r.stability_valid_repetitions<30:
                axes[1,1].annotate(f'{int(r.stability_valid_repetitions)}/30',(i,r.stability_ARI_median),
                                   xytext=(4,-13),textcoords='offset points',fontsize=7)
    axes[0,0].axhline(.9,color='0.4',linestyle='--',linewidth=.8)
    axes[0,0].text(3.45,.9,'90%',ha='right',va='bottom',fontsize=7,color='0.35')
    axes[0,0].set_ylim(0,1.08);axes[0,0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0,0].set_ylabel('已分组记录占比')
    axes[0,1].set_ylim(.2,.55);axes[0,1].set_ylabel('平均轮廓系数')
    axes[1,0].set_ylim(1.5,3.5);axes[1,0].set_yticks([2,3]);axes[1,0].set_ylabel('非噪声类别数')
    axes[1,1].set_ylim(0,1.05);axes[1,1].set_ylabel('共同已分组记录上的 ARI')
    titles=['(a) 分组覆盖率','(b) 已分组子集的分离度','(c) 本轮类别数','(d) 日期块子抽样稳定性']
    for ax,title in zip(axes.flat,titles):
        ax.set_title(title,loc='left',fontsize=10.5,fontweight='bold')
        ax.set_xticks(x,labels=SEASONS);ax.grid(axis='y',color='0.9',linewidth=.5);ax.set_axisbelow(True)
    handles=[Line2D([0],[0],color='black',linestyle=M_LINES[i],marker=M_MARKERS[i],markerfacecolor=FILLS[i],label=m) for i,m in enumerate(METHODS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3,frameon=False,fontsize=9)
    fig.suptitle('长沙气象聚类：三方法比较',y=.995,fontsize=13,fontweight='bold')
    lines=['全部10站、35,646条记录纳入；K-means与选中CLASSIX为全覆盖，HDBSCAN保留噪声。',
           'HDBSCAN各季未达90%工作门槛，图示为最大覆盖诊断解；其轮廓系数仅针对已分组子集。',
           '稳定性：30次约80%日期块无放回子抽样；误差线为四分位范围，标注为可计算ARI的次数。',
           'CLASSIX选中距离合并＋小类重分配；春季小类仅2.6%。各方法ARI的共同分组支持范围不同。']
    for y,line in zip([.108,.080,.052,.024],lines):fig.text(.5,y,line,ha='center',fontsize=7.5)
    fig.subplots_adjust(left=.10,right=.98,top=.86,bottom=.20,hspace=.43,wspace=.35)
    save(fig,figs/'01_三方法覆盖率分离度与稳定性',True)

    # Every original record is plotted; coincident observations are not jittered.
    fig,axes=plt.subplots(4,3,figsize=(8.6,10.9),sharex=True,sharey=True)
    for si,season in enumerate(SEASONS):
        part=data[data.get_season==season]
        for mi,method in enumerate(METHODS):
            ax=axes[si,mi];col=f'{method}_label'
            noise=part[col]<0
            ax.scatter(part.loc[noise,'Wind_speed'],part.loc[noise,'Day_BLH'],s=4,c='0.75',marker='x',
                       alpha=.25,linewidths=.25,rasterized=True)
            for c,g in part.loc[~noise].groupby(col):
                ci=int(c)-1
                ax.scatter(g.Wind_speed,g.Day_BLH,s=7,facecolors='none',edgecolors='black',marker=MARKERS[ci],
                           linewidths=.3,alpha=.13,rasterized=True)
                wx,bh=float(g.Wind_speed.mean()),float(g.Day_BLH.mean())
                ax.plot(wx,bh,marker=MARKERS[ci],markerfacecolor='white',markeredgecolor='black',markersize=5.5)
                offset=(-5,-10) if ci==0 else (4,6+ci*2)
                ax.annotate(f'C{c}',(wx,bh),xytext=offset,textcoords='offset points',fontsize=7,
                            ha='right' if ci==0 else 'left',
                            bbox={'facecolor':'white','edgecolor':'none','pad':.3},zorder=10)
            s=summary[(summary.season==season)&(summary.method==method)].iloc[0]
            ax.text(.04,.95,f'K={int(s.K)}; 覆盖 {s.coverage:.1%}',transform=ax.transAxes,va='top',fontsize=7.5,
                    bbox={'facecolor':'white','edgecolor':'none','pad':1})
            if si==0:ax.set_title(method,fontsize=11,fontweight='bold',pad=9)
            if mi==0:ax.set_ylabel(f'{season}\n边界层高度 / m',fontsize=8.5)
            if si==3:ax.set_xlabel('合成风速 / (m/s)',fontsize=8.5)
            ax.set_xlim(0,9);ax.set_ylim(0,1400);ax.set_xticks([0,3,6,9]);ax.set_yticks([0,400,800,1200])
            ax.tick_params(labelsize=7);ax.grid(color='0.92',linewidth=.45);ax.set_axisbelow(True)
    handles=[Line2D([0],[0],marker=m,color='none',markeredgecolor='black',markerfacecolor='white',label=f'C{i+1}') for i,m in enumerate(MARKERS[:3])]
    handles.append(Line2D([0],[0],marker='x',linestyle='none',color='0.65',label='噪声'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.96),ncol=4,frameon=False,fontsize=9)
    fig.suptitle('全部站点记录在原始物理空间中的分布',y=.993,fontsize=13,fontweight='bold')
    fig.text(.5,.055,'每条站点日记录均绘出；重合点保持原位，较大符号为类别均值。',ha='center',fontsize=8)
    fig.text(.5,.033,'该图仅投影风速与BLH；风向也参与聚类，二维重叠不能单独判定聚类失败。',ha='center',fontsize=8)
    fig.text(.5,.012,'类别编号在各方法、各季节内独立；HDBSCAN为未达90%覆盖门槛的诊断解。',ha='center',fontsize=8)
    fig.subplots_adjust(left=.10,right=.98,top=.90,bottom=.10,hspace=.22,wspace=.15)
    save(fig,figs/'02_全部记录的三方法聚类散点对照')

    grid=pd.read_csv(OUT/'全部候选参数.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.8,6.8))
    for ax,season in zip(axes.flat,SEASONS):
        for mi,method in enumerate(METHODS):
            g=grid[(grid.season==season)&(grid.method==method)&grid.silhouette_assigned.notna()]
            g=g.drop_duplicates(['coverage','silhouette_assigned'])
            ax.scatter(g.coverage,g.silhouette_assigned,marker=M_MARKERS[mi],s=22,facecolors=FILLS[mi],edgecolors='black',alpha=.45,linewidths=.6)
            s=summary[(summary.season==season)&(summary.method==method)].iloc[0]
            ax.scatter(s.coverage,s.silhouette_assigned,marker='o',s=105,facecolors='none',edgecolors='black',linewidths=1.0,zorder=10)
        ax.axvline(.9,color='0.45',linestyle='--',linewidth=.8)
        ax.set_title(season,loc='left',fontsize=11,fontweight='bold')
        ax.set_xlim(0,1.045);ax.set_ylim(-.05,.75)
        ax.set_xlabel('分组覆盖率');ax.set_ylabel('已分组子集轮廓系数')
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(color='0.9',linewidth=.5);ax.set_axisbelow(True)
    fig.suptitle('参数候选的覆盖率与分离度取舍',y=.995,fontsize=13,fontweight='bold')
    handles=[Line2D([0],[0],color='none',marker=M_MARKERS[i],markerfacecolor=FILLS[i],markeredgecolor='black',label=m) for i,m in enumerate(METHODS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3,frameon=False,fontsize=9)
    fig.text(.5,.055,'仅绘出2-8类且最小类达到全样本1%的可评分候选；虚线为90%工作门槛。',ha='center',fontsize=7.8)
    fig.text(.5,.025,'圆圈标出本轮采用或诊断的参数点；覆盖率不同的条件分数不能直接视为全样本优劣。',ha='center',fontsize=7.8)
    fig.subplots_adjust(left=.10,right=.98,top=.86,bottom=.15,hspace=.43,wspace=.32)
    save(fig,figs/'03_候选参数覆盖率与轮廓系数')
    print('PLOTS_COMPLETE',str(figs),flush=True)

if __name__=='__main__':main()
