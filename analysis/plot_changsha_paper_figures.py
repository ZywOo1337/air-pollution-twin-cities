"""Redraw the fixed seasonal K-means and original pure-XGBoost explanation.

No fit, relabeling or new threshold estimation occurs in this figure revision.
"""

from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS, load_records, design_matrix, write_csv
from met_benchmark_common import plt, style
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


OUT = ROOT/'outputs/changsha_paper_figures_20261109'
FULL = ROOT/'outputs/changsha_shap_full_bootstrap_20261107'
LINK = ROOT/'outputs/changsha_cluster_linked_shap_20261107'
CLUSTER = SOURCE.parent
COLORS = ['#0072B2','#D55E00','#008267']
MARKERS = ['o','s','^']
DRIVERS = ['O₃','气温','相对湿度','近地面风向','边界层高度','近地面风速',
           '太阳辐射','高空风速','海平面气压','高空风向','降水','总云量']
GROUPS = DRIVERS+['年内季节周期','长期时间趋势','站点']
PDF = OUT/'长沙_Kmeans与原XGBoost_论文图.pdf'
CMAP = LinearSegmentedColormap.from_list('low_high',['#0072B2','#B8B8B8','#CC3D55'])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(folder,name):
    return pd.read_csv(folder/name,float_precision='round_trip')


def prepare():
    data=load_records(SOURCE)
    metadata=json.loads((LINK/'分类SHAP计算元数据.json').read_text(encoding='utf-8'))
    assert sha(SOURCE)==metadata['source_sha256']
    for name,expected in metadata['output_sha256'].items():
        assert sha(LINK/name)==expected,name
    assert sha(FULL/metadata['global_model'])==metadata['global_model_sha256']
    ordinary=read(FULL,'全样本_SHAP_weather_o3.csv')
    pairs=read(FULL,'全样本_湿度臭氧SHAP交互.csv')
    def align(frame):
        assert len(frame)==len(data) and frame.source_excel_row.is_unique
        frame=frame.set_index('source_excel_row').loc[data.source_excel_row].reset_index()
        assert frame.Site.eq(data.Site).all()
        assert pd.to_datetime(frame.Date).eq(data.Date).all()
        return frame
    ordinary,pairs=align(ordinary),align(pairs)
    pred=ordinary[GROUPS].sum(axis=1)+ordinary['基准预测']
    assert np.max(np.abs(pred-pairs.weather_o3_margin))<.001
    profiles=read(CLUSTER,'类别特征与占比.csv')
    assert profiles.n.sum()==len(data)==35646 and profiles.code.nunique()==11
    return data,ordinary,pairs,profiles,metadata


def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(direction='out',length=2.5,width=.6,pad=2)
    ax.grid(False)


def panel(ax,label):
    ax.text(-.04,1.055,f'({label})',transform=ax.transAxes,ha='left',va='bottom',
            fontsize=8.5,weight='bold')


def clustering(data,profiles):
    fig=plt.figure(figsize=(7.6,7.2))
    grid=fig.add_gridspec(4,3,left=.09,right=.965,top=.94,bottom=.075,
                          hspace=.65,wspace=.64,width_ratios=[1,1,.95])
    for row,season in enumerate(SEASONS):
        subset=data[data.get_season.eq(season)]
        groups=list(subset.groupby('Kmeans_cluster',sort=True))
        p=profiles[profiles.season.eq(season)]
        for col,(variable,ylabel,limits) in enumerate([
                ('Wind_speed','矢量合成风速 (m s⁻¹)',(0,9)),
                ('Day_BLH','边界层高度 (m)',(0,1400))]):
            ax=fig.add_subplot(grid[row,col])
            values=[group[variable].to_numpy() for _,group in groups]
            box=ax.boxplot(values,positions=np.arange(1,len(groups)+1),widths=.5,
                           whis=(5,95),patch_artist=True,showfliers=True,
                           medianprops={'color':'black','linewidth':.85},
                           flierprops={'marker':'.','markersize':1.2,'markeredgewidth':0,'alpha':.13})
            for i,artist in enumerate(box['boxes']):
                artist.set(facecolor=COLORS[i],alpha=.45,linewidth=.65)
                for key in ['whiskers','caps']:
                    for line in box[key][2*i:2*i+2]:line.set(color=COLORS[i],linewidth=.65)
                box['fliers'][i].set(markerfacecolor=COLORS[i])
            labels=[f'C{int(item.cluster)}\n{item.fraction*100:.1f}%' for item in p.itertuples()]
            ax.set_xticks(range(1,len(groups)+1),labels,fontsize=7)
            ax.set_xlim(.4,3.6)
            ax.set_ylim(*limits)
            ax.set_ylabel(ylabel,fontsize=7.5)
            clean(ax)
            panel(ax,chr(97+row*3+col))
            if col==0:
                ax.text(.99,1.06,f'{season}  k={len(groups)}',transform=ax.transAxes,ha='right',fontsize=8.3)
        ax=fig.add_subplot(grid[row,2],projection='polar')
        theta=np.arange(8)*np.pi/4
        for i,item in enumerate(p.itertuples()):
            values=np.array([getattr(item,'p_'+d) for d in ['N','NE','E','SE','S','SW','W','NW']])*100
            ax.plot(np.r_[theta,theta[0]],np.r_[values,values[0]],color=COLORS[i],
                    marker=MARKERS[i],markersize=2.2,linewidth=.9,label=f'C{item.cluster}')
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_xticks(theta,['北','东北','东','东南','南','西南','西','西北'],fontsize=6.4)
        ax.set_ylim(0,100)
        ax.set_yticks([25,50,75,100],['','50%','',''],fontsize=5.5)
        ax.set_rlabel_position(35)
        ax.tick_params(pad=0)
        ax.grid(color='#D9D9D9',linewidth=.45)
        ax.spines['polar'].set(linewidth=.55,color='#999999')
        ax.text(-.17,1.11,f'({chr(99+row*3)})',transform=ax.transAxes,fontsize=8.5,weight='bold')
    fig.legend([Line2D([],[],color=c,marker=m,linewidth=.9,markersize=3) for c,m in zip(COLORS,MARKERS)],
               ['C1','C2','C3'],loc='upper center',bbox_to_anchor=(.5,.998),ncol=3,frameon=False,fontsize=8)
    return fig


def observation_bridge(data,profiles):
    fig=plt.figure(figsize=(7.6,4.9))
    grid=fig.add_gridspec(1,3,left=.15,right=.925,top=.94,bottom=.27,
                         width_ratios=[1,1,1.7],wspace=.36)
    labels=[f'{r.season[0]}-C{r.cluster}' for r in profiles.itertuples()]
    exports=[]
    for col,variable in enumerate(['CPM','CO3']):
        ax=fig.add_subplot(grid[0,col])
        for i,item in enumerate(profiles.itertuples()):
            values=data.loc[data.Regime_code.eq(item.code),variable]
            q=values.quantile([.05,.25,.5,.75,.95])
            color=COLORS[item.cluster-1]
            ax.hlines(i,q.loc[.05],q.loc[.95],color=color,linewidth=.6)
            ax.hlines(i,q.loc[.25],q.loc[.75],color=color,linewidth=3)
            ax.plot(q.loc[.5],i,marker=MARKERS[item.cluster-1],markersize=4,
                    color=color,markerfacecolor='white',markeredgewidth=.9)
            ax.annotate(f'{q.loc[.5]:.0f}',(q.loc[.5],i),xytext=(0,5),textcoords='offset points',
                        ha='center',fontsize=6.2,color='#333333')
            exports.append({'Regime_code':item.code,'variable':variable,'n':len(values),
                            'P05':q.loc[.05],'Q1':q.loc[.25],'median':q.loc[.5],
                            'Q3':q.loc[.75],'P95':q.loc[.95]})
        ax.set_ylim(10.6,-.6)
        ax.set_yticks(range(11),labels if col==0 else ['']*11,fontsize=7.5)
        ax.set_xlim(left=0)
        ax.set_xlabel('PM₂.₅ (原表数值)' if variable=='CPM' else 'O₃ (原表数值)',fontsize=7.5)
        for y in [2.5,4.5,7.5]:ax.axhline(y,color='#D0D0D0',linewidth=.6)
        clean(ax)
        panel(ax,chr(97+col))
    importance=read(LINK,'分类普通SHAP重要性.csv')
    matrix=importance.pivot(index='Regime_code',columns='feature',values='mean_abs_SHAP').reindex(index=profiles.code,columns=DRIVERS)
    ax=fig.add_subplot(grid[0,2])
    pic=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=matrix.to_numpy().max(),aspect='auto')
    ax.set_xticks(range(12),DRIVERS,rotation=60,ha='right',fontsize=6.7)
    ax.set_yticks(range(11),labels,fontsize=7)
    ax.tick_params(length=0,pad=2)
    for y in [2.5,4.5,7.5]:ax.axhline(y,color='white',linewidth=1.2)
    ax.spines[:].set_visible(False)
    panel(ax,'c')
    colorbar=fig.colorbar(pic,cax=fig.add_axes([.94,.27,.012,.67]))
    colorbar.set_label('平均 |SHAP| (CPM原表量纲)',fontsize=7)
    colorbar.ax.tick_params(labelsize=6.5,length=2)
    write_csv(pd.DataFrame(exports),OUT/'图2_污染物类内分位数.csv')
    return fig


def xgb_summary(data,ordinary):
    features,_,_=design_matrix(data)
    values={'O₃':data.CO3,'气温':data.Day_T2m,'相对湿度':data.Day_RH,
            '边界层高度':data.Day_BLH,'近地面风速':features.ws10,'太阳辐射':data.Day_SSR,
            '高空风速':features.ws500,'海平面气压':data.Day_SLP,'降水':data.Day_TP,'总云量':data.Day_TCC,
            '长期时间趋势':features.elapsed_years}
    order=ordinary[GROUPS].abs().mean().sort_values(ascending=False).index.tolist()
    fig=plt.figure(figsize=(7.6,5.3))
    gs=fig.add_gridspec(2,2,left=.17,right=.90,top=.93,bottom=.13,width_ratios=[1.15,1],hspace=.47,wspace=.58)
    ax=fig.add_subplot(gs[:,0])
    rng=np.random.default_rng(20261109)
    for i,feature in enumerate(order):
        x=ordinary[feature].to_numpy()
        edges=np.linspace(x.min()-1e-8,x.max()+1e-8,100)
        bins=np.clip(np.digitize(x,edges)-1,0,len(edges)-2)
        counts=np.bincount(bins,minlength=len(edges)-1)
        width=.36*np.sqrt(counts[bins]/max(counts))
        y=i+rng.uniform(-1,1,len(x))*width
        sample=rng.permutation(len(x))
        if feature in values:
            color=values[feature].to_numpy(dtype=float)
            lo,hi=np.quantile(color,[.02,.98])
            color=np.clip((color-lo)/max(hi-lo,1e-12),0,1)
            ax.scatter(x[sample],y[sample],c=color[sample],cmap=CMAP,vmin=0,vmax=1,
                       s=1.6,alpha=.40,linewidths=0,rasterized=True)
        else:
            ax.scatter(x[sample],y[sample],color='#919191',s=1.3,alpha=.27,linewidths=0,rasterized=True)
    ax.set_yticks(range(15),order,fontsize=7.3)
    ax.set_ylim(14.65,-.65)
    ax.axvline(0,color='#888888',linewidth=.6,zorder=0)
    ax.set_xlabel('SHAP (CPM原表量纲)',fontsize=7.8)
    clean(ax)
    panel(ax,'a')
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=CMAP),
                    cax=fig.add_axes([.49,.14,.009,.76]))
    bar.set_ticks([0,1],labels=['低','高'])
    bar.ax.tick_params(length=0,labelsize=7,pad=2)
    bar.set_label('特征值',fontsize=7,labelpad=3)
    for row,(feature,column,color_column,color_label,xlabel) in enumerate([
            ('相对湿度','Day_RH','CO3','O₃ (原表数值)','相对湿度 (原表数值)'),
            ('O₃','CO3','Day_RH','相对湿度 (原表数值)','O₃ (原表数值)')]):
        ax=fig.add_subplot(gs[row,1])
        lo,hi=data[color_column].quantile([.02,.98])
        points=ax.scatter(data[column],ordinary[feature],c=data[color_column],cmap='viridis',
                          vmin=lo,vmax=hi,s=2.2,alpha=.40,linewidths=0,rasterized=True)
        ax.axhline(0,color='#777777',linewidth=.6,linestyle='--',zorder=0)
        ax.set_xlabel(xlabel,fontsize=7.5)
        ax.set_ylabel(f'{feature} SHAP',fontsize=7.5)
        clean(ax)
        panel(ax,chr(98+row))
        cb=fig.colorbar(points,ax=ax,pad=.025,fraction=.055)
        cb.ax.tick_params(labelsize=6.2,length=2,pad=1)
        cb.set_label(color_label,fontsize=6.5,labelpad=2)
    importance=ordinary[GROUPS].abs().mean().sort_values(ascending=False).rename('mean_abs_SHAP').rename_axis('feature').reset_index()
    importance['rank_all_15']=np.arange(1,16)
    importance['role']=np.where(importance.feature.isin(['年内季节周期','长期时间趋势','站点']),'control','weather_or_O3')
    write_csv(importance,OUT/'图3_完整15组普通SHAP排序.csv')
    return fig


def class_curves(profiles):
    curves=read(LINK,'分类分箱曲线.csv')
    fig,axes=plt.subplots(2,4,figsize=(7.6,4.6))
    fig.subplots_adjust(left=.085,right=.98,top=.86,bottom=.14,hspace=.50,wspace=.27)
    for row,feature in enumerate(['Day_RH','CO3']):
        group=curves[curves.feature.eq(feature)&curves.effect.eq('total')&curves.n_bins.eq(20)]
        ymin=group.bootstrap_lo95.min();ymax=group.bootstrap_hi95.max()
        margin=(ymax-ymin)*.06
        for col,season in enumerate(SEASONS):
            ax=axes[row,col]
            for item in profiles[profiles.season.eq(season)].itertuples():
                part=group[group.Regime_code.eq(item.code)].sort_values('bin')
                support=part.supported.astype(bool)
                limits=(30,105) if feature=='Day_RH' else (0,220)
                assert part.loc[support,'x_median'].between(*limits).all()
                color=COLORS[item.cluster-1]
                ax.plot(part.x_median,part.baseline_median.where(support),color=color,
                        marker=MARKERS[item.cluster-1],markersize=2,linewidth=.9,label=f'C{item.cluster}')
                ax.fill_between(part.x_median,part.bootstrap_lo95.where(support),part.bootstrap_hi95.where(support),
                                color=color,alpha=.14,linewidth=0)
            ax.axhline(0,color='#777777',linewidth=.55,linestyle='--')
            ax.set_ylim(ymin-margin,ymax+margin)
            ax.set_xlim(limits)
            ax.set_xlabel('相对湿度 (原表数值)' if row==0 else 'O₃ (原表数值)',fontsize=7)
            if col==0:ax.set_ylabel('RH 普通SHAP' if row==0 else 'O₃ 普通SHAP',fontsize=7.5)
            else:ax.tick_params(labelleft=False)
            if row==0:ax.set_title(season,fontsize=8.5,pad=9)
            clean(ax)
            panel(ax,chr(97+row*4+col))
    fig.legend([Line2D([],[],color=c,marker=m,linewidth=.9,markersize=3) for c,m in zip(COLORS,MARKERS)],
               ['C1','C2','C3'],loc='upper center',bbox_to_anchor=(.5,.999),ncol=3,frameon=False,fontsize=7)
    return fig


def paired_interaction(data,pairs,metadata):
    cuts=metadata['interaction_cuts']
    rh=pd.cut(data.Day_RH,[-np.inf,*cuts['Day_RH'],np.inf],labels=False,right=True)
    o3=pd.cut(data.CO3,[-np.inf,*cuts['CO3'],np.inf],labels=False,right=True)
    records=[]
    for season in SEASONS:
        for i in range(5):
            for j in range(5):
                mask=data.get_season.eq(season)&rh.eq(i)&o3.eq(j)
                rows=data.loc[mask]
                v=pairs.loc[mask,'weather_o3_2Phi_RH_O3']
                records.append({'season':season,'rh_bin':i,'o3_bin':j,'n_records':len(rows),
                                'n_dates':rows.Date.nunique(),'supported':len(rows)>=30 and rows.Date.nunique()>=10,
                                'mean_2Phi':v.mean()})
    table=pd.DataFrame(records)
    write_csv(table,OUT/'图S1_四季RH臭氧配对值与支持.csv')
    supported_values=table.loc[table.supported,'mean_2Phi']
    limit=float(np.ceil(supported_values.abs().max()*10)/10)
    maximum=table.n_records.max()
    fig,axes=plt.subplots(2,4,figsize=(7.6,4.6))
    fig.subplots_adjust(left=.12,right=.90,top=.92,bottom=.18,wspace=.16,hspace=.28)
    rh_labels=['≤59.4','59.4–70.7','70.7–79.6','79.6–87.5','>87.5']
    o3_labels=['≤46','46–73','73–97','97–131','>131']
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#E2E2E2')
    for col,season in enumerate(SEASONS):
        part=table[table.season.eq(season)]
        means=part.pivot(index='rh_bin',columns='o3_bin',values='mean_2Phi')
        supported=part.pivot(index='rh_bin',columns='o3_bin',values='supported')
        counts=part.pivot(index='rh_bin',columns='o3_bin',values='n_records')
        for row in [0,1]:
            ax=axes[row,col]
            if row==0:
                pic=ax.imshow(means.where(supported),origin='lower',norm=TwoSlopeNorm(vcenter=0,vmin=-limit,vmax=limit),cmap=cmap,aspect='equal')
            else:
                pic_count=ax.imshow(counts.where(counts.gt(0)),origin='lower',norm=LogNorm(vmin=1,vmax=maximum),cmap='Greys',aspect='equal')
            for i in range(5):
                for j in range(5):
                    if row==0:
                        if supported.iloc[i,j]:
                            value=means.iloc[i,j]
                            ax.text(j,i,f'{value:+.2f}',ha='center',va='center',fontsize=6.0,
                                    color='white' if abs(value)>.58*limit else '#202020')
                        else:
                            ax.text(j,i,'×',ha='center',va='center',fontsize=7,color='#777777')
                    else:
                        value=counts.iloc[i,j]
                        ax.text(j,i,str(int(value)),ha='center',va='center',fontsize=6.2,
                                color='white' if value>np.sqrt(maximum) else '#202020')
            ax.set_xticks(range(5),o3_labels,rotation=60,ha='right',fontsize=6.0)
            if row==0:ax.tick_params(labelbottom=False)
            ax.set_yticks(range(5),rh_labels if col==0 else ['']*5,fontsize=6.2)
            ax.tick_params(length=0,pad=2)
            ax.set_xticks(np.arange(-.5,5),minor=True);ax.set_yticks(np.arange(-.5,5),minor=True)
            ax.grid(which='minor',color='white',linewidth=.7)
            ax.tick_params(which='minor',length=0)
            ax.spines[:].set_visible(False)
            if col==0:ax.set_ylabel('相对湿度分箱',fontsize=7)
            if row==1:ax.set_xlabel('O₃分箱 (原表数值)',fontsize=6.8)
            if row==0:ax.set_title(season,fontsize=8.5,pad=10)
            panel(ax,chr(97+row*4+col))
    cb=fig.colorbar(pic,cax=fig.add_axes([.925,.565,.014,.35]))
    cb.ax.tick_params(labelsize=6.5,length=2,pad=2)
    cb.set_label('平均配对贡献 2Φ (CPM原表量纲)',fontsize=6.8,labelpad=3)
    cb2=fig.colorbar(pic_count,cax=fig.add_axes([.925,.18,.014,.35]))
    cb2.ax.tick_params(labelsize=6.5,length=2,pad=2)
    cb2.set_label('站点日记录数 (对数色阶)',fontsize=6.8,labelpad=3)
    return fig


def captions():
    text='''# 长沙K-means与原XGBoost论文图及图注

本次只重绘原季节K-means和2026-11-07全量纯XGBoost版本。原标签、记录、模型、SHAP与100次日期块重训结果不变。没有使用2026-11-08混合模型或将其外测指标套到本图。

## 图1 四季气象聚类的变量分布与来风方位

按行依次为春、夏、秋、冬。左、中列为各类风速和边界层高度的箱线图：箱为Q1–Q3，黑线为中位数，须为P5–P95，须外小点为其余记录。右列为类内八方位频率极坐标轮廓，北在上、顺时针，径向为该类全部站点日的百分比，所有季节共同0–100%刻度。它不是风速极坐标点图。C1/C2/C3采用蓝/橙/绿及不同符号；相同C编号只在季内有效。各箱下百分比为季内站点日比例。

风速为sqrt(Day_U10²+Day_V10²)，即原表两个风分量合成矢量的模；Day字段的时间统计口径待确认，不将它直接称为逐时标量风速的日平均。来向为atan2(−u,−v)mod360。全部35,646条、10站逐条参与；9站共享一个日气象序列，另1站为另一序列，所以记录数不等于独立天气事件数。聚类还使用风向的圆周编码，不能将WS/BLH二维分布重叠理解为完整聚类空间相同。

## 图2 相同气象类别的污染物分布与XGBoost归因

(a,b)圆点/方点/三角为类内中位数，粗线为Q1–Q3，细线为P5–P95，统计使用该类全部站点日。完整极值另存原始记录；图示中央分布而非极值范围。(c)同一全量XGBoost在11类固定记录中计算的平均绝对分组普通SHAP，统一线性色标。显示气象与O₃的12组，排序固定；时间周期、长期趋势与站点仍在模型中，只从这个气象驱动热图中省略。颜色深表示贡献幅度更大，不表示方向或因果强度。

源CPM/CO3单位与臭氧平均时段尚未确认，因此轴保留原表数值，未擅自标MDA8或法规浓度单位。

## 图3 全量纯XGBoost的普通SHAP摘要与依赖关系

(a)所有15组按mean|SHAP|排序；每个点对应一条原始站点日记录，横轴有符号分组SHAP，纵向抖动仅避免遮挡，不用于估计概率密度。风向sin/cos、年周期sin/cos及站点哑变量先逐行有符号求和再汇总。可单调着色的连续输入按各自P2–P98缩放，超出者颜色饱和；风向/年周期/站点用灰色，避免将圆周变量或类别映成‘高低’。(b,c)湿度和O₃的普通SHAP依赖散点，分别以另一变量着色，每幅包含全部35,646条记录，没有按SHAP正负筛选，也没有删除源异常值。所有点用栅格化嵌入，标签与坐标保留矢量。

本图的普通SHAP包含分配给该特征的交互份额。另一变量着色只提示条件分布，不能当作SHAP交互值；正式配对交互另见图S1。灰色时间/站点控制仍属于模型，不能写‘相对湿度为整个模型第一驱动’。这些是同一全量拟合内解释，不能作为时间外精度或气象因果效应。

## 图4 不同气象类别中湿度和O₃的归因曲线

列为四季，上排为RH、下排为O₃。线/符号为原全量纯XGBoost普通SHAP在固定季内20分位箱中的中位数；同季各类共享切点。阴影为原100次全局14日日期块有放回重采样、固定参数及516轮重训后同箱中位数的逐点2.5–97.5分位范围。只连接至少30条且10个日期的箱，不足支持处断线。没有在每类内单独重训，也没有重聚类。横轴为箱内输入中位数，并非所有原始点的位置。水平虚线为SHAP=0，不能解释成法规线或化学阈值；未给图上每次过零都标阈值。区间条件于固定参数、标签与解释样本，不覆盖选参和重新聚类不确定性。坐标覆盖所有达到支持门槛的箱中心；原曲线CSV保留全体箱。

## 图S1 四季RH×O₃的精确SHAP配对项与数据支持

上排为2Φ_RH,O3=Φ_RH,O3+Φ_O3,RH的季内分箱均值，所有季节共同以0为中心的色阶；正/负表示相对于该模型加性分配的正/负配对贡献，不等于总预测、排放反应或因果协同。灰底×为少于30条或10日，不显示其交互均值。下排展示对应原始站点日数，采用共同对数色阶；零格显示0。五分箱边界沿用此前保存的共同切点：RH59.4401/70.6625/79.6386/87.5464，O₃46/73/97/131（原始训练参考切点，非本次重定）。聚合包含各季全部记录；RH最高×O₃最高共仅10条、7日，不能据此声称极高湿高O₃具有显著正协同。

这幅配对交互图是原单一模型的点估计；既有100次重训数组只保存对角主效应和普通SHAP，没有逐次配对项，不能据此宣称交互符号已获Bootstrap稳健性证明。

分箱使用原源表完整精度RH。旧交互CSV将RH写为10有效位，使恰等于87.54643249511719切点的9条2018-02-18记录被舍入到切点右侧；本图按原值和右闭规则归入原应在的箱，修正其冬季边界归属。模型和逐条2Φ不变，支持掩码与最高湿×最高O₃格10条7日的结论不变。

## 制图方式和文件

图内保留面板编号、变量、单位口径、图例与统计色标；研究背景、解释和结论放在本图注。白底、细轴、季内一致颜色、共同尺度。PNG与TIFF为600 dpi，SVG可编辑；一个5页矢量PDF汇集图1–4及S1。相应脚本和统计CSV随图包交付。原图来源及对照设计见论文图式参考.md。
'''
    (OUT/'图注与使用边界.md').write_text(text,encoding='utf-8')


def run():
    OUT.mkdir(exist_ok=True)
    data,ordinary,pairs,profiles,metadata=prepare()
    style()
    plt.rcParams.update({'font.size':7.5,'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,
                         'legend.fontsize':7,'axes.titlesize':8.5,'lines.linewidth':.85,
                         'pdf.compression':6,'svg.fonttype':'none'})
    plots=[('图1_四季Kmeans气象分布',clustering(data,profiles)),
           ('图2_气象类别污染与SHAP联动',observation_bridge(data,profiles)),
           ('图3_XGBoost普通SHAP摘要与依赖',xgb_summary(data,ordinary)),
           ('图4_分气象类别SHAP曲线',class_curves(profiles)),
           ('图S1_湿度臭氧配对项与样本支持',paired_interaction(data,pairs,metadata))]
    with PdfPages(PDF,metadata={'Title':'Changsha seasonal K-means and original XGBoost: manuscript figures','Author':''}) as pdf:
        for name,fig in plots:
            fig.savefig(OUT/(name+'.png'),dpi=600)
            fig.savefig(OUT/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
            fig.savefig(OUT/(name+'.svg'),dpi=600)
            pdf.savefig(fig,dpi=600)
            plt.close(fig)
    captions()
    source_paths=[SOURCE,CLUSTER/'类别特征与占比.csv',LINK/'分类SHAP计算元数据.json',
                  LINK/'分类分箱曲线.csv',LINK/'分类普通SHAP重要性.csv',
                  FULL/'全样本_SHAP_weather_o3.csv',FULL/'全样本_湿度臭氧SHAP交互.csv',
                  FULL/'模型/weather_o3_full.ubj']
    record={'script_sha256':sha(__file__),'source_rows':len(data),'sites':data.Site.nunique(),
            'dates':data.Date.nunique(),'original_class_assignments_retained':True,
            'model':'Original pure XGBoost 516-round full-fit version 20261107',
            'model_refitted':False,'new_bootstrap_runs':0,'existing_bootstrap_refits_reused':100,
            'new_hybrid_or_OOF_explanation_used':False,'PDF_pages':5,'raster_dpi':600,
            'pair_binning_precision_note':'Full-precision source RH corrects nine boundary assignments affected by legacy 10-significant-digit RH export; original model and per-row 2Phi unchanged.',
            'figure_order':[name for name,_ in plots],
            'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths},
            'output_sha256':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in {'.pdf','.png','.tiff','.svg','.csv','.md'}}}
    (OUT/'论文图重绘元数据.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PAPER_FIGURES_EXPORTED',OUT,'5 figures; source rows',len(data),flush=True)


if __name__=='__main__':
    run()
