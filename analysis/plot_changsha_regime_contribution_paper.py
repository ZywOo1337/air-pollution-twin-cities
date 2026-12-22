"""Manuscript small multiples: variable contribution within fixed regimes."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

from model_changsha_pm25_ozone import ROOT,SOURCE,SEASONS,load_records,write_csv
from met_benchmark_common import plt,style
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

OUT=ROOT/'outputs/changsha_regime_contribution_paper_20261109'
LINK=ROOT/'outputs/changsha_cluster_linked_shap_20261107'
FULL=ROOT/'outputs/changsha_shap_full_bootstrap_20261107'
PDF=OUT/'长沙_同气象类别变量贡献_论文图.pdf'
CLASS_COLORS=['#0072B2','#D55E00','#008267']
WEATHER_COLOR='#3A6585'
O3_COLOR='#CE743A'
CONTROL_COLOR='#A5A5A5'
CONTROLS=['年内季节周期','长期时间趋势','站点']
SHORT={
    'SPR-C1':'偏北弱风 · 低边界层',
    'SPR-C2':'东南至南弱风 · 中等边界层',
    'SPR-C3':'较强风 · 高边界层（北向为主）',
    'SUM-C1':'弱风 · 低边界层 · 来向分散',
    'SUM-C2':'南向为主 · 较强风 · 高边界层',
    'AUT-C1':'偏北弱风 · 低边界层',
    'AUT-C2':'东至东南弱风 · 中等边界层',
    'AUT-C3':'北向集中 · 较强风 · 高边界层',
    'WIN-C1':'东南弱风 · 低边界层',
    'WIN-C2':'偏北弱风 · 低边界层',
    'WIN-C3':'北向集中 · 较强风 · 高边界层',
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    meta=json.loads((LINK/'分类SHAP计算元数据.json').read_text(encoding='utf-8'))
    assert sha(SOURCE)==meta['source_sha256']
    table_path=LINK/'分类普通SHAP重要性.csv'
    assert sha(table_path)==meta['output_sha256'][table_path.name]
    assert sha(FULL/meta['global_model'])==meta['global_model_sha256']
    source=load_records(SOURCE)
    table=pd.read_csv(table_path,float_precision='round_trip')
    profiles=pd.read_csv(SOURCE.parent/'类别特征与占比.csv',float_precision='round_trip')
    ordinary=pd.read_csv(FULL/'全样本_SHAP_weather_o3.csv',float_precision='round_trip')
    assert ordinary.source_excel_row.is_unique and len(ordinary)==len(source)==35646
    ordinary=ordinary.set_index('source_excel_row').loc[source.source_excel_row].reset_index()
    assert ordinary.Site.eq(source.Site).all() and pd.to_datetime(ordinary.Date).eq(source.Date).all()
    assert len(table)==165 and profiles.n.sum()==35646
    errors=[]
    for code,part in table.groupby('Regime_code'):
        mask=source.Regime_code.eq(code)
        assert len(part)==15 and part.n_records.eq(mask.sum()).all()
        values=ordinary.loc[mask,part.feature].abs().mean()
        errors.extend(np.abs(values.to_numpy()-part.mean_abs_SHAP.to_numpy()))
    assert max(errors)<1e-6
    return source,table,profiles,meta,max(errors)


def contribution_figure(table,profiles,all_groups=False):
    displayed=table if all_groups else table[~table.feature.isin(CONTROLS)]
    selected=[]
    for code in profiles.code:
        part=displayed[displayed.Regime_code.eq(code)].sort_values('mean_abs_SHAP',ascending=False,kind='stable').head(5)
        part=part.copy()
        part['display_rank']=range(1,6)
        selected.append(part)
    selected=pd.concat(selected,ignore_index=True)
    maximum=selected.mean_abs_SHAP.max()
    step=10 if all_groups else 2
    limit=float(np.ceil((maximum*1.16)/step)*step)
    fig=plt.figure(figsize=(7.6,7.3))
    gs=fig.add_gridspec(4,3,left=.135,right=.978,top=.92,bottom=.085,hspace=.91,wspace=1.02)
    letter=0
    for row,season in enumerate(SEASONS):
        for col in range(3):
            ax=fig.add_subplot(gs[row,col])
            profile=profiles[profiles.season.eq(season)&profiles.cluster.eq(col+1)]
            if profile.empty:
                ax.set_axis_off()
                continue
            profile=profile.iloc[0]
            code=profile.code
            part=selected[selected.Regime_code.eq(code)].sort_values('display_rank')
            colors=[CONTROL_COLOR if name in CONTROLS else (O3_COLOR if name=='O₃' else WEATHER_COLOR)
                    for name in part.feature]
            ax.barh(np.arange(5),part.mean_abs_SHAP,color=colors,height=.60,edgecolor='none')
            for i,value in enumerate(part.mean_abs_SHAP):
                ax.text(value+limit*.025,i,f'{value:.2f}',fontsize=6.9,va='center',color='#333333')
            ax.set_yticks(range(5),part.feature,fontsize=7.2)
            for tick,name in zip(ax.get_yticklabels(),part.feature):
                if name=='O₃':tick.set_color(O3_COLOR)
                elif name in CONTROLS:tick.set_color('#777777')
            ax.set_ylim(4.65,-.65)
            ax.set_xlim(0,limit)
            ax.set_xticks(np.arange(0,limit+.001,step))
            ax.tick_params(axis='x',labelsize=6.8,length=2,width=.6,pad=2)
            ax.tick_params(axis='y',length=0,pad=3)
            ax.spines[['top','right','left']].set_visible(False)
            ax.spines['bottom'].set_color('#777777')
            ax.spines['bottom'].set_linewidth(.55)
            ax.grid(axis='x',color='#E3E3E3',linewidth=.45)
            ax.set_axisbelow(True)
            title=f'({chr(97+letter)}) {season[0]}-C{col+1}'
            ax.text(-.02,1.30,title,transform=ax.transAxes,fontsize=8.4,weight='bold',
                    color=CLASS_COLORS[col],ha='left',va='bottom')
            ax.text(1.0,1.31,f'n={int(profile.n):,}',transform=ax.transAxes,fontsize=6.5,
                    color='#5A5A5A',ha='right',va='bottom')
            ax.text(-.02,1.10,SHORT[code],transform=ax.transAxes,fontsize=6.5,
                    color='#444444',ha='left',va='bottom')
            letter+=1
    legends=[Line2D([],[],color=WEATHER_COLOR,linewidth=4),Line2D([],[],color=O3_COLOR,linewidth=4)]
    labels=['气象变量','O₃']
    if all_groups:
        legends.append(Line2D([],[],color=CONTROL_COLOR,linewidth=4));labels.append('时间与站点控制项')
    fig.legend(legends,labels,loc='upper center',bbox_to_anchor=(.53,.999),ncol=len(labels),
               frameon=False,fontsize=7.5,handlelength=1.5,columnspacing=2)
    fig.supxlabel('平均绝对 SHAP 值（PM₂.₅ 原表量纲）',fontsize=8.3,y=.025)
    return fig,selected


def notes():
    text='''# 同一气象类别中，哪些变量的模型贡献较大

## 正文图图注（可用于论文）

图X 长沙不同季节气象类别内气象与O₃变量对PM₂.₅预测的贡献排序。每个面板对应一个固定季节K-means类别，依次为春3类、夏2类、秋3类、冬3类；夏季没有C3，因此该位置留空。条形表示同一全量纯XGBoost模型在该类全部站点日记录上的平均绝对分组普通SHAP值，仅显示气象与O₃共12组中的前5组。每个面板按精确值降序排列，所有面板使用同一横轴和原始贡献量纲，条末数字保留两位小数。蓝色条为气象变量，橙色条为O₃；面板类别颜色与原聚类图一致。n表示站点日记录数，不等于独立天气样本数。

风向sin/cos先逐记录有符号求和，再计算该组绝对贡献均值。年内周期、长期趋势与站点仍包含在模型中，本正文图只对气象与O₃子集排序；完整15组的同类Top5对照见补充图S1及完整数据表。图示平均贡献幅度，不表示作用方向、解释方差份额或因果效应。相近条长不能作为排名显著不同的证据；冬C2的O₃与近地面风向非常接近，两位小数均为5.70。

全部35,646条、10站记录逐条参与，没有先做站点平均。沿用原11类K-means标签，以及2026-11-07的516轮全量纯XGBoost和普通SHAP结果；没有按各类重新训练，也没有使用之后的混合模型。SHAP属于全量拟合样本解释，原聚类与完整模型的时间和站点控制保持不变。CPM的浓度单位及臭氧平均时段待核实，故保留原表量纲。各季独立聚类，同C编号不代表跨季同一气象类型。

## 补充图S1图注

完整15组模型输入在各类中的前5组平均绝对分组SHAP。灰色为年内周期、长期趋势或站点控制；蓝/橙色与正文图一致。采用所有面板共同横轴，供核查正文气象子集排序与完整模型排序的区别。两幅图的横轴范围分别在各自图内固定，比较数值时请读坐标，不跨图比较像素条长。

## 结果可怎样概括

O₃在春C1、春C2、夏C1及秋季3类中贡献幅度最大；春C3和夏C2以边界层高度最大；冬C1以近地面风向最大，冬C2和冬C3以气温最大。这个结论限定在气象与O₃的12组比较中，不能把它改写为完整模型全部输入的第一贡献，也不应把贡献幅度大直接写成化学驱动更强。

## 文件和复现

正文图和补充图均有600dpi PNG、TIFF以及可编辑SVG，一个2页矢量PDF汇集两幅。图内只保留面板、简短物理描述、变量、样本数、数值与坐标，完整说明在本图注。原分类普通SHAP表、源类别表、元数据和制图脚本随统计包交付；重绘不需要重新拟合。
'''
    (OUT/'图注与结果说明.md').write_text(text,encoding='utf-8')


def run():
    OUT.mkdir(exist_ok=True)
    source,table,profiles,meta,max_error=prepare()
    style()
    plt.rcParams.update({'font.size':7.5,'axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42})
    figures=[]
    for all_groups,name in [(False,'图X_同气象类别内气象与臭氧贡献Top5'),
                            (True,'图S1_完整模型15组贡献Top5')]:
        fig,selected=contribution_figure(table,profiles,all_groups)
        write_csv(selected,OUT/(name+'.csv'))
        figures.append((name,fig))
    with PdfPages(PDF,metadata={'Title':'Changsha meteorological regimes: within-regime SHAP importance','Author':''}) as pdf:
        for name,fig in figures:
            fig.savefig(OUT/(name+'.png'),dpi=600)
            fig.savefig(OUT/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
            fig.savefig(OUT/(name+'.svg'))
            pdf.savefig(fig)
            plt.close(fig)
    notes()
    metadata={'script_sha256':sha(__file__),'source_sha256':sha(SOURCE),'model_sha256':meta['global_model_sha256'],
              'source_rows':len(source),'sites':source.Site.nunique(),'classes':11,
              'model':'Original full pure XGBoost 516-round version 20261107',
              'full_group_count':15,'main_figure_ranked_groups':12,'top_groups_per_regime':5,
              'all_original_station_day_rows_retained':True,'model_refitted':False,
              'source_mean_abs_SHAP_replay_max_error':float(max_error),'PDF_pages':2,'raster_dpi':600,
              'output_sha256':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in {'.pdf','.png','.tiff','.svg','.csv','.md'}}}
    (OUT/'分类贡献论文图元数据.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REGIME_CONTRIBUTION_FIGURES_EXPORTED',OUT,flush=True)


if __name__=='__main__':run()
