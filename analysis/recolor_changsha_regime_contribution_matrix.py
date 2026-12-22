"""High-contrast linear-color redraw; original contributions and ranks retained."""

import hashlib
import json
from pathlib import Path

from plot_changsha_regime_contribution_paper import prepare,ROOT,CONTROLS
from model_changsha_pm25_ozone import SOURCE,write_csv
from met_benchmark_common import plt,style
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

OUT=ROOT/'outputs/changsha_regime_contribution_paper_20261109/高对比配色版'
STEM='同气象类别变量贡献_高对比配色'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    OUT.mkdir(exist_ok=True)
    source,table,profiles,meta,error=prepare()
    ordinary=pd.read_csv(ROOT/'outputs/changsha_shap_full_bootstrap_20261107/全样本_SHAP_weather_o3.csv',float_precision='round_trip')
    drivers=[name for name in table.feature.unique() if name not in CONTROLS]
    order=ordinary[drivers].abs().mean().sort_values(ascending=False).index.tolist()
    values=table.pivot(index='feature',columns='Regime_code',values='mean_abs_SHAP').reindex(index=order,columns=profiles.code)
    ranks=values.rank(axis=0,method='first',ascending=False)
    assert values.shape==(12,11) and np.isfinite(values.to_numpy()).all()
    assert int(ranks.le(3).sum().sum())==33
    style()
    plt.rcParams.update({'font.size':8,'axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(7.6,5.0))
    ax=fig.add_axes([.18,.17,.69,.69])
    cmap=plt.get_cmap('viridis')
    image=ax.imshow(values,aspect='auto',cmap=cmap,norm=Normalize(vmin=0,vmax=10),interpolation='nearest')
    ax.set_xticks(range(11),[f'C{int(c)}' for c in profiles.cluster],fontsize=8)
    ax.set_yticks(range(12),order,fontsize=8)
    ax.tick_params(axis='x',top=True,labeltop=True,bottom=False,labelbottom=False,length=0,pad=4)
    ax.tick_params(axis='y',length=0,pad=6)
    for tick,feature in zip(ax.get_yticklabels(),order):
        if feature=='O₃':tick.set_color('#B15D2F')
    ax.set_xticks(np.arange(-.5,11),minor=True)
    ax.set_yticks(np.arange(-.5,12),minor=True)
    ax.grid(which='minor',color='white',linewidth=.6)
    ax.tick_params(which='minor',length=0)
    ax.spines[:].set_visible(False)
    for boundary in [2.5,4.5,7.5]:ax.axvline(boundary,color='white',linewidth=2.5)
    for left,right,season in [(0,2,'春季'),(3,4,'夏季'),(5,7,'秋季'),(8,10,'冬季')]:
        ax.text((left+right)/2,1.115,season,transform=ax.get_xaxis_transform(),
                ha='center',va='center',fontsize=9.3)
        ax.plot([left-.35,right+.35],[1.075,1.075],transform=ax.get_xaxis_transform(),
                color='#5D5D5D',linewidth=.65,clip_on=False)
    top=[]
    for i in range(12):
        for j in range(11):
            rank=int(ranks.iloc[i,j])
            if rank<=3:
                ax.text(j,i,str(rank),ha='center',va='center',fontsize=7.3,weight='bold',color='#172D3D',
                        bbox={'boxstyle':'circle,pad=.16','facecolor':'white','edgecolor':'#526978',
                              'linewidth':.5,'alpha':.95})
                top.append({'Regime_code':profiles.iloc[j].code,'feature':order[i],
                            'rank_within_12':rank,'mean_abs_SHAP':values.iloc[i,j]})
    for j,row in enumerate(profiles.itertuples()):
        ax.text(j,-.065,f'{int(row.n):,}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=6.8,color='#555555')
    ax.text(-.66,-.065,'n',transform=ax.get_xaxis_transform(),ha='right',va='top',fontsize=7,color='#555555')
    bar=fig.colorbar(image,cax=fig.add_axes([.90,.17,.016,.69]))
    bar.set_ticks([0,1,2,4,6,8,10])
    bar.ax.tick_params(length=2,labelsize=7,pad=3)
    bar.set_label('平均 |SHAP|（PM₂.₅ 原表量纲）',fontsize=8,labelpad=6)
    fig.text(.18,.045,'1–3：该气象类别内贡献前三位',fontsize=8,color='#343434')
    for suffix in ['.png','.tiff','.svg','.pdf']:
        options={'dpi':600} if suffix in ['.png','.tiff'] else {}
        if suffix=='.tiff':options['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(OUT/(STEM+suffix),**options)
    plt.close(fig)
    tidy=values.rename_axis('feature').reset_index().melt(id_vars='feature',var_name='Regime_code',value_name='mean_abs_SHAP')
    ranking=ranks.rename_axis('feature').reset_index().melt(id_vars='feature',var_name='Regime_code',value_name='rank_within_12')
    tidy=tidy.merge(ranking,on=['feature','Regime_code'],validate='one_to_one')
    write_csv(tidy,OUT/'全部132项贡献与类内排名.csv')
    write_csv(pd.DataFrame(top),OUT/'各气象类别前三位.csv')
    note='''# 图注：同一气象类别内哪些变量的模型贡献较大

列为长沙四季11个原K-means气象类别，按春3类、夏2类、秋3类、冬3类排列；行是气象与O3的全部12个分组，按全量原记录的总体平均绝对普通SHAP排序。每个单元格表示同一全量纯XGBoost在该类所有原始站点日上的平均绝对分组SHAP，共用0–10色阶。颜色由深紫经青绿到亮黄表示预测贡献幅度由小到大，所有132项均显示，非前三位不是零贡献。圆圈1、2、3标出各列的前三位点估计排序。相近数值的排名未经差异显著性检验，冬C2的O3和近地面风向非常接近（5.6965与5.6951）。底部n为站点日数，不是独立天气事件数。

全部35646条、10站记录保留，不做站点平均。复用2026-11-07原全量纯XGBoost与原季节标签；没有重新拟合、重聚类，也未使用之后的hybrid解释。时间周期、长期趋势和站点仍在完整模型中，此图只显示气象与O3这12组；完整15组对照沿用上一级目录补充图。风向和站点的分组是先逐记录有符号求和，再取绝对值求均值。

SHAP是拟合样本预测归因，平均绝对值表示幅度，不能判断促进/抑制或化学因果。原表浓度单位与O3平均时段待确认。该版压缩重复坐标、将类别物理描述移到图注引用的原类别表，并采用全部变量固定行序，方便同时比较类内排序和类间贡献格局。本版只替换为高对比viridis色带；所有类别继续共用0–10线性色阶，没有逐列归一化或放大低值差异。

原类物理描述及n详见上级原始类别表；本版不改变类别含义。PNG/TIFF600dpi，SVG可编辑，PDF为矢量。统计与33个Top3标记已单独导出供核验。
'''
    (OUT/'图注与设计说明.md').write_text(note,encoding='utf-8')
    record={'script_sha256':sha(__file__),'base_preparation_script_sha256':sha(ROOT/'analysis/plot_changsha_regime_contribution_paper.py'),
            'source_sha256':sha(SOURCE),'model_sha256':meta['global_model_sha256'],
            'rows':35646,'classes':11,'displayed_groups':12,'matrix_cells':132,'top3_marks':33,
            'source_meanabs_replay_max_error':float(error),'model_refitted':False,
            'colormap':'viridis','color_normalization':'linear','color_min':0,'color_max':10,
            'output_sha256':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in {'.png','.tiff','.svg','.pdf','.csv','.md'}}}
    (OUT/'矩阵重绘元数据.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('COMPACT_MATRIX_EXPORTED',OUT,flush=True)


if __name__=='__main__':run()
