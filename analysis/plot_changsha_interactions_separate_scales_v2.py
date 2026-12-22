"""Alternative display of the existing paired interaction table, without refitting."""
from pathlib import Path
import hashlib
import json
from model_changsha_pm25_ozone import ROOT
from met_benchmark_common import style
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def main():
    base=ROOT/'outputs/changsha_stage2_stage3_20261111'
    path=base/'解释复核/条件模型_RH与另一污染物_精确配对交互分箱.csv'
    result=pd.read_csv(path); cells=result[result.row_type.eq('cell')]
    style(); fig,axes=plt.subplots(1,2,figsize=(11.7,5.2))
    limits={}
    for panel,(target,ax) in enumerate(zip(['CPM','CO3'],axes)):
        data=cells[cells.target.eq(target)]
        matrix=data.pivot(index='RH_bin',columns='other_bin',values='mean_pair2Phi').reindex(index=range(10),columns=range(10))
        supported=data.pivot(index='RH_bin',columns='other_bin',values='supported').reindex(index=range(10),columns=range(10)).fillna(False).to_numpy(bool)
        limit=float(np.max(np.abs(matrix.to_numpy()[supported])))
        limits[target]=limit
        plot=ax.imshow(np.ma.masked_where(~supported,matrix),origin='lower',aspect='equal',cmap='RdBu_r',
                       norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit))
        ax.set_facecolor('#dddddd')
        for r,c in zip(*np.where(~supported)):
            ax.text(c,r,'×',ha='center',va='center',fontsize=10,color='#555555')
        ax.set_xticks(range(10),range(1,11));ax.set_yticks(range(10),range(1,11))
        ax.set_xlabel(('O₃' if target=='CPM' else 'PM₂.₅')+'浓度十分位组（低 → 高）')
        ax.set_ylabel('相对湿度十分位组（低 → 高）')
        ax.set_title(f'({chr(97+panel)}) '+('PM₂.₅：RH × O₃' if target=='CPM' else 'O₃：RH × PM₂.₅'),loc='left')
        cbar=fig.colorbar(plot,ax=ax,fraction=.046,pad=.04)
        cbar.set_label('平均配对项 2Φ（该目标原始浓度尺度）',fontsize=8)
        cbar.ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=.065,right=.98,bottom=.18,top=.91,wspace=.4)
    fig.text(.065,.055,'两图采用各自色标，颜色深浅不能跨目标比较；灰×：不足30条站点日或10个日期。',fontsize=8)
    fig.text(.065,.02,'同一模型的精确配对项；不表示化学反应速率、因果协同或两个目标间的对称机制。',fontsize=8)
    filename=base/'论文图/Fig03b_双目标条件交互_各目标独立色标'
    fig.savefig(str(filename)+'.png',dpi=450,bbox_inches='tight')
    fig.savefig(str(filename)+'.svg',bbox_inches='tight');plt.close(fig)
    (base/'解释复核/独立色标图元数据.json').write_text(json.dumps({
        'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'color_half_ranges':limits,'same_data_no_refit':True,'cross_target_colors_comparable':False,
        'output_sha256':{suffix:hashlib.sha256(Path(str(filename)+suffix).read_bytes()).hexdigest() for suffix in ['.png','.svg']}
    },ensure_ascii=False,indent=2),encoding='utf-8')
    print('INTERACTION_ALTERNATIVE_DISPLAY',limits)


if __name__=='__main__':main()
