"""Supplement same-block K-means stability and multi-start GMM optimization checks."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from cluster_o3 import (DEFAULT_OUT, SEASONS, BASE_SEED, day_blocks, resample_days,
                        fit_gmm, sorted_labels, kmeans_grid, threadpool_limits,
                        adjusted_rand_score, plt, plot_setup, COLORS, norm)

def work(item):
    season,frame,params=item
    frame=frame.reset_index(drop=True)
    frame.Date=pd.to_datetime(frame.Date)
    x=frame.CO3.to_numpy(float)
    z=((x-x.mean())/x.std(ddof=0))[:,None]
    packs=day_blocks(frame)
    rng=np.random.default_rng(BASE_SEED+SEASONS.index(season)*1000)
    ref_km=frame['Kmeans组别'].to_numpy(int)
    ref_gm=frame['GMM组别'].to_numpy(int)
    boot=[];multi=[]
    with threadpool_limits(limits=1):
        for b in range(30):
            ix=resample_days(packs,rng,7)
            km,rows=kmeans_grid(z[ix])
            lab=sorted_labels(km,z)
            boot.append({'季节':season,'重复':b+1,'选中K':km.n_clusters,'ARI':float(adjusted_rand_score(ref_km,lab))})
        for j in range(5):
            m=fit_gmm(z,params['K'],params['covariance_type'],BASE_SEED+10000+j,20)
            multi.append({'季节':season,'随机种子':BASE_SEED+10000+j,'n_init':20,
                          'K':m.n_components,'BIC':float(m.bic(z)),
                          'ARI':float(adjusted_rand_score(ref_gm,sorted_labels(m,z))),
                          '收敛':bool(m.converged_)})
    return boot,multi

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    out=parser.parse_args().out
    params=json.loads((out/'model_parameters.json').read_text(encoding='utf-8'))
    data=pd.concat([pd.read_csv(out/'分季节数据'/f'长沙O3_{s}_全部站点.csv') for s in SEASONS])
    bootstrap=[];multi=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        fut=[pool.submit(work,(s,data[data.get_season==s],params[s])) for s in SEASONS]
        for f in as_completed(fut):
            b,m=f.result();bootstrap.extend(b);multi.extend(m)
    bs=pd.DataFrame(bootstrap);ms=pd.DataFrame(multi)
    bs.to_csv(out/'Kmeans日期块重抽样.csv',index=False,encoding='utf-8-sig')
    ms.to_csv(out/'GMM多初始化复核.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for s in SEASONS:
        b=bs[bs['季节']==s];m=ms[ms['季节']==s]
        summary.append({'季节':s,'Kmeans重抽样同K比例':float((b['选中K']==2).mean()),
                        'Kmeans重抽样ARI中位数':float(b.ARI.median()),'Kmeans重抽样ARI_P10':float(b.ARI.quantile(.1)),
                        'Kmeans重抽样ARI最小值':float(b.ARI.min()),
                        'GMM_ninit20多seed最小ARI':float(m.ARI.min()),'GMM_ninit20多seed中位ARI':float(m.ARI.median()),
                        'GMM_ninit20多seed最小BIC':float(m.BIC.min())})
    (out/'补充稳定性.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    payload=json.loads((out/'workbook_payload.json').read_text(encoding='utf-8'))
    payload['supplement']=summary
    payload['kmeans_bootstrap']=bootstrap
    payload['gmm_multistart']=multi
    (out/'workbook_payload.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    # Correct a label: records describe station-days, never people.
    g=pd.read_csv(out/'组别统计.csv').rename(columns={'人数':'记录数'})
    g.to_csv(out/'组别统计.csv',index=False,encoding='utf-8-sig')
    # Regenerate the density graphic with font fallback for Unicode subscripts.
    plot_setup();plt.rcParams['font.family']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(2,2,figsize=(12,8.2))
    for ax,season in zip(axes.flat,SEASONS):
        x=data.loc[data.get_season==season,'CO3'].to_numpy(float)
        pp=params[season]
        grid=np.linspace(max(0,x.min()-5),x.max()+5,1200)
        ax.hist(x,bins=np.arange(0,311,10),density=True,color='#DCE5ED',edgecolor='white',label='全部站点日记录')
        density=np.zeros_like(grid)
        for i,p in enumerate(pp['parameters']):
            y=p['组分权重']*norm.pdf(grid,p['组分均值'],p['组分标准差']);density+=y
            ax.plot(grid,y,color=COLORS[i],linewidth=1.7,label=f'G{i+1}  均值 {p["组分均值"]:.1f}')
        ax.plot(grid,density,color='#263B4C',linewidth=2.2,label='GMM总密度')
        ax.set(title=f'{season}  |  n={len(x):,}  |  GMM {pp["K"]}组',xlabel='O₃ 原始数值（CO3）',ylabel='概率密度')
        ax.set_xlim(0,310);ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8,frameon=False)
    fig.suptitle('长沙各季节 O₃ 分布与 GMM 拟合',fontsize=17,y=.995)
    fig.text(.5,.01,'统计口径与单位待确认；全站点记录等权；G组为统计组分，编号仅在本季节有效。',ha='center',fontsize=10,color='#52616E')
    fig.tight_layout(rect=(0,.04,1,.97));fig.savefig(out/'图件'/'01_四季O3分布与聚类.png',dpi=200);fig.savefig(out/'图件'/'01_四季O3分布与聚类.svg');plt.close(fig)
    # A separate baseline figure supports the more stable concentration split.
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,season in zip(axes.flat,SEASONS):
        f=data[data.get_season==season]
        for i,cl in enumerate([1,2]):
            a=f.loc[f['Kmeans组别']==cl,'CO3'].to_numpy(float)
            ax.hist(a,bins=np.arange(0,311,10),weights=np.ones(len(a))/len(f),color=COLORS[i],alpha=.72,label=f'组{cl}：均值 {a.mean():.1f}；{len(a)/len(f):.1%}')
        centers=params[season]['kmeans_centers'];boundary=float(np.mean(centers))
        ax.axvline(boundary,color='#5B6770',linestyle='--',linewidth=1.2)
        ax.set(title=f'{season}  |  K-means 两组',xlabel='O₃ 原始数值（CO3）',ylabel='记录比例 / 10数值区间',xlim=(0,310))
        ax.yaxis.set_major_formatter(__import__('matplotlib').ticker.PercentFormatter(1));ax.legend(fontsize=9,frameon=False);ax.grid(axis='y',alpha=.15)
    fig.suptitle('长沙四季 O₃ 浓度分层：K-means 对照',fontsize=17)
    fig.text(.5,.015,'仅表示本季节内相对较低 / 较高；统计口径与单位待确认，不代表空气质量等级。',ha='center',fontsize=10,color='#52616E')
    fig.tight_layout(rect=(0,.045,1,.95));fig.savefig(out/'图件'/'05_Kmeans四季浓度分层.png',dpi=200);plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
