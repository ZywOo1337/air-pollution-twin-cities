"""Seasonal, station-day O3 clustering. Never edits the source workbook."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import sys
LOCAL_LIBS = Path(__file__).resolve().parents[1] / '.analysis_libs'
if LOCAL_LIBS.exists():
    sys.path.insert(0, str(LOCAL_LIBS))
import argparse
import hashlib
import json
import warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(r'E:\Wechatfiles\xwechat_files\LOCAL_USER\msg\file\2026-11\CS_airmet_new_PMMDA8CONO2SO2.xlsx')
DEFAULT_OUT = ROOT / 'outputs' / 'changsha_o3_01a1a94b'
SEASONS = ['春季', '夏季', '秋季', '冬季']
MONTH_SEASON = {3:'春季',4:'春季',5:'春季',6:'夏季',7:'夏季',8:'夏季',9:'秋季',10:'秋季',11:'秋季',12:'冬季',1:'冬季',2:'冬季'}
COLORS = ['#3274A1','#33A58E','#E6B24A','#DB7956','#9A6FB0','#795C4B']
BASE_SEED = 20261105

def exact_silhouette_1d(x, labels):
    """Exact all-record score, compressing identical values within each class."""
    x = np.asarray(x).ravel()
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        return None
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    cl = np.array([labels[np.flatnonzero(inv == i)[0]] for i in range(len(vals))])
    assert np.all(labels == cl[inv]), 'Equal O3 values must have deterministic labels.'
    dist = np.abs(vals[:,None] - vals[None,:])
    totals = np.column_stack([dist @ (counts * (cl == c)) for c in classes])
    sizes = np.array([np.sum(labels == c) for c in classes])
    own = np.searchsorted(classes, cl)
    own_n = sizes[own]
    a = totals[np.arange(len(vals)), own] / np.maximum(own_n - 1, 1)
    means = totals / sizes
    means[np.arange(len(vals)), own] = np.inf
    b = means.min(axis=1)
    den = np.maximum(a, b)
    scores = np.divide(b-a, den, out=np.zeros_like(a), where=den>0)
    scores[own_n <= 1] = 0
    return float(np.average(scores, weights=counts))

def sorted_labels(model, z):
    centers = model.means_.ravel() if isinstance(model, GaussianMixture) else model.cluster_centers_.ravel()
    rank = np.empty(len(centers), dtype=int)
    rank[np.argsort(centers)] = np.arange(1, len(centers)+1)
    return rank[model.predict(z)]

def fit_gmm(z, k, cov, seed, n_init):
    return GaussianMixture(n_components=k,covariance_type=cov,random_state=int(seed),n_init=n_init,max_iter=500,tol=1e-4,reg_covar=1e-6).fit(z)

def grid_gmm(z, seed=BASE_SEED, n_init=20):
    rows, models = [], {}
    for cov in ['full','tied']:
        for k in range(1,7):
            model = fit_gmm(z,k,cov,seed,n_init)
            bic = float(model.bic(z))
            models[(cov,k)] = model
            lab = sorted_labels(model,z)
            rows.append({'方法':'GMM','方差形式':cov,'K':k,'BIC':bic,'AIC':float(model.aic(z)),
                         '轮廓系数':exact_silhouette_1d(z.ravel(),lab),'收敛':bool(model.converged_),
                         '迭代次数':int(model.n_iter_),'最小硬分组人数':int(pd.Series(lab).value_counts().min()),
                         '最小组分权重':float(model.weights_.min())})
    best = min(rows,key=lambda r:r['BIC'])
    for r in rows:
        r['与最小BIC之差'] = r['BIC']-best['BIC']
        r['选中'] = r is best
    return models[(best['方差形式'],best['K'])], rows

def kmeans_grid(z):
    rows, models = [], {}
    for k in range(2,7):
        model = KMeans(n_clusters=k,n_init=30,max_iter=500,random_state=BASE_SEED).fit(z)
        lab = sorted_labels(model,z)
        models[k] = model
        rows.append({'方法':'K-means','方差形式':'不适用','K':k,'BIC':None,'AIC':None,
                     '轮廓系数':exact_silhouette_1d(z.ravel(),lab),'收敛':True,'迭代次数':int(model.n_iter_),
                     '最小硬分组人数':int(pd.Series(lab).value_counts().min()),'最小组分权重':None,
                     '与最小BIC之差':None})
    best = max(rows,key=lambda r:r['轮廓系数'])
    for r in rows:
        r['选中'] = r is best
    return models[best['K']], rows

def component_params(model, mean, scale):
    order = np.argsort(model.means_.ravel())
    variances = model.covariances_.ravel() if model.covariance_type == 'full' else np.repeat(float(model.covariances_.ravel()[0]),model.n_components)
    return [{'组别':i+1,'组分均值':float(model.means_.ravel()[c]*scale+mean),
             '组分标准差':float(np.sqrt(variances[c])*scale),'组分权重':float(model.weights_[c])} for i,c in enumerate(order)]

def day_blocks(frame):
    packs=[]
    for y, group in frame.groupby('custom_year',sort=True):
        y=int(y)
        if group['get_season'].iloc[0]=='春季': start,end=pd.Timestamp(y,3,1),pd.Timestamp(y,5,31)
        elif group['get_season'].iloc[0]=='夏季': start,end=pd.Timestamp(y,6,1),pd.Timestamp(y,8,31)
        elif group['get_season'].iloc[0]=='秋季': start,end=pd.Timestamp(y,9,1),pd.Timestamp(y,11,30)
        else: start,end=pd.Timestamp(y,12,1),pd.Timestamp(y+1,3,1)-pd.Timedelta(days=1)
        days=pd.date_range(start,end)
        bydate={d:np.array(idx,dtype=int) for d,idx in group.groupby('Date').groups.items()}
        packs.append([bydate.get(d,np.array([],dtype=int)) for d in days])
    return packs

def resample_days(packs, rng, length=7):
    pieces=[]
    for rows_by_day in packs:
        n=len(rows_by_day)
        starts=rng.integers(0,n-length+1,size=int(np.ceil(n/length)))
        positions=np.concatenate([np.arange(s,s+length) for s in starts])[:n]
        pieces.extend(rows_by_day[i] for i in positions)
    return np.concatenate(pieces)

def bootstrap_season(payload):
    season, frame, repetitions = payload
    with threadpool_limits(limits=1):
        x=frame['CO3'].to_numpy(float)
        mean,scale=float(x.mean()),float(x.std(ddof=0))
        z=((x-mean)/scale).reshape(-1,1)
        ref,_=grid_gmm(z,n_init=20)
        ref_lab=sorted_labels(ref,z)
        packs=day_blocks(frame)
        rng=np.random.default_rng(BASE_SEED+SEASONS.index(season)*1000)
        out=[]
        for b in range(repetitions):
            ix=resample_days(packs,rng,7)
            # Re-select both covariance form and K in every repetition.
            candidate=[]
            for cov in ['full','tied']:
                for k in range(1,7):
                    m=fit_gmm(z[ix],k,cov,BASE_SEED+b+100,5)
                    candidate.append((float(m.bic(z[ix])),m))
            chosen=min(candidate,key=lambda p:p[0])[1]
            lab=sorted_labels(chosen,z)
            out.append({'季节':season,'重复':b+1,'块长度_天':7,'抽样行数':len(ix),
                        '选中K':chosen.n_components,'方差形式':chosen.covariance_type,
                        'ARI':float(adjusted_rand_score(ref_lab,lab)),
                        '与参考K相同':chosen.n_components==ref.n_components,'收敛':bool(chosen.converged_)})
        return out

def plot_setup():
    chinese=Path(r'C:\Windows\Fonts\msyh.ttc')
    if chinese.exists():
        font_manager.fontManager.addfont(str(chinese))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(chinese)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'bold'})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--bootstrap',type=int,default=30)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    (out/'分季节数据').mkdir(exist_ok=True)
    (out/'图件').mkdir(exist_ok=True)
    raw=pd.read_excel(args.source)
    raw['Date']=pd.to_datetime(raw['Date'])
    assert len(raw)==35646 and not raw.duplicated(['Site','Date']).any()
    assert raw['CO3'].notna().all() and np.isfinite(raw['CO3']).all()
    assert (raw['get_season']==raw['Date'].dt.month.map(MONTH_SEASON)).all()
    assert (raw['custom_year']==raw['Date'].dt.year-(raw['Date'].dt.month<=2)).all()
    data=raw.copy()
    data.insert(0,'source_excel_row',np.arange(2,len(data)+2))
    data['GMM组别']=0
    data['GMM最大后验概率']=np.nan
    data['GMM归属待定']=False
    data['Kmeans组别']=0
    data['数据核查标记']=''
    flagged=(data['Site']=='1335A') & data['Date'].isin(pd.to_datetime(['2016-02-24','2016-02-25']))
    data.loc[flagged,'数据核查标记']='局部突增待核查；主分析保留'
    # Independently verify the compressed exact silhouette implementation.
    check_x=np.array([1,1,2,3,8,9,9,10],dtype=float)
    check_labels=np.array([0,0,0,0,1,1,1,1])
    assert np.isclose(exact_silhouette_1d(check_x,check_labels),silhouette_score(check_x[:,None],check_labels),atol=1e-12)
    comparison=[]; summaries=[]; groups=[]; random_runs=[]; model_params={}; models={}; payloads=[]
    for season in SEASONS:
        idx=data.index[data['get_season']==season]
        frame=data.loc[idx].copy().reset_index(drop=True)
        x=frame['CO3'].to_numpy(float)
        mean,scale=float(x.mean()),float(x.std(ddof=0))
        z=((x-mean)/scale)[:,None]
        with threadpool_limits(limits=1):
            gm,g_rows=grid_gmm(z)
            km,k_rows=kmeans_grid(z)
            for r in g_rows+k_rows: r['季节']=season
            comparison.extend(g_rows+k_rows)
            glab,klab=sorted_labels(gm,z),sorted_labels(km,z)
            prob=gm.predict_proba(z).max(axis=1)
            for j in range(10):
                alt=fit_gmm(z,gm.n_components,gm.covariance_type,BASE_SEED+j+500,1)
                random_runs.append({'季节':season,'随机种子':BASE_SEED+j+500,'K':gm.n_components,
                                    'ARI':float(adjusted_rand_score(glab,sorted_labels(alt,z))),
                                    'BIC':float(alt.bic(z)),'收敛':bool(alt.converged_)})
        data.loc[idx,'GMM组别']=glab
        data.loc[idx,'GMM最大后验概率']=prob
        data.loc[idx,'GMM归属待定']=prob<0.6
        data.loc[idx,'Kmeans组别']=klab
        params=component_params(gm,mean,scale)
        grid=np.linspace(x.min(),x.max(),3001)
        monotone=bool(np.all(np.diff(sorted_labels(gm,((grid-mean)/scale)[:,None]))>=0))
        s={'季节':season,'记录数':len(frame),'站点数':int(frame.Site.nunique()),'日期数':int(frame.Date.nunique()),
           '原始均值':float(x.mean()),'原始中位数':float(np.median(x)),
           'GMM_K':gm.n_components,'GMM方差形式':gm.covariance_type,
           'GMM_BIC':float(gm.bic(z)),'GMM轮廓系数':exact_silhouette_1d(x,glab),
           'GMM平均最大后验概率':float(prob.mean()),'GMM后验概率小于0.6比例':float((prob<0.6).mean()),
           'GMM类别沿浓度单调':monotone,'Kmeans_K':km.n_clusters,
           'Kmeans轮廓系数':exact_silhouette_1d(x,klab),'GMM最小硬分组人数':int(pd.Series(glab).value_counts().min())}
        summaries.append(s)
        for method,lab in [('GMM',glab),('K-means',klab)]:
            for cl in sorted(np.unique(lab)):
                a=x[lab==cl]
                row={'季节':season,'方法':method,'组别':int(cl),'人数':len(a),'占比':len(a)/len(x),
                     '均值':float(a.mean()),'中位数':float(np.median(a)),'标准差':float(a.std(ddof=1)) if len(a)>1 else None,
                     '最小值':float(a.min()),'P25':float(np.quantile(a,.25)),'P75':float(np.quantile(a,.75)),'最大值':float(a.max()),
                     '平均最大后验概率':float(prob[lab==cl].mean()) if method=='GMM' else None}
                if method=='GMM': row.update({k:v for k,v in params[int(cl)-1].items() if k!='组别'})
                groups.append(row)
        model_params[season]={'mean':mean,'scale':scale,'K':gm.n_components,'covariance_type':gm.covariance_type,
                              'parameters':params,'monotone':monotone,
                              'kmeans_centers':sorted((km.cluster_centers_.ravel()*scale+mean).tolist())}
        models[season]=(gm,mean,scale)
        payloads.append((season,frame,args.bootstrap))
        print(json.dumps(s,ensure_ascii=False),flush=True)
    # Save preliminary model output before the computational stability step.
    pd.DataFrame(comparison).to_csv(out/'模型候选比较.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(groups).to_csv(out/'组别统计.csv',index=False,encoding='utf-8-sig')
    (out/'model_parameters.json').write_text(json.dumps(model_params,ensure_ascii=False,indent=2),encoding='utf-8')
    bootstrap=[]
    if args.bootstrap:
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(bootstrap_season,p):p[0] for p in payloads}
            for f in as_completed(futures):
                bootstrap.extend(f.result())
                print('BOOTSTRAP_COMPLETE',futures[f],flush=True)
    boot=pd.DataFrame(bootstrap)
    if len(boot):
        boot=boot.sort_values(['季节','重复'])
        boot.to_csv(out/'日期块重抽样.csv',index=False,encoding='utf-8-sig')
        for s in summaries:
            b=boot[boot['季节']==s['季节']]
            s.update({'Bootstrap次数':len(b),'Bootstrap相同K比例':float(b['与参考K相同'].mean()),
                      'Bootstrap_ARI中位数':float(b.ARI.median()),'Bootstrap_ARI_P10':float(b.ARI.quantile(.1)),
                      'Bootstrap_ARI最小值':float(b.ARI.min()),
                      'Bootstrap_K频数':'; '.join(f'{int(k)}:{v}' for k,v in sorted(b['选中K'].value_counts().items()))})
    pd.DataFrame(random_runs).to_csv(out/'随机初始化稳定性.csv',index=False,encoding='utf-8-sig')
    # Explicitly labelled sensitivity: the main results above retain both flagged records.
    winter=data[data['get_season']=='冬季'].copy()
    kept=winter[winter['数据核查标记']=='']
    xx=kept.CO3.to_numpy(float); mu=float(xx.mean()); sd=float(xx.std(ddof=0)); zz=((xx-mu)/sd)[:,None]
    with threadpool_limits(limits=1):
        sg,sen_rows=grid_gmm(zz)
        sk,sen_krows=kmeans_grid(zz)
    sensitivity={'说明':'仅敏感性分析暂不纳入1335A站2016-02-24和2016-02-25两条；主分析始终保留',
                 '保留记录数':len(kept),'GMM_K':sg.n_components,'GMM方差形式':sg.covariance_type,
                 'GMM分配_共同记录ARI':float(adjusted_rand_score(kept['GMM组别'],sorted_labels(sg,zz))),
                 'Kmeans_K':sk.n_clusters,'Kmeans分配_共同记录ARI':float(adjusted_rand_score(kept['Kmeans组别'],sorted_labels(sk,zz)))}
    print('SENSITIVITY',json.dumps(sensitivity,ensure_ascii=False),flush=True)
    pd.DataFrame(sen_rows+sen_krows).to_csv(out/'冬季核查点敏感性.csv',index=False,encoding='utf-8-sig')
    # Full original fields are preserved in the season CSVs, together with traceable outputs.
    for season in SEASONS:
        subset=data[data.get_season==season].copy()
        subset.to_csv(out/'分季节数据'/f'长沙O3_{season}_全部站点.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.17g')
    detail_cols=['source_excel_row','Date','Site','CO3','get_season','custom_year','GMM组别','GMM最大后验概率','GMM归属待定','Kmeans组别','数据核查标记']
    details=data[detail_cols].copy()
    details['Date']=details['Date'].dt.strftime('%Y-%m-%d')
    stations=[]
    for (season,site),frame in data.groupby(['get_season','Site']):
        for method,col in [('GMM','GMM组别'),('K-means','Kmeans组别')]:
            maxcl=int(data.loc[data.get_season==season,col].max())
            for cl in range(1,maxcl+1):
                n=int((frame[col]==cl).sum())
                stations.append({'季节':season,'站点':site,'方法':method,'组别':cl,'该组记录数':n,'站点季节记录数':len(frame),'站内占比':n/len(frame)})
    station_df=pd.DataFrame(stations)
    station_df.to_csv(out/'站点组别占比.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summaries).to_csv(out/'季节结果汇总.csv',index=False,encoding='utf-8-sig')
    plot_setup()
    fig,axes=plt.subplots(2,2,figsize=(12,8.2))
    for ax,season in zip(axes.flat,SEASONS):
        x=data.loc[data.get_season==season,'CO3'].to_numpy(float)
        gm,mu,sd=models[season]
        grid=np.linspace(max(0,x.min()-5),x.max()+5,1200)
        ax.hist(x,bins=np.arange(0,311,10),density=True,color='#DCE5ED',edgecolor='white',label='全部站点日记录')
        density=np.zeros_like(grid)
        for i,p in enumerate(model_params[season]['parameters']):
            y=p['组分权重']*norm.pdf(grid,p['组分均值'],p['组分标准差'])
            density+=y
            ax.plot(grid,y,color=COLORS[i],linewidth=1.7,label=f'G{i+1}  均值 {p["组分均值"]:.1f}')
        ax.plot(grid,density,color='#263B4C',linewidth=2.2,label='GMM总密度')
        ax.set(title=f'{season}  |  n={len(x):,}  |  GMM {gm.n_components}组',xlabel='O₃ 原始数值（CO3）',ylabel='概率密度')
        ax.set_xlim(0,310);ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8,frameon=False)
    fig.suptitle('长沙各季节 O₃ 分布与 GMM 拟合',fontsize=17,y=.995)
    fig.text(.5,.01,'统计口径与单位待确认；全站点记录等权；G组为统计组分，编号仅在本季节有效。',ha='center',fontsize=10,color='#52616E')
    fig.tight_layout(rect=(0,.04,1,.97))
    fig.savefig(out/'图件'/'01_四季O3分布与聚类.png',dpi=200)
    fig.savefig(out/'图件'/'01_四季O3分布与聚类.svg')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    gdf=pd.DataFrame(groups)
    for ax,method in zip(axes,['GMM','K-means']):
        for i,season in enumerate(SEASONS):
            sub=gdf[(gdf['季节']==season)&(gdf['方法']==method)]
            left=0
            for _,r in sub.iterrows():
                ax.barh(i,r['占比'],left=left,color=COLORS[int(r['组别'])-1],edgecolor='white',height=.58)
                if r['占比']>.08: ax.text(left+r['占比']/2,i,f'组{int(r["组别"])}\n{r["占比"]:.0%}',ha='center',va='center',fontsize=9,color='#152A38')
                left+=r['占比']
        ax.set(yticks=range(4),yticklabels=SEASONS,xlim=(0,1),title=method,xlabel='站点日记录占比')
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.invert_yaxis()
    fig.suptitle('四季统计组别占比',fontsize=16)
    fig.text(.5,.015,'颜色表示各季节内的均值排序；同色不表示跨季节的同一浓度区间。',ha='center',fontsize=10,color='#52616E')
    fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(out/'图件'/'02_四季组别占比.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,season in zip(axes.flat,SEASONS):
        sub=station_df[(station_df['季节']==season)&(station_df['方法']=='GMM')]
        pivot=sub.pivot(index='站点',columns='组别',values='站内占比').sort_index()
        im=ax.imshow(pivot.to_numpy(),vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set(yticks=range(len(pivot)),yticklabels=pivot.index,xticks=range(len(pivot.columns)),xticklabels=[f'G{c}' for c in pivot.columns],title=season)
        for (i,j),v in np.ndenumerate(pivot.to_numpy()): ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v>.5 else '#16344A',fontsize=9)
    fig.suptitle('各站点在季节内的 GMM 组别占比',fontsize=16)
    fig.tight_layout(rect=(0,.02,.92,.94));cb=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.025,pad=.035);cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.savefig(out/'图件'/'03_站点组别占比热力图.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7.5))
    comp=pd.DataFrame(comparison)
    for ax,season in zip(axes.flat,SEASONS):
        for cov,style in [('full','-o'),('tied','--s')]:
            a=comp[(comp['季节']==season)&(comp['方法']=='GMM')&(comp['方差形式']==cov)]
            ax.plot(a['K'],a['与最小BIC之差'],style,label='各组方差独立' if cov=='full' else '各组共用方差',markersize=4)
        ax.set(title=season,xlabel='候选组分数 K',ylabel='ΔBIC（越低越好）',xticks=range(1,7));ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=9)
    fig.suptitle('GMM 组分数与方差形式选择',fontsize=16)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out/'图件'/'04_GMM模型选择.png',dpi=200);plt.close(fig)
    meta={'source':str(args.source),'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),
          'n_records':len(data),'features':['CO3'],'unit':'待确认','aggregation':'不进行站点平均；每条站点日记录等权',
          'seed':BASE_SEED,'gmm_candidates':{'K':list(range(1,7)),'covariance':['full','tied'],'n_init':20,'tol':1e-4,'reg_covar':1e-6},
          'bootstrap':{'repetitions_per_season':args.bootstrap,'block_days':7,'n_init':5,'reselect_K_and_covariance':True},
          'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__},
          'summaries':summaries,'winter_sensitivity':sensitivity}
    (out/'analysis_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    # JSON payload for the artifact-tool workbook builder, with no Excel authoring by Python.
    payload={'summary':summaries,'comparison':comparison,'groups':groups,
             'detail_headers':detail_cols,'details':details.where(pd.notna(details),None).values.tolist(),
             'stations':stations,'bootstrap':bootstrap,'random_runs':random_runs,'sensitivity':sensitivity,'metadata':meta}
    (out/'workbook_payload.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')
    assert int(sum(s['记录数'] for s in summaries))==len(raw)
    assert data['source_excel_row'].is_unique and data['GMM组别'].gt(0).all()
    assert data['GMM最大后验概率'].between(0,1).all()
    # Round-trip checks cover all original values and complete row preservation in season CSVs.
    recovered=pd.concat([pd.read_csv(out/'分季节数据'/f'长沙O3_{s}_全部站点.csv') for s in SEASONS]).sort_values('source_excel_row')
    assert recovered['source_excel_row'].tolist()==data['source_excel_row'].tolist()
    assert np.array_equal(recovered['CO3'].to_numpy(),raw['CO3'].to_numpy())
    assert np.array_equal(recovered['Site'].to_numpy(),raw['Site'].to_numpy())
    print('ANALYSIS_COMPLETE',str(out),flush=True)

if __name__=='__main__':
    main()
