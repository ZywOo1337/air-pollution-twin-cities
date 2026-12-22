"""All-station Beijing seasonal K-means, using Changsha's physical encoding.

Exact all-record silhouette is evaluated in distance blocks, including repeated
site-day weights. No station averaging and no pollutant-guided K selection.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib,json,time,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_libs'))
sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,silhouette_score
from threadpoolctl import threadpool_limits

SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
OUT=ROOT/'outputs/beijing_analysis_20261116/clustering'
SEASONS=['春季','夏季','秋季','冬季']
PREFIX=dict(zip(SEASONS,['SPR','SUM','AUT','WIN']))
SEED=20261105  # Same fixed seed as the accepted Changsha benchmark.
SECTORS=['N','NE','E','SE','S','SW','W','NW']
BEARINGS=['北','东北','东','东南','南','西南','西','西北']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(data,path):
    data.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g',date_format='%Y-%m-%d')


def encode(ws,wd,blh):
    ws,wd,blh=[np.asarray(v,float) for v in (ws,wd,blh)]
    valid=np.isfinite(wd)
    angles=np.deg2rad(np.where(valid,wd,0))
    circular=np.column_stack([np.sin(angles),np.cos(angles)])
    circular[~valid]=0
    cm=circular[valid].mean(axis=0)
    divisor=float(np.sqrt(circular[valid].var(axis=0,ddof=0).sum()))
    direction=(circular-cm)/divisor
    direction[~valid]=0
    x=np.column_stack([(ws-ws.mean())/ws.std(),(blh-blh.mean())/blh.std(),direction])
    return x,dict(WS_mean=float(ws.mean()),WS_sd=float(ws.std()),BLH_mean=float(blh.mean()),
        BLH_sd=float(blh.std()),direction_sin_cos_mean=cm.tolist(),direction_common_divisor=divisor,
        direction_weight=1.,clustering_coordinates=['z_WS','z_BLH','centered_sin_wd/common_sd','centered_cos_wd/common_sd'])


def exact_silhouettes(x,label_arrays,block=256):
    """One distance pass scores every K, preserving original row multiplicities."""
    unique,inverse=np.unique(x,axis=0,return_inverse=True)
    matrices=[];sizes=[];offsets=[0]
    for labels in label_arrays:
        labels=np.asarray(labels,int)
        k=int(labels.max())+1
        matrix=np.zeros((len(unique),k),float)
        np.add.at(matrix,(inverse,labels),1.)
        matrices.append(matrix);sizes.append(matrix.sum(axis=0));offsets.append(offsets[-1]+k)
    all_counts=np.column_stack(matrices)
    totals=np.zeros(len(matrices),float)
    for start in range(0,len(unique),block):
        stop=min(start+block,len(unique))
        # Exact zero-distance duplicate contribution is implicit in D @ counts.
        distances=cdist(unique[start:stop],unique,'euclidean')
        for j in range(start,stop):distances[j-start,j]=0.
        sums=distances@all_counts
        for m,(counts,size) in enumerate(zip(matrices,sizes)):
            current=counts[start:stop]
            distances_to_classes=sums[:,offsets[m]:offsets[m+1]]
            for c in range(len(size)):
                mask=current[:,c]>0
                a=distances_to_classes[mask,c]/max(size[c]-1,1)
                alternatives=distances_to_classes[mask]/size
                alternatives[:,c]=np.inf
                b=alternatives.min(axis=1)
                denom=np.maximum(a,b)
                score=np.divide(b-a,denom,out=np.zeros_like(a),where=denom>0)
                if size[c]<=1:score[:]=0
                totals[m]+=np.dot(score,current[mask,c])
    return (totals/len(x)).tolist(),len(unique)


def rank_labels(labels,blh):
    mapping={c:i+1 for i,c in enumerate(sorted(np.unique(labels),key=lambda c:float(np.mean(blh[labels==c]))))}
    return np.asarray([mapping[c] for c in labels],int)


def day_blocks(frame):
    packs=[]
    for year,group in frame.groupby('custom_year',sort=True):
        year=int(year);season=group.get_season.iloc[0]
        if season=='春季':start,end=pd.Timestamp(year,3,1),pd.Timestamp(year,5,31)
        elif season=='夏季':start,end=pd.Timestamp(year,6,1),pd.Timestamp(year,8,31)
        elif season=='秋季':start,end=pd.Timestamp(year,9,1),pd.Timestamp(year,11,30)
        else:start,end=pd.Timestamp(year,12,1),pd.Timestamp(year+1,3,1)-pd.Timedelta(days=1)
        bydate={date:np.asarray(ix,int) for date,ix in group.groupby('Date').groups.items()}
        packs.append([bydate.get(d,np.array([],int)) for d in pd.date_range(start,end)])
    return packs


def subset_blocks(packs,rng):
    selected=[]
    for days in packs:
        offset=int(rng.integers(0,7));blocks=[];pos=0
        if offset:blocks.append(list(range(offset)));pos=offset
        while pos<len(days):blocks.append(list(range(pos,min(pos+7,len(days)))));pos+=7
        n=max(1,min(len(blocks),int(round(.8*len(blocks)))))
        for b in rng.choice(len(blocks),size=n,replace=False):
            selected.extend(days[d] for d in blocks[b])
    idx=np.sort(np.concatenate(selected));assert len(idx)==len(np.unique(idx))
    return idx


def season_worker(season,frame,reps):
    frame=frame.reset_index(drop=True)
    with threadpool_limits(limits=1):
        x,scaling=encode(frame.Wind_speed,frame.Wind_from_deg,frame.Day_BLH)
        models=[];candidate_rows=[]
        for k in range(2,9):
            before=time.perf_counter()
            model=KMeans(n_clusters=k,n_init=50,max_iter=500,tol=1e-4,random_state=SEED).fit(x)
            models.append(model)
            counts=np.bincount(model.labels_,minlength=k)
            candidate_rows.append(dict(season=season,K=k,n_records=len(frame),
                inertia=float(model.inertia_),min_cluster_n=int(counts.min()),
                min_cluster_fraction=float(counts.min()/len(frame)),eligible=bool(counts.min()/len(frame)>=.01),
                fit_seconds=time.perf_counter()-before))
        scores,n_unique=exact_silhouettes(x,[m.labels_ for m in models])
        for row,score in zip(candidate_rows,scores):row['silhouette_exact_all_records']=score;row['unique_physical_rows']=n_unique
        best=max([r for r in candidate_rows if r['eligible']],key=lambda r:(r['silhouette_exact_all_records'],-r['K']))
        model=models[best['K']-2]
        labels=rank_labels(model.labels_,frame.Day_BLH.to_numpy())
        frame['Kmeans_cluster']=labels
        frame['Cluster']=labels
        frame['Regime_code']=[f'{PREFIX[season]}-C{c}' for c in labels]
        packs=day_blocks(frame);rng=np.random.default_rng(SEED+1000*SEASONS.index(season))
        stability=[]
        for rep in range(reps):
            idx=subset_blocks(packs,rng)
            sub=KMeans(n_clusters=best['K'],n_init=50,max_iter=500,tol=1e-4,random_state=SEED).fit(x[idx])
            stability.append(dict(season=season,replicate=rep+1,K=best['K'],n_sample=len(idx),sample_fraction=len(idx)/len(x),
                ARI_subset=float(adjusted_rand_score(labels[idx],sub.labels_)),
                ARI_full_reassigned=float(adjusted_rand_score(labels,sub.predict(x)))))
        sd=pd.DataFrame(stability)
        best=dict(best,stability_repetitions=reps,stability_ARI_median=float(sd.ARI_subset.median()),
            stability_ARI_q25=float(sd.ARI_subset.quantile(.25)),stability_ARI_q75=float(sd.ARI_subset.quantile(.75)))
        # Test the exact multiplicity-based score against sklearn on a real subset.
        real=np.random.default_rng(SEED).choice(len(x),size=min(700,len(x)),replace=False)
        scored,_=exact_silhouettes(x[real],[model.labels_[real]],block=100)
        reference=float(silhouette_score(x[real],model.labels_[real]))
        assert abs(scored[0]-reference)<1e-10,(scored[0],reference)
        print('COMPLETE',PREFIX[season],len(frame),'K',best['K'],'silhouette',best['silhouette_exact_all_records'],
              'ARI',best['stability_ARI_median'],flush=True)
        return frame,candidate_rows,best,scaling,sd


def profiles_and_highs(data):
    thresholds=data.groupby(['Site','get_season'])[['CPM','CO3']].quantile(.75).rename(columns={'CPM':'PM25_P75','CO3':'O3_P75'}).reset_index()
    data=data.merge(thresholds,on=['Site','get_season'],how='left',validate='many_to_one')
    valid=data.CPM.notna()&data.CO3.notna()
    data['Joint_high']=np.where(valid,(data.CPM>=data.PM25_P75)&(data.CO3>=data.O3_P75),np.nan)
    data['Compound_state']=np.select([~valid,(data.CPM>=data.PM25_P75)&(data.CO3>=data.O3_P75),
        data.CPM>=data.PM25_P75,data.CO3>=data.O3_P75],['目标缺测','同日双高','仅PM₂.₅高值','仅O₃高值'],default='均非高值')
    profiles=[]
    for season in SEASONS:
        part=data[data.get_season==season]
        for c,g in part.groupby('Kmeans_cluster'):
            wd=g.Wind_from_deg.dropna();a=np.deg2rad(wd.to_numpy(dtype=float))
            sn,cs=np.sin(a).mean(),np.cos(a).mean()
            mean_from=float(np.degrees(np.arctan2(sn,cs))%360);R=float(np.hypot(sn,cs))
            direction='来向分散' if R<.2 else BEARINGS[int(np.floor(((mean_from+22.5)%360)/45))]+'向'
            speed='较弱风' if g.Wind_speed.median()<part.Wind_speed.median() else '较强风'
            boundary='较低边界层' if g.Day_BLH.median()<part.Day_BLH.median() else '较高边界层'
            desc=f'{direction}、{speed}、{boundary}'
            code=f'{PREFIX[season]}-C{c}';data.loc[data.Regime_code.eq(code),'Regime_description']=desc
            row=dict(season=season,cluster=int(c),class_id=int(c),code=code,description=desc,n=len(g),
                fraction=len(g)/len(part),season_fraction=len(g)/len(part),site_n=g.Site.nunique(),date_n=g.Date.nunique(),
                WD_circular_mean_deg=mean_from,direction_R=R,direction_label=direction,wind_direction_valid_n=len(wd),
                wind_direction_undefined_n=len(g)-len(wd),RH_median=float(g.Day_RH.median()),
                PM25_median=float(g.CPM.median()),O3_MDA8_median=float(g.CO3.median()),
                paired_n=int(g.Joint_high.notna().sum()),joint_high_n=int(g.Joint_high.eq(1).sum()),
                joint_high_fraction=float(g.Joint_high.mean()))
            for col,prefix in [('Wind_speed','WS'),('Day_BLH','BLH')]:
                row[prefix+'_mean']=float(g[col].to_numpy(dtype=float).mean())
                for q,name in [(0,'min'),(.25,'q25'),(.5,'median'),(.75,'q75'),(1,'max')]:row[prefix+'_'+name]=float(g[col].quantile(q))
            sectors=np.floor(((wd.to_numpy()+22.5)%360)/45).astype(int)
            for i,sector in enumerate(SECTORS):row['p_'+sector]=float(np.mean(sectors==i))
            profiles.append(row)
    return data,pd.DataFrame(profiles),thresholds


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    fields=['Date','Site','station_name','network_epoch','Lon','Lat','grid_lat','grid_lon','custom_year','get_season',
        'Wind_speed','Wind_from_deg','Day_U10','Day_V10','Day_BLH','Day_RH','Day_T2m','Day_SSR','Day_TP',
        'CPM','CO3','valid_cluster_physical','valid_dual_target','source_ozone_extreme_review']
    source=pd.read_parquet(SOURCE,columns=fields)
    source['Date']=pd.to_datetime(source.Date).dt.as_unit('ns')
    assert len(source)==127225 and not source.duplicated(['Date','Site']).any()
    assert source.valid_cluster_physical.all()
    assert source.groupby('Date').Site.size().eq(35).all()
    source['source_station_day_id']=np.arange(1,len(source)+1)
    protocol=dict(source=str(SOURCE),source_sha256=sha(SOURCE),n_records=len(source),
        physical_inputs=['Wind_speed','Wind_from_deg','Day_BLH'],no_station_averaging=True,
        fit='all station-day records; no training subsampling',K_candidates=list(range(2,9)),
        K_selection='maximum exact all-record Euclidean silhouette among K=2..8 with min class share>=0.01',
        final_numbering='ascending class mean BLH within season; C numbers do not correspond across seasons or cities',
        kmeans=dict(n_init=50,max_iter=500,tol=.0001,random_state=SEED),
        stability=dict(repetitions=40,block_days=7,sampling='80% nonoverlapping blocks without replacement within research-year season',
            scaler='fixed full-season physical encoding, matching Changsha protocol'),
        dual_high='same Site/version and season full-period P75 of each valid target; paired-valid denominator only',
        encoding_reference=str(ROOT/'analysis/met_benchmark_common.py'),encoding_reference_sha256=sha(ROOT/'analysis/met_benchmark_common.py'))
    (OUT/'聚类计算协议.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    results=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(season_worker,s,source.loc[source.get_season.eq(s)].copy(),40) for s in SEASONS]
        for task in as_completed(tasks):results.append(task.result())
    data=pd.concat([r[0] for r in results]).sort_values('source_station_day_id').reset_index(drop=True)
    data,profiles,thresholds=profiles_and_highs(data)
    candidate=pd.DataFrame([row for r in results for row in r[1]])
    selected=pd.DataFrame([r[2] for r in results])
    stability=pd.concat([r[4] for r in results],ignore_index=True)
    data.to_parquet(OUT/'北京全部站点_Kmeans聚类结果.parquet',index=False)
    write_csv(data,OUT/'北京全部站点_Kmeans聚类结果.csv')
    for table,name in [(profiles,'类别特征与占比.csv'),(thresholds,'逐站分季双高P75阈值.csv'),
                       (candidate,'Kmeans_全部K候选.csv'),(selected,'Kmeans_分季选择与稳定性.csv'),
                       (stability,'Kmeans_日期块子抽样稳定性.csv')]:write_csv(table,OUT/name)
    write_csv(profiles,OUT/'Fig01_北京分季气象聚类雷达图_绘图数据.csv')
    write_csv(profiles,OUT/'Fig02_北京气象类别占比与分布_绘图数据.csv')
    write_csv(profiles[['season','cluster','code','n','paired_n','joint_high_n','joint_high_fraction']],OUT/'Fig03_北京类别内观测双高比例_绘图数据.csv')
    summary={'source_sha256':protocol['source_sha256'],'all_records':len(data),'assigned_records':int(data.Kmeans_cluster.notna().sum()),
        'same_station_day_keys':True,'site_versions':int(data.Site.nunique()),'concurrent_sites_per_day':35,
        'selected_models':selected.to_dict('records'),'encodings':{r[0].get_season.iloc[0]:r[3] for r in results},
        'classes':len(profiles),'paired_targets':int(data.Joint_high.notna().sum()),
        'exact_silhouette_independent_sklearn_subset_check':'all four seasons passed at1e-10',
        'pollutants_used_for_K_selection':False,'clustered_RH':False}
    (OUT/'聚类核验与结果.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    assert len(data)==127225 and profiles.n.sum()==127225 and data.Joint_high.notna().sum()==115891
    assert np.allclose(profiles.groupby('season').fraction.sum(),1)
    assert not data.duplicated(['Date','Site']).any()
    print(json.dumps({'rows':len(data),'classes':len(profiles),'models':selected.to_dict('records')},ensure_ascii=True),flush=True)


if __name__=='__main__':main()
