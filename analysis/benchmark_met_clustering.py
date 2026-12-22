"""All-record, season-specific K-means / CLASSIX / HDBSCAN comparison.

No station averaging, deduplication, jitter, target-pollutant tuning or forced
assignment of HDBSCAN noise. Fixed physical encoding from the corrected analysis.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import sys
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.analysis_libs').exists():sys.path.insert(0,str(ROOT/'.analysis_libs'))
import argparse,json,hashlib,warnings,time,importlib.metadata
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans,HDBSCAN
from sklearn.metrics import adjusted_rand_score,silhouette_score
from threadpoolctl import threadpool_limits
from classix import CLASSIX
import classix
from met_benchmark_common import encode,SEASONS,SEED,day_blocks

BASE=ROOT/'outputs'/'changsha_speed_direction_corrected_20261105'
OUT=ROOT/'outputs'/'changsha_clustering_benchmark_20261105'
METHODS=['K-means','CLASSIX','HDBSCAN']

class Metric:
    """Exact silhouette of any assigned subset, keeping all record multiplicities.

Duplicate feature rows may have different labels; a unique-point x label count
matrix handles that case too, without changing labels or original weights.
"""
    def __init__(self,x):
        self.x=x
        self.unique,self.inverse,self.counts=np.unique(x,axis=0,return_inverse=True,return_counts=True)
        self.dist=cdist(self.unique,self.unique)

    def silhouette(self,labels,mask=None):
        labels=np.asarray(labels)
        use=labels>=0
        if mask is not None:use &= np.asarray(mask,bool)
        classes=np.unique(labels[use]);n=int(use.sum())
        if len(classes)<2 or n<=len(classes):return None
        ci=np.searchsorted(classes,labels[use])
        matrix=np.zeros((len(self.unique),len(classes)),float)
        np.add.at(matrix,(self.inverse[use],ci),1)
        sizes=matrix.sum(axis=0)
        sums=self.dist@matrix
        total=0.
        for j in range(len(classes)):
            ix=np.flatnonzero(matrix[:,j]>0)
            a=sums[ix,j]/max(sizes[j]-1,1)
            bmat=sums[ix]/sizes
            bmat[:,j]=np.inf
            b=bmat.min(axis=1)
            denom=np.maximum(a,b)
            s=np.divide(b-a,denom,out=np.zeros_like(a),where=denom>0)
            if sizes[j]<=1:s[:]=0
            total+=np.dot(s,matrix[ix,j])
        return float(total/n)

    def duplicate_disagreement_fraction(self,labels):
        frame=pd.DataFrame({'u':self.inverse,'label':labels})
        counts=frame.groupby('u').label.nunique()
        mixed=counts[counts>1].index
        return float(np.isin(self.inverse,mixed).mean())

def basic_metrics(labels,cache):
    valid=labels>=0;classes,counts=np.unique(labels[valid],return_counts=True)
    k=len(classes)
    min_share=float(counts.min()/len(labels)) if k else 0.
    structurally_valid=2<=k<=8 and min_share>=.01
    return {'K':k,'coverage':float(valid.mean()),'noise_n':int((~valid).sum()),
            'min_cluster_n':int(counts.min()) if k else 0,'min_cluster_fraction':min_share,
            'silhouette_assigned':cache.silhouette(labels) if structurally_valid else None,
            'within_cluster_window':structurally_valid}

def instantiate(method,params,n):
    if method=='K-means':
        return KMeans(n_clusters=int(params['K']),n_init=50,max_iter=500,tol=1e-4,random_state=SEED)
    if method=='CLASSIX':
        return CLASSIX(radius=params['radius'],minPts=max(2,int(np.ceil(params['min_fraction']*n))),
                       sorting='pca',metric='euclidean',group_merging=params['group_merging'],
                       post_alloc=params['post_alloc'],mergeScale=1.5,mergeTinyGroups=True,verbose=0)
    return HDBSCAN(min_cluster_size=max(2,int(np.ceil(params['min_fraction']*n))),
                   min_samples=int(params['min_samples']),cluster_selection_epsilon=params['epsilon'],
                   cluster_selection_method='eom',allow_single_cluster=False,metric='euclidean',
                   n_jobs=1,copy=True)

def run_fit(method,params,x):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        start=time.perf_counter();model=instantiate(method,params,len(x));model.fit(x)
        elapsed=time.perf_counter()-start
    labels=np.asarray(model.labels_,int)
    scale=float(model.dataScale_) if method=='CLASSIX' else None
    return labels,elapsed,[str(w.message) for w in caught],scale

def grid(method):
    if method=='K-means':return [{'K':k} for k in range(2,9)]
    if method=='CLASSIX':
        return [{'radius':r,'min_fraction':f,'group_merging':g,'post_alloc':p}
                for g,p in [('distance',True),('density',False)]
                for r in [.08,.12,.18,.25,.35,.50,.70,1.0] for f in [.01,.03,.05]]
    return [{'min_fraction':f,'min_samples':s,'epsilon':e}
            for f in [.02,.03,.05,.10] for s in [15,30,60] for e in [0.,.10,.20]]

def select(rows,threshold=.90):
    eligible=[r for r in rows if r.get('within_cluster_window') and r['coverage']>=threshold and r['silhouette_assigned'] is not None]
    if eligible:
        return max(eligible,key=lambda r:(r['silhouette_assigned'],r['coverage'],-r['K'])),True
    # Explicit diagnostic fallback, never relabelled as an eligible solution.
    pool=[r for r in rows if r.get('within_cluster_window')] or [r for r in rows if 'coverage' in r]
    return max(pool,key=lambda r:(r['coverage'],r.get('silhouette_assigned') if r.get('silhouette_assigned') is not None else -2)),False

def rank_labels(labels,blh):
    result=np.full(len(labels),-1,dtype=int)
    classes=np.unique(labels[labels>=0])
    order=sorted(classes,key=lambda c:np.mean(blh[labels==c]))
    for i,c in enumerate(order):result[labels==c]=i+1
    return result

def common_ari(a,b):
    common=(a>=0)&(b>=0)
    value=None
    if len(np.unique(a[common]))>=2 and len(np.unique(b[common]))>=2:
        value=float(adjusted_rand_score(a[common],b[common]))
    return value,float(common.mean())

def subsample(packs,rng,fraction=.8):
    selected=[]
    for days in packs:
        # Randomize the block boundary; blocks do not overlap and are sampled
        # without replacement, so no weather record is artificially duplicated.
        offset=int(rng.integers(0,7))
        blocks=[];pos=0
        if offset:
            blocks.append(list(range(offset)));pos=offset
        while pos<len(days):
            blocks.append(list(range(pos,min(pos+7,len(days)))));pos+=7
        take=max(1,min(len(blocks),int(round(fraction*len(blocks)))))
        chosen=rng.choice(len(blocks),size=take,replace=False)
        for j in chosen:
            selected.extend(days[d] for d in blocks[j])
    ids=np.sort(np.concatenate(selected))
    assert len(ids)==len(np.unique(ids))
    return ids

def season_worker(item):
    season,frame,n_reps,outstr=item;out=Path(outstr)
    frame=frame.reset_index(drop=True)
    with threadpool_limits(limits=1):
        x,scaling=encode(frame.Wind_speed,frame.Wind_from_deg,frame.Day_BLH)
        cache=Metric(x);rows=[];stored={};selected=[];sensitivity=[]
        for method in METHODS:
            for number,params in enumerate(grid(method),1):
                cid=f'{method}_{number:02d}'
                row={'season':season,'method':method,'candidate_id':cid,'params':params,'params_json':json.dumps(params,sort_keys=True)}
                try:
                    lab,elapsed,warn,scale=run_fit(method,params,x)
                    row.update(basic_metrics(lab,cache));row.update({'fit_seconds':elapsed,'warnings':warn,'classix_scalar':scale})
                    stored[cid]=lab
                except Exception as exc:
                    row.update({'error':repr(exc),'warnings':[]})
                rows.append(row)
            candidates=[r for r in rows if r['method']==method and 'coverage' in r]
            if not candidates:raise RuntimeError(f'All {method} fits failed in {season}')
            winner,eligible=select(candidates,.90)
            result={**winner,'eligible_90pct':eligible}
            result['label_column']=method.replace('-','')
            lab=rank_labels(stored[winner['candidate_id']],frame.Day_BLH.to_numpy())
            stored[method]=lab
            result['duplicate_disagreement_fraction']=cache.duplicate_disagreement_fraction(lab)
            for threshold in [.8,.90,.95]:
                alt,ok=select(candidates,threshold)
                sensitivity.append({'season':season,'method':method,'coverage_threshold':threshold,
                                    'eligible':ok,'candidate_id':alt['candidate_id'],'K':alt['K'],
                                    'coverage':alt['coverage'],'silhouette_assigned':alt['silhouette_assigned']})
            selected.append(result)
            print('GRID_DONE',season,method,'K',result['K'],'coverage',round(result['coverage'],4),'eligible',eligible,flush=True)
        common=np.logical_and.reduce([stored[m]>=0 for m in METHODS])
        for r in selected:
            r['common_coverage']=float(common.mean())
            r['silhouette_common']=cache.silhouette(stored[r['method']],common)
        pairwise=[]
        for i,a in enumerate(METHODS):
            for b in METHODS[i+1:]:
                mask=(stored[a]>=0)&(stored[b]>=0)
                pairwise.append({'season':season,'method_a':a,'method_b':b,'coverage':float(mask.mean()),
                                 'silhouette_a':cache.silhouette(stored[a],mask),
                                 'silhouette_b':cache.silhouette(stored[b],mask)})
        # Save a full-grid checkpoint before the stability step.
        (out/f'checkpoint_{SEASONS.index(season)}.json').write_text(json.dumps({'rows':rows,'selected':selected},ensure_ascii=False,indent=2),encoding='utf-8')
        packs=day_blocks(frame);rng=np.random.default_rng(SEED+1000*SEASONS.index(season))
        stability=[]
        for b in range(n_reps):
            ix=subsample(packs,rng)
            for ref in selected:
                method=ref['method'];lab,elapsed,warn,scale=run_fit(method,ref['params'],x[ix])
                ari,support=common_ari(stored[method][ix],lab)
                normal=lab>=0
                stability.append({'season':season,'method':method,'replicate':b+1,'sample_n':len(ix),
                                  'sample_fraction':len(ix)/len(x),'K':int(len(np.unique(lab[normal]))),
                                  'coverage':float(normal.mean()),'ARI_common_assigned':ari,
                                  'common_assigned_fraction_of_sample':support,
                                  'noise_state_agreement':float(np.mean((stored[method][ix]<0)==(lab<0))),
                                  'ARI_including_noise_supplement':float(adjusted_rand_score(stored[method][ix],lab)),
                                  'classix_scalar':scale,'warning_n':len(warn)})
        sdf=pd.DataFrame(stability)
        for ref in selected:
            s=sdf[sdf.method==ref['method']];valid=s.ARI_common_assigned.dropna()
            ref.update({'stability_repetitions':len(s),'stability_valid_repetitions':len(valid),
                        'stability_ARI_median':float(valid.median()) if len(valid) else None,
                        'stability_ARI_q25':float(valid.quantile(.25)) if len(valid) else None,
                        'stability_ARI_q75':float(valid.quantile(.75)) if len(valid) else None,
                        'stability_common_fraction_median':float(s.common_assigned_fraction_of_sample.median()),
                        'stability_coverage_median':float(s.coverage.median()),
                        'stability_same_K_fraction':float((s.K==ref['K']).mean()),
                        'stability_noise_agreement_median':float(s.noise_state_agreement.median())})
        # Three independent row-order checks; labels are returned to original IDs.
        permutations=[];prng=np.random.default_rng(SEED+9000+SEASONS.index(season))
        for b in range(3):
            perm=prng.permutation(len(x))
            for ref in selected:
                lab,elapsed,warn,scale=run_fit(ref['method'],ref['params'],x[perm])
                reordered=np.empty_like(lab);reordered[perm]=lab
                ari,support=common_ari(stored[ref['method']],reordered)
                permutations.append({'season':season,'method':ref['method'],'replicate':b+1,
                                     'ARI_common_assigned':ari,'common_fraction':support,
                                     'noise_state_agreement':float(np.mean((stored[ref['method']]<0)==(reordered<0)))})
        return {'season':season,'ids':frame.source_excel_row.tolist(),'labels':{m:stored[m].tolist() for m in METHODS},
                'selected':selected,'grid':rows,'stability':stability,'threshold_sensitivity':sensitivity,
                'pairwise':pairwise,'permutations':permutations,'scaling':scaling}

def validate_metric():
    x=np.array([[0,0],[0,0],[.1,0],[1,1],[1,1],[1.2,1.1],[5,5]],float)
    labels=np.array([0,0,0,1,1,1,-1])
    m=Metric(x)
    assert np.isclose(m.silhouette(labels),silhouette_score(x[labels>=0],labels[labels>=0]),atol=1e-12)
    labels=np.array([0,1,0,1,1,0,-1])  # same point, different labels
    assert np.isclose(m.silhouette(labels),silhouette_score(x[labels>=0],labels[labels>=0]),atol=1e-12)
    assert m.silhouette(np.full(len(x),-1)) is None
    assert m.silhouette(np.zeros(len(x),int)) is None

def main():
    p=argparse.ArgumentParser();p.add_argument('--repetitions',type=int,default=30);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--input',type=Path,default=BASE/'长沙全部站点_风速风向转换及聚类.csv')
    p.add_argument('--source-metadata',type=Path,default=BASE/'修正版分析元数据.json')
    args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    validate_metric()
    data=pd.read_csv(args.input,float_precision='round_trip')
    data.Date=pd.to_datetime(data.Date)
    assert len(data)==35646 and data.Site.nunique()==10 and data.source_excel_row.is_unique
    cols=['source_excel_row','Date','Site','custom_year','get_season','Wind_speed','Wind_from_deg','Day_BLH']
    results=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(season_worker,(s,data.loc[data.get_season==s,cols].copy(),args.repetitions,str(out))) for s in SEASONS]
        for f in as_completed(futures):
            r=f.result();results.append(r);print('SEASON_COMPLETE',r['season'],flush=True)
    results.sort(key=lambda r:SEASONS.index(r['season']))
    selected=[r for s in results for r in s['selected']]
    for season in results:
        ix=np.asarray(season['ids'])-2
        for method,lab in season['labels'].items():data.loc[ix,f'{method}_label']=lab
    for method in METHODS:data[f'{method}_label']=data[f'{method}_label'].astype(int)
    data.to_csv(out/'长沙全部站点_三方法逐条结果.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d',float_format='%.17g')
    for key,filename in [('grid','全部候选参数.csv'),('stability','日期块子抽样稳定性.csv'),
                         ('threshold_sensitivity','覆盖率门槛敏感性.csv'),('pairwise','共同覆盖两两比较.csv'),
                         ('permutations','输入行顺序敏感性.csv')]:
        pd.DataFrame([r for s in results for r in s[key]]).to_csv(out/filename,index=False,encoding='utf-8-sig')
    pd.DataFrame(selected).to_csv(out/'三方法比较汇总.csv',index=False,encoding='utf-8-sig')
    base_meta=json.loads(args.source_metadata.read_text(encoding='utf-8'))
    meta={'n':len(data),'sites':int(data.Site.nunique()),'source':base_meta['source'],'source_sha256':base_meta['source_sha256'],
          'input_file':str(args.input),
          'physical_inputs':['Wind_speed','Wind_from_deg','Day_BLH'],'selection_rule':{'coverage_min':.90,'K_min':2,'K_max':8,'min_cluster_fraction':.01,'criterion':'max assigned-only exact silhouette among eligible candidates'},
          'selection_note':'Working rules, not universal standards. A fallback diagnostic is explicitly marked if no eligible solution exists.',
          'stability_rule':{'repetitions':args.repetitions,'calendar_block_days':7,'target_fraction':.8,'replacement':False,
                            'same_dates_for_all_methods':True,'fixed_selected_hyperparameters':True,'class_size_thresholds_rescaled_as_fractions':True,
                            'metric':'ARI on sampled records assigned by both main and refitted model; support reported separately'},
          'classix_internal_scaling':'center each column, divide whole matrix by one scalar; radius fixed in internal units in subsamples',
          'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,
                      'scikit-learn':importlib.metadata.version('scikit-learn'),'classixclustering':importlib.metadata.version('classixclustering'),
                      'classix_cython':bool(classix.cython_is_available(verbose=0))},'selected':selected,
          'season_scaling':{r['season']:r['scaling'] for r in results}}
    (out/'比较分析元数据.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('BENCHMARK_COMPLETE',str(out),flush=True)

if __name__=='__main__':main()
