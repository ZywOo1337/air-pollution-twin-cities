"""Independent CPU and calendar-block audit of chemical interaction sensitivity.

Default registers checks without reading the new effects. run() is called by
the source-bound producer only after its full115891-row completion record.
No training, CUDA calls or producer aggregation functions are used here.
"""
from pathlib import Path
import os,sys,json,hashlib,argparse,gc
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'analysis'))
BASE=ROOT/'outputs/beijing_optimization_20261117'
OUT=BASE/'chemical_interaction_sensitivity';BLOCK=BASE/'blocked_interpolation'
EX=BASE/'retrospective_explanations';REF=EX/'interactions'
CONTEXT='CPM__chemical_plus_O3';REFERENCE_CONTEXT='CPM__conditional_O3__shared39'
FIELDS=['main_i','main_j','ordinary_i','ordinary_j','pair_2phi']
KEYS=['source_row','Date','Site'];SEASONS=['春季','夏季','秋季','冬季']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix(path.suffix+'.part')
    part.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');part.replace(path)
def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def register():
    registration=read(OUT/'registration.json')
    assert registration['dependencies_sha256'][str(Path(__file__).resolve())]==sha(__file__)
    files=[Path(__file__),ROOT/'analysis/beijing_chemical_interaction_sensitivity_v3.py',
        ROOT/'analysis/beijing_optimization_evaluation_v2.py',ROOT/'analysis/beijing_exact_pair_shap.py',
        BLOCK/'protocol.json',REF/'all_OOF_exact_pair.parquet',REF/'complete.json']
    body={'version':'independent-chemical-interaction-CPU-and-calendar-audit-v3',
        'auditor_sha256':sha(__file__),'producer_registration_sha256':sha(OUT/'registration.json'),
        'producer_registration_signature':registration['signature'],
        'source_bound_before_new_calculation':'Auditor source hash is frozen in producer registration before any new chemical pair calculation.',
        'checks':'All source keys, original labels and both model inputs; all ordinary values; deterministic independent CPU native interaction checks; right-closed bins via independent upper-edge search; independently regenerated2000 calendar-block draws, all650 bins,14 subset summaries and shape descriptors.',
        'no_training':True,'no_CUDA':True,'reference_rows':115891,
        'CPU_sample_seed':20261123,'calendar_draw_seed':20261119,
        'dependencies_sha256':{str(p.resolve()):sha(p) for p in files}}
    body['signature']=digest(body);path=OUT/'independent_audit_registration.json'
    if path.exists():assert read(path)==body,'Independent chemical audit registration changed'
    else:save(path,body)
    return body

def flags(series):return series.astype(str).str.lower().isin(['true','1']).to_numpy()
def dates(frame):
    frame=frame.copy();frame['Date']=pd.to_datetime(frame.Date).dt.as_unit('ns');return frame

def close(actual,expected,atol=1e-8):
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(expected,dtype=np.float64)
    np.testing.assert_allclose(a,b,rtol=2e-8,atol=atol,equal_nan=True)
    mask=np.isfinite(a)&np.isfinite(b)
    return float(np.max(np.abs(a[mask]-b[mask]))) if mask.any() else 0.

def independent_blocks(frame):
    # Build actual calendar starts and lexicographic block IDs without importing
    # either producer's block or fixed_bin_summary implementation.
    start_month=frame.get_season.map({'春季':3,'夏季':6,'秋季':9,'冬季':12}).to_numpy()
    start=pd.to_datetime({'year':frame.custom_year.to_numpy(),'month':start_month,'day':np.ones(len(frame),dtype=int)})
    block=(frame.Date.to_numpy()-start.to_numpy()).astype('timedelta64[D]').astype(np.int64)//14
    keys=list(zip(frame.custom_year.astype(int),frame.get_season.astype(str),block.tolist()))
    catalog=sorted(set(keys));lookup={key:i for i,key in enumerate(catalog)}
    ids=np.fromiter((lookup[key] for key in keys),dtype=np.int64,count=len(frame))
    strata={}
    for i,(year,season,_) in enumerate(catalog):strata.setdefault((year,season),[]).append(i)
    rng=np.random.default_rng(20261119);weights=np.zeros((2000,len(catalog)),dtype=np.float64)
    for key in sorted(strata):
        index=np.asarray(strata[key],dtype=int);probability=np.full(len(index),1/len(index))
        weights[:,index]=rng.multinomial(len(index),probability,size=2000)
    return ids,catalog,weights

def block_ci(frame,mask,values,ids,catalog,weights):
    chosen=frame.loc[mask];b=ids[mask]
    count=np.bincount(b,minlength=len(catalog));sums=np.bincount(b,weights=np.asarray(values)[mask],minlength=len(catalog))
    denominator=weights@count
    draw=np.divide(weights@sums,denominator,out=np.full(2000,np.nan),where=denominator>0)
    valid=np.isfinite(draw);n=len(chosen);nd=chosen.Date.nunique();nb=int(np.count_nonzero(count))
    support=n>=30 and nd>=10;ci=support and nb>=5 and valid.sum()>=1900
    lo,hi=np.quantile(draw[valid],[.025,.975]) if ci else [np.nan,np.nan]
    return {'n':n,'n_dates':int(nd),'n_date_blocks':nb,'supported':support,
        'CI_supported':ci,'nonzero_CI':bool(ci and (lo>0 or hi<0)),
        'nonempty_resamples':int(valid.sum()),'lo95':float(lo),'hi95':float(hi)}

def check_bins(frame,unified,ids,catalog,weights):
    # <=upper-edge places10%/25/300 in the preceding interval;>300 is12.
    rh=frame.Day_RH.to_numpy();ozone=frame.CO3.to_numpy()
    assert np.isfinite(rh).all() and ((rh>=0)&(rh<=100)).all() and (ozone>=0).all()
    rh_index=np.searchsorted(np.arange(10,101,10),rh,side='left')
    ozone_index=np.searchsorted(np.arange(25,301,25),ozone,side='left')
    cell=rh_index*13+ozone_index
    np.testing.assert_array_equal(np.searchsorted(np.arange(25,301,25),[0,25,300,300.0001],side='left'),[0,0,11,12])
    assert len(unified)==650 and not unified.duplicated(['season','rh_bin','o3_bin']).any()
    results=[];mean_error=ci_error=0.
    values={name:frame[column].to_numpy(dtype=np.float64) for name,column in [
        ('reference','reference_pair_2phi'),('chemical','chemical_pair_2phi'),('difference','pair_2phi_difference')]}
    for season in ['全部',*SEASONS]:
        region=np.ones(len(frame),dtype=bool) if season=='全部' else frame.get_season.eq(season).to_numpy()
        nb=len(catalog);count=np.zeros((nb,130),dtype=np.int64)
        np.add.at(count,(ids[region],cell[region]),1)
        denominator=weights@count;nonempty=np.sum(denominator>0,axis=0)
        draws={}
        for prefix,v in values.items():
            total=np.zeros((nb,130));np.add.at(total,(ids[region],cell[region]),v[region])
            draws[prefix]=np.divide(weights@total,denominator,out=np.full_like(denominator,np.nan),where=denominator>0)
        region_rows=unified[unified.season.eq(season)]
        assert len(region_rows)==130 and int(region_rows.n.sum())==int(region.sum())
        for i in range(10):
            for j in range(13):
                mask=region&(cell==i*13+j);part=frame.loc[mask]
                row=region_rows[(region_rows.rh_bin==i+1)&(region_rows.o3_bin==j+1)]
                assert len(row)==1;row=row.iloc[0];column=i*13+j
                assert (int(row.n),int(row.n_dates),int(row.n_date_blocks))==(len(part),part.Date.nunique(),int(np.count_nonzero(count[:,column])))
                expected_support=len(part)>=30 and part.Date.nunique()>=10
                assert flags(pd.Series([row.supported]))[0]==expected_support
                close([row.rh_low,row.rh_high,row.o3_low,row.display_o3_low,row.display_o3_high],
                    [i*10,(i+1)*10,j*25,j*25,(j+1)*25])
                assert bool(flags(pd.Series([row.ozone_overflow]))[0])==(j==12)
                if j==12:assert np.isposinf(row.o3_high)
                else:close([row.o3_high],[(j+1)*25])
                ci=expected_support and np.count_nonzero(count[:,column])>=5 and nonempty[column]>=1900
                for prefix,v in values.items():
                    actual_mean=float(row[prefix+'_mean']);expected_mean=float(np.mean(v[mask])) if mask.any() else np.nan
                    mean_error=max(mean_error,close(actual_mean,expected_mean,atol=2e-6))
                    expected_median=float(np.median(v[mask])) if mask.any() else np.nan
                    mean_error=max(mean_error,close(row[prefix+'_median'],expected_median,atol=2e-6))
                    draw=draws[prefix][:,column];valid=np.isfinite(draw)
                    lo,hi=np.quantile(draw[valid],[.025,.975]) if ci else [np.nan,np.nan]
                    ci_error=max(ci_error,close([row[prefix+'_lo95'],row[prefix+'_hi95']],[lo,hi]))
                    assert flags(pd.Series([row[prefix+'_CI_supported']]))[0]==ci
                    assert flags(pd.Series([row[prefix+'_nonzero_CI']]))[0]==bool(ci and (lo>0 or hi<0))
                    assert int(row[prefix+'_nonempty_resamples'])==int(valid.sum())
                results.append({'season':season,'rh_bin':i+1,'o3_bin':j+1,'n':len(part),
                    'source_rows_sha256':hashlib.sha256(part.source_row.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
                    'all_three_point_and_interval_summaries_rebuilt':True})
    return results,mean_error,ci_error

def check_subsets(frame,actual,ids,catalog,weights):
    subsets=[('all','all',np.ones(len(frame),dtype=bool)),
        *[('season',s,frame.get_season.eq(s).to_numpy()) for s in SEASONS],
        *[('regime',s,frame.Regime_code.eq(s).to_numpy()) for s in sorted(frame.Regime_code.unique())],
        ('preregistered_high_RH_O3','RH>=80_and_O3>=160',((frame.Day_RH>=80)&(frame.CO3>=160)).to_numpy())]
    assert len(actual)==len(subsets)==14;errors=[]
    for scope,label,mask in subsets:
        row=actual[(actual.scope==scope)&(actual.group==label)];assert len(row)==1;row=row.iloc[0]
        part=frame.loc[mask];delta=frame.pair_2phi_difference.to_numpy(dtype=float)
        ci=block_ci(frame,mask,delta,ids,catalog,weights)
        for name in ['n','n_dates','n_date_blocks','nonempty_resamples']:assert int(row[name])==ci[name]
        assert int(row.repeats)==2000 and int(row.block_days)==14
        for col,key in [('supported','supported'),('difference_CI_supported','CI_supported'),('difference_nonzero_CI','nonzero_CI')]:
            assert flags(pd.Series([row[col]]))[0]==ci[key]
        error=close([row.difference_lo95,row.difference_hi95],[ci['lo95'],ci['hi95']])
        expected=[part.reference_pair_2phi.mean(),part.chemical_pair_2phi.mean(),part.pair_2phi_difference.mean(),
            part.reference_pair_2phi.abs().mean(),part.chemical_pair_2phi.abs().mean(),part.pair_2phi_difference.abs().mean()]
        error=max(error,close(row[['reference_mean','chemical_mean','difference_mean','reference_mean_abs','chemical_mean_abs','mean_abs_difference']],expected,atol=2e-6))
        errors.append({'scope':scope,'group':label,'n':len(part),'maximum_numeric_error':error,'passed':True})
    return errors

def run():
    global np,pd,xgb
    registration=register()
    for path,expected in registration['dependencies_sha256'].items():assert sha(path)==expected
    sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    import beijing_optimization_evaluation_v2 as E
    from beijing_exact_pair_shap import exact_pair_shap
    complete=read(OUT/'complete.json');protocol=read(OUT/'registration.json');parent=read(BLOCK/'protocol.json')
    assert complete['status']=='complete' and complete['registration_signature']==protocol['signature']
    assert complete['new_model_fits']==0 and complete['n_OOF']==115891 and complete['features']==113
    for name,expected in complete['files'].items():assert sha(OUT/name)==expected
    data,x=E.load_data(parent);setting=next(s for s in parent['contexts'] if s['context']==CONTEXT)
    reference=dates(pd.read_parquet(REF/'all_OOF_exact_pair.parquet')).sort_values('source_row').reset_index(drop=True)
    chemical=dates(pd.read_parquet(OUT/'all_OOF_exact_pair.parquet')).sort_values('source_row').reset_index(drop=True)
    comparison=dates(pd.read_parquet(OUT/'paired_information_set_comparison.parquet')).sort_values('source_row').reset_index(drop=True)
    ids=reference.source_row.to_numpy(dtype=np.int64)
    expected_ids=data.loc[data.CPM.notna()&data.CO3.notna(),'source_row'].to_numpy(dtype=np.int64)
    np.testing.assert_array_equal(ids,expected_ids)
    assert len(reference)==len(chemical)==len(comparison)==115891 and all(f.source_row.is_unique for f in [reference,chemical,comparison])
    columns=KEYS+['custom_year','get_season','CPM','CO3','fold_id']
    for f in [chemical,comparison]:pd.testing.assert_frame_equal(f[columns],reference[columns],check_exact=True)
    pd.testing.assert_frame_equal(reference[KEYS],data.loc[ids,KEYS].reset_index(drop=True),check_exact=True)
    for f in [chemical,comparison]:np.testing.assert_array_equal(f.Regime_code,data.loc[ids,'Regime_code'])
    np.testing.assert_array_equal(reference.Day_RH.to_numpy(),x.loc[ids,'Day_RH'].to_numpy(dtype=np.float32))
    np.testing.assert_array_equal(reference.CO3.to_numpy(dtype=np.float32),x.loc[ids,'CO3'].to_numpy(dtype=np.float32))
    for f in [chemical,comparison]:
        assert f.Day_RH.to_numpy().dtype==reference.Day_RH.to_numpy().dtype
        assert f.CO3.to_numpy().dtype==reference.CO3.to_numpy().dtype
        np.testing.assert_array_equal(f.Day_RH.to_numpy(),reference.Day_RH.to_numpy())
        np.testing.assert_array_equal(f.CO3.to_numpy(),reference.CO3.to_numpy())
    for name in FIELDS:
        assert np.isfinite(chemical[name]).all()
        np.testing.assert_array_equal(comparison['reference_'+name],reference[name])
        np.testing.assert_array_equal(comparison['chemical_'+name],chemical[name])
    close(comparison.pair_2phi_difference,chemical.pair_2phi.to_numpy(dtype=float)-reference.pair_2phi.to_numpy(dtype=float),atol=2e-6)
    models=[];all_ordinary_error=0.
    for fold in range(5):
        folder=BLOCK/'outer'/str(fold)/CONTEXT;ordinary=EX/'folds'/str(fold)/CONTEXT
        seal=read(folder/'complete.json');os=read(ordinary/'complete.json');effect=read(OUT/'folds'/str(fold)/'complete.json')
        base_seal=read(BLOCK/'outer'/str(fold)/REFERENCE_CONTEXT/'complete.json')
        for name in ['n_train','n_test','train_rows_sha256','test_rows_sha256']:
            assert seal[name]==base_seal[name]
        for p,record in [(folder,seal),(ordinary,os)]:
            for name,expected in record['files'].items():assert sha(p/name)==expected
        assert effect['fingerprint']['model_sha256']==sha(folder/'model.ubj')
        assert effect['fingerprint']['ordinary_file_sha256']==sha(ordinary/'feature_shap.parquet')
        assert effect['pair_sha256']==sha(OUT/'folds'/str(fold)/'pair.parquet')
        assert os['identity']['model_sha256']==sha(folder/'model.ubj')
        f=chemical[chemical.fold_id==fold].reset_index(drop=True);part_ids=f.source_row.to_numpy(dtype=np.int64)
        raw=dates(pd.read_parquet(ordinary/'feature_shap.parquet',columns=KEYS+['SHAP__Day_RH','SHAP__CO3']))
        pd.testing.assert_frame_equal(raw[KEYS],f[KEYS],check_exact=True)
        error=float(np.max(np.abs(raw[['SHAP__Day_RH','SHAP__CO3']].to_numpy(dtype=float)-f[['ordinary_i','ordinary_j']].to_numpy(dtype=float))))
        assert error<.005;all_ordinary_error=max(all_ordinary_error,error)
        xx=x.loc[part_ids,setting['features']]
        rng=np.random.default_rng(20261123+fold);sample=set(rng.choice(len(f),size=min(24,len(f)),replace=False).tolist())
        missing=np.flatnonzero(xx[['CCO','CNO2','CSO2']].isna().any(axis=1))
        if len(missing):sample.update(missing[np.linspace(0,len(missing)-1,min(8,len(missing)),dtype=int)].tolist())
        for col in ['Day_RH','CO3']:sample.update([int(np.argmin(xx[col].to_numpy())),int(np.argmax(xx[col].to_numpy()))])
        sample=np.asarray(sorted(sample),dtype=int)
        booster=xgb.Booster();booster.load_model(folder/'model.ubj');booster.set_param({'device':'cpu','nthread':2})
        assert booster.feature_names==setting['features'] and booster.num_boosted_rounds()==seal['choice']['rounds']
        replay=exact_pair_shap(booster,xx.iloc[sample],'Day_RH','CO3',backend='native',device='cpu',batch_rows=32,n_jobs=2)
        errors={name:float(np.max(np.abs(f[name].to_numpy(dtype=float)[sample]-replay[name]))) for name in FIELDS}
        assert max(errors.values())<.003,errors
        models.append({'fold_id':fold,'n_all_rows':len(f),'n_gas_missing':len(missing),'CPU_sample_n':len(sample),
            'actual_trees':booster.num_boosted_rounds(),'ordinary_all_rows_max_error':error,
            'CPU_max_errors':errors,'model_sha256':sha(folder/'model.ubj')})
        del booster,replay,xx,raw;gc.collect()
    unified=pd.read_csv(OUT/'unified_physical_bins.csv');subset=pd.read_csv(OUT/'paired_difference_summary.csv')
    bid,catalog,weights=independent_blocks(comparison)
    cellchecks,mean_error,ci_error=check_bins(comparison,unified,bid,catalog,weights)
    subsetchecks=check_subsets(comparison,subset,bid,catalog,weights)
    shape=pd.read_csv(OUT/'supported_cell_shape_descriptors.csv')
    for season,z in unified.groupby('season'):
        z=z[flags(z.supported)&z.reference_mean.notna()&z.chemical_mean.notna()]
        row=shape[shape.season==season];assert len(row)==1;row=row.iloc[0]
        assert int(row.supported_cells)==len(z) and int(row.supported_records)==int(z.n.sum())
        same=(np.sign(z.reference_mean)==np.sign(z.chemical_mean)).to_numpy();w=z.n.to_numpy(dtype=float)
        close(row[['cell_Pearson','cell_Spearman','cell_sign_agreement','record_weighted_cell_sign_agreement']],
            [z.reference_mean.corr(z.chemical_mean),z.reference_mean.corr(z.chemical_mean,method='spearman'),same.mean(),w@same/w.sum()])
    for path,expected in registration['dependencies_sha256'].items():assert sha(path)==expected
    assert sha(OUT/'registration.json')==registration['producer_registration_sha256']
    pd.DataFrame(cellchecks).to_csv(OUT/'independent_all650_cell_checks.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(subsetchecks).to_csv(OUT/'independent_all14_subset_checks.csv',index=False,encoding='utf-8-sig')
    result={'status':'passed','registration_signature':registration['signature'],
        'producer_registration_signature':protocol['signature'],'reference_n':115891,'all_source_keys_and_labels_verified':True,
        'all_ordinary_rows_checked':115891,'all_ordinary_max_error':all_ordinary_error,
        'common_bin_coordinates_verified':'Original model-float32 RH and original observation CO3 preserved bit-for-bit.',
        'right_closed_cells_reconstructed':650,'paired_block_resamples_independently_rebuilt':2000,
        'calendar_blocks':len(catalog),'bin_max_point_statistic_error':mean_error,'bin_max_CI_error':ci_error,
        'all14_subset_summaries_verified':True,'shape_descriptors_verified':True,'CPU_fold_replays':models,
        'new_model_fits':0,'CUDA_calls':0,'auditor_sha256':sha(__file__),'complete_sha256':sha(OUT/'complete.json')}
    save(OUT/'independent_audit.json',result);print(json.dumps(result,ensure_ascii=True),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:run()
    else:register();print('CHEMICAL_INTERACTION_CPU_AUDIT_REGISTERED; no new effects read',flush=True)
