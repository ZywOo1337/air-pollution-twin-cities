"""Independent C protocol and actual source-array audit. Never calls a producer.

Preflight reconstructs all temporal roles from the unchanged observations.
Asset QA computes daily features by direct hourly slicing (not rolling cumsums).
"""
from pathlib import Path
import sys,json,hashlib,argparse,gc
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
for folder in ['.analysis_libs','.beijing_data_libs','analysis']:
    sys.path.insert(0,str(ROOT/folder))
import numpy as np
import pandas as pd
import beijing_refinement_audit_v4 as A
OUT=ROOT/'outputs/beijing_refinement_20261118/transport_models'
ASSET=OUT.parent/'transport_features'
PRODUCER=ROOT/'analysis/beijing_transport_models_v4.py'
FEATURES=['tr_u850_day_mean','tr_v850_day_mean','tr_omega850_day_mean',
 'tr_src_windcube_prev48','tr_src_t_td_prev48','tr_src_tp7_mm',
 'tr_src_u700_to_bj_prev48','tr_src_upomega700_prev48']
KEYS=A.KEYS
read=A.read;sha=A.sha;ah=A.ah
def save(path,v):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def khash(f):return ah(pd.util.hash_pandas_object(f[KEYS],index=False).to_numpy())
def now():return datetime.now(timezone.utc).isoformat()

def roles(data,name,a,b):
    valid=data.CPM.notna().to_numpy();r=np.full(len(data),'',dtype=object)
    if name.startswith('forward/'):
        r[:]='excluded_future';r[a]='train';r[b]='validation' if '/inner_' in name else 'test'
    else:
        outer=int(name.split('outer_')[1].split('_')[0])
        dates=pd.date_range('2015-03-01','2025-02-28')
        mi=(dates.year.to_numpy()-2015)*12+dates.month.to_numpy()-3
        pos=((data.Date-np.datetime64('2015-03-01'))/pd.Timedelta(days=1)).to_numpy(dtype=np.int64)
        if '_inner_' in name:
            outside=A.distance(mi%5==outer)<=14
            r[:]='inner_purged';r[outside[pos]]='excluded_outer';r[b]='validation';r[a]='train'
        else:r[:]='purged';r[b]='test';r[a]='train'
    r[~valid]='not_eligible';return r

def preflight():
    p=read(OUT/'protocol.json');asset=read(ASSET/'protocol.json')
    assert sha(PRODUCER)==p['producer_sha256'] and sha(A.SOURCE)==p['source_sha256']
    raw=dict(p);signature=raw.pop('signature')
    assert hashlib.sha256(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==signature
    assert not list((OUT/'inner').rglob('model.ubj')) and not list((OUT/'outer').rglob('model.ubj'))
    for path,h in p['dependencies_sha256'].items():assert sha(path)==h
    data,x,weather,trend,hinges=A.independent_matrix(read(A.OUT/'protocol.json'));x=x[weather]
    assert p['original_design_matrix']=={'shape':list(x.shape),'columns':weather,'dtype':'float32','values_sha256':ah(x.to_numpy(dtype=np.float32))}
    assert p['source_keys_sha256']==khash(data)
    assert p['source_keys_json_records_sha256']==hashlib.sha256(data[KEYS].to_json(date_format='iso',orient='records').encode()).hexdigest()
    assert p['new_feature_columns']==weather+FEATURES and p['transport_feature_columns']==FEATURES
    assert p['setting']['features']==weather+FEATURES
    assert p['transport_asset_protocol_signature']==asset['protocol_sha256']
    assert p['transport_asset_protocol_file_sha256']==sha(ASSET/'protocol.json')
    assert p['source_sha256']==asset['source_sha256']
    assert sorted(f for v in p['setting']['groups'].values() for f in v)==sorted(weather+FEATURES)
    assert p['routes']==['matched','nested'] and p['budgets']==[1000,2000,4000] and p['seed']==20261116
    expected=A.independent_splits(data);assert set(expected)==set(p['splits'])
    splitchecks=[];cover={'forward':[],'historical':[]}
    for name,(a,b,gap) in expected.items():
        s=p['splits'][name];npz=Path(s['indices_path']);rp=Path(s['roles_path'])
        assert npz.resolve().is_relative_to(OUT.resolve()) and rp.resolve().is_relative_to(OUT.resolve())
        assert sha(npz)==s['indices_sha256'] and sha(rp)==s['roles_sha256']
        indices=np.load(npz);np.testing.assert_array_equal(a,indices['train']);np.testing.assert_array_equal(b,indices['test'])
        assert len(a)==s['n_train'] and len(b)==s['n_test'] and ah(a)==s['train_rows_sha256'] and ah(b)==s['test_rows_sha256']
        assert khash(data.loc[a])==s['train_keys_sha256'] and khash(data.loc[b])==s['test_keys_sha256']
        frame=data[KEYS].copy();frame['eligible_PM']=data.CPM.notna();frame['role']=roles(data,name,a,b)
        pd.testing.assert_frame_equal(frame,pd.read_parquet(rp),check_exact=True)
        splitchecks.append({'split':name,'n_train':len(a),'n_validation_or_test':len(b),'gap_calendar_days':gap,'all_role_rows_independently_matched':len(frame)})
        if '/outer_' in name and '_inner_' not in name:cover[name.split('/')[0]].extend(b.tolist())
    np.testing.assert_array_equal(np.sort(cover['historical']),np.flatnonzero(data.CPM.notna()))
    np.testing.assert_array_equal(np.sort(cover['forward']),np.flatnonzero(data.CPM.notna()&data.custom_year.between(2018,2024)))
    for task in ['forward','historical']:
        pairs=[(d,c) for d in [2,4,6] for c in [12,30]] if task=='forward' else [(d,30) for d in [2,4,6]]
        catalog=[{'id':f'D{d}_C{c}','depth':d,'child':c,'policy':'uniform','order':i} for i,(d,c) in enumerate(pairs)]
        assert p['candidate_catalog'][task]==catalog
        for c in catalog:
            params={'objective':'reg:squarederror','tree_method':'hist','device':'cuda:0','nthread':4,
                'seed':20261116,'eta':.05,'lambda':5.,'max_bin':256,'subsample':.85,'colsample_bytree':.9,
                'max_depth':c['depth'],'min_child_weight':c['child'],'disable_default_eval_metric':1}
            assert p['parameters_by_task_candidate'][task][c['id']]==params
    baselinechecks=[];assert len(p['baseline_references'])==12
    for name,r in p['baseline_references'].items():
        task,outer=name.split('/');a,b,_=expected[task+'/outer_'+outer]
        assert r['features']==weather and r['n_train']==len(a) and r['n_test']==len(b)
        assert r['train_rows_sha256']==ah(a) and r['test_rows_sha256']==ah(b)
        assert r['train_keys_sha256']==khash(data.loc[a]) and r['test_keys_sha256']==khash(data.loc[b])
        for entry in r['files'].values():assert sha(entry['path'])==entry['sha256']
        selection=read(r['files']['selection']['path']);seal=read(r['files']['complete']['path'])
        old=selection['choices']['uniform'] if task=='forward' else selection['choice']
        assert old==r['choice']==seal['choice'] and r['parameters']==seal['parameters']
        assert r['seed']==r['parameters']['seed']==20261116 and old['policy']=='uniform'
        weights=np.load(r['files']['train_weights']['path']);np.testing.assert_array_equal(weights,np.ones(len(a)))
        pred=pd.read_parquet(r['files']['prediction']['path'],columns=KEYS+['CPM'])
        pd.testing.assert_frame_equal(data.loc[b,KEYS+['CPM']].reset_index(drop=True),pred,check_exact=True)
        if task=='forward':
            original=pd.read_parquet(r['files']['split_rows']['path'])
            pd.testing.assert_frame_equal(data.loc[a,KEYS].reset_index(drop=True),original.loc[original.role.eq('train'),KEYS].reset_index(drop=True),check_exact=True)
        baselinechecks.append({'split':name,'rounds':old['rounds'],'n_train':len(a),'n_test':len(b),'uniform_weights_identical':True})
    pd.testing.assert_frame_equal(data[KEYS+['custom_year','get_season','network_epoch','CPM','CO3']],pd.read_parquet(OUT/'reference_rows.parquet'),check_exact=True)
    assert sha(OUT/'reference_rows.parquet')==p['reference_rows_sha256']
    review={'new117_feature_NaN_preserved_native_missing_branch':True,'no_imputation_or_new_feature_based_row_deletion':True,
      'eligibility_only_original_observed_PM':True,'matched_uses_frozen_old_parameters_rounds_seed_and_keys':True,
      'matched_parameters_differ_only_information_set':True,'matched_not_claimed_isolated_causal_effect':True,
      'nested_refits_new117_inner_models_not_old109_curves':True,'same_complete_contributors_every_round':True,
      'inner_only_selection_common_budget1000_2000_4000':True,'original_target_units_no_transform_or_clip':True,
      'all_original_station_rows_no_station_averaging':True,'no_pollution_or_cluster_feature':True,
      'reused_outer_tests_disclosed_repeated_benchmark':True,'asset_and_producer_independent_QA_and_parent_run_gate':True,
      'writes_only_new_transport_models_OUT':True,'shared_GPU_file_lock':True}
    report={'status':'passed','generated_utc':now(),'protocol_signature':signature,'protocol_sha256':sha(OUT/'protocol.json'),
      'producer_sha256':sha(PRODUCER),'source_sha256':sha(A.SOURCE),'auditor_sha256':sha(__file__),
      'models_fit_by_audit':0,'producer_not_imported_or_executed':True,'asset_present_during_preflight':(ASSET/'complete.json').exists(),
      'asset_requires_separate_independent_gate':True,'original_design_columns':109,'transport_design_columns':117,
      'source_rows':127225,'valid_PM_rows':118344,'forward_outer_coverage':len(cover['forward']),
      'historical_outer_coverage':len(cover['historical']),'splits_reconstructed':splitchecks,
      'old_baseline_bindings_verified':baselinechecks,'manual_full_executable_source_review':review}
    save(OUT/'independent_preflight_audit.json',report)
    print('TRANSPORT_INDEPENDENT_PREFLIGHT_PASS',signature,flush=True)

def finite(x):return np.isfinite(x)&(np.abs(x)<1e30)

def asset_audit():
    p=read(ASSET/'protocol.json');complete=read(ASSET/'complete.json')
    signature=p['protocol_sha256'];assert complete['protocol_sha256']==signature
    assert sha(A.SOURCE)==p['source_sha256']==complete['source_sha256']
    protocol_bare={k:v for k,v in p.items() if k not in ['protocol_sha256','frozen_utc','producer_sha256_at_freeze']}
    assert hashlib.sha256(json.dumps(protocol_bare,sort_keys=True,ensure_ascii=False,separators=(',',':'),default=str).encode()).hexdigest()==signature
    assert p['feature_columns']==FEATURES and p['snapshot_id']=='VKGPX45BPEQJMVZZXZEG'
    for name,entry in complete['files'].items():assert sha(ASSET/name)==entry['sha256']
    source=pd.read_parquet(A.SOURCE,columns=['Date','Site','grid_lat','grid_lon']).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    source.Date=pd.to_datetime(source.Date).dt.as_unit('ns');source.insert(0,'source_row',np.arange(len(source),dtype=np.int64))
    assert len(source)==127225 and not source.duplicated(['Date','Site']).any()
    assert hashlib.sha256(source[KEYS].to_json(date_format='iso',orient='records').encode()).hexdigest()==p['source_key_sha256']
    grids=source[['grid_lat','grid_lon']].drop_duplicates().sort_values(['grid_lat','grid_lon']).to_numpy(dtype=float)
    nodes=np.array([(lat,lon) for lat in [40.,44.,48.] for lon in [100.,106.,110.]])
    np.testing.assert_array_equal(grids,p['local_grids_lat_lon']);np.testing.assert_array_equal(nodes,p['fixed_upstream_sample_nodes_lat_lon'])
    hours=pd.date_range('2015-02-21 17:00','2025-02-28 16:00',freq='h');days=pd.date_range('2015-03-01','2025-02-28')
    assert len(hours)==87840 and len(days)==3653
    specs=p['native_specs'];assert len(specs)==13
    raw={s[0]:np.empty((len(hours),19 if s[4]=='local' else 9),dtype=np.float32) for s in specs}
    metadata=read(ASSET/'source_metadata.json');assert metadata['snapshot_id']==p['snapshot_id']
    cursor=0;monthly_checks=[];year_arrays={};year_bindings={};year_active=None
    files=sorted((ASSET/'cache/monthly').glob('*.npz'));assert len(files)==121
    for path in files:
        info=read(path.with_suffix('.json'));assert info['protocol_sha256']==signature and info['snapshot_id']==p['snapshot_id']
        assert sha(path)==info['file_sha256'];year=info['utc_year']
        if year!=year_active:
            year_arrays.clear();gc.collect();year_active=year
            for s in specs:
                name,group,variable,level,kind,unit=s;yp=ASSET/'cache/year_variable'/str(year)/(name+'.npz');ym=read(yp.with_suffix('.json'))
                assert ym['protocol_sha256']==signature and ym['snapshot_id']==p['snapshot_id'] and ym['native_units']==unit
                assert ym['group']==group+'/temporal' and ym['source_variable']==variable and ym['pressure_level_hPa']==level
                assert ym['points_lat_lon']==(grids if kind=='local' else nodes).tolist()
                assert sha(yp)==ym['file_sha256'];year_bindings[str(yp)]=sha(yp)
                with np.load(yp,allow_pickle=False) as z:
                    value=z['values'];times=z['time_utc'];assert value.dtype==np.float32
                    assert ah(value)==ym['raw_array_sha256'];np.testing.assert_array_equal(times,hours[hours.year==year].to_numpy())
                    year_arrays[name]=value
                assert metadata['variables'][name]['units']==unit
        with np.load(path,allow_pickle=False) as z:
            times=z['time_utc'];n=len(times);np.testing.assert_array_equal(times,hours[cursor:cursor+n].to_numpy())
            np.testing.assert_array_equal(z['local_lat_lon'],grids);np.testing.assert_array_equal(z['source_lat_lon'],nodes)
            year_start=int(np.flatnonzero(hours.year==year)[0]);ys=cursor-year_start
            for s in specs:
                name=s[0];value=z[name];assert value.dtype==np.float32 and ah(value)==info['raw_arrays'][name]['raw_array_sha256']
                np.testing.assert_array_equal(value,year_arrays[name][ys:ys+n]);raw[name][cursor:cursor+n]=value
                assert info['year_variable_input_file_sha256'][name]==year_bindings[str(ASSET/'cache/year_variable'/str(year)/(name+'.npz'))]
        monthly_checks.append({'month':path.stem,'n_hours':n,'sha256':sha(path),'raw_variable_arrays_matched_to_year_cache':13});cursor+=n
    assert cursor==87840;year_arrays.clear();gc.collect()
    # Direct slices use local midnight UTC16, independently of producer reshapes/cumsums.
    starts=hours.get_indexer(days-pd.Timedelta(hours=7));assert (starts>=168).all()
    local_values=np.full((len(days),19,3),np.nan);local_counts=np.zeros((len(days),19,4),dtype=np.int64)
    upstream=np.full((len(days),5),np.nan);upcounts=np.zeros((len(days),5),dtype=np.int64)
    rad=np.pi/180.;dx=np.cos((nodes[:,0]+40.)/2*rad)*(116.5-nodes[:,1])*rad;dy=(40.-nodes[:,0])*rad
    norm=np.hypot(dx,dy);east,north=dx/norm,dy/norm
    def avg(value,ok,required,accumulation=False):
        count=int(ok.sum());return (float(value[ok].sum(dtype=float)/(9 if accumulation else count)) if count>=required else np.nan),count
    for i,start in enumerate(starts):
        current=slice(start,start+24);past=slice(start-48,start);week=slice(start-168,start)
        assert hours[start]+pd.Timedelta(hours=8)==days[i]+pd.Timedelta(hours=1)
        assert hours[start-1]+pd.Timedelta(hours=8)==days[i]
        sp=raw['local_sp'][current].astype(float);oksp=finite(sp)&(sp>85000)
        local_counts[i,:,3]=oksp.sum(axis=0)
        for j,name in enumerate(['local_u850','local_v850','local_omega850']):
            value=raw[name][current].astype(float);ok=oksp&finite(value);count=ok.sum(axis=0)
            local_counts[i,:,j]=count
            for g in range(19):
                if count[g]>=18:local_values[i,g,j]=value[:,g][ok[:,g]].mean()
        u,v=raw['source_u10'][past].astype(float),raw['source_v10'][past].astype(float)
        value=np.hypot(u,v)**3;upstream[i,0],upcounts[i,0]=avg(value,finite(u)&finite(v)&finite(value),432)
        t,td=raw['source_t2m'][past].astype(float),raw['source_d2m'][past].astype(float)
        upstream[i,1],upcounts[i,1]=avg(t-td,finite(t)&finite(td),432)
        tp=raw['source_tp'][week].astype(float);upstream[i,2],upcounts[i,2]=avg(np.maximum(tp*1000,0),finite(tp),1512,True)
        sp=raw['source_sp'][past].astype(float);oksp=finite(sp)&(sp>70000)
        u,v=raw['source_u700'][past].astype(float),raw['source_v700'][past].astype(float)
        projection=u*east+v*north;upstream[i,3],upcounts[i,3]=avg(projection,oksp&finite(u)&finite(v),324)
        omega=raw['source_omega700'][past].astype(float);upstream[i,4],upcounts[i,4]=avg(np.maximum(-omega,0),oksp&finite(omega),324)
    local=pd.DataFrame({'Date':np.repeat(days.to_numpy(),19),'grid_lat':np.tile(grids[:,0],len(days)),'grid_lon':np.tile(grids[:,1],len(days))})
    for j,f in enumerate(FEATURES[:3]):local[f]=local_values[:,:,j].ravel()
    up=pd.DataFrame({'Date':days,**{f:upstream[:,j] for j,f in enumerate(FEATURES[3:])}})
    comparisons=[]
    for name,expected,columns in [('transport_daily_local19.parquet',local,FEATURES[:3]),('transport_daily_upstream9.parquet',up,FEATURES[3:])]:
        actual=pd.read_parquet(ASSET/name)
        pd.testing.assert_frame_equal(actual.drop(columns=columns),expected.drop(columns=columns),check_exact=True)
        for f in columns:
            np.testing.assert_allclose(actual[f],expected[f],rtol=1e-10,atol=1e-7,equal_nan=True)
            mask=expected[f].notna();error=float(np.max(np.abs(actual.loc[mask,f].to_numpy(dtype=float)-expected.loc[mask,f].to_numpy(dtype=float)),initial=0))
            comparisons.append({'feature':f,'n_daily_values':len(expected),'n_missing':int((~mask).sum()),'max_direct_slice_absolute_error':error})
    lc=pd.read_parquet(ASSET/'coverage_daily_local19.parquet');uc=pd.read_parquet(ASSET/'coverage_daily_upstream9.parquet')
    for j,f in enumerate(FEATURES[:3]):np.testing.assert_array_equal(lc[f+'_valid_hours'],local_counts[:,:,j].ravel())
    np.testing.assert_array_equal(lc.sp_above850_hours,local_counts[:,:,3].ravel())
    for j,f in enumerate(FEATURES[3:]):
        np.testing.assert_array_equal(uc[f+'_valid_point_hours'],upcounts[:,j])
        np.testing.assert_array_equal(uc[f+'_coverage_fraction'],upcounts[:,j]/(1512 if f==FEATURES[5] else 432))
    expected=source.merge(local,on=['Date','grid_lat','grid_lon'],validate='many_to_one').merge(up,on='Date',validate='many_to_one')[KEYS+FEATURES]
    actual=pd.read_parquet(ASSET/'transport_features_all_source_rows.parquet')
    pd.testing.assert_frame_equal(actual[KEYS],source[KEYS],check_exact=True)
    assert len(actual)==127225 and not actual.duplicated(KEYS).any()
    for f in FEATURES:np.testing.assert_allclose(actual[f],expected[f],rtol=1e-10,atol=1e-7,equal_nan=True)
    report={'status':'passed','generated_utc':now(),'source_sha256':sha(A.SOURCE),'asset_sha256':sha(ASSET/'transport_features_all_source_rows.parquet'),
      'asset_protocol_sha256':sha(ASSET/'protocol.json'),'asset_protocol_signature':signature,'auditor_sha256':sha(__file__),
      'source_rows_and_asset_rows':127225,'hourly_steps':87840,'calendar_days':3653,'monthly_caches':monthly_checks,
      'native_year_variable_bindings':year_bindings,'all_monthly_raw_arrays_exactly_match_year_cache':True,
      'no_source_download_by_audit':True,'native_snapshot_and_units_bound_to_manifests':True,
      'independent_algorithm':'Direct per-day hourly slices; individual-grid masked mean and explicit previous48h/168h node means, no cumulative sums',
      'all_daily_values_independently_recomputed':comparisons,'all_pressure_masks_and_coverage_counts_exactly_matched':True,
      'original_source_keys_one_to_one_and_original_order':True,'no_pollution_values_accessed_by_asset_audit':True,
      'raw_negative_tp_retained':int((finite(raw['source_tp'])&(raw['source_tp']<0)).sum()),
      'new_models_fit_by_audit':0,'producer_complete_sha256':sha(ASSET/'complete.json')}
    save(ASSET/'independent_asset_audit.json',report)
    print('TRANSPORT_INDEPENDENT_ASSET_PASS',signature,len(actual),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['preflight','asset'],required=True);args=parser.parse_args()
    preflight() if args.task=='preflight' else asset_audit()
