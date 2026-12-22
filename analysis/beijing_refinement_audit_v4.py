"""Independent, no-fit preflight of the finite refinement protocol.

Reconstructs the feature matrix and all35 temporal split files from source.
Does not import/call the new producer or fit any linear/tree model.
"""
from pathlib import Path
import sys,json,hashlib,ast
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
for folder in ['.analysis_libs','.beijing_data_libs']:
    sys.path.insert(0,str(ROOT/folder))
import numpy as np
import pandas as pd

OUT=ROOT/'outputs/beijing_refinement_20261118'
PRODUCER=ROOT/'analysis/beijing_refinement_v4.py'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
KEYS=['source_row','Date','Site']
START=pd.Timestamp('2015-03-01');STOP=pd.Timestamp('2025-03-01')
KNOTS=['2017-03-01','2020-03-01','2023-03-01']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def ah(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def independent_catalog():
    result=[]
    for leaves in [32,64]:
        for child in [30,100]:
            result.append({'id':f'L_L{leaves}_C{child}','family':'leafwise_XGB','depth':8,
                'child':child,'leaves':leaves,'basis':None,'alpha':None})
    for basis,alpha,depth in [('linear',10,4),('linear',100,4),('hinge',10,4),
            ('hinge',100,4),('hinge',10,6),('hinge',100,6)]:
        result.append({'id':f'H_{basis}_A{alpha}_D{depth}_C30','family':'trend_residual_XGB',
            'depth':depth,'child':30,'leaves':None,'basis':basis,'alpha':alpha})
    for order,c in enumerate(result):c['order']=order
    return result

def independent_parameters(c):
    p={'objective':'reg:squarederror','tree_method':'hist','device':'cuda:0','nthread':4,
       'seed':20261116,'eta':.05,'lambda':5.,'max_bin':256,'subsample':.85,
       'colsample_bytree':.9,'max_depth':c['depth'],'min_child_weight':c['child'],
       'disable_default_eval_metric':1,'grow_policy':'depthwise'}
    if c['family']=='leafwise_XGB':p.update(grow_policy='lossguide',max_leaves=c['leaves'])
    return p

def independent_matrix(p):
    fields=read(ROOT/'analysis/beijing_preprocessing_protocol.json')['non_site_weather_predictors']
    metadata=['Date','Site','custom_year','get_season','network_epoch','CPM','CO3']
    data=pd.read_parquet(SOURCE,columns=list(dict.fromkeys(metadata+fields)))
    data=data.sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data['Date']=pd.to_datetime(data.Date).dt.as_unit('ns')
    data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    assert len(data)==127225 and not data.duplicated(['Date','Site']).any()
    assert int(data.CPM.notna().sum())==118344 and np.isfinite(data.loc[data.CPM.notna(),'CPM']).all()
    assert len(fields)==39 and np.isfinite(data[fields].to_numpy(dtype=float)).all()
    sites=pd.get_dummies(data.Site,prefix='site',dtype=np.float32)
    assert len(sites.columns)==70 and np.array_equal(sites.sum(axis=1).to_numpy(),np.ones(len(data)))
    x=pd.concat([data[fields].astype(np.float32),sites],axis=1)
    weather=list(x.columns)
    trend=['elapsed_years','doy_sin','doy_cos','doy2_sin','doy2_cos',*sites.columns,
           'cny_eve','cny_day0','cny_week0_6','weekday_sin','weekday_cos']
    hinges=[]
    for knot in KNOTS:
        field='trend_hinge_'+knot.replace('-','');hinges.append(field)
        # Whole dates -> integer days; independent of the producer's seconds expression.
        days=(data.Date.to_numpy()-np.datetime64(knot))/np.timedelta64(1,'D')
        x[field]=np.maximum(days/365.25,0).astype(np.float32)
    assert len(weather)==109 and len(trend)==80 and x.shape==(127225,112)
    s=p['setting']
    assert s['target']=='CPM' and s['spec']=='weather'
    assert s['features']==weather and s['trend_features']==trend
    assert s['trend_hinge_features']==trend+hinges
    assert s['residual_full_features']==[f for f in weather if f!='elapsed_years']
    assert len(s['residual_full_features'])==108
    assert not set(hinges)&set(s['residual_full_features'])
    assert sorted(v for fields in s['groups'].values() for v in fields)==sorted(x.columns)
    assert s['groups']['长期时间趋势']==['elapsed_years',*hinges]
    assert p['knots']==KNOTS and list(x.columns)==p['design_matrix']['columns']
    assert list(x.shape)==p['design_matrix']['shape'] and p['design_matrix']['dtype']=='float32'
    assert ah(x.to_numpy(dtype=np.float32))==p['design_matrix']['values_sha256']
    reference=pd.read_parquet(OUT/'reference_rows.parquet')
    reference.Date=pd.to_datetime(reference.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data[reference.columns],reference,check_exact=True)
    return data,x,weather,trend,hinges

def distance(mask):
    hits=np.flatnonzero(mask);assert hits.size
    indices=np.arange(len(mask));j=np.searchsorted(hits,indices)
    left=np.full(len(mask),-1000000,dtype=np.int64);right=np.full(len(mask),1000000,dtype=np.int64)
    ok=j>0;left[ok]=hits[j[ok]-1]
    ok=j<len(hits);right[ok]=hits[j[ok]]
    return np.minimum(indices-left,right-indices)

def independent_splits(data):
    calendar=pd.date_range(START,STOP-pd.Timedelta(days=1),freq='D')
    assert len(calendar)==3653
    month_index=(calendar.year.to_numpy()-2015)*12+calendar.month.to_numpy()-3
    research=(calendar.year.to_numpy()-(calendar.month.to_numpy()<3).astype(int))-2015
    outer=month_index%5;inner=(month_index+research)%3
    source_indices=(data.Date.to_numpy()-np.datetime64(START))/np.timedelta64(1,'D')
    assert np.array_equal(source_indices,source_indices.astype(np.int64))
    source_indices=source_indices.astype(np.int64)
    assert np.array_equal(calendar.to_numpy()[source_indices],data.Date.to_numpy())
    valid=data.CPM.notna().to_numpy();result={}
    for kind,years in [('outer',range(2018,2025)),('inner',range(2016,2024))]:
        for year in years:
            train=valid & data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
            test=valid & data.Date.ge(pd.Timestamp(year,3,1)).to_numpy() & data.Date.lt(pd.Timestamp(year+1,3,1)).to_numpy()
            a,b=np.flatnonzero(train),np.flatnonzero(test)
            result[f'forward/{kind}_{year}']=(a,b,None)
    for o in range(5):
        test=outer==o;allowed=distance(test)>14
        for i in [None,0,1,2]:
            if i is None:tr,te=allowed,test
            else:
                te=allowed&(inner==i);tr=allowed&(distance(te)>14)
            a=np.flatnonzero(valid&tr[source_indices]);b=np.flatnonzero(valid&te[source_indices])
            name=f'historical/outer_{o}'+('' if i is None else '_inner_'+str(i))
            gap=int(distance(te)[np.unique(source_indices[a])].min())
            assert gap>=15 and not np.any(test[source_indices[a]])
            if i is not None:assert allowed[source_indices[a]].all() and allowed[source_indices[b]].all()
            result[name]=(a,b,gap)
    assert len(result)==35
    return result

def main():
    p=read(OUT/'protocol.json')
    assert sha(SOURCE)==p['source_sha256'] and sha(PRODUCER)==p['producer_sha256']
    for name,digest in p['dependencies_sha256'].items():assert sha(name)==digest
    bare=dict(p);signature=bare.pop('signature')
    assert hashlib.sha256(json.dumps(bare,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==signature
    assert not list((OUT/'outer').rglob('model.ubj')) and not list((OUT/'inner').rglob('model.ubj'))
    assert p['seed']==20261116 and p['weights']=='all allowed training station-days weight1'
    assert p['candidate_catalog']==independent_catalog()
    assert p['parameters_by_candidate']=={c['id']:independent_parameters(c) for c in independent_catalog()}
    assert p['budgets']==[1000,2000,4000] and p['families']==['leafwise_XGB','trend_residual_XGB']
    assert p['baseline_parameters']=={'algorithm':'StandardScaler(training only) + Ridge(cholesky, intercept=True)','alphas':[10,100]}
    data,x,weather,trend,hinges=independent_matrix(p)
    expected=independent_splits(data);assert set(expected)==set(p['splits'])
    rows=[];forward=[];historical=[]
    for name,(a,b,gap) in expected.items():
        entry=p['splits'][name];path=Path(entry['path'])
        assert path.resolve().is_relative_to(OUT.resolve()) and sha(path)==entry['sha256']
        stored=np.load(path);np.testing.assert_array_equal(stored['train'],a);np.testing.assert_array_equal(stored['test'],b)
        assert len(a)==entry['n_train'] and len(b)==entry['n_test']
        assert ah(a)==entry['train_rows_sha256'] and ah(b)==entry['test_rows_sha256']
        assert ah(pd.util.hash_pandas_object(data.loc[a,KEYS],index=False).to_numpy())==entry['train_keys_sha256']
        assert ah(pd.util.hash_pandas_object(data.loc[b,KEYS],index=False).to_numpy())==entry['test_keys_sha256']
        assert not np.intersect1d(a,b).size
        assert not np.intersect1d(data.loc[a,'Date'].unique(),data.loc[b,'Date'].unique()).size
        if name.startswith('forward/'):assert data.loc[a,'Date'].max()<data.loc[b,'Date'].min()
        inactive=[f for f in trend+hinges if np.ptp(x.loc[a,f].to_numpy(dtype=float))==0]
        rows.append({'split':name,'n_train':len(a),'n_test':len(b),'gap_min_calendar_days':gap,
            'source_train_hash':ah(a),'source_test_hash':ah(b),'inactive_baseline_fields':inactive})
        if name.startswith('forward/outer_'):forward.extend(b.tolist())
        if name.startswith('historical/') and '_inner_' not in name:historical.extend(b.tolist())
    wanted=np.flatnonzero(data.CPM.notna().to_numpy())
    np.testing.assert_array_equal(np.sort(historical),wanted)
    wanted_forward=np.flatnonzero(data.CPM.notna().to_numpy()&data.Date.ge(pd.Timestamp('2018-03-01')).to_numpy())
    np.testing.assert_array_equal(np.sort(forward),wanted_forward)
    assert len(forward)==84367 and len(historical)==118344 and len(set(forward))==len(forward) and len(set(historical))==len(historical)
    tree=ast.parse(PRODUCER.read_text(encoding='utf-8'))
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert all(n in functions for n in ['prepare','linear_baseline','baseline_predict','fit_inner','choose','fit_outer','run'])
    # The executable source was manually read in full as part of this independent review.
    # This digest binds that review, rather than pretending AST text checks prove no leakage.
    review={'fold_local_scaler_and_ridge':True,'validation_offset_added_before_original_RMSE':True,
        'training_residuals_only_use_training_baseline':True,'no_outer_baseline_reused_in_inner':True,
        'same_contributors_at_every_selected_round':True,'family_specific_common_budget':True,
        'combined_route_selected_only_by_inner_scores':True,'JSON_normalized_choice_for_resume':True,
        'new_write_paths_restricted_to_new_OUT':True,'no_same_day_pollutant_in_PM_weather_inputs':True,
        'B_labelled_additive_hybrid_not_pure_TreeSHAP':True,'full_source_and_original_target_cohorts_preserved':True}
    report={'status':'passed','generated_utc':datetime.now(timezone.utc).isoformat(),'protocol_signature':signature,
        'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':sha(PRODUCER),'auditor_sha256':sha(__file__),
        'source_sha256':sha(SOURCE),'model_training_started_by_audit':False,'producer_not_imported_or_executed':True,
        'linear_models_fit_by_audit':0,'tree_models_fit_by_audit':0,'independent_feature_matrix_hash_matches':True,
        'source_rows':len(data),'eligible_PM':118344,'split_count':35,'forward_splits':15,'historical_splits':20,
        'forward_outer_coverage':84367,'historical_outer_coverage':118344,'same_date_stations_never_split_between_roles':True,
        'source_original109_unchanged':True,'hinge_features':hinges,'tree_features_A':len(weather),
        'tree_features_B':108,'baseline_features_linear':len(trend),'baseline_features_hinge':len(trend+hinges),
        'candidate_count':10,'manual_executable_source_review':review,'split_reconstruction':rows,
        'registration_sha256':sha(OUT/'registration_complete.json')}
    save(OUT/'preflight_independent_audit.json',report)
    print('REFINEMENT_PREFLIGHT_INDEPENDENT_PASS',signature,len(rows),118344,84367,flush=True)

if __name__=='__main__':main()
