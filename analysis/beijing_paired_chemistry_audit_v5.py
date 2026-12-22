"""Independent common-cohort chemistry preflight and CPU evaluation.

No producer import, new fits, CUDA, parameter search or threshold bootstrap.
The only fitting is in the separately authorized 48-model producer.
"""
from pathlib import Path
import sys,json,hashlib,argparse,os,ctypes,time,subprocess,gc
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
AB=ROOT/'outputs/beijing_refinement_20261118';OUT=AB/'paired_chemistry_models';EVAL=OUT/'evaluation'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
PRODUCER=ROOT/'analysis/beijing_paired_chemistry_v5.py';CI_SCRIPT=ROOT/'analysis/beijing_optimization_evaluation_v2.py'
KEYS=['source_row','Date','Site'];GASES=['CCO','CNO2','CSO2'];CHEM=['CO3',*GASES]
ADDITIONS={'weather_common':[],'with_O3':['CO3'],'with_gases':GASES,'with_gases_O3':CHEM}
STATES=['neither_high','PM_only_high','O3_only_high','joint_high'];CPU_TOL=.005
CONTRASTS=[('weather_common','with_O3'),('weather_common','with_gases'),('with_gases','with_gases_O3')]
COHORTS={'forward':['paired_PM_O3_82991'],'historical':['paired_PM_O3_115891','paired_PM_O3_research_years2018_2024_82991']}
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def normpath(path):return os.path.normcase(os.path.abspath(str(path)))
def science():
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
    for folder in ['.analysis_libs','.beijing_data_libs','analysis']:sys.path.insert(0,str(ROOT/folder))
    import numpy as np
    import pandas as pd
    return np,pd
def source_and_splits(p):
    np,pd=science();assert sha(SOURCE)==p['source_sha256'] and sha(PRODUCER)==p['producer_sha256']
    for path,h in p['dependencies_sha256'].items():assert sha(path)==h
    fields=read(ROOT/'analysis/beijing_preprocessing_protocol.json')['non_site_weather_predictors'];assert len(fields)==39
    keep=list(dict.fromkeys(['Date','Site','network_epoch','custom_year','get_season','CPM','CO3',*GASES,'source_ozone_extreme_review',*fields]))
    data=pd.read_parquet(SOURCE,columns=keep).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data.Date=pd.to_datetime(data.Date).dt.as_unit('ns');data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    assert len(data)==127225 and not data.duplicated(['Date','Site']).any()
    site=pd.get_dummies(data.Site,prefix='site',dtype=np.float32);assert len(site.columns)==70
    x=pd.concat([data[fields].astype(np.float32),site],axis=1);weather=list(x.columns)
    assert x.shape==(127225,109) and np.isfinite(x.to_numpy()).all() and weather==p['original_weather_features']
    for feature in CHEM:x[feature]=data[feature].to_numpy(dtype=np.float32)
    assert x.shape==(127225,113) and not np.isinf(x.to_numpy()).any()
    ah=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    kh=lambda f:ah(pd.util.hash_pandas_object(f[KEYS],index=False).to_numpy())
    assert ah(x[weather].to_numpy(dtype=np.float32))==p['original109_float32_matrix_sha256']
    assert ah(x.to_numpy(dtype=np.float32))==p['full113_float32_matrix_sha256']
    assert ah(x[CHEM].to_numpy(dtype=np.float32))==p['chemistry_float32_matrix_sha256'] and kh(data)==p['source_keys_sha256']
    common=(data.CPM.notna()&data.CO3.notna()).to_numpy();assert common.sum()==115891 and kh(data.loc[common])==p['common_keys_sha256']
    assert int((common&data.custom_year.between(2018,2024).to_numpy()).sum())==82991
    assert np.isfinite(data.loc[common,['CPM','CO3']].to_numpy(dtype=float)).all()
    assert sha(OUT/'common_eligibility.npy')==p['common_eligibility_sha256'];np.testing.assert_array_equal(np.load(OUT/'common_eligibility.npy'),common)
    assert ah(pd.util.hash_pandas_object(data.source_ozone_extreme_review,index=False).to_numpy())==p['source_extreme_flag']['values_sha256']
    cluster=Path(p['clustering']['path']);assert sha(cluster)==p['clustering']['sha256']
    labels=pd.read_parquet(cluster,columns=['Date','Site','Regime_code']);labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    data=data.merge(labels,on=['Date','Site'],how='left',validate='one_to_one',sort=False);assert data.Regime_code.notna().all() and data.Regime_code.nunique()==8
    state=np.full(len(data),None,dtype=object);high_pm=data.CPM.to_numpy()>75;high_o3=data.CO3.to_numpy()>160
    for mask,label in [(~high_pm&~high_o3,STATES[0]),(high_pm&~high_o3,STATES[1]),(~high_pm&high_o3,STATES[2]),(high_pm&high_o3,STATES[3])]:state[common&mask]=label
    data['fixed_pollution_state']=state
    for f in GASES:data['missing_'+f]=data[f].isna()
    for name,h in p['reference_rows_sha256'].items():
        assert sha(OUT/name)==h;actual=pd.read_parquet(OUT/name)
        expected=data if name.startswith('all_') else data.loc[common].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected[actual.columns],check_exact=True)
    calendar=pd.date_range('2015-03-01','2025-02-28');assert len(calendar)==3653
    pos=((data.Date-pd.Timestamp('2015-03-01'))/pd.Timedelta(days=1)).to_numpy(dtype=np.int64)
    np.testing.assert_array_equal(calendar.to_numpy()[pos],data.Date.to_numpy())
    def distance(mask):
        hits=np.flatnonzero(mask);a=np.arange(len(mask));j=np.searchsorted(hits,a)
        lo=np.where(j>0,hits[np.maximum(j-1,0)],-1000000);hi=np.where(j<len(hits),hits[np.minimum(j,len(hits)-1)],1000000)
        return np.minimum(a-lo,hi-a)
    result={}
    for year in range(2018,2025):
        a=np.flatnonzero(common&data.Date.lt(pd.Timestamp(year,3,1)).to_numpy())
        b=np.flatnonzero(common&data.Date.ge(pd.Timestamp(year,3,1)).to_numpy()&data.Date.lt(pd.Timestamp(year+1,3,1)).to_numpy())
        assert data.loc[a,'Date'].max()<data.loc[b,'Date'].min();result['forward/'+str(year)]=(a,b,None)
    month=(calendar.year.to_numpy()-2015)*12+calendar.month.to_numpy()-3
    for outer in range(5):
        test=month%5==outer;train=distance(test)>14
        a=np.flatnonzero(common&train[pos]);b=np.flatnonzero(common&test[pos]);gap=int(distance(test)[np.unique(pos[a])].min());assert gap>=15
        result['historical/'+str(outer)]=(a,b,gap)
    assert len(result)==12 and set(result)==set(p['splits'])
    return np,pd,data,x,weather,common,result,ah,kh
def verify_protocol(p):
    bare=dict(p);signature=bare.pop('signature')
    assert hashlib.sha256(json.dumps(bare,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==signature
    assert p['routes']==list(ADDITIONS) and p['planned_outer_fits']==48 and p['planned_inner_fits']==0 and p['registration_zero_fits']
    assert p['evaluation_interface']['cohorts']==COHORTS
    assert p['evaluation_interface']['paired_contrasts']==[list(v) for v in CONTRASTS]
    assert p['evaluation_interface']['scopes']==['all','season','research_year','regime','pollution_state']
    assert p['thresholds']['states']==STATES
def preflight():
    p=read(OUT/'protocol.json');verify_protocol(p);assert not list((OUT/'outer').rglob('model.ubj')) and not list((OUT/'inner').rglob('model.ubj'))
    np,pd,data,x,weather,common,splits,ah,kh=source_and_splits(p)
    parent=read(AB/'protocol.json');assert parent['source_sha256']==p['source_sha256']
    assert parent['setting']['features']==weather
    top=read(AB/'evaluation/complete.json');assert top['status']=='passed' and top['signature']==parent['signature'] and top['sequential_children_exited']
    areports={};abindings={}
    for task in ['forward','historical']:
        path=AB/'evaluation'/task/'independent_evaluation_complete.json';v=read(path)
        assert top['task_reports'][task]==sha(path)==p['A_reports_sha256'][task] and v['status']=='passed' and v['signature']==parent['signature']
        assert v['protocol_sha256']==sha(AB/'protocol.json') and v['producer_sha256']==parent['producer_sha256']
        areports[task]=v;abindings[task]={normpath(k):value for k,value in v['predictor_inputs_and_prediction_bindings'].items()}
    original_groups={g:[f for f in fs if f in weather] for g,fs in parent['setting']['groups'].items()};original_groups={g:fs for g,fs in original_groups.items() if fs}
    chem_groups={'同日O₃':['CO3'],'CO协变量':['CCO'],'NO2协变量':['CNO2'],'SO2协变量':['CSO2']}
    for route,extra in ADDITIONS.items():
        s=p['settings'][route];assert s['route']==route and s['features']==weather+extra
        expected_groups=dict(original_groups);expected_groups.update({g:fs for g,fs in chem_groups.items() if fs[0] in extra})
        assert s['groups']==expected_groups and s['same_day_co_pollutants']==extra
        assert len(s['features'])==109+len(extra) and len(set(s['features']))==len(s['features'])
        assert not set(['CPM','Regime_code','fixed_pollution_state','source_ozone_extreme_review',*['missing_'+f for f in GASES]])&set(s['features'])
    checks=[];coverage={'forward':[],'historical':[]};assert len(p['locked_A_configurations'])==12
    for name,(a,b,gap) in splits.items():
        task,outer=name.split('/');outer=int(outer);s=p['splits'][name]
        assert Path(s['path']).resolve().is_relative_to(OUT.resolve()) and sha(s['path'])==s['sha256']
        with np.load(s['path']) as z:np.testing.assert_array_equal(a,z['train']);np.testing.assert_array_equal(b,z['test'])
        assert s['n_train']==len(a) and s['n_test']==len(b) and s['train_rows_sha256']==ah(a) and s['test_rows_sha256']==ah(b)
        assert s['train_keys_sha256']==kh(data.loc[a]) and s['test_keys_sha256']==kh(data.loc[b])
        oldsplit=parent['splits'][task+'/outer_'+str(outer)]
        with np.load(oldsplit['path']) as z:
            old_a=z['train'];old_b=z['test'];np.testing.assert_array_equal(a,old_a[common[old_a]]);np.testing.assert_array_equal(b,old_b[common[old_b]])
        r=p['locked_A_configurations'][name];meta=read(r['A_outer_complete_path'])
        assert sha(r['A_outer_complete_path'])==r['A_outer_complete_sha256'] and meta['status']=='complete'
        assert meta['signature']==parent['signature'] and meta['baseline_path'] is None and meta['choice']['candidate']['family']=='leafwise_XGB'
        assert r['choice']==meta['choice'] and r['parameters']==meta['parameters'] and r['rounds']==meta['choice']['rounds'] and r['seed']==20261116
        assert meta['features']==weather and meta['train_rows_sha256']==ah(old_a) and meta['test_rows_sha256']==ah(old_b)
        c=r['choice']['candidate'];expected_params={'objective':'reg:squarederror','tree_method':'hist','device':'cuda:0','nthread':4,'seed':20261116,'eta':.05,
            'lambda':5.,'max_bin':256,'subsample':.85,'colsample_bytree':.9,'max_depth':8,'min_child_weight':c['child'],
            'disable_default_eval_metric':1,'grow_policy':'lossguide','max_leaves':c['leaves']}
        assert r['parameters']==expected_params
        for key,filename in [('A_native_model','model.ubj'),('A_prediction','predictions.parquet')]:
            path=r[key+'_path'];assert sha(path)==r[key+'_sha256']==meta['files'][filename]==abindings[task][normpath(path)]
        assert sha(r['A_independent_audit_path'])==r['A_independent_audit_sha256']==p['A_reports_sha256'][task]
        assert r['A_protocol_signature']==parent['signature'] and r['A_protocol_sha256']==sha(AB/'protocol.json')
        assert r['common_n_train']==len(a) and r['common_n_test']==len(b) and r['A_original_n_train']==len(old_a) and r['A_original_n_test']==len(old_b)
        assert len(a)<len(old_a) and len(b)<=len(old_b)
        assert r['common_train_rows_sha256']==ah(a) and r['common_test_rows_sha256']==ah(b) and r['common_train_keys_sha256']==kh(data.loc[a]) and r['common_test_keys_sha256']==kh(data.loc[b])
        assert r['common_training_weights_allones_sha256']==ah(np.ones(len(a))) and r['A_original_training_weights_allones_sha256']==ah(np.ones(len(old_a)))
        coverage[task].extend(b.tolist());checks.append({'split':name,'n_common_train':len(a),'n_common_test':len(b),'original_A_n_train':len(old_a),'original_A_n_test':len(old_b),
            'calendar_purge_min_days':gap,'fixed_A_rounds':r['rounds'],'fixed_A_candidate':c['id'],'same_configuration_all_four_routes':True})
    np.testing.assert_array_equal(np.sort(coverage['historical']),np.flatnonzero(common))
    np.testing.assert_array_equal(np.sort(coverage['forward']),np.flatnonzero(common&data.custom_year.between(2018,2024).to_numpy()))
    missing={f:int(data.loc[common,f].isna().sum()) for f in GASES}
    review={'all_four_routes_genuinely_refitted_on_common_training_keys':True,'no_old118344_trained_weather_model_substitution':True,
        'A_family_specific_leafwise_configuration_not_AB_inner_selected':True,'all12_A_configurations_were_independently_passed':True,
        'original109_unchanged_CO3_and_three_gases_exact_source_key_alignment':True,'gas_NaN_native_no_imputation_no_row_deletion':True,
        'source_ozone_extreme_flag_retained_metadata_only_no_capping_or_deletion':True,'no_target_PM_or_lag_PM_predictor':True,
        'fixed_A_candidate_rounds_seed_parameters_no_new_inner_or_selection':True,'whole_date_forward_and_month_purge_roles_unchanged':True,
        'same_day_conditional_information_not_weather_only_variance_or_future_forecast':True,'information_difference_not_O3_causal_effect':True,
        'raw_negative_predictions_preserved_no_calibration':True,'all_original_station_days_separate_no_averaging':True,'only_new_OUT_writes_and_shared_GPU_lock':True}
    report={'status':'passed','generated_utc':datetime.now(timezone.utc).isoformat(),'protocol_signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),
        'producer_sha256':sha(PRODUCER),'source_sha256':sha(SOURCE),'auditor_sha256':sha(__file__),'producer_not_imported_or_executed':True,
        'models_fit_by_audit':0,'source_rows':127225,'common_historical_rows':115891,'common_forward_rows':82991,
        'independent_original109_full113_chem4_matrix_hashes_match':True,'common_gas_missing_counts_preserved':missing,
        'twelve_split_files_twentyfour_role_arrays_reconstructed':checks,'outer_fits_planned':48,'new_inner_fits':0,'manual_full_executable_source_review':review}
    save(OUT/'independent_preflight_audit.json',report);print('PAIRED_CHEMISTRY_INDEPENDENT_PREFLIGHT_PASS',p['signature'],flush=True)
def available_gib():
    if os.name!='nt':return 100.
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(k,ctypes.c_ulonglong) for k in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    m=Memory();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.available/1024**3
def register():
    p=read(OUT/'protocol.json');verify_protocol(p);q=read(OUT/'independent_preflight_audit.json')
    assert q['status']=='passed' and q['protocol_signature']==p['signature'] and q['protocol_sha256']==sha(OUT/'protocol.json')
    assert q['source_sha256']==p['source_sha256'] and q['producer_sha256']==sha(PRODUCER)==p['producer_sha256']
    plan={'protocol_signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':p['producer_sha256'],'source_sha256':p['source_sha256'],
        'preflight_sha256':sha(OUT/'independent_preflight_audit.json'),'auditor_sha256':sha(__file__),'native_CPU_absolute_tolerance':CPU_TOL,
        'actual_outer_models_required':48,'new_inner_fits':0,'rows_per_route':{'historical':115891,'forward':82991},'routes':list(ADDITIONS),
        'cohorts':COHORTS,'metric_groups':['all','season','research_year','regime','pollution_state','gas_availability'],
        'paired_contrasts_reference_new':[list(v) for v in CONTRASTS],'date_block_repeats':2000,'date_block_lengths':[14,7,28],
        'CI_scopes':['all','season','research_year','regime'],'four_state_metrics':'Descriptive observed-state conditional error/support tables; no new state-based inferred thresholds or causal interpretation.',
        'CI_implementation_sha256':sha(CI_SCRIPT),'no_GPU_no_training_no_producer_import':True,
        'run_gate':'All48 new outer fits and actual producer exit marker; RAM>=3.5GiB; single sequential forward then historical scientific child.'}
    path=EVAL/'audit_registration.json'
    if path.exists():assert read(path)['identity']==plan
    else:save(path,{'status':'registered_before_CPU_audit','generated_utc':datetime.now(timezone.utc).isoformat(),'identity':plan})
    return p
def assert_exit(p):
    gate=read(OUT/'training_process_exited.json')
    assert gate['status']=='exited_successfully' and gate['signature']==p['signature'] and gate['exit_code']==0
    assert gate['protocol_sha256']==sha(OUT/'protocol.json') and gate['producer_sha256']==p['producer_sha256']
    assert gate['training_complete_sha256']==sha(OUT/'training_complete.json')
    train=read(OUT/'training_complete.json');assert train['status']=='complete' and train['signature']==p['signature'] and train['actual_outer_fits']==48 and train['actual_inner_fits']==0
    assert len(train['outer_seal_sha256'])==48
    for path,h in train['outer_seal_sha256'].items():assert sha(path)==h
def queue(wait):
    p=register();paths=[OUT/'training_complete.json',OUT/'training_process_exited.json']
    while not all(v.exists() for v in paths) or available_gib()<3.5:
        if not wait:raise RuntimeError('All48 fits and successful process exit/RAM gate not ready')
        print('PAIRED_CHEMISTRY_CPU_STDLIB_WAIT',[v.exists() for v in paths],round(available_gib(),3),flush=True);time.sleep(30)
    assert_exit(p)
    for task in ['forward','historical']:
        complete=EVAL/task/'independent_evaluation_complete.json'
        if complete.exists():assert read(complete)['status']=='passed' and read(complete)['signature']==p['signature'];continue
        while available_gib()<3.5:
            if not wait:raise RuntimeError('Insufficient free RAM')
            print('PAIRED_CHEMISTRY_CPU_RAM_WAIT',task,round(available_gib(),3),flush=True);time.sleep(30)
        with (EVAL/(task+'_independent_evaluation.log')).open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--task',task],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        assert result.returncode==0 and read(complete)['status']=='passed',(task,result.returncode)
        print('PAIRED_CHEMISTRY_CPU_TASK_EXITED',task,flush=True)
    save(EVAL/'complete.json',{'status':'passed','signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':p['producer_sha256'],
        'source_sha256':p['source_sha256'],'auditor_sha256':sha(__file__),'sequential_children_exited':True,'no_GPU_no_training':True,
        'task_reports':{task:sha(EVAL/task/'independent_evaluation_complete.json') for task in ['forward','historical']}})
def audit_task(task):
    p=register();assert_exit(p);np,pd,data,x,weather,common,splits,ah,kh=source_and_splits(p)
    import xgboost as xgb
    import beijing_optimization_evaluation_v2 as CI
    started=time.perf_counter();dest=EVAL/task;dest.mkdir(parents=True,exist_ok=True);bindings={str(SOURCE):sha(SOURCE)}
    def bind(path,expected=None):
        h=sha(path)
        if expected is not None:assert h==expected
        bindings[str(Path(path).resolve())]=h;return h
    for path in [OUT/'protocol.json',OUT/'independent_preflight_audit.json',OUT/'training_process_exited.json',OUT/'training_complete.json']:bind(path)
    parent=read(AB/'protocol.json');a_report_path=AB/'evaluation'/task/'independent_evaluation_complete.json';a_report=read(a_report_path)
    assert a_report['status']=='passed' and a_report['signature']==parent['signature'];bind(a_report_path,p['A_reports_sha256'][task])
    abindings={normpath(k):v for k,v in a_report['predictor_inputs_and_prediction_bindings'].items()}
    gate=read(OUT/(task+'_training_complete.json'));assert gate['status']=='complete' and gate['signature']==p['signature'] and gate['actual_inner_fits']==0
    outers=list(range(2018,2025)) if task=='forward' else list(range(5));parts={r:[] for r in ADDITIONS};checks=[];cohortkeys=[]
    reference_columns=KEYS+['custom_year','get_season','network_epoch','Regime_code','CPM','CO3',*GASES,'source_ozone_extreme_review','fixed_pollution_state',*['missing_'+f for f in GASES]]
    for outer in outers:
        name=task+'/'+str(outer);a,b,_=splits[name];split=p['splits'][name];configuration=p['locked_A_configurations'][name]
        bind(split['path'],split['sha256'])
        with np.load(split['path']) as z:np.testing.assert_array_equal(a,z['train']);np.testing.assert_array_equal(b,z['test'])
        oldmeta=read(configuration['A_outer_complete_path']);bind(configuration['A_outer_complete_path'],configuration['A_outer_complete_sha256'])
        assert oldmeta['choice']==configuration['choice'] and oldmeta['parameters']==configuration['parameters'] and oldmeta['baseline_path'] is None
        assert oldmeta['choice']['candidate']['family']=='leafwise_XGB'
        for key in ['A_native_model','A_prediction']:
            assert normpath(configuration[key+'_path']) in abindings;bind(configuration[key+'_path'],abindings[normpath(configuration[key+'_path'])])
        for route in ADDITIONS:
            folder=OUT/'outer'/task/str(outer)/route;seal=read(folder/'complete.json');setting=p['settings'][route];features=weather+ADDITIONS[route]
            assert seal['status']=='complete' and seal['signature']==p['signature'] and seal['source_sha256']==p['source_sha256']
            assert seal['task']==task and seal['outer']==outer and seal['route']==route and seal['locked_A_configuration']==configuration
            assert seal['features']==setting['features']==features and seal['parameters']==configuration['parameters'] and seal['rounds']==configuration['rounds']
            assert seal['n_train']==len(a) and seal['n_test']==len(b) and seal['train_rows_sha256']==ah(a) and seal['test_rows_sha256']==ah(b)
            assert seal['train_keys_sha256']==kh(data.loc[a]) and seal['test_keys_sha256']==kh(data.loc[b])
            assert seal['train_target_float32_sha256']==ah(data.loc[a,'CPM'].to_numpy(dtype=np.float32))
            assert seal['weights_sha256']==ah(np.ones(len(a)))==configuration['common_training_weights_allones_sha256']
            for file,h in seal['files'].items():bind(folder/file,h)
            bind(folder/'complete.json');np.testing.assert_array_equal(np.load(folder/'train_weights.npy'),np.ones(len(a)))
            assert seal['training_feature_missing']=={f:int(x.loc[a,f].isna().sum()) for f in features}
            assert seal['test_feature_missing']=={f:int(x.loc[b,f].isna().sum()) for f in features}
            assert read(folder/'selection.json')=={'status':'fixed_from_independently_passed_A','signature':p['signature'],'locked_A_configuration':configuration,'new_inner_fits':0,'uses_new_outer_errors':False}
            f=pd.read_parquet(folder/'predictions.parquet');pd.testing.assert_frame_equal(f[reference_columns],data.loc[b,reference_columns].reset_index(drop=True),check_exact=True)
            assert f.task.eq(task).all() and f.outer_fold.eq(outer).all() and f.route.eq(route).all() and f.information_set.eq(setting['information_set']).all()
            assert np.isfinite(f.prediction).all()
            model=xgb.Booster();model.load_model(folder/'model.ubj');model.set_param({'device':'cpu','nthread':2})
            assert model.feature_names==features and model.num_features()==len(features) and model.num_boosted_rounds()==configuration['rounds']
            recovered=model.predict(xgb.DMatrix(x.loc[b,features],feature_names=features,nthread=2)).astype(float)
            error=float(np.max(np.abs(recovered-f.prediction.to_numpy(dtype=float))));assert error<CPU_TOL,(folder,error)
            checks.append({'task':task,'outer':outer,'route':route,'n_features':len(features),'n_common_train':len(a),'n_common_test':len(b),'rounds':configuration['rounds'],
                'candidate':configuration['choice']['candidate']['id'],'max_CPU_prediction_error':error,'all_test_rows_CPU_replayed':len(b),'common_train_keys_sha256':kh(data.loc[a]),'common_test_keys_sha256':kh(data.loc[b]),'status':'passed'})
            parts[route].append(f);del model,recovered;gc.collect()
            print('PAIRED_CHEMISTRY_CPU_OUTER_PASSED',task,outer,route,len(b),error,flush=True)
        cohortkeys.append({'task':task,'outer':outer,'four_routes_same_training_and_test_keys':True,'n_train':len(a),'n_test':len(b),'no_gas_missing_row_removed':True})
    frames={route:pd.concat(v,ignore_index=True).sort_values('source_row').reset_index(drop=True) for route,v in parts.items()}
    mask=common&(data.custom_year.between(2018,2024).to_numpy() if task=='forward' else True);expected=data.loc[mask,reference_columns].reset_index(drop=True);n=82991 if task=='forward' else 115891
    for route,f in frames.items():
        assert len(f)==n and not f.duplicated(KEYS).any();pd.testing.assert_frame_equal(f[reference_columns],expected,check_exact=True)
        path=OUT/(task+'_'+route+'_OOF.parquet');bind(path,gate['OOF_sha256'][route]);pd.testing.assert_frame_equal(f,pd.read_parquet(path),check_exact=True)
        f['gas_availability']=np.where(f[GASES].isna().any(axis=1),'any_gas_missing','all_three_gases_observed')
    paired_path=OUT/(task+'_paired_predictions.parquet');bind(paired_path,gate['paired_predictions_sha256']);paired=pd.read_parquet(paired_path)
    pd.testing.assert_frame_equal(paired[KEYS+['CPM','CO3']],expected[KEYS+['CPM','CO3']],check_exact=True)
    for route,f in frames.items():np.testing.assert_array_equal(paired['prediction_'+route],f.prediction)
    def metric(y,pred):
        y=np.asarray(y,dtype=float);pred=np.asarray(pred,dtype=float);err=pred-y;yc=y-y.mean();pc=pred-pred.mean();sums=float(yc@yc);den=float(np.sqrt(sums*(pc@pc)))
        return {'n':len(y),'RMSE':float(np.sqrt(np.mean(err**2))),'MAE':float(np.mean(abs(err))),'bias':float(err.mean()),
            'R2':float(1-(err@err)/sums) if sums>0 else None,'Pearson_r':float((yc@pc)/den) if den>0 else None,'nonpositive_predictions':int((pred<=0).sum())}
    def cohorts(f):
        yield COHORTS[task][0],f
        if task=='historical':yield COHORTS[task][1],f.loc[f.custom_year.between(2018,2024)]
    def groups(f):
        yield 'all','all',f
        for scope,col in [('season','get_season'),('research_year','custom_year'),('regime','Regime_code'),('pollution_state','fixed_pollution_state'),('gas_availability','gas_availability')]:
            for group,z in f.groupby(col,observed=True,sort=True):yield scope,str(group),z
    table=[];intervals=[];paired_checks=[];state_support=[]
    for route,f in frames.items():
        for cohort,z in cohorts(f):
            for scope,group,part in groups(z):table.append({'task':task,'route':route,'cohort':cohort,'scope':scope,'group':group,'n_features':len(p['settings'][route]['features']),
                'n_dates':int(part.Date.nunique()),'n_sites':int(part.Site.nunique()),**metric(part.CPM,part.prediction)})
        if route=='weather_common':
            for cohort,z in cohorts(f):
                for state in STATES:
                    part=z.loc[z.fixed_pollution_state.eq(state)]
                    state_support.append({'task':task,'cohort':cohort,'state':state,'n':len(part),'n_dates':int(part.Date.nunique()),'n_sites':int(part.Site.nunique()),
                        'observed_PM_mean':float(part.CPM.mean()),'observed_O3_mean':float(part.CO3.mean()),'gas_missing_any':int(part[GASES].isna().any(axis=1).sum())})
    for reference,new in CONTRASTS:
        f=frames[new].rename(columns={'prediction':'new'}).merge(frames[reference][KEYS+['CPM','CO3','prediction']].rename(columns={'CPM':'reference_truth','CO3':'reference_O3','prediction':'reference'}),on=KEYS,validate='one_to_one')
        assert len(f)==n;np.testing.assert_array_equal(f.CPM,f.reference_truth);np.testing.assert_array_equal(f.CO3,f.reference_O3)
        paired_checks.append({'task':task,'reference':reference,'route':new,'n':n,'n_dates':int(f.Date.nunique()),'same_source_keys_truth_and_common_training':True})
        for cohort,z in cohorts(f):
            for scope,group,part in groups(z):
                if scope not in ['all','season','research_year','regime']:continue
                for days in [14,7,28]:intervals.append({'task':task,'reference':reference,'route':new,'contrast':new+'__minus__'+reference,'cohort':cohort,'scope':scope,'group':group,**CI.paired_ci(part.reset_index(drop=True),'CPM',days)})
        CI.WEIGHT_CACHE.clear();gc.collect();print('PAIRED_CHEMISTRY_DATE_BLOCK_CI_FINISHED',task,reference,new,flush=True)
    metrics_path=OUT/(task+'_metrics.csv');bind(metrics_path,gate['metrics_sha256']);published=pd.read_csv(metrics_path)
    for row in table:
        if row['scope']=='gas_availability':continue
        m=published.loc[published.route.eq(row['route'])&published.cohort.eq(row['cohort'])&published.scope.eq(row['scope'])&published.group.astype(str).eq(row['group'])]
        assert len(m)==1,(row['route'],row['cohort'],row['scope'],row['group'])
        assert int(m.iloc[0]['n'])==row['n'] and int(m.iloc[0]['n_dates'])==row['n_dates']
        for field in ['RMSE','MAE','bias','R2','Pearson_r']:assert abs(float(m.iloc[0][field])-row[field])<1e-8,(row['scope'],field)
    outputs=[('metrics_all_groups.csv',table),('paired_gain_CI.csv',intervals),('native_outer_model_audit.csv',checks),
        ('same_training_test_keys_audit.csv',cohortkeys),('paired_contrast_keys_audit.csv',paired_checks),('fixed_four_state_support.csv',state_support)]
    for name,records in outputs:pd.DataFrame(records).to_csv(dest/name,index=False,encoding='utf-8-sig',float_format='%.12g')
    assert len(checks)==len(outers)*4
    report={'status':'passed','task':task,'signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':p['producer_sha256'],'source_sha256':p['source_sha256'],
        'auditor_sha256':sha(__file__),'audit_registration_sha256':sha(EVAL/'audit_registration.json'),'preflight_sha256':sha(OUT/'independent_preflight_audit.json'),
        'producer_exit_gate_sha256':sha(OUT/'training_process_exited.json'),'no_GPU_no_fitting_no_producer_import':True,'actual_new_native_outer_models':len(checks),
        'all_common_OOF_rows_per_route':n,'native_CPU_prediction_rows':sum(v['all_test_rows_CPU_replayed'] for v in checks),'max_CPU_prediction_error':max(v['max_CPU_prediction_error'] for v in checks),
        'all_four_routes_new_common_training_and_same_test_keys':True,'no_old_full_PM_weather_model_substitution':True,'fixed_A_parameters_rounds_seed_verified':True,
        'gas_missingness_retained_native_no_row_deletion':True,'all_raw_negative_predictions_scored':True,'original_fixed8_regimes_and_observed4_states':True,
        'same_day_conditional_not_future_forecast_or_O3_causal_effect':True,'metric_rows':len(table),'paired_interval_rows':len(intervals),
        'paired_date_block_repeats':2000,'paired_date_block_days':[14,7,28],'paired_contrasts_reference_new':[list(v) for v in CONTRASTS],
        'four_state_metrics_descriptive_no_CI':True,'predictor_inputs_and_prediction_bindings':bindings,
        'outputs_sha256':{name:sha(dest/name) for name,_ in outputs},'seconds':time.perf_counter()-started}
    save(dest/'independent_evaluation_complete.json',report)
    print('PAIRED_CHEMISTRY_INDEPENDENT_EVALUATION_PASSED',task,json.dumps([v for v in table if v['scope']=='all'],ensure_ascii=False),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['preflight','register','queue','forward','historical'],default='register');parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    if args.task=='preflight':preflight()
    elif args.task=='register':register();print('PAIRED_CHEMISTRY_CPU_REGISTERED_STDLIB_ONLY',flush=True)
    elif args.task=='queue':queue(args.wait)
    else:audit_task(args.task)
