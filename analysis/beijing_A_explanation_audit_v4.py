"""Independent exact A-only explanation audit; default stdlib registration.

One CPU worker is released only after the actual explanation process exit and
all D scientific audits. No producer import, tree fit, GPU, or new thresholds.
"""
from pathlib import Path
import sys,json,hashlib,argparse,os,ctypes,time,subprocess
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'outputs/beijing_refinement_20261118'
OUT=PARENT/'explanations/A_leafwise'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
PRODUCER=ROOT/'analysis/beijing_refinement_explanations_v4.py'
MODEL_AUDIT=PARENT/'evaluation/historical/independent_evaluation_complete.json'
CONTROLS=['年内季节周期','长期时间趋势','春节相位','周内周期','站点']
KEYS=['source_row','Date','Site'];CPU_TOL=.003;ADDITIVITY_TOL=.005;SUMMARY_ATOL=2e-8;SAMPLE_SEED=20261118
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
def available_gib():
    if os.name!='nt':return 100.
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(k,ctypes.c_ulonglong) for k in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    m=Memory();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.available/1024**3
def register():
    p=read(OUT/'protocol.json');parent=read(PARENT/'protocol.json')
    assert p['route']=='A_leafwise' and p['model_protocol_signature']==parent['signature']
    assert p['producer_sha256']==sha(PRODUCER) and p['model_protocol_sha256']==sha(PARENT/'protocol.json')
    assert p['checks']['GPU_CPU_contribution_abs_tolerance']==CPU_TOL and p['checks']['individual_and_group_additivity_abs_tolerance']==ADDITIVITY_TOL
    plan={'explanation_protocol_signature':p['signature'],'explanation_protocol_sha256':sha(OUT/'protocol.json'),
        'explanation_producer_sha256':sha(PRODUCER),'model_protocol_signature':parent['signature'],
        'model_protocol_sha256':sha(PARENT/'protocol.json'),'source_sha256':p['source_sha256'],
        'auditor_sha256':sha(__file__),'raw_features':109,'weather_groups':21,'control_groups':5,'original_regime_codes':8,
        'full_rows':118344,'paired_rows':115891,'sample_seed':SAMPLE_SEED,'CPU_exact_samples_per_fold':32,
        'CPU_raw_contribution_absolute_tolerance':CPU_TOL,'full_row_additivity_absolute_tolerance':ADDITIVITY_TOL,
        'CSV_summary_roundtrip_absolute_tolerance':SUMMARY_ATOL,
        'scope':'Every source/truth/OOF key; every raw float32 field; every row feature/group additivity; exact signed group sums; every cohort/all/season/regime meanabs/signed, denominator, percentage, rank, support; five independently CPU-recomputed exact native sample contributions.',
        'no_GPU_no_model_fitting_no_producer_import':True,
        'wait_gate':'Complete A explanation plus persistent successful postprocess exit marker and current D independent audit children exited; RAM>=3.5GiB; single child.'}
    path=OUT/'independent_audit_registration.json'
    if path.exists():assert read(path)['identity']==plan
    else:save(path,{'status':'registered_before_explanation_CPU_audit','generated_utc':datetime.now(timezone.utc).isoformat(),'identity':plan})
    return p
def gates():
    p=register();complete=read(OUT/'complete.json');exit_gate=read(OUT/'postprocess_process_exited.json')
    assert complete['status']=='complete' and complete['explanation_protocol_signature']==p['signature']
    assert exit_gate['status']=='exited_successfully' and exit_gate['signature']==p['signature'] and exit_gate['exit_code']==0
    assert exit_gate['protocol_sha256']==sha(OUT/'protocol.json') and exit_gate['producer_sha256']==sha(PRODUCER)
    assert exit_gate['complete_sha256']==sha(OUT/'complete.json')
    droot=PARENT/'positive_trend_models';dp=read(droot/'protocol.json');dq=read(droot/'evaluation/complete.json')
    assert dq['status']=='passed' and dq['signature']==dp['signature'] and dq['sequential_children_exited']
    for task in ['forward','historical']:
        report=droot/'evaluation'/task/'independent_evaluation_complete.json';v=read(report)
        assert sha(report)==dq['task_reports'][task] and v['status']=='passed' and v['signature']==dp['signature']
        assert v['protocol_sha256']==sha(droot/'protocol.json') and v['producer_sha256']==dp['producer_sha256']
    return p,complete
def queue(wait):
    p=register();paths=[OUT/'complete.json',OUT/'postprocess_process_exited.json',PARENT/'positive_trend_models/evaluation/complete.json']
    while not all(path.exists() for path in paths) or available_gib()<3.5:
        if not wait:raise RuntimeError('A explanation has not exited, D audit incomplete, or RAM below limit')
        print('A_SHAP_AUDIT_STDLIB_WAIT',[path.exists() for path in paths],round(available_gib(),3),flush=True);time.sleep(30)
    gates();report=OUT/'independent_explanation_audit.json'
    if report.exists():assert read(report)['status']=='passed' and read(report)['explanation_protocol_signature']==p['signature'];return
    with (OUT/'independent_CPU_audit.log').open('w',encoding='utf-8') as stream:
        result=subprocess.run([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--run'],cwd=ROOT,
            stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert result.returncode==0 and read(report)['status']=='passed',result.returncode
    print('A_EXPLANATION_INDEPENDENT_CPU_WORKER_EXITED',flush=True)
def audit():
    p,complete=gates()
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
    for folder in ['.analysis_libs','.beijing_data_libs']:sys.path.insert(0,str(ROOT/folder))
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    started=time.perf_counter();bindings={str(OUT/'protocol.json'):sha(OUT/'protocol.json')}
    def bind(path,expected=None):
        h=sha(path)
        if expected is not None:assert h==expected
        bindings[str(Path(path).resolve())]=h;return h
    bind(SOURCE,p['source_sha256']);bind(PRODUCER,p['producer_sha256']);bind(OUT/'complete.json');bind(OUT/'postprocess_process_exited.json')
    for path,h in p['dependencies_sha256'].items():bind(path,h)
    for name,h in complete['files'].items():bind(OUT/name,h)
    parent=read(PARENT/'protocol.json');assert parent['source_sha256']==p['source_sha256']
    model_audit=read(MODEL_AUDIT);bind(MODEL_AUDIT,complete['identity']['independent_audit_sha256'])
    assert model_audit['status']=='passed' and model_audit['task']=='historical' and model_audit['signature']==parent['signature']
    assert model_audit['protocol_sha256']==sha(PARENT/'protocol.json') and model_audit['producer_sha256']==parent['producer_sha256']
    audited={normpath(k):v for k,v in model_audit['predictor_inputs_and_prediction_bindings'].items()}
    field_protocol=ROOT/'analysis/beijing_preprocessing_protocol.json';fields=read(field_protocol)['non_site_weather_predictors'];bind(field_protocol)
    metadata=KEYS+['custom_year','get_season','network_epoch','CPM','CO3']
    data=pd.read_parquet(SOURCE,columns=list(dict.fromkeys(metadata[1:]+fields))).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data.Date=pd.to_datetime(data.Date).dt.as_unit('ns');data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    assert len(data)==127225 and int(data.CPM.notna().sum())==118344
    site=pd.get_dummies(data.Site,prefix='site',dtype=np.float32);x=pd.concat([data[fields].astype(np.float32),site],axis=1)
    features=list(x.columns);assert len(features)==109 and features==p['features']==parent['setting']['features']
    assert not any(f.startswith('tr_') or f.startswith('trend_hinge_') for f in features)
    expected_groups={g:[f for f in fs if f in features] for g,fs in parent['setting']['groups'].items()}
    expected_groups={g:fs for g,fs in expected_groups.items() if fs};assert p['groups']==expected_groups
    groups=list(expected_groups);weather=[g for g in groups if g not in CONTROLS];controls=[g for g in groups if g in CONTROLS]
    assert len(groups)==26 and len(weather)==21 and set(controls)==set(CONTROLS)
    assert p['weather_groups']==weather and p['control_groups']==controls
    assert sorted(f for fs in expected_groups.values() for f in fs)==sorted(features)
    cluster=Path(p['clustering_path']);bind(cluster,p['clustering_sha256']);labels=pd.read_parquet(cluster,columns=['Date','Site','Regime_code']);labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    expected=data.loc[data.CPM.notna(),metadata].reset_index(drop=True).merge(labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert len(expected)==118344 and expected.CO3.notna().sum()==115891 and expected.Regime_code.nunique()==8 and expected.Regime_code.notna().all()
    raw=pd.read_parquet(OUT/'OOF_feature_SHAP.parquet');grouped=pd.read_parquet(OUT/'OOF_grouped_SHAP.parquet')
    raw_columns=['SHAP__'+f for f in features]
    assert all(raw[f].dtype==np.float32 for f in raw_columns) and len(raw)==len(grouped)==118344
    for frame in [raw,grouped]:
        assert not frame.duplicated(KEYS).any() and frame.source_row.is_monotonic_increasing
        pd.testing.assert_frame_equal(frame[metadata+['Regime_code']],expected,check_exact=True)
        assert frame.route.eq('A_leafwise').all() and frame.information_set.eq('original39_plus70_site_109').all()
    pd.testing.assert_frame_equal(raw[metadata+['Regime_code','outer_fold','route','information_set','prediction','SHAP_bias']],
                                  grouped[metadata+['Regime_code','outer_fold','route','information_set','prediction','SHAP_bias']],check_exact=True)
    values=raw[raw_columns].to_numpy(dtype=np.float64);assert values.shape==(118344,109) and np.isfinite(values).all()
    bias=raw.SHAP_bias.to_numpy(dtype=float);predicted=raw.prediction.to_numpy(dtype=float)
    individual_error=float(np.max(np.abs(values.sum(axis=1)+bias-predicted)));assert individual_error<ADDITIVITY_TOL
    group_values=np.zeros((len(raw),26),dtype=float);group_errors=[]
    feature_index={f:i for i,f in enumerate(features)}
    for j,(group,columns) in enumerate(expected_groups.items()):
        columns_index=[feature_index[f] for f in columns];sums=values[:,columns_index].sum(axis=1,dtype=float)
        error=float(np.max(np.abs(sums-grouped[group].to_numpy(dtype=float))));assert error<1e-10
        group_values[:,j]=sums;group_errors.append({'group':group,'features':'+'.join(columns),'kind':'control' if group in controls else 'weather','all_rows':len(raw),'max_signed_group_sum_error':error})
    grouped_error=float(np.max(np.abs(group_values.sum(axis=1)+bias-predicted)));assert grouped_error<ADDITIVITY_TOL
    sample_rows=[];samples=[];native_pred_errors=[];max_native_term_error=0.;max_native_bias_error=0.
    for fold in range(5):
        folder=PARENT/'outer/historical'/str(fold)/'leafwise_XGB';model_path=folder/'model.ubj';pred_path=folder/'predictions.parquet';seal=read(folder/'complete.json')
        assert seal['status']=='complete' and seal['signature']==parent['signature'] and seal['baseline_path'] is None and seal['features']==features
        assert seal['choice']['candidate']['family']=='leafwise_XGB'
        for path in [model_path,pred_path]:assert normpath(path) in audited;bind(path,audited[normpath(path)])
        output=pd.read_parquet(pred_path,columns=KEYS+['CPM','prediction']);index=np.flatnonzero(raw.outer_fold.eq(fold).to_numpy())
        pd.testing.assert_frame_equal(raw.iloc[index][KEYS+['CPM','prediction']].reset_index(drop=True),output,check_exact=True)
        split=parent['splits']['historical/outer_'+str(fold)]
        with np.load(split['path']) as z:np.testing.assert_array_equal(raw.iloc[index].source_row,z['test'])
        bind(split['path'],split['sha256'])
        info=next(v for v in complete['identity']['folds'] if v['fold']==fold)
        assert sha(model_path)==info['model_sha256'] and sha(pred_path)==info['prediction_sha256'] and sha(folder/'complete.json')==info['complete_sha256']
        foldout=OUT/'folds'/str(fold);foldseal=read(foldout/'complete.json')
        assert foldseal['identity']['all_inputs']==complete['identity'] and foldseal['identity']['fold']==info
        assert foldseal['n_rows']==len(index) and foldseal['raw_feature_SHAP_dtype']=='float32' and foldseal['native_exact_TreeSHAP']
        for name,h in foldseal['files'].items():bind(foldout/name,h)
        for filename,aggregate in [('feature_SHAP.parquet',raw),('grouped_SHAP.parquet',grouped)]:
            actual=pd.read_parquet(foldout/filename);pd.testing.assert_frame_equal(actual,aggregate.iloc[index].reset_index(drop=True),check_exact=True)
        rng=np.random.default_rng(SAMPLE_SEED+fold);selected=np.sort(rng.choice(index,size=32,replace=False));source_rows=raw.iloc[selected].source_row.to_numpy(dtype=np.int64)
        model=xgb.Booster();model.load_model(model_path);model.set_param({'device':'cpu','nthread':2})
        assert model.feature_names==features and model.num_features()==109 and model.num_boosted_rounds()==seal['choice']['rounds']
        dm=xgb.DMatrix(x.loc[source_rows,features],feature_names=features,nthread=2)
        native=model.predict(dm,pred_contribs=True,approx_contribs=False);prediction=model.predict(dm).astype(float)
        assert native.shape==(32,110) and native.dtype==np.float32
        term_error=float(np.max(np.abs(native[:,:109].astype(float)-values[selected])))
        bias_error=float(np.max(np.abs(native[:,-1].astype(float)-bias[selected])))
        pred_error=float(np.max(np.abs(prediction-predicted[selected])))
        native_add=float(np.max(np.abs(native[:,:109].sum(axis=1,dtype=float)+native[:,-1].astype(float)-prediction)))
        assert term_error<CPU_TOL and bias_error<CPU_TOL and pred_error<ADDITIVITY_TOL and native_add<ADDITIVITY_TOL
        max_native_term_error=max(max_native_term_error,term_error);max_native_bias_error=max(max_native_bias_error,bias_error);native_pred_errors.append(pred_error)
        sample_rows.append({'fold':fold,'seed':SAMPLE_SEED+fold,'n_exact_CPU_rows':32,'model_sha256':sha(model_path),'max_raw_feature_contribution_error':term_error,
            'max_bias_contribution_error':bias_error,'max_prediction_error':pred_error,'max_native_CPU_additivity_error':native_add,'status':'passed'})
        for value in source_rows:samples.append({'fold':fold,'source_row':int(value),'Date':data.loc[value,'Date'],'Site':str(data.loc[value,'Site'])})
        print('A_INDEPENDENT_EXACT_CPU_SAMPLE_PASSED',fold,term_error,bias_error,pred_error,flush=True)
    group_summary=pd.read_csv(OUT/'group_contributions_all_season_regime.csv');feature_summary=pd.read_csv(OUT/'feature_contributions_all_season_regime.csv');support=pd.read_csv(OUT/'cohort_support.csv')
    assert not group_summary.duplicated(['cohort','scope','scope_label','feature_group']).any()
    assert not feature_summary.duplicated(['cohort','scope','scope_label','feature']).any()
    assert not support.duplicated(['cohort','scope','scope_label']).any()
    summary_rows=[];summary_max_error=0.;n_group=0;n_feature=0;n_support=0
    def near(actual,expected):
        nonlocal summary_max_error
        if expected is None:assert pd.isna(actual);return
        assert np.isfinite(float(actual));error=abs(float(actual)-float(expected));summary_max_error=max(summary_max_error,error)
        assert error<=SUMMARY_ATOL+abs(float(expected))*1e-11,(actual,expected,error)
    for cohort in ['all_PM_valid_118344','paired_PM_O3_115891']:
        eligible=np.ones(len(raw),dtype=bool) if cohort=='all_PM_valid_118344' else raw.CO3.notna().to_numpy()
        assert eligible.sum()==(118344 if cohort.startswith('all_') else 115891)
        scopes=[('all','全部',np.flatnonzero(eligible))]
        for scope,column in [('season','get_season'),('Regime_code','Regime_code')]:
            for name in sorted(raw.loc[eligible,column].unique()):scopes.append((scope,str(name),np.flatnonzero(eligible&raw[column].eq(name).to_numpy())))
        assert len(scopes)==13
        for scope,label,where in scopes:
            abs_mean=np.abs(group_values[where]).mean(axis=0);signed=group_values[where].mean(axis=0)
            feature_abs=np.abs(values[where]).mean(axis=0);feature_signed=values[where].mean(axis=0)
            total=float(abs_mean.sum());wi=[groups.index(g) for g in weather];ci=[groups.index(g) for g in controls];wd=float(abs_mean[wi].sum());cd=float(abs_mean[ci].sum())
            mask=(group_summary.cohort.eq(cohort)&group_summary.scope.eq(scope)&group_summary.scope_label.eq(label));gs=group_summary.loc[mask].set_index('feature_group')
            fm=(feature_summary.cohort.eq(cohort)&feature_summary.scope.eq(scope)&feature_summary.scope_label.eq(label));fs=feature_summary.loc[fm].set_index('feature')
            sm=support.loc[support.cohort.eq(cohort)&support.scope.eq(scope)&support.scope_label.eq(label)]
            assert set(gs.index)==set(groups) and set(fs.index)==set(features) and len(sm)==1
            date_count=int(raw.iloc[where].Date.nunique());fold_count=int(raw.iloc[where].outer_fold.nunique())
            for frame in [gs,fs,sm]:
                assert frame.route.eq('A_leafwise').all() and frame.information_set.eq('original39_plus70_site_109').all()
                assert frame.weather_denominator_id.eq(p['weather_denominator_id']).all() and frame.n_weather_groups.eq(21).all()
                assert frame.n_rows.eq(len(where)).all() and frame.n_dates.eq(date_count).all()
                for field,value in [('all_group_meanabs_sum',total),('weather_group_meanabs_sum',wd),('control_group_meanabs_sum',cd)]:
                    for actual in frame[field]:near(actual,value)
            assert int(sm.iloc[0].n_outer_folds)==fold_count
            for j,group in enumerate(groups):
                row=gs.loc[group];kind='control' if group in controls else 'weather';pool=ci if kind=='control' else wi
                rank=1+int((abs_mean[pool]>abs_mean[j]).sum())
                assert row.kind==kind and row.group_definition=='+'.join(expected_groups[group]) and row.operation=='mean(abs(sum_signed_feature_SHAP_per_row))'
                for actual,value in [(row.mean_abs_SHAP,abs_mean[j]),(row.mean_signed_SHAP,signed[j]),(row.rank_within_kind,rank),
                    (row.contribution_pct_all,100*abs_mean[j]/total if total else None),
                    (row.contribution_pct_weather,100*abs_mean[j]/wd if kind=='weather' and wd else None),
                    (row.contribution_pct_control,100*abs_mean[j]/cd if kind=='control' and cd else None)]:near(actual,value)
            for j,f in enumerate(features):
                row=fs.loc[f];group=next(g for g,columns in expected_groups.items() if f in columns)
                assert row.feature_group==group and row.kind==('control' if group in controls else 'weather') and bool(row.not_used_as_group_percentage_denominator)
                near(row.mean_abs_SHAP,feature_abs[j]);near(row.mean_signed_SHAP,feature_signed[j])
            near(gs.contribution_pct_all.sum(),100.);near(gs.loc[weather,'contribution_pct_weather'].sum(),100.);near(gs.loc[controls,'contribution_pct_control'].sum(),100.)
            n_group+=len(gs);n_feature+=len(fs);n_support+=1
            summary_rows.append({'cohort':cohort,'scope':scope,'scope_label':label,'n_rows':len(where),'n_dates':date_count,'n_outer_folds':fold_count,
                'groups_verified':26,'features_verified':109,'all_group_meanabs_sum':total,'weather_group_meanabs_sum':wd,'control_group_meanabs_sum':cd,'status':'passed'})
    assert len(group_summary)==n_group==676 and len(feature_summary)==n_feature==2834 and len(support)==n_support==26
    assert complete['group_summary_rows']==n_group and complete['feature_summary_rows']==n_feature
    csvs=[('independent_group_row_sum_audit.csv',group_errors),('independent_native_CPU_sample_audit.csv',sample_rows),
          ('independent_native_CPU_sample_keys.csv',samples),('independent_cohort_scope_summary_audit.csv',summary_rows)]
    for name,records in csvs:pd.DataFrame(records).to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.12g')
    report={'status':'passed','route':'A_leafwise','explanation_protocol_signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),
        'producer_sha256':sha(PRODUCER),'auditor_sha256':sha(__file__),'audit_registration_sha256':sha(OUT/'independent_audit_registration.json'),
        'source_sha256':p['source_sha256'],'model_protocol_signature':parent['signature'],'model_historical_independent_audit_sha256':sha(MODEL_AUDIT),
        'explanation_complete_sha256':sha(OUT/'complete.json'),'true_explanation_process_exit_sha256':sha(OUT/'postprocess_process_exited.json'),
        'D_independent_audits_exited_sha256':sha(PARENT/'positive_trend_models/evaluation/complete.json'),
        'no_GPU_no_fitting_no_producer_import':True,'all_original_PM_valid_keys':118344,'all_common_PM_O3_keys':115891,
        'raw_feature_dtype':'float32','features':109,'groups':26,'weather_groups':21,'control_groups':5,'original_regime_codes':8,
        'native_CPU_exact_sample_rows':160,'fixed_sample_seed':SAMPLE_SEED,'max_native_CPU_raw_SHAP_error':max_native_term_error,
        'max_native_CPU_SHAP_bias_error':max_native_bias_error,'max_native_CPU_prediction_error':max(native_pred_errors),
        'max_all_row_feature_additivity_error':individual_error,'max_all_row_group_additivity_error':grouped_error,
        'max_all_row_signed_group_sum_error':max(v['max_signed_group_sum_error'] for v in group_errors),
        'all26_cohort_scope_summaries_independently_recomputed':True,'all676_group_rows_independently_recomputed':True,
        'all2834_feature_rows_independently_recomputed':True,'max_summary_CSV_roundtrip_numeric_error':summary_max_error,
        'new_threshold_bootstrap_or_loglink_D_explanation':False,'input_bindings':bindings,
        'outputs_sha256':{name:sha(OUT/name) for name,_ in csvs},'seconds':time.perf_counter()-started}
    save(OUT/'independent_explanation_audit.json',report);print('A_INDEPENDENT_EXPLANATION_AUDIT_PASSED',118344,115891,summary_max_error,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--queue',action='store_true');parser.add_argument('--wait',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args();assert not(args.queue and args.run)
    if args.queue:queue(args.wait)
    elif args.run:audit()
    else:register();print('A_SHAP_AUDIT_REGISTERED_STDLIB_ONLY',flush=True)
