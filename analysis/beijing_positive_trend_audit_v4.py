"""Independent D preflight and single-worker CPU audit. No model fitting.

The queue is standard-library only until completed D training and earlier
scientific audit children have exited. Baseline validation uses the convex
quasi-likelihood gradient, never refitting the Poisson model.
"""
from pathlib import Path
import sys,json,hashlib,argparse,ctypes,os,time,subprocess,gc
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/beijing_refinement_20261118/positive_trend_models'
AB=OUT.parent;EVAL=OUT/'evaluation'
PRODUCER=ROOT/'analysis/beijing_positive_trend_v4.py'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
CI_SCRIPT=ROOT/'analysis/beijing_optimization_evaluation_v2.py'
KEYS=['source_row','Date','Site'];FAMILY='positive_trend_XGB'
CPU_TOL=.005;CURVE_TOL=.005001;GRADIENT_TOL=1e-6
POISSON={'solver':'newton-cholesky','max_iter':300,'tol':1e-8,'fit_intercept':True,'warm_start':False}
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def catalog():
    return [{'id':'P_A'+str(a).replace('.','p')+'_D'+str(d)+'_C30','family':FAMILY,
        'alpha':a,'depth':d,'child':30,'order':i} for i,(a,d) in enumerate((a,d) for a in [.0001,.001,.01] for d in [4,6])]
def params(c):
    return {'objective':'reg:squarederror','tree_method':'hist','device':'cuda:0','nthread':4,
        'seed':20261116,'eta':.05,'lambda':5.,'max_bin':256,'subsample':.85,'colsample_bytree':.9,
        'max_depth':c['depth'],'min_child_weight':30,'disable_default_eval_metric':1,'grow_policy':'depthwise'}
def science():
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
    for folder in ['.analysis_libs','.beijing_data_libs','analysis']:sys.path.insert(0,str(ROOT/folder))
    import beijing_refinement_audit_v4 as A
    import numpy as np
    import pandas as pd
    return A,np,pd
def independent_data(p):
    A,np,pd=science();data,x,weather,trend,hinges=A.independent_matrix(read(AB/'protocol.json'));x=x[weather]
    assert sha(SOURCE)==p['source_sha256'] and sha(PRODUCER)==p['producer_sha256']
    for path,h in p['dependencies_sha256'].items():assert sha(path)==h
    assert p['design_matrix']=={'columns':weather,'shape':list(x.shape),'dtype':'float32','values_sha256':A.ah(x.to_numpy(dtype=np.float32))}
    assert p['setting']['features']==weather and p['setting']['baseline_features']==trend and len(trend)==80
    residual=[f for f in weather if f!='elapsed_years'];assert len(residual)==108
    assert p['setting']['residual_features']==residual and not any(f.startswith('tr_') for f in weather)
    assert p['source_keys_sha256']==A.ah(pd.util.hash_pandas_object(data[KEYS],index=False).to_numpy())
    pd.testing.assert_frame_equal(data[KEYS+['custom_year','get_season','network_epoch','CPM','CO3']],pd.read_parquet(OUT/'reference_rows.parquet'),check_exact=True)
    return A,np,pd,data,x,weather,trend,residual,A.independent_splits(data)
def verify_protocol(p):
    raw=dict(p);signature=raw.pop('signature')
    assert hashlib.sha256(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==signature
    assert p['route']==p['family']==FAMILY and p['candidate_catalog']==catalog()
    assert p['parameters_by_candidate']=={c['id']:params(c) for c in catalog()}
    assert p['baseline_parameters']=={**POISSON,'alpha_values':[.0001,.001,.01]}
    assert p['baseline_stationarity_tolerance']==GRADIENT_TOL
    assert p['budgets']==[1000,2000,4000] and p['planned_outer_fits']==12 and p['seed']==20261116
    assert p['split_reference_AB_protocol_sha256']==sha(AB/'protocol.json')
def preflight():
    p=read(OUT/'protocol.json');verify_protocol(p)
    assert not list((OUT/'baselines').rglob('*.joblib')) and not list((OUT/'inner').rglob('model.ubj')) and not list((OUT/'outer').rglob('model.ubj'))
    A,np,pd,data,x,weather,trend,residual,splits=independent_data(p)
    assert len(splits)==35 and set(splits)==set(p['splits'])
    rows=[];coverage={'forward':[],'historical':[]}
    for name,(a,b,gap) in splits.items():
        s=p['splits'][name];path=Path(s['path']);assert path.resolve().is_relative_to(OUT.resolve()) and sha(path)==s['sha256']
        with np.load(path) as z:np.testing.assert_array_equal(a,z['train']);np.testing.assert_array_equal(b,z['test'])
        assert len(a)==s['n_train'] and len(b)==s['n_test'] and A.ah(a)==s['train_rows_sha256'] and A.ah(b)==s['test_rows_sha256']
        for ids,kind in [(a,'train'),(b,'test')]:assert A.ah(pd.util.hash_pandas_object(data.loc[ids,KEYS],index=False).to_numpy())==s[kind+'_keys_sha256']
        rows.append({'split':name,'n_train':len(a),'n_test_or_validation':len(b),'gap_calendar_days':gap})
        if '/outer_' in name and '_inner_' not in name:coverage[name.split('/')[0]].extend(b.tolist())
    np.testing.assert_array_equal(np.sort(coverage['historical']),np.flatnonzero(data.CPM.notna()))
    np.testing.assert_array_equal(np.sort(coverage['forward']),np.flatnonzero(data.CPM.notna()&data.custom_year.between(2018,2024)))
    domain=p['target_domain'];y=data.CPM.dropna().to_numpy(dtype=float)
    for key,value in {'n_source_rows':127225,'n_observed':118344,'n_missing':8881,'n_negative':int((y<0).sum()),
        'n_zero':int((y==0).sum()),'min':float(y.min()),'max':float(y.max()),'all_observed_finite':bool(np.isfinite(y).all())}.items():assert domain[key]==value
    assert domain['n_negative']==0 and domain['zero_and_nonnegative_continuous_in_loss_domain'] and not domain['negative_in_loss_domain']
    assert read(OUT/'target_domain_check.json')==domain
    references=[];assert len(p['baseline_references'])==12
    for name,r in p['baseline_references'].items():
        task,outer=name.split('/');a,b,_=splits[task+'/outer_'+outer]
        for field in ['prediction','selection','complete']:assert sha(r[field+'_path'])==r[field+'_sha256']
        assert r['n_train']==len(a) and r['n_test']==len(b) and r['train_rows_sha256']==A.ah(a) and r['test_rows_sha256']==A.ah(b)
        assert r['test_keys_sha256']==A.ah(pd.util.hash_pandas_object(data.loc[b,KEYS],index=False).to_numpy())
        f=pd.read_parquet(r['prediction_path'],columns=KEYS+['CPM']);pd.testing.assert_frame_equal(data.loc[b,KEYS+['CPM']].reset_index(drop=True),f,check_exact=True)
        seal=read(r['complete_path']);sel=read(r['selection_path']);choice=sel['choices']['uniform'] if task=='forward' else sel['choice']
        assert choice==seal['choice'] and choice['policy']=='uniform' and seal['setting']['features']==weather
        weights=np.load(Path(r['complete_path']).parent/'train_weights.npy');np.testing.assert_array_equal(weights,np.ones(len(a)))
        references.append({'split':name,'n_train':len(a),'n_test':len(b),'old_prediction_sha256':sha(r['prediction_path'])})
    review={'baseline_train_only_each_inner_and_outer':True,'unpenalized_intercept_average_quasilikelihood_gradient_correct':True,
        'continuous_concentration_not_count_not_rounded_or_log_transformed_target':True,'all_original_target_valid_rows_preserved':True,
        'original109_matrix_no_C_information':True,'baseline80_residual108_preserve_season_site':True,
        'validation_mu_added_before_original_unit_RMSE':True,'finite6_same_round_complete_curves_budget_rule':True,
        'inner_only_selection_no_outer_errors':True,'positive_baseline_not_guaranteed_positive_additive_final':True,
        'negative_total_predictions_unclipped_scored':True,'no_claim_of_linear_raw_unit_GLM_SHAP_or_pure_total_TreeSHAP':True,
        'post_AB_diagnostics_exploratory_reused_benchmark_disclosed':True,'default_zero_fits_parent_and_independent_gate_run':True,
        'shared_GPU_lock_and_only_new_OUT_writes':True}
    report={'status':'passed','generated_utc':datetime.now(timezone.utc).isoformat(),'protocol_signature':p['signature'],
        'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':sha(PRODUCER),'source_sha256':sha(SOURCE),'auditor_sha256':sha(__file__),
        'producer_not_imported_or_executed':True,'baseline_models_fit_by_audit':0,'tree_models_fit_by_audit':0,
        'independent_source109_float32_hash_matches':True,'baseline_features':80,'residual_features':108,
        'source_rows':127225,'valid_PM_rows':118344,'forward_outer_rows':len(coverage['forward']),'historical_outer_rows':len(coverage['historical']),
        'all35_split_reconstructions':rows,'all12_original_uniform_prediction_bindings':references,
        'target_domain_independently_matched':True,'manual_full_executable_source_review':review}
    save(OUT/'independent_preflight_audit.json',report);print('POSITIVE_TREND_PREFLIGHT_INDEPENDENT_PASS',p['signature'],flush=True)

def available_gib():
    if os.name!='nt':return 100.
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(k,ctypes.c_ulonglong) for k in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    m=Memory();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.available/1024**3
def register():
    p=read(OUT/'protocol.json');q=read(OUT/'independent_preflight_audit.json');verify_protocol(p)
    assert q['status']=='passed' and q['protocol_signature']==p['signature'] and q['producer_sha256']==sha(PRODUCER)
    identity={'protocol_signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':p['producer_sha256'],
      'source_sha256':p['source_sha256'],'auditor_sha256':sha(__file__),'preflight_sha256':sha(OUT/'independent_preflight_audit.json'),
      'original_unit_CPU_prediction_tolerance':CPU_TOL,'original_unit_curve_RMSE_tolerance':CURVE_TOL,
      'Poisson_stationarity_max_abs_gradient_tolerance':GRADIENT_TOL,
      'baseline_scope':'Independent full-training mean/std, exp standardized and raw-log predictors, penalized average quasi-likelihood objective/gradient (including unpenalized intercept), optimizer iterations and warnings. No refit.',
      'tree_scope':'Every sealed inner terminal full-validation prediction; winning prefixes; all outer rows; every frozen curve and candidate/shared-budget choice.',
      'evaluation':'Original units; distinct Pearson_r/R2; same-source-key original39 comparison; all/season/year/originalRegime/train-onlyP75; 2000 fixed-prediction7/14/28-date-block CIs.',
      'CI_implementation_sha256':sha(CI_SCRIPT),'no_GPU_no_model_fitting':True,
      'wait_gate':'D actual12 outer fits plus persistent successful producer-process exit marker; A/B and C current-protocol scientific audit children exited with both task-report SHA bindings; RAM>=3.5GiB; sequential forward/historical child.'}
    path=EVAL/'audit_registration.json'
    if path.exists():assert read(path)['identity']==identity
    else:save(path,{'status':'registered_before_CPU_audit','generated_utc':datetime.now(timezone.utc).isoformat(),'identity':identity})
    return p
def queue(wait):
    p=register();gates=[OUT/'training_complete.json',OUT/'training_process_exited.json',AB/'evaluation/complete.json',AB/'transport_models/evaluation/complete.json']
    while not all(path.exists() for path in gates) or available_gib()<3.5:
        if not wait:raise RuntimeError('D training and previous scientific audits must finish first')
        print('D_CPU_STDLIB_WAIT',[path.exists() for path in gates],round(available_gib(),3),flush=True);time.sleep(30)
    assert read(gates[0])['status']=='complete' and read(gates[0])['signature']==p['signature'] and read(gates[0])['actual_outer_fits']==12
    exit_gate=read(gates[1])
    assert exit_gate['status']=='exited_successfully' and exit_gate['signature']==p['signature'] and exit_gate['exit_code']==0
    assert exit_gate['protocol_sha256']==sha(OUT/'protocol.json') and exit_gate['producer_sha256']==p['producer_sha256']
    assert exit_gate['training_complete_sha256']==sha(gates[0])
    for folder,path in [(AB,gates[2]),(AB/'transport_models',gates[3])]:
        prior=read(path);protocol=read(folder/'protocol.json')
        assert prior['status']=='passed' and prior['sequential_children_exited'] and prior['signature']==protocol['signature']
        assert protocol['source_sha256']==p['source_sha256']
        for task in ['forward','historical']:
            report=folder/'evaluation'/task/'independent_evaluation_complete.json'
            assert sha(report)==prior['task_reports'][task]
            content=read(report)
            assert content['status']=='passed' and content['task']==task and content['signature']==protocol['signature']
            assert content['protocol_sha256']==sha(folder/'protocol.json') and content['producer_sha256']==protocol['producer_sha256']
    for task in ['forward','historical']:
        complete=EVAL/task/'independent_evaluation_complete.json'
        if complete.exists():assert read(complete)['status']=='passed' and read(complete)['signature']==p['signature'];continue
        while available_gib()<3.5:
            if not wait:raise RuntimeError('Insufficient free RAM')
            print('D_CPU_STDLIB_RAM_WAIT',task,round(available_gib(),3),flush=True);time.sleep(30)
        with (EVAL/(task+'_independent_evaluation.log')).open('w',encoding='utf-8') as stream:
            r=subprocess.run([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--task',task],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        assert r.returncode==0,(task,r.returncode);assert read(complete)['status']=='passed';print('D_INDEPENDENT_TASK_COMPLETE',task,flush=True)
    save(EVAL/'complete.json',{'status':'passed','signature':p['signature'],'producer_sha256':p['producer_sha256'],'auditor_sha256':sha(__file__),
        'sequential_children_exited':True,'no_model_fitting_no_GPU':True,'task_reports':{t:sha(EVAL/t/'independent_evaluation_complete.json') for t in ['forward','historical']}})

def audit_task(task):
    p=register();verify_protocol(p);A,np,pd,data,x,weather,trend,residual,splits=independent_data(p)
    import xgboost as xgb
    import joblib
    import beijing_optimization_evaluation_v2 as CI
    started=time.perf_counter();dest=EVAL/task;dest.mkdir(parents=True,exist_ok=True)
    task_gate=read(OUT/(task+'_training_complete.json'));assert task_gate['status']=='complete' and task_gate['signature']==p['signature']
    exit_gate=read(OUT/'training_process_exited.json')
    assert exit_gate['status']=='exited_successfully' and exit_gate['exit_code']==0 and exit_gate['signature']==p['signature']
    assert exit_gate['protocol_sha256']==sha(OUT/'protocol.json') and exit_gate['producer_sha256']==p['producer_sha256']
    assert exit_gate['training_complete_sha256']==sha(OUT/'training_complete.json')
    bindings={str(SOURCE):sha(SOURCE),str(OUT/'protocol.json'):sha(OUT/'protocol.json')};baselines={};inner_cache={};prefix_done=set()
    baseline_checks=[];curve_checks=[];model_checks=[];selection_checks=[]
    def bind(path,expected=None):
        h=sha(path)
        if expected is not None:assert h==expected
        bindings[str(Path(path).resolve())]=h;return h
    def ids(name):
        a,b,_=splits[task+'/'+name];s=p['splits'][task+'/'+name];bind(s['path'],s['sha256'])
        with np.load(s['path']) as z:np.testing.assert_array_equal(a,z['train']);np.testing.assert_array_equal(b,z['test'])
        return a,b
    def baseline(name,c,a):
        path=OUT/'baselines'/task/name/('poisson_a'+str(c['alpha']).replace('.','p')+'.joblib');meta=path.with_suffix('.json');v=read(meta)
        expected={'signature':p['signature'],'train_rows_sha256':A.ah(a),'train_keys_sha256':A.ah(pd.util.hash_pandas_object(data.loc[a,KEYS],index=False).to_numpy()),
                  'features':trend,'alpha':c['alpha'],'Poisson_parameters':POISSON,'target':'CPM'}
        assert v['identity']==expected;bind(path,v['model_sha256']);bind(meta)
        if str(path) not in baselines:
            m=joblib.load(path);assert m['identity']==expected and m['features']==trend
            glm,scaler=m['glm'],m['scaler'];gp=glm.get_params()
            for key,value in {**POISSON,'alpha':c['alpha']}.items():assert gp[key]==value
            raw=x.loc[a,trend].to_numpy(dtype=float);y=data.loc[a,'CPM'].to_numpy(dtype=float)
            mean=raw.mean(axis=0);variance=((raw-mean)**2).mean(axis=0);scale=np.sqrt(variance);scale[variance==0]=1
            np.testing.assert_allclose(scaler.mean_,mean,rtol=0,atol=1e-11);np.testing.assert_allclose(scaler.scale_,scale,rtol=1e-10,atol=1e-11)
            for actual in [m['training_mean'],v['scaler_training_mean']]:np.testing.assert_allclose(actual,mean,rtol=0,atol=1e-11)
            for actual in [m['training_scale'],v['scaler_training_scale']]:np.testing.assert_allclose(actual,scale,rtol=1e-10,atol=1e-11)
            z=(raw-mean)/scale;eta=z@glm.coef_+glm.intercept_;mu=np.exp(eta)
            np.testing.assert_allclose(glm.predict(z),mu,rtol=1e-12,atol=1e-10)
            assert np.isfinite(mu).all() and (mu>0).all()
            gradient=z.T@(mu-y)/len(y)+float(c['alpha'])*glm.coef_;intercept_gradient=float((mu-y).mean())
            maximum=max(float(np.max(np.abs(gradient))),abs(intercept_gradient));assert maximum<=GRADIENT_TOL
            np.testing.assert_allclose(v['beta_gradient'],gradient,rtol=0,atol=2e-10)
            assert abs(v['intercept_gradient']-intercept_gradient)<2e-10 and abs(v['stationarity_max_abs_gradient']-maximum)<2e-10
            objective=float(np.mean(mu-y*eta)+float(c['alpha'])/2*np.sum(glm.coef_**2))
            assert abs(objective-v['objective_without_target_only_constant'])<1e-9
            np.testing.assert_allclose(m['raw_coef'],glm.coef_/scale,rtol=1e-11,atol=1e-11)
            raw_intercept=float(glm.intercept_-np.dot(glm.coef_/scale,mean));assert abs(m['raw_intercept']-raw_intercept)<1e-10
            raw_mu=np.exp(raw@np.asarray(m['raw_coef'])+m['raw_intercept']);np.testing.assert_allclose(raw_mu,mu,rtol=1e-10,atol=1e-8)
            np.testing.assert_array_equal(v['scaled_coef'],glm.coef_);assert v['scaled_intercept']==float(glm.intercept_)
            np.testing.assert_array_equal(v['raw_log_coef'],m['raw_coef']);assert v['raw_log_intercept']==m['raw_intercept']
            assert v['n_iter']==glm.n_iter_ and 0<glm.n_iter_<=POISSON['max_iter'] and v['training_rows']==len(a)
            assert abs(v['training_target_mean']-y.mean())<1e-10 and abs(v['training_positive_prediction_mean']-mu.mean())<1e-10
            assert abs(m['training_mean_positive_prediction']-mu.mean())<1e-10
            assert abs(v['training_prediction_min']-mu.min())<1e-10 and abs(v['training_prediction_max']-mu.max())<1e-9
            inactive=np.ptp(raw,axis=0)==0;assert np.max(np.abs(glm.coef_[inactive]),initial=0)<1e-8
            baseline_checks.append({'split':name,'path':str(path),'alpha':c['alpha'],'n_train':len(a),'n_features':80,
                'max_abs_penalized_gradient_including_intercept':maximum,'objective':objective,'n_iter':int(glm.n_iter_),
                'optimizer_warnings':json.dumps(v['warnings'],ensure_ascii=False),'inactive_coefficients_zero':True,'status':'passed'})
            baselines[str(path)]=m;del raw,z,eta,mu,raw_mu;gc.collect()
        return baselines[str(path)],path
    def offset(m,b):
        return m['glm'].predict(m['scaler'].transform(x.loc[b,trend].to_numpy(dtype=float)))
    def model(path,rounds):
        b=xgb.Booster();b.load_model(path);b.set_param({'device':'cpu','nthread':2})
        assert b.num_boosted_rounds()==rounds and b.feature_names==residual and b.num_features()==108;return b
    def predict(m,b,rounds=None):
        dm=xgb.DMatrix(x.loc[b,residual],feature_names=residual,nthread=2)
        return m.predict(dm,**({} if rounds is None else {'iteration_range':(0,rounds)})).astype(float)
    def load_inner(name,c,budget):
        key=(name,c['id'],budget)
        if key in inner_cache:return inner_cache[key]
        folder=OUT/'inner'/task/name/c['id']/('b'+str(budget));seal=read(folder/'complete.json');a,b=ids(name)
        assert seal['signature']==p['signature'] and seal['task']==task and seal['split_name']==name and seal['candidate']==c and seal['budget']==budget
        assert seal['features']==residual and seal['parameters']==params(c) and seal['n_train']==len(a) and seal['n_validation']==len(b)
        assert seal['train_rows_sha256']==A.ah(a) and seal['validation_rows_sha256']==A.ah(b)
        for file,h in seal['files'].items():bind(folder/file,h)
        bind(folder/'complete.json');m,path=baseline(name,c,a)
        assert seal['baseline_path']==str(path) and seal['baseline_sha256']==sha(path)
        labels=(data.loc[a,'CPM'].to_numpy(dtype=float)-offset(m,a)).astype(np.float32);assert A.ah(labels)==seal['transformed_train_labels_sha256']
        curve=np.load(folder/'curves.npz')['RMSE'];assert curve.shape==(budget,) and np.isfinite(curve).all()
        tree=model(folder/'model.ubj',budget);pred=predict(tree,b)+offset(m,b)
        rmse=float(np.sqrt(np.mean((pred-data.loc[b,'CPM'].to_numpy(dtype=float))**2)));assert abs(rmse-curve[-1])<CURVE_TOL
        curve_checks.append({'split':name,'candidate':c['id'],'budget':budget,'round':budget,'kind':'terminal_all_validation_CPU',
            'n_validation':len(b),'stored_original_RMSE':float(curve[-1]),'CPU_original_RMSE':rmse,'absolute_error':abs(rmse-float(curve[-1]))})
        inner_cache[key]=(folder,curve,m,b);del tree,pred,labels;gc.collect();return inner_cache[key]
    def prefix(name,c,budget,rounds):
        key=(name,c['id'],budget,rounds)
        if key in prefix_done:return
        prefix_done.add(key);folder,curve,m,b=load_inner(name,c,budget)
        if rounds==budget:return
        tree=model(folder/'model.ubj',budget);pred=predict(tree,b,rounds)+offset(m,b)
        rmse=float(np.sqrt(np.mean((pred-data.loc[b,'CPM'].to_numpy(dtype=float))**2)));assert abs(rmse-curve[rounds-1])<CURVE_TOL
        curve_checks.append({'split':name,'candidate':c['id'],'budget':budget,'round':rounds,'kind':'winning_prefix_all_validation_CPU',
            'n_validation':len(b),'stored_original_RMSE':float(curve[rounds-1]),'CPU_original_RMSE':rmse,'absolute_error':abs(rmse-float(curve[rounds-1]))})
        del tree,pred;gc.collect()
    def choose(outer):
        inner=[outer-2,outer-1] if task=='forward' else [0,1,2];budget=1000
        while True:
            rows=[]
            for c in catalog():
                curves=[load_inner('inner_'+str(i) if task=='forward' else f'outer_{outer}_inner_{i}',c,budget)[1] for i in inner]
                mean=np.mean(np.stack(curves),axis=0);j=int(np.argmin(mean))
                rows.append({'candidate':c,'rounds':j+1,'score':float(mean[j]),'budget':budget,'inner_scores':[float(v[j]) for v in curves],'inner_splits':inner})
            rows.sort(key=lambda r:(r['score'],r['candidate']['order'],r['rounds']));edge=rows[0]['rounds']>=budget-50
            selection_checks.append({'outer':outer,'budget':budget,'winner':rows[0]['candidate']['id'],'rounds':rows[0]['rounds'],'edge':edge,'extended':edge and budget<4000,'inner_contributors':len(inner)})
            if not edge or budget==4000:break
            budget*=2
        winner=rows[0]
        for i in inner:prefix('inner_'+str(i) if task=='forward' else f'outer_{outer}_inner_{i}',winner['candidate'],budget,winner['rounds'])
        return winner,rows
    outers=list(range(2018,2025)) if task=='forward' else list(range(5));parts=[];refs=[];high=[]
    for outer in outers:
        choice,candidates=choose(outer);c=choice['candidate'];a,b=ids('outer_'+str(outer))
        folder=OUT/'outer'/task/str(outer)/FAMILY;seal=read(folder/'complete.json')
        assert seal['status']=='complete' and seal['signature']==p['signature'] and seal['task']==task and seal['outer']==outer and seal['route']==FAMILY
        assert seal['choice']==choice and seal['features']==residual and seal['parameters']==params(c) and seal['n_train']==len(a) and seal['n_test']==len(b)
        for ids_,kind in [(a,'train'),(b,'test')]:
            assert seal[kind+'_rows_sha256']==A.ah(ids_) and seal[kind+'_keys_sha256']==A.ah(pd.util.hash_pandas_object(data.loc[ids_,KEYS],index=False).to_numpy())
        for file,h in seal['files'].items():bind(folder/file,h)
        bind(folder/'complete.json')
        assert read(folder/'selection.json')=={'signature':p['signature'],'task':task,'outer':outer,'choice':choice,'candidate_summaries':candidates,'selection_uses_outer_scores':False}
        np.testing.assert_array_equal(np.load(folder/'train_weights.npy'),np.ones(len(a)))
        m,path=baseline('outer_'+str(outer),c,a);assert seal['baseline_path']==str(path) and seal['baseline_sha256']==sha(path)
        labels=(data.loc[a,'CPM'].to_numpy(dtype=float)-offset(m,a)).astype(np.float32);assert A.ah(labels)==seal['transformed_train_labels_sha256']
        f=pd.read_parquet(folder/'predictions.parquet');pd.testing.assert_frame_equal(data.loc[b,KEYS+['custom_year','get_season','network_epoch','CPM','CO3']].reset_index(drop=True),f[KEYS+['custom_year','get_season','network_epoch','CPM','CO3']],check_exact=True)
        assert f.task.eq(task).all() and f.outer_fold.eq(outer).all() and f.route.eq(FAMILY).all() and f.family.eq(FAMILY).all()
        tree=model(folder/'model.ubj',choice['rounds']);raw=predict(tree,b);mu=offset(m,b);total=raw+mu
        assert np.isfinite(mu).all() and (mu>0).all() and np.isfinite(f.prediction).all()
        np.testing.assert_allclose(f.baseline_prediction,mu,rtol=0,atol=1e-8);np.testing.assert_array_equal(f.baseline_prediction,f.trend_prediction)
        err=float(np.max(np.abs(total-f.prediction)));assert err<CPU_TOL
        assert float(np.max(np.abs(raw-f.tree_prediction)))<CPU_TOL
        np.testing.assert_allclose(f.prediction,f.baseline_prediction+f.tree_prediction.astype(float),rtol=0,atol=1e-10)
        model_checks.append({'task':task,'outer':outer,'route':FAMILY,'n_train':len(a),'n_test':len(b),'rounds':choice['rounds'],
            'candidate':c['id'],'all_test_rows_CPU_replayed':len(b),'max_CPU_prediction_error':err,'positive_baseline_min':float(mu.min()),'unclipped_nonpositive_total':int(f.prediction.le(0).sum()),'status':'passed'})
        parts.append(f);del tree,raw,total,labels;gc.collect()
        r=p['baseline_references'][task+'/'+str(outer)];bind(r['prediction_path'],r['prediction_sha256']);ref=pd.read_parquet(r['prediction_path'])
        pd.testing.assert_frame_equal(f[KEYS+['CPM']],ref[KEYS+['CPM']],check_exact=True);refs.append(ref)
        train=data.loc[a];held=data.loc[b,KEYS+['get_season','CPM']].copy();cut=train.groupby(['Site','get_season'],observed=True).CPM.quantile(.75);fallback=train.groupby('get_season',observed=True).CPM.quantile(.75)
        values=cut.reindex(pd.MultiIndex.from_frame(held[['Site','get_season']])).to_numpy(dtype=float,copy=True);missing=~np.isfinite(values);values[missing]=held.get_season.map(fallback).to_numpy(dtype=float)[missing]
        assert np.isfinite(values).all();held['high_training_P75']=held.CPM.to_numpy()>values;high.append(held[KEYS+['high_training_P75']])
        print('D_CPU_OUTER_PASSED',task,outer,c['id'],choice['rounds'],err,flush=True)
    for path in sorted((OUT/'inner'/task).rglob('complete.json')):
        v=read(path);assert v['candidate'] in catalog();load_inner(v['split_name'],v['candidate'],v['budget'])
    f=pd.concat(parts,ignore_index=True).sort_values('source_row').reset_index(drop=True);reference=pd.concat(refs,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    expected=84367 if task=='forward' else 118344;assert len(f)==len(reference)==expected and not f.duplicated(KEYS).any()
    path=OUT/(task+'_'+FAMILY+'_OOF.parquet');bind(path,task_gate['OOF_sha256'][FAMILY]);pd.testing.assert_frame_equal(f,pd.read_parquet(path),check_exact=True)
    assert int(f.prediction.le(0).sum())==task_gate['unclipped_nonpositive_predictions'];pd.testing.assert_frame_equal(f[KEYS+['CPM']],reference[KEYS+['CPM']],check_exact=True)
    cluster=ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet';bind(cluster);labels=pd.read_parquet(cluster,columns=['Date','Site','Regime_code'])
    high=pd.concat(high,ignore_index=True);routes={FAMILY:f,'original39_XGB':reference}
    for route,value in list(routes.items()):
        value=value.merge(labels,on=['Date','Site'],how='left',validate='one_to_one').merge(high,on=KEYS,how='left',validate='one_to_one')
        assert value.Regime_code.notna().all() and value.high_training_P75.notna().all();routes[route]=value
    def metrics(y,pred):
        y=np.asarray(y,dtype=float);pred=np.asarray(pred,dtype=float);err=pred-y;yc=y-y.mean();pc=pred-pred.mean();sums=float(yc@yc);den=float(np.sqrt(sums*(pc@pc)))
        return {'n':len(y),'RMSE':float(np.sqrt(np.mean(err**2))),'MAE':float(np.mean(abs(err))),'R2':float(1-(err@err)/sums) if sums>0 else None,
            'Pearson_r':float((yc@pc)/den) if den>0 else None,'bias':float(err.mean()),'nonpositive_predictions':int((pred<=0).sum())}
    def groups(f):
        yield 'all','all',f
        for scope,col in [('season','get_season'),('research_year','custom_year'),('regime','Regime_code'),('high_state','high_training_P75')]:
            for name,part in f.groupby(col,observed=True,sort=True):yield scope,str(name),part
    def cohorts(f):
        yield ('forward2018_2024' if task=='forward' else 'all_valid_source'),f
        if task=='historical':yield 'common_research_years2018_2024',f.loc[f.custom_year.between(2018,2024)]
    table=[];intervals=[]
    for route,value in routes.items():
        for cohort,z in cohorts(value):
            for scope,group,part in groups(z):table.append({'task':task,'route':route,'cohort':cohort,'scope':scope,'group':group,'n_dates':int(part.Date.nunique()),**metrics(part.CPM,part.prediction)})
    paired=routes[FAMILY].rename(columns={'prediction':'new'}).merge(routes['original39_XGB'][KEYS+['CPM','prediction']].rename(columns={'CPM':'reference_truth','prediction':'reference'}),on=KEYS,validate='one_to_one');np.testing.assert_array_equal(paired.CPM,paired.reference_truth);assert len(paired)==expected
    for cohort,z in cohorts(paired):
        for scope,group,part in groups(z):
            for days in [14,7,28]:intervals.append({'task':task,'route':FAMILY,'reference':'original39_XGB','cohort':cohort,'scope':scope,'group':group,**CI.paired_ci(part.reset_index(drop=True),'CPM',days)})
    rows=[('metrics_all_groups.csv',table),('paired_gain_CI.csv',intervals),('Poisson_baseline_gradient_audit.csv',baseline_checks),
          ('inner_curve_CPU_replays.csv',curve_checks),('native_outer_model_audit.csv',model_checks),('selection_and_budget_audit.csv',selection_checks)]
    for name,values in rows:pd.DataFrame(values).to_csv(dest/name,index=False,encoding='utf-8-sig',float_format='%.12g')
    report={'status':'passed','task':task,'signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':p['producer_sha256'],
        'source_sha256':p['source_sha256'],'auditor_sha256':sha(__file__),'preflight_sha256':sha(OUT/'independent_preflight_audit.json'),
        'audit_registration_sha256':sha(EVAL/'audit_registration.json'),'producer_exit_gate_sha256':sha(OUT/'training_process_exited.json'),
        'producer_exit_observed_before_scientific_child':True,'no_GPU_no_model_fitting_no_producer_import':True,
        'baseline_training_only_exp_link_and_objective_gradients_verified':len(baseline_checks),
        'max_baseline_absolute_gradient':max(v['max_abs_penalized_gradient_including_intercept'] for v in baseline_checks),
        'native_outer_models':len(model_checks),'outer_native_CPU_rows':sum(v['all_test_rows_CPU_replayed'] for v in model_checks),
        'max_CPU_saved_outer_prediction_error':max(v['max_CPU_prediction_error'] for v in model_checks),
        'sealed_inner_models_and_curves':len(inner_cache),'inner_original_unit_curve_CPU_replays':len(curve_checks),
        'max_inner_curve_RMSE_error':max(v['absolute_error'] for v in curve_checks),'selection_reconstructed_without_outer_errors':True,
        'all_original_target_keys_and_negative_total_predictions_scored':True,'positive_baseline_not_claimed_positive_total':True,
        'metric_rows':len(table),'paired_interval_rows':len(intervals),'date_block_repeats':2000,'date_block_lengths':[14,7,28],
        'predictor_inputs_and_prediction_bindings':bindings,'outputs_sha256':{path.name:sha(path) for path in dest.glob('*.csv')},'seconds':time.perf_counter()-started}
    save(dest/'independent_evaluation_complete.json',report)
    print('D_INDEPENDENT_EVALUATION_PASSED',task,json.dumps([v for v in table if v['scope']=='all'],ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['preflight','register','queue','forward','historical'],default='register');parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    if args.task=='preflight':preflight()
    elif args.task=='register':register();print('D_CPU_AUDIT_REGISTERED_NO_SCIENCE_IMPORT_NO_FIT',flush=True)
    elif args.task=='queue':queue(args.wait)
    else:audit_task(args.task)
