"""Single-use CPU audits/evaluation, with a standard-library-only wait queue.

Never fits a tree or writes an earlier experiment. Ridge coefficients are
independently recomputed by normal equations solely to verify saved baselines.
"""
from pathlib import Path
import sys,json,hashlib,time,subprocess,ctypes,os,argparse,gc
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/beijing_refinement_20261118'
EVAL=OUT/'evaluation'
CPU_TOL=.005
CURVE_TOL=.005001

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for b in iter(lambda:handle.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def available_gib():
    if os.name!='nt':return 100.
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
          *[(k,ctypes.c_ulonglong) for k in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    m=Memory();m.length=ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.available/1024**3

def register():
    p=read(OUT/'protocol.json');pre=read(OUT/'preflight_independent_audit.json')
    assert pre['status']=='passed' and pre['protocol_signature']==p['signature']
    identity={'protocol_signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),
       'producer_sha256':p['producer_sha256'],'auditor_sha256':sha(__file__),
       'scope':'CPU native replay, linear coefficient verification, frozen-curve selection, same-key scores and date-block CIs',
       'no_GPU_no_tree_training':True,'raw_prediction_CPU_absolute_tolerance':CPU_TOL,
       'original_unit_curve_RMSE_absolute_tolerance':CURVE_TOL,
       'curve_scope':'Every sealed inner model terminal full-validation RMSE; each winning inner-prefix full-validation RMSE; all candidate arrays independently reconstruct selection.',
       'Ridge_verification':'Independent training-only mean/std and closed-form penalized normal equations, no fitted candidate added.',
       'metrics':['Pearson_r','R2','RMSE','MAE','bias','nonpositive_predictions'],
       'groups':['all','season','research_year','original_fixed_Regime','training_only_high_state'],
       'CI':'2000 fixed-prediction whole date blocks,14 primary7/28 sensitivity; original39 reference minus new',
       'worker':'stdlib-only queue; science imported only in one child after each task complete and RAM>=3.5GiB'}
    path=EVAL/'audit_registration.json'
    if path.exists():assert read(path)['identity']==identity
    else:save(path,{'status':'registered_before_audit','generated_utc':datetime.now(timezone.utc).isoformat(),'identity':identity})
    return p

def queue(wait):
    p=register()
    for task in ['forward','historical']:
        completed=EVAL/task/'independent_evaluation_complete.json'
        if completed.exists():
            assert read(completed)['status']=='passed' and read(completed)['signature']==p['signature']
            continue
        gate=OUT/(task+'_training_complete.json')
        while not gate.exists() or available_gib()<3.5:
            if not wait:raise RuntimeError('Task is not ready: '+task)
            print('WAITING_STDLIB',task,'available_GiB',round(available_gib(),3),flush=True)
            time.sleep(30)
        assert read(gate)['status']=='complete' and read(gate)['signature']==p['signature']
        log=EVAL/(task+'_independent_evaluation.log')
        with log.open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--task',task],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        assert result.returncode==0,(task,result.returncode,str(log))
        assert read(completed)['status']=='passed'
        print('REFINEMENT_READONLY_TASK_FINISHED',task,flush=True)
    save(EVAL/'complete.json',{'status':'passed','signature':p['signature'],
       'sequential_children_exited':True,'no_model_fitting_or_GPU_started':True,
       'task_reports':{t:sha(EVAL/t/'independent_evaluation_complete.json') for t in ['forward','historical']}})

def audit_task(task):
    # All imports below this point are deferred until the stdlib queue has a gate.
    sys.path.insert(0,str(ROOT/'analysis'))
    import beijing_refinement_audit_v4 as A
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    import joblib
    import beijing_optimization_evaluation_v2 as CI
    p=register();dest=EVAL/task;dest.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();model_checks=[];baseline_checks=[];curve_checks=[];bindings={}
    assert read(OUT/(task+'_training_complete.json'))['signature']==p['signature']
    assert sha(ROOT/'analysis/beijing_refinement_v4.py')==p['producer_sha256']
    assert sha(A.SOURCE)==p['source_sha256']
    for path,h in p['dependencies_sha256'].items():assert sha(path)==h
    data,x,weather,trend,hinges=A.independent_matrix(p)
    splits=A.independent_splits(data);candidates=A.independent_catalog()
    baselines={};inner_terminal={};inner_prefix={};inner_metadata={}

    def ids(name):
        a,b,_=splits[task+'/'+name]
        path=Path(p['splits'][task+'/'+name]['path'])
        assert sha(path)==p['splits'][task+'/'+name]['sha256']
        stored=np.load(path);np.testing.assert_array_equal(a,stored['train']);np.testing.assert_array_equal(b,stored['test'])
        return a,b

    def baseline(name,c,a):
        if c['family']=='leafwise_XGB':return None,None
        path=OUT/'baselines'/task/name/(c['basis']+'_a'+str(c['alpha'])+'.joblib')
        meta=path.with_suffix('.json');metadata=read(meta)
        columns=trend if c['basis']=='linear' else trend+hinges
        expected={'signature':p['signature'],'train_rows_sha256':A.ah(a),'features':columns,
                  'basis':c['basis'],'alpha':c['alpha'],'target':'CPM'}
        assert metadata['identity']==expected and sha(path)==metadata['model_sha256']
        bindings[str(path)]=sha(path);bindings[str(meta)]=sha(meta)
        if str(path) not in baselines:
            m=joblib.load(path);assert m['identity']==expected and m['features']==columns
            assert m['ridge'].get_params()['alpha']==float(c['alpha'])
            assert m['ridge'].get_params()['solver']=='cholesky' and m['ridge'].fit_intercept
            raw=x.loc[a,columns].to_numpy(dtype=np.float64);y=data.loc[a,'CPM'].to_numpy(dtype=float)
            mean=raw.mean(axis=0);variance=((raw-mean)**2).mean(axis=0)
            scale=np.sqrt(variance);scale[variance==0]=1
            np.testing.assert_allclose(m['scaler'].mean_,mean,rtol=0,atol=1e-11)
            np.testing.assert_allclose(m['scaler'].scale_,scale,rtol=1e-10,atol=1e-11)
            z=(raw-mean)/scale;zm=z.mean(axis=0);zc=z-zm;ym=y.mean()
            beta=np.linalg.solve(zc.T@zc+float(c['alpha'])*np.eye(len(columns)),zc.T@(y-ym))
            intercept=ym-float(zm@beta)
            np.testing.assert_allclose(m['ridge'].coef_,beta,rtol=1e-7,atol=2e-7)
            assert abs(float(m['ridge'].intercept_)-intercept)<2e-7
            np.testing.assert_allclose(m['raw_coef'],beta/scale,rtol=1e-7,atol=2e-7)
            assert abs(m['raw_intercept']-(intercept-np.dot(beta/scale,mean)))<2e-6
            assert abs(m['training_expected_value']-ym)<1e-10
            inactive=np.ptp(raw,axis=0)==0
            assert np.max(np.abs(np.asarray(m['raw_coef'])[inactive]),initial=0)<1e-8
            assert metadata['inactive_training_fields']==[f for f,ok in zip(columns,inactive) if ok]
            baseline_checks.append({'path':str(path),'n_train':len(a),'n_features':len(columns),'basis':c['basis'],
                'alpha':c['alpha'],'max_independent_standardized_coefficient_error':float(np.max(np.abs(m['ridge'].coef_-beta))),
                'training_rows_sha256':A.ah(a),'model_sha256':sha(path),'status':'passed'})
            baselines[str(path)]=m
            del raw,z,zc
        return baselines[str(path)],path

    def offset(m,b):
        if m is None:return np.zeros(len(b),dtype=float)
        return m['ridge'].predict(m['scaler'].transform(x.loc[b,m['features']].to_numpy(dtype=float)))

    def load_inner(name,c,budget):
        key=(name,c['id'],budget)
        if key in inner_metadata:return inner_metadata[key]
        folder=OUT/'inner'/task/name/c['id']/('b'+str(budget));seal=read(folder/'complete.json')
        a,b=ids(name);features=weather if c['family']=='leafwise_XGB' else [f for f in weather if f!='elapsed_years']
        assert seal['signature']==p['signature'] and seal['candidate']==c and seal['budget']==budget
        assert seal['parameters']==A.independent_parameters(c) and seal['features']==features
        assert seal['n_train']==len(a) and seal['n_validation']==len(b)
        assert seal['train_rows_sha256']==A.ah(a) and seal['validation_rows_sha256']==A.ah(b)
        for f,h in seal['files'].items():assert sha(folder/f)==h;bindings[str(folder/f)]=h
        m,lp=baseline(name,c,a);oa=offset(m,a)
        label=(data.loc[a,'CPM'].to_numpy(dtype=float)-oa).astype(np.float32)
        assert A.ah(label)==seal['transformed_train_labels_sha256']
        assert seal['baseline_path']==(str(lp) if lp else None)
        assert seal['baseline_sha256']==(sha(lp) if lp else None)
        curve=np.load(folder/'curves.npz')['RMSE']
        assert len(curve)==budget and np.isfinite(curve).all()
        ob=offset(m,b)
        model=xgb.Booster();model.load_model(folder/'model.ubj');model.set_param({'device':'cpu','nthread':4})
        assert model.num_boosted_rounds()==budget and model.num_features()==len(features) and model.feature_names==features
        predicted=model.predict(xgb.DMatrix(x.loc[b,features],feature_names=features,nthread=4)).astype(float)+ob
        rmse=float(np.sqrt(np.mean((predicted-data.loc[b,'CPM'].to_numpy(dtype=float))**2)))
        assert abs(rmse-float(curve[-1]))<CURVE_TOL,(folder,rmse,float(curve[-1]))
        curve_checks.append({'split':name,'candidate':c['id'],'budget':budget,'round':budget,'n_validation':len(b),
            'kind':'full_validation_terminal_CPU','stored_original_RMSE':float(curve[-1]),'CPU_original_RMSE':rmse,
            'absolute_error':abs(rmse-float(curve[-1]))})
        info=(folder,seal,curve,a,b,m,features)
        inner_metadata[key]=info
        del model,predicted,oa,label;gc.collect()
        return info

    def verify_prefix(name,c,budget,rounds):
        key=(name,c['id'],budget,rounds)
        if key in inner_prefix:return inner_prefix[key]
        folder,seal,curve,a,b,m,features=load_inner(name,c,budget)
        if rounds==budget:return float(curve[-1])
        model=xgb.Booster();model.load_model(folder/'model.ubj');model.set_param({'device':'cpu','nthread':4})
        tree=model.predict(xgb.DMatrix(x.loc[b,features],feature_names=features,nthread=4),iteration_range=(0,rounds))
        rmse=float(np.sqrt(np.mean((tree.astype(float)+offset(m,b)-data.loc[b,'CPM'].to_numpy(dtype=float))**2)))
        assert abs(rmse-float(curve[rounds-1]))<CURVE_TOL
        curve_checks.append({'split':name,'candidate':c['id'],'budget':budget,'round':rounds,'n_validation':len(b),
           'kind':'winning_prefix_full_validation_CPU','stored_original_RMSE':float(curve[rounds-1]),
           'CPU_original_RMSE':rmse,'absolute_error':abs(rmse-float(curve[rounds-1]))})
        inner_prefix[key]=rmse;del model;return rmse

    def reproduce_family(outer,family):
        pool=[c for c in candidates if c['family']==family]
        inners=[outer-2,outer-1] if task=='forward' else [0,1,2]
        budget=1000
        while True:
            rows=[]
            for c in pool:
                curves=[load_inner('inner_'+str(i) if task=='forward' else f'outer_{outer}_inner_{i}',c,budget)[2] for i in inners]
                mean=np.mean(np.stack(curves),axis=0);j=int(np.argmin(mean))
                rows.append({'candidate':c,'rounds':j+1,'score':float(mean[j]),'budget':budget,
                    'inner_scores':[float(v[j]) for v in curves],'inner_splits':inners})
            rows.sort(key=lambda z:(z['score'],z['candidate']['order'],z['rounds']))
            if rows[0]['rounds']<budget-50 or budget==4000:break
            budget*=2
        win=rows[0]
        for i in inners:
            verify_prefix('inner_'+str(i) if task=='forward' else f'outer_{outer}_inner_{i}',win['candidate'],budget,win['rounds'])
        return win,rows

    outer_ids=list(range(2018,2025)) if task=='forward' else list(range(5))
    frames={family:[] for family in p['families']};inner_selected=[];high=[]
    for outer in outer_ids:
        winners=[];summaries={};published=read(OUT/'outer'/task/str(outer)/'selection.json')
        for family in p['families']:
            choice,rows=reproduce_family(outer,family);winners.append(choice);summaries[family]=rows
            folder=OUT/'outer'/task/str(outer)/family;seal=read(folder/'complete.json')
            assert seal['status']=='complete' and seal['signature']==p['signature'] and seal['choice']==choice
            c=choice['candidate'];a,b=ids('outer_'+str(outer))
            features=weather if family=='leafwise_XGB' else [f for f in weather if f!='elapsed_years']
            assert seal['features']==features and seal['parameters']==A.independent_parameters(c)
            assert seal['train_rows_sha256']==A.ah(a) and seal['test_rows_sha256']==A.ah(b)
            assert seal['n_train']==len(a) and seal['n_test']==len(b)
            for f,h in seal['files'].items():assert sha(folder/f)==h;bindings[str(folder/f)]=h
            m,lp=baseline('outer_'+str(outer),c,a)
            label=(data.loc[a,'CPM'].to_numpy(dtype=float)-offset(m,a)).astype(np.float32)
            assert seal['transformed_train_labels_sha256']==A.ah(label)
            assert seal['baseline_path']==(str(lp) if lp else None) and seal['baseline_sha256']==(sha(lp) if lp else None)
            f=pd.read_parquet(folder/'predictions.parquet');f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
            pd.testing.assert_frame_equal(data.loc[b,A.KEYS].reset_index(drop=True),f[A.KEYS],check_exact=True)
            np.testing.assert_array_equal(f.CPM,data.loc[b,'CPM'])
            assert f.outer_fold.eq(outer).all() and f.family.eq(family).all() and f.task.eq(task).all()
            model=xgb.Booster();model.load_model(folder/'model.ubj');model.set_param({'device':'cpu','nthread':4})
            assert model.num_boosted_rounds()==choice['rounds'] and model.feature_names==features and model.num_features()==len(features)
            native=model.predict(xgb.DMatrix(x.loc[b,features],feature_names=features,nthread=4)).astype(float)
            baseline_value=offset(m,b);replay=native+baseline_value
            np.testing.assert_allclose(f.trend_prediction,baseline_value,rtol=0,atol=1e-8)
            error=float(np.max(np.abs(replay-f.prediction.to_numpy(dtype=float))))
            assert error<CPU_TOL,(task,outer,family,error)
            assert float(np.max(np.abs(native-f.tree_prediction.to_numpy(dtype=float))))<CPU_TOL
            np.testing.assert_allclose(f.prediction,f.trend_prediction+f.tree_prediction.astype(float),rtol=0,atol=1e-10)
            model_checks.append({'task':task,'outer':outer,'family':family,'candidate':c['id'],'n_train':len(a),'n_test':len(b),
                'rounds':choice['rounds'],'tree_features':len(features),'baseline_features':0 if m is None else len(m['features']),
                'all_test_rows_CPU_replayed':len(b),'max_CPU_prediction_error':error,'status':'passed'})
            frames[family].append(f);del model,native,replay,label;gc.collect()
            print('REFINEMENT_CPU_OUTER_PASSED',task,outer,family,len(b),round(error,7),flush=True)
        selected=min(winners,key=lambda z:(z['score'],z['candidate']['order'],z['rounds']))
        assert published=={'signature':p['signature'],'task':task,'outer':outer,'family_winners':winners,
            'inner_selected':selected,'candidate_summaries':summaries,'selection_uses_outer_scores':False}
        part=frames[selected['candidate']['family']][-1].copy();part['strategy']='inner_selected';inner_selected.append(part)
        a,b=ids('outer_'+str(outer));training=data.loc[a]
        cuts=training.groupby(['Site','get_season'],observed=True).CPM.quantile(.75)
        fallback=training.groupby('get_season',observed=True).CPM.quantile(.75)
        held=data.loc[b,A.KEYS+['get_season','CPM']].copy()
        values=cuts.reindex(pd.MultiIndex.from_frame(held[['Site','get_season']])).to_numpy(dtype=float,copy=True)
        missing=~np.isfinite(values);values[missing]=held.get_season.map(fallback).to_numpy(dtype=float)[missing]
        assert np.isfinite(values).all()
        held['high_training_P75']=held.CPM.to_numpy()>values;high.append(held[A.KEYS+['high_training_P75']])
    # Verify all additional cached fits, including initial budgets not used by final winners.
    for sealpath in sorted((OUT/'inner'/task).rglob('complete.json')):
        v=read(sealpath);load_inner(v['split_name'],v['candidate'],v['budget'])
    routes={name:pd.concat(parts,ignore_index=True) for name,parts in frames.items()}
    routes['inner_selected']=pd.concat(inner_selected,ignore_index=True)
    expected=84367 if task=='forward' else 118344
    training_gate=read(OUT/(task+'_training_complete.json'))
    for name,f in routes.items():
        path=OUT/(task+'_'+name+'_OOF.parquet');stored=pd.read_parquet(path)
        assert sha(path)==training_gate['OOF_sha256'][name]
        pd.testing.assert_frame_equal(stored,f,check_exact=True)
        assert len(f)==expected and not f.duplicated(A.KEYS).any()
        bindings[str(path)]=sha(path)

    # Read only the sealed original39 baseline partitions, not the large all-route table.
    legacy=ROOT/'outputs/beijing_optimization_20261117'
    refparts=[]
    for outer in outer_ids:
        if task=='forward':
            parent=legacy/'modeling/outer'/str(outer)/'CPM__weather__shared39'
            choice=read(parent/'selection.json')['choices']['uniform']
            folder=parent/'models'/(choice['id']+'_r'+str(choice['rounds'])+'_s20261116')
        else:folder=legacy/'blocked_interpolation/outer'/str(outer)/'CPM__weather__shared39'
        seal=read(folder/'complete.json');path=folder/'predictions.parquet'
        assert sha(path)==seal['files']['predictions.parquet']
        refparts.append(pd.read_parquet(path));bindings[str(path)]=sha(path)
    reference=pd.concat(refparts,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    reference.Date=pd.to_datetime(reference.Date).dt.as_unit('ns')
    assert len(reference)==expected and not reference.duplicated(A.KEYS).any()
    needed=A.KEYS+['custom_year','get_season','network_epoch','CPM','prediction']
    routes['original39_XGB']=reference[needed].copy()
    labels=pd.read_parquet(legacy.parent/'beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet',columns=['Date','Site','Regime_code'])
    labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    high=pd.concat(high,ignore_index=True)
    for name,f in list(routes.items()):
        f=f.sort_values('source_row').reset_index(drop=True)
        pd.testing.assert_frame_equal(f[A.KEYS],reference[A.KEYS],check_exact=True)
        np.testing.assert_array_equal(f.CPM,reference.CPM)
        f=f.merge(labels,on=['Date','Site'],how='left',validate='one_to_one').merge(high,on=A.KEYS,how='left',validate='one_to_one')
        assert f.Regime_code.notna().all() and f.high_training_P75.notna().all()
        routes[name]=f
    def metrics(y,hat):
        y=np.asarray(y,dtype=float);hat=np.asarray(hat,dtype=float);err=hat-y
        yc=y-y.mean();pc=hat-hat.mean();sums=float(yc@yc);den=float(np.sqrt(sums*(pc@pc)))
        return {'n':len(y),'RMSE':float(np.sqrt(np.mean(err**2))),'MAE':float(np.mean(abs(err))),
            'R2':float(1-(err@err)/sums) if sums>0 else None,'Pearson_r':float((yc@pc)/den) if den>0 else None,
            'bias':float(err.mean()),'nonpositive_predictions':int((hat<=0).sum())}
    def groups(f):
        yield 'all','all',f
        for scope,column in [('season','get_season'),('research_year','custom_year'),('regime','Regime_code'),('high_state','high_training_P75')]:
            for group,z in f.groupby(column,observed=True,sort=True):yield scope,str(group),z
    def cohorts(f):
        yield 'all_valid_source' if task=='historical' else 'forward2018_2024',f
        if task=='historical':yield 'common_research_years2018_2024',f.loc[f.custom_year.between(2018,2024)]
    table=[];intervals=[];pair_rows=[]
    for name,f in routes.items():
        for cohort,z in cohorts(f):
            for scope,group,part in groups(z):
                table.append({'task':task,'route':name,'cohort':cohort,'scope':scope,'group':group,
                    'n_dates':part.Date.nunique(),**metrics(part.CPM,part.prediction)})
    for name in p['families']+['inner_selected']:
        f=routes[name].rename(columns={'prediction':'new'})
        f=f.merge(routes['original39_XGB'][A.KEYS+['prediction']].rename(columns={'prediction':'reference'}),on=A.KEYS,validate='one_to_one')
        assert len(f)==expected
        pair_rows.append({'task':task,'route':name,'reference':'original39_XGB','n':len(f),'same_source_keys':True,'same_truth':True})
        for cohort,z in cohorts(f):
            for scope,group,part in groups(z):
                for days in [14,7,28]:
                    intervals.append({'task':task,'route':name,'reference':'original39_XGB','cohort':cohort,'scope':scope,
                        'group':group,**CI.paired_ci(part.reset_index(drop=True),'CPM',days)})
    def write_csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')
    for name,rows in [('metrics_all_groups.csv',table),('paired_gain_CI.csv',intervals),('paired_key_audit.csv',pair_rows),
                      ('native_outer_model_audit.csv',model_checks),('inner_curve_CPU_replays.csv',curve_checks),
                      ('linear_baseline_coefficient_audit.csv',baseline_checks)]:write_csv(pd.DataFrame(rows),dest/name)
    report={'status':'passed','signature':p['signature'],'task':task,'protocol_sha256':sha(OUT/'protocol.json'),
        'producer_sha256':p['producer_sha256'],'auditor_sha256':sha(__file__),
        'preflight_sha256':sha(OUT/'preflight_independent_audit.json'),'audit_registration_sha256':sha(EVAL/'audit_registration.json'),
        'no_GPU_no_tree_fitting':True,'baseline_linear_algebra_recomputed_only_for_verification':len(baseline_checks),
        'native_outer_models':len(model_checks),'outer_native_CPU_rows':sum(v['all_test_rows_CPU_replayed'] for v in model_checks),
        'max_CPU_saved_outer_prediction_error':max(v['max_CPU_prediction_error'] for v in model_checks),
        'sealed_inner_models_and_curves':len(inner_metadata),'inner_original_unit_curve_CPU_replays':len(curve_checks),
        'max_inner_original_unit_curve_RMSE_error':max(v['absolute_error'] for v in curve_checks),
        'selection_reconstructed_without_outer_errors':True,'all_raw_negative_predictions_scored':True,
        'Pearson_r_reported_separately_from_R2':True,'metric_rows':len(table),'paired_interval_rows':len(intervals),
        'date_block_repeats':2000,'date_block_lengths':[14,7,28],'predictor_inputs_and_prediction_bindings':bindings,
        'outputs_sha256':{path.name:sha(path) for path in dest.glob('*.csv')},'seconds':time.perf_counter()-start}
    save(dest/'independent_evaluation_complete.json',report)
    overall=[v for v in table if v['scope']=='all' and v['cohort'] in ['all_valid_source','forward2018_2024']]
    print('REFINEMENT_AUDIT_EVALUATION_COMPLETE',task,json.dumps(overall,ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['queue','forward','historical'],default='queue')
    parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    if args.task=='queue':queue(args.wait)
    else:audit_task(args.task)
