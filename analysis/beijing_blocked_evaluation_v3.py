"""Independent same-task evaluation of buffered historical monthly holdouts.

No forward/historical R2 difference is called an algorithmic gain. This file
does not train a model or start CUDA; all native model replay runs on CPU.
"""
from pathlib import Path
import sys,json,hashlib,argparse,time,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_evaluation_v2 as E
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
OUT=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation/evaluation'
BLOCK=OUT.parent;TASK='buffered_month_interpolation';KEYS=E.KEYS
DATES=pd.date_range('2015-03-01','2025-02-28',freq='D')
MASK_CACHE={};INNER_CACHE={};Q_CACHE={}

def read(p):return E.read(p)
def sha(p):return E.sha(p)
def save(p,v):E.save(p,v)
def csv(f,name):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.part')
    f.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d');tmp.replace(path)
def route(context,family='XGBoost'):return TASK+'::'+context+'::'+family
def ah(v):return hashlib.sha256(np.asarray(v).tobytes()).hexdigest()

def calendar_arrays():
    # NumPy month offsets reproduce calendar assignment without the producer.
    month=(DATES.to_numpy(dtype='datetime64[M]')-np.datetime64('2015-03','M')).astype(int)
    research=month//12
    return month%5,(month+research)%3

def remove_neighbours(mask,width):
    # Explicit intervals are independent of the trainer's convolution dilation.
    allowed=np.ones(len(mask),dtype=bool)
    for index in np.flatnonzero(mask):allowed[max(0,index-width):min(len(mask),index+width+1)]=False
    return allowed

def cal_masks(fold,inner=None,width=14):
    key=(fold,inner,width)
    if key in MASK_CACHE:return MASK_CACHE[key]
    outer,inside=calendar_arrays();test=outer==fold;allowed=remove_neighbours(test,width)
    if inner is None:result={'train':allowed,'test':test,'purged':~(allowed|test)}
    else:
        validation=allowed&(inside==inner);train=allowed&remove_neighbours(validation,width)
        result={'train':train,'validation':validation,'outer_allowed':allowed,
            'excluded_outer':~allowed,'purged_inner':allowed&~(train|validation)}
    MASK_CACHE[key]=result;return result

def eligible(data,s):
    keep=data[s['target']].notna().to_numpy(copy=True)
    if s['spec'] in ['conditional_O3','chemical_controls','chemical_plus_O3']:keep &= data.CO3.notna().to_numpy()
    return keep

def masks(data,s,fold,inner=None,width=14):
    index=(data.Date-pd.Timestamp('2015-03-01')).dt.days.to_numpy(dtype=np.int64)
    return {k:eligible(data,s)&v[index] for k,v in cal_masks(fold,inner,width).items()}

def audit_calendar(protocol,data):
    outer,inner=calendar_arrays();cal=pd.read_parquet(BLOCK/'calendar/assignments.parquet')
    assert len(cal)==3653 and np.array_equal(cal.Date.to_numpy(),DATES.to_numpy())
    np.testing.assert_array_equal(cal.outer_fold,outer);np.testing.assert_array_equal(cal.inner_fold,inner)
    for name,digest in protocol['calendar_files_sha256'].items():assert sha(BLOCK/name)==digest
    manifest={str(Path(k)):v for k,v in read(BLOCK/'split_file_hashes.json').items()};rows=[]
    assert len(manifest)==len(protocol['contexts'])*5*4==180
    for s in protocol['contexts']:
        ok=eligible(data,s)
        for fold in protocol['outer_folds']:
            for inside in [None,*protocol['inner_folds']]:
                name=f'splits/{fold}/{s["context"]}/'+('outer_roles.parquet' if inside is None else f'inner_{inside}_roles.parquet')
                assert sha(BLOCK/name)==manifest[str(Path(name))]
                f=pd.read_parquet(BLOCK/name);f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
                pd.testing.assert_frame_equal(f[KEYS],data[KEYS],check_exact=True)
                np.testing.assert_array_equal(f.eligible,ok)
                m=masks(data,s,fold,inside,protocol['buffer_days'])
                if inside is None:
                    expected=np.where(~ok,'not_eligible',np.where(m['test'],'outer_test',np.where(m['train'],'outer_train','outer_purged')))
                else:
                    expected=np.where(~ok,'not_eligible',np.where(m['excluded_outer'],'excluded_outer',
                        np.where(m['validation'],'inner_validation',np.where(m['train'],'inner_train','inner_purged'))))
                np.testing.assert_array_equal(f.role.astype(str),expected)
                valid=f.loc[f.eligible];assert valid.groupby('Date').role.nunique().le(1).all()
                rows.append({'context':s['context'],'fold_id':fold,'inner_id':-1 if inside is None else inside,
                    'n_train':int(m['train'].sum()),'n_test_or_validation':int(m['test' if inside is None else 'validation'].sum()),
                    'all_source_keys_present':len(f),'status':'passed'})
    csv(pd.DataFrame(rows),'calendar_role_independent_audit.csv')
    return rows

def curve(data,s,outer,inner,c,budget,protocol,registry):
    key=(s['context'],outer,inner,c['id'],budget)
    if key in INNER_CACHE:return INNER_CACHE[key]
    folder=BLOCK/'inner'/str(outer)/s['context']/str(inner)/(c['id']+f'_b{budget}')
    seal=read(folder/'complete.json');path=folder/'curve.npz'
    assert seal['signature']==protocol['signature'] and seal['task']==TASK
    assert seal['context']==s['context'] and seal['fold_id']==outer and seal['inner_id']==inner and seal['candidate']==c
    assert seal['budget']==budget and sha(path)==seal['curve_sha256']
    m=masks(data,s,outer,inner,protocol['buffer_days']);tr,va=m['train'],m['validation']
    assert seal['n_train']==int(tr.sum()) and seal['n_validation']==int(va.sum())
    assert seal['train_rows_sha256']==ah(data.loc[tr,'source_row'].to_numpy(dtype=np.int64))
    assert seal['validation_rows_sha256']==ah(data.loc[va,'source_row'].to_numpy(dtype=np.int64))
    values=np.load(path)['RMSE'];assert len(values)==budget and np.isfinite(values).all()
    p=seal['parameters'];assert p['objective']=='reg:squarederror' and p['seed']==protocol['seed']
    assert p['max_depth']==c['depth'] and p['min_child_weight']==c['child'] and c['policy']=='uniform'
    registry.append({'context':s['context'],'fold_id':outer,'inner_id':inner,'candidate_id':c['id'],'budget':budget,
        'n_train':int(tr.sum()),'n_validation':int(va.sum()),'curve_sha256':sha(path),'status':'passed'})
    INNER_CACHE[key]=values;return values

def reproduce_selection(data,s,folds,metadata,protocol,registry):
    final=metadata['budget'];assert final in protocol['budgets']
    last_rows=None
    for budget in [b for b in protocol['budgets'] if b<=final]:
        rows=[]
        for c in protocol['candidate_catalog']:
            arrays=[curve(data,s,o,i,c,budget,protocol,registry) for o,i in folds]
            mean=np.mean(np.stack(arrays),axis=0);best=int(np.argmin(mean))
            rows.append({**c,'rounds':best+1,'score':float(mean[best]),'budget':budget,
                'contributors_per_round':len(folds),'per_fold_RMSE_at_selected_round':[float(a[best]) for a in arrays]})
        rows.sort(key=lambda q:(q['score'],q['order'],q['rounds']))
        if budget<final:assert rows[0]['rounds']>=budget-50
        else:assert budget==max(protocol['budgets']) or rows[0]['rounds']<budget-50
        last_rows=rows
    assert metadata['signature']==protocol['signature'] and metadata['task']==TASK and metadata['context']==s['context']
    assert metadata['uses_outer_errors'] is False and metadata['scored_round_contributors']==len(folds)
    assert [list(v) for v in folds]==metadata['inner_folds']
    assert len(metadata['candidate_summaries'])==len(last_rows)==3
    for actual,expected in zip(metadata['candidate_summaries'],last_rows):
        assert actual.keys()==expected.keys()
        for key,value in expected.items():
            if isinstance(value,float):assert abs(actual[key]-value)<1e-10
            elif isinstance(value,list):np.testing.assert_allclose(actual[key],value,rtol=0,atol=1e-10)
            else:assert actual[key]==value
    assert metadata['choice']==metadata['candidate_summaries'][0]
    return last_rows[0]

def attach(f,data,s,fold,tr):
    f=f.copy();pos=f.source_row.to_numpy(dtype=int)
    pd.testing.assert_frame_equal(f[KEYS].reset_index(drop=True),data.loc[pos,KEYS].reset_index(drop=True),check_exact=True)
    assert f.fold_id.eq(fold).all() and f.outer_fold.eq(fold).all() and f.task.eq(TASK).all() and f.context.eq(s['context']).all()
    for name in ['CPM','CO3']:
        np.testing.assert_allclose(f[name],data.loc[pos,name],rtol=0,atol=0,equal_nan=True)
    for name in ['custom_year','get_season','network_epoch','Regime_code','gas_complete','source_ozone_extreme_review']:
        f[name]=data.loc[pos,name].to_numpy()
    # One common weather-training definition is used by all information sets.
    qkey=(s['target'],fold)
    if qkey not in Q_CACHE:
        weather=next(c for c in PROTOCOL['contexts'] if c['target']==s['target'] and c['spec']=='weather' and c['information_set']=='shared39')
        wm=masks(data,weather,fold,width=PROTOCOL['buffer_days'])['train'];past=data.loc[wm]
        Q_CACHE[qkey]=(past.groupby(['Site','get_season'])[s['target']].quantile(.75),
            past.groupby('get_season')[s['target']].quantile(.75))
    by_site,by_season=Q_CACHE[qkey]
    cuts=np.asarray([by_site.get((r.Site,r.get_season),by_season[r.get_season]) for r in f.itertuples()],dtype=float)
    f['weather_training_site_season_P75']=cuts;f['high_training_P75']=f[s['target']].to_numpy()>cuts
    f['station_seen_in_model_training']=f.Site.isin(set(data.loc[tr,'Site']))
    return f

def audit_tree(data,x,s,fold,protocol,inner_registry,model_registry):
    folder=BLOCK/'outer'/str(fold)/s['context'];seal=read(folder/'complete.json');meta=read(folder/'selection.json')
    assert seal['signature']==protocol['signature'] and seal['task']==TASK and seal['setting']==s
    for name,digest in seal['files'].items():assert sha(folder/name)==digest
    choice=reproduce_selection(data,s,[(fold,i) for i in protocol['inner_folds']],meta,protocol,inner_registry)
    assert choice==seal['choice']
    m=masks(data,s,fold,width=protocol['buffer_days']);tr,te=m['train'],m['test']
    assert seal['n_train']==int(tr.sum()) and seal['n_test']==int(te.sum())
    assert seal['train_rows_sha256']==ah(data.loc[tr,'source_row'].to_numpy(dtype=np.int64))
    assert seal['test_rows_sha256']==ah(data.loc[te,'source_row'].to_numpy(dtype=np.int64))
    weights=np.load(folder/'train_weights.npy');np.testing.assert_array_equal(weights,np.ones(int(tr.sum())))
    f=pd.read_parquet(folder/'predictions.parquet');f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(f[KEYS],data.loc[te,KEYS].reset_index(drop=True),check_exact=True)
    b=xgb.Booster();b.load_model(folder/'model.ubj');b.set_param({'device':'cpu','nthread':2})
    assert b.feature_names==s['features'] and b.num_boosted_rounds()==choice['rounds']
    pred=b.predict(xgb.DMatrix(x.loc[f.source_row,s['features']],nthread=2)).astype(float)
    error=float(np.max(np.abs(pred-f.prediction.to_numpy())));assert error<.002,(s['context'],fold,error)
    model_registry.append({'task':TASK,'context':s['context'],'family':'XGBoost','fold_id':fold,
        'n_train':int(tr.sum()),'n_test':len(f),'rounds':choice['rounds'],'max_native_CPU_prediction_error':error,
        'all_test_rows_replayed':len(f),'verified_files':len(seal['files']),'status':'passed'})
    del b
    return attach(f,data,s,fold,tr)

def audit_ridge(data,x,s,fold,protocol,model_registry):
    folder=BLOCK/'ridge'/str(fold)/s['context'];seal=read(folder/'complete.json');sel=read(folder/'selection.json')
    assert seal['signature']==protocol['signature'] and seal['task']==TASK
    for name,digest in seal['files'].items():assert sha(folder/name)==digest
    scores=sel['candidates'];assert {q['alpha'] for q in scores}=={1.,10.,100.}
    for q in scores:assert len(q['inner_RMSE'])==3 and abs(q['mean_RMSE']-np.mean(q['inner_RMSE']))<1e-10
    expected=min(scores,key=lambda q:(q['mean_RMSE'],q['alpha']));assert sel['choice']==seal['choice']==expected
    assert sel['uses_outer_errors'] is False
    m=masks(data,s,fold,width=protocol['buffer_days']);tr,te=m['train'],m['test']
    assert seal['n_train']==int(tr.sum()) and seal['n_test']==int(te.sum())
    fit=joblib.load(folder/'model.joblib');raw=fit['raw'];assert fit['feature_names']==s['features']==raw['features']
    train=x.loc[tr,s['features']].to_numpy(dtype=float);mean=train.mean(axis=0);var=train.var(axis=0)
    scaler=fit['scaler'];np.testing.assert_allclose(scaler.mean_,mean,rtol=1e-12,atol=1e-10)
    assert int(scaler.n_samples_seen_)==int(tr.sum())
    np.testing.assert_allclose(scaler.var_,var,rtol=1e-10,atol=1e-10)
    z=(train-scaler.mean_)/scaler.scale_;ridge=fit['ridge'];y=data.loc[tr,s['target']].to_numpy(dtype=float)
    assert ridge.alpha==expected['alpha']==raw['alpha']
    residual=z@ridge.coef_+ridge.intercept_-y
    gradient=z.T@residual+float(expected['alpha'])*ridge.coef_
    relative=float(np.max(np.abs(gradient))/max(1.,np.linalg.norm(y)*len(y)))
    assert relative<1e-8 and abs(residual.mean())<1e-7
    np.testing.assert_allclose(raw['coef'],ridge.coef_/scaler.scale_,rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(raw['background_mean'],mean,rtol=1e-12,atol=1e-10)
    f=pd.read_parquet(folder/'predictions.parquet');f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
    assert f.family.eq('Ridge').all()
    pd.testing.assert_frame_equal(f[KEYS],data.loc[te,KEYS].reset_index(drop=True),check_exact=True)
    values=x.loc[f.source_row,s['features']].to_numpy(dtype=float)
    recovered=values@np.asarray(raw['coef'])+float(raw['intercept'])
    error=float(np.max(np.abs(recovered-f.prediction.to_numpy())));assert error<1e-7
    model_registry.append({'task':TASK,'context':s['context'],'family':'Ridge','fold_id':fold,
        'n_train':int(tr.sum()),'n_test':len(f),'alpha':expected['alpha'],'max_native_CPU_prediction_error':error,
        'all_test_rows_replayed':len(f),'verified_files':len(seal['files']),
        'training_scaler_moments_verified':True,'ridge_training_normal_equation_relative_error':relative,'status':'passed'})
    return attach(f,data,s,fold,tr)

def groups(f):
    yield 'all','all',f
    for scope,col in [('season','get_season'),('research_year','custom_year'),('fold','fold_id'),
        ('high_state','high_training_P75'),('network','network_epoch'),('regime','Regime_code')]:
        for value,z in f.groupby(col,sort=True):yield scope,str(value),z

def record_metrics(routes,desc):
    results=[];long=[];review=[]
    for key,f in routes.items():
        d=desc[key]
        for cohort,z in [('all_eligible_source',f),('research_years_2018_2024_common',f.loc[f.custom_year.between(2018,2024)])]:
            for scope,group,part in groups(z):results.append({**d,'cohort':cohort,'scope':scope,'group':group,**E.metrics(part[d['target']],part.prediction)})
            for label,sub in [('all_original_values',z),('source_O3_review_flag_excluded_evaluation_only',z.loc[~z.source_ozone_extreme_review])]:
                review.append({**d,'cohort':cohort,'evaluation_sensitivity':label,
                    'n_review_flags_in_original_cohort':int(z.source_ozone_extreme_review.sum()),
                    'no_retraining_performed':True,**E.metrics(sub[d['target']],sub.prediction)})
        if d['target']=='CPM':
            pair=f.loc[f.CO3.notna()]
            for cohort,z in [('paired_PM_O3_full_115891',pair),('paired_PM_O3_2018_2024_82991',pair.loc[pair.custom_year.between(2018,2024)])]:
                assert len(z)==(115891 if cohort=='paired_PM_O3_full_115891' else 82991)
                results.append({**d,'cohort':cohort,'scope':'all','group':'all',**E.metrics(z.CPM,z.prediction)})
                for state,sub in z.groupby('gas_complete'):
                    results.append({**d,'cohort':cohort,'scope':'gas_complete','group':str(state),**E.metrics(sub.CPM,sub.prediction)})
        z=f.copy()
        for col,value in d.items():z[col]=value
        long.append(z)
    table=pd.DataFrame(results);csv(table,'metrics_all_groups.csv')
    csv(pd.DataFrame(review),'source_review_flag_evaluation_sensitivity.csv')
    pd.concat(long,ignore_index=True).to_parquet(OUT/'OOF_evaluation_long.parquet',index=False)
    return table

def planned_contrasts():
    rows=[]
    def add(label,a,b):rows.append({'contrast':label,'reference_route':a,'new_route':b})
    for target in ['CPM','CO3']:
        add('weather_beyond_calendar_and_site',route(target+'__calendar_site_only'),route(target+'__weather__shared39'))
    for context in ['CPM__weather__shared39','CO3__weather__shared39','CPM__conditional_O3__shared39']:
        add('XGBoost_vs_same_fold_Ridge',route(context,'Ridge'),route(context))
    weather=route('CPM__weather__shared39');cond=route('CPM__conditional_O3__shared39')
    no3=route('CPM__chemical_controls');yes3=route('CPM__chemical_plus_O3')
    add('same_day_O3_conditional_increment',weather,cond)
    add('chemical_controls_vs_weather_common_keys',weather,no3)
    add('chemical_plus_O3_vs_weather_common_keys',weather,yes3)
    add('O3_increment_after_chemical_controls',no3,yes3)
    add('chemical_increment_after_O3',cond,yes3)
    add('physics44_vs_weather',weather,route('CPM__weather__physics44'))
    add('physics47_vs_weather',weather,route('CPM__weather__physics47'))
    add('physics47_vs_physics44',route('CPM__weather__physics44'),route('CPM__weather__physics47'))
    return rows

def gains(routes,desc):
    results=[];pair_checks=[]
    for c in planned_contrasts():
        a,b=routes[c['reference_route']],routes[c['new_route']];target=desc[c['new_route']]['target']
        assert desc[c['reference_route']]['target']==target
        f=a.drop(columns=['prediction']).merge(b[KEYS+['prediction']],on=KEYS,validate='one_to_one').rename(columns={'prediction':'new'})
        f=f.merge(a[KEYS+['prediction']].rename(columns={'prediction':'reference'}),on=KEYS,validate='one_to_one')
        is_pair=len(f)==115891
        expected=115891 if is_pair else 118344 if target=='CPM' else 117657;assert len(f)==expected
        cohorts=[('paired_PM_O3_full_115891' if is_pair else 'all_eligible_source',f),
            ('paired_PM_O3_2018_2024_82991' if is_pair else 'research_years_2018_2024_common',f.loc[f.custom_year.between(2018,2024)])]
        pair_checks.append({**c,'task':TASK,'target':target,'n_full_paired':len(f),'n_common_2018_2024':len(cohorts[1][1])})
        for cohort,z in cohorts:
            for scope,group,part in groups(z):
                for days in [14,7,28]:results.append({**c,'task':TASK,'target':target,'cohort':cohort,'scope':scope,'group':group,**E.paired_ci(part,target,days)})
            if 'chemical' in c['reference_route'] or 'chemical' in c['new_route']:
                for state,part in z.groupby('gas_complete'):
                    for days in [14,7,28]:results.append({**c,'task':TASK,'target':target,'cohort':cohort,'scope':'gas_complete','group':str(state),**E.paired_ci(part,target,days)})
        print('BLOCKED_PAIRED',c['contrast'],target,len(f),flush=True)
    csv(pd.DataFrame(results),'paired_gain_CI.csv');csv(pd.DataFrame(pair_checks),'paired_route_key_checks.csv')
    return results

def audit_full_selections(data,protocol,registry):
    reports=[]
    for s in protocol['contexts']:
        folder=BLOCK/'full_selection'/s['context'];meta=read(folder/'selection_details.json')
        folds=[(o,i) for o in protocol['outer_folds'] for i in protocol['inner_folds']]
        choice=reproduce_selection(data,s,folds,meta,protocol,registry)
        obj=read(folder/'full_fit_selection.json');body={k:v for k,v in obj.items() if k!='selection_signature'}
        assert hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True).encode()).hexdigest()==obj['selection_signature']
        assert obj['parent_signature']==protocol['signature'] and obj['task']==TASK and obj['features']==s['features'] and obj['groups']==s['groups']
        assert obj['selection_details_sha256']==sha(folder/'selection_details.json') and obj['no_outer_error_selection'] is True
        assert obj['parent_protocol_sha256']==sha(BLOCK/'protocol.json') and obj['source_sha256']==protocol['source_sha256']
        for name in ['depth','child','rounds','policy']:assert obj['choice'][name]==choice[name]
        assert obj['choice']['seed']==protocol['seed']
        saved=np.load(folder/'candidate_mean_curves.npz');assert saved['RMSE'].shape==(3,choice['budget'])
        np.testing.assert_array_equal(saved['candidate_ids'],[c['id'] for c in protocol['candidate_catalog']])
        np.testing.assert_array_equal(saved['contributors'],np.full(choice['budget'],15))
        for index,c in enumerate(protocol['candidate_catalog']):
            independent=np.mean([curve(data,s,o,i,c,choice['budget'],protocol,registry) for o,i in folds],axis=0)
            np.testing.assert_allclose(saved['RMSE'][index],independent,rtol=0,atol=1e-10)
        reports.append({'context':s['context'],'n_common_contributors':15,'choice':choice,'status':'passed'})
    save(OUT/'full_fit_hyperparameter_independent_audit.json',reports);return reports

def completed_context_reports():
    """Audit only complete five-fold contexts; never imply all nine are finished."""
    global PROTOCOL
    p=read(BLOCK/'protocol.json');PROTOCOL=p;reports=BLOCK/'completed_context_reports';reports.mkdir(exist_ok=True)
    assert sha(ROOT/'analysis/beijing_blocked_interpolation_v3.py')==p['producer_script_sha256']
    for path,digest in p['dependencies_sha256'].items():assert sha(path)==digest
    ready=[]
    for s in p['contexts']:
        files=[BLOCK/'outer'/str(o)/s['context']/'complete.json' for o in p['outer_folds']]
        if s['ridge_baseline']:files += [BLOCK/'ridge'/str(o)/s['context']/'complete.json' for o in p['outer_folds']]
        if all(path.exists() for path in files):ready.append((s,files))
    need=[];all_routes={};all_desc={};all_metrics=[]
    for s,files in ready:
        path=reports/(s['context']+'_independent_audit.json')
        fingerprint={str(f.relative_to(BLOCK)):sha(f) for f in files}
        if path.exists():
            old=read(path)
            if old['signature']==p['signature'] and old['evaluation_script_sha256']==sha(__file__) and old['model_seal_hashes']==fingerprint:
                for family in ['XGBoost',*(['Ridge'] if s['ridge_baseline'] else [])]:
                    key=route(s['context'],family);f=pd.read_parquet(reports/(s['context']+'_'+family+'_independent_OOF.parquet'))
                    all_routes[key]=f;all_desc[key]={'task':TASK,'route_id':key,'context':s['context'],'family':family,
                        'target':s['target'],'spec':s['spec'],'information_set':s['information_set']}
                all_metrics.append(pd.read_csv(reports/(s['context']+'_independent_metrics.csv')))
                continue
        need.append((s,files,fingerprint))
    if need:
        data,x=E.load_data(p);matrix=p['design_matrix']
        assert list(x)==matrix['ordered_columns'] and ah(x.to_numpy(dtype=np.float32))==matrix['values_sha256']
        calendar_report=audit_calendar(p,data)
        for s,files,fingerprint in need:
            models=[];inners=[];current={};descriptions={}
            f=pd.concat([audit_tree(data,x,s,o,p,inners,models) for o in p['outer_folds']],ignore_index=True).sort_values('source_row').reset_index(drop=True)
            np.testing.assert_array_equal(f.source_row,data.loc[eligible(data,s),'source_row']);assert f.source_row.is_unique
            key=route(s['context']);current[key]=f
            descriptions[key]={'task':TASK,'route_id':key,'context':s['context'],'family':'XGBoost',
                'target':s['target'],'spec':s['spec'],'information_set':s['information_set']}
            if s['ridge_baseline']:
                r=pd.concat([audit_ridge(data,x,s,o,p,models) for o in p['outer_folds']],ignore_index=True).sort_values('source_row').reset_index(drop=True)
                np.testing.assert_array_equal(r.source_row,f.source_row)
                key=route(s['context'],'Ridge');current[key]=r;descriptions[key]={**descriptions[route(s['context'])],'route_id':key,'family':'Ridge'}
            scores=[]
            for key,f in current.items():
                d=descriptions[key]
                for cohort,z in [('all_eligible_source',f),('research_years_2018_2024_common',f.loc[f.custom_year.between(2018,2024)])]:
                    for scope,group,part in groups(z):scores.append({**d,'cohort':cohort,'scope':scope,'group':group,**E.metrics(part[d['target']],part.prediction)})
                if d['target']=='CPM':
                    pair=f.loc[f.CO3.notna()]
                    for cohort,z in [('paired_PM_O3_full_115891',pair),('paired_PM_O3_2018_2024_82991',pair.loc[pair.custom_year.between(2018,2024)])]:
                        scores.append({**d,'cohort':cohort,'scope':'all','group':'all',**E.metrics(z.CPM,z.prediction)})
                        for state,q in z.groupby('gas_complete'):
                            scores.append({**d,'cohort':cohort,'scope':'gas_complete','group':str(state),**E.metrics(q.CPM,q.prediction)})
                f.to_parquet(reports/(s['context']+'_'+d['family']+'_independent_OOF.parquet'),index=False)
            table=pd.DataFrame(scores);tmp=reports/(s['context']+'_independent_metrics.csv')
            table.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g')
            full_selection=BLOCK/'full_selection'/s['context']/'full_fit_selection.json'
            save(reports/(s['context']+'_independent_audit.json'),{'status':'passed','task':TASK,'signature':p['signature'],
                'evaluation_script_sha256':sha(__file__),'context':s['context'],'models_checked':len(models),
                'all_test_predictions_CPU_replayed':sum(m['all_test_rows_replayed'] for m in models),
                'maximum_prediction_replay_error':max(m['max_native_CPU_prediction_error'] for m in models),
                'model_seal_hashes':fingerprint,'inner_cache_checks':len(inners),'model_reports':models,
                'all_eligible_source_covered_once':True,'full_fit_selection_currently_available':full_selection.exists(),
                'this_is_a_completed_context_not_all_contexts':True,'no_model_fitting_or_CUDA_started':True})
            all_routes.update(current);all_desc.update(descriptions);all_metrics.append(table)
            print('INDEPENDENT_COMPLETED_CONTEXT',s['context'],len(current),'families',flush=True)
    if all_metrics:
        combined=pd.concat(all_metrics,ignore_index=True);combined.to_csv(reports/'independent_completed_context_metrics.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    contrasts=[]
    for c in planned_contrasts():
        if c['reference_route'] not in all_routes or c['new_route'] not in all_routes:continue
        a=all_routes[c['reference_route']];b=all_routes[c['new_route']];target=all_desc[c['new_route']]['target']
        f=a.drop(columns=['prediction']).merge(b[KEYS+['prediction']],on=KEYS,validate='one_to_one').rename(columns={'prediction':'new'})
        f=f.merge(a[KEYS+['prediction']].rename(columns={'prediction':'reference'}),on=KEYS,validate='one_to_one')
        pair=len(f)==115891
        for cohort,z in [('paired_PM_O3_full_115891' if pair else 'all_eligible_source',f),
            ('paired_PM_O3_2018_2024_82991' if pair else 'research_years_2018_2024_common',f.loc[f.custom_year.between(2018,2024)])]:
            for scope,group,part in groups(z):
                first=E.metrics(part[target],part.reference);second=E.metrics(part[target],part.new)
                contrasts.append({**c,'task':TASK,'target':target,'cohort':cohort,'scope':scope,'group':group,'n':len(part),
                    'RMSE_reference':first['RMSE'],'RMSE_new':second['RMSE'],'RMSE_gain':first['RMSE']-second['RMSE'],
                    'MAE_gain':first['MAE']-second['MAE'],'R2_gain':second['R2']-first['R2'],'intervals_not_computed_in_partial_report':True})
    if contrasts:pd.DataFrame(contrasts).to_csv(reports/'independent_completed_context_point_contrasts.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    save(reports/'independent_completed_context_status.json',{'status':'passed','task':TASK,'signature':p['signature'],
        'n_complete_contexts_independently_audited':len(ready),'n_total_contexts':len(p['contexts']),
        'completed_contexts':[s['context'] for s,_ in ready],'formal_all_context_audit_complete':False})
    return len(ready)

def main():
    global PROTOCOL
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);p=read(BLOCK/'protocol.json');PROTOCOL=p
    body={k:v for k,v in p.items() if k!='signature'}
    assert hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True).encode()).hexdigest()==p['signature']
    assert p['task']==TASK and p['buffer_days']==14 and p['outer_folds']==list(range(5)) and p['inner_folds']==list(range(3))
    assert sha(ROOT/'analysis/beijing_blocked_interpolation_v3.py')==p['producer_script_sha256']
    assert sha(E.SOURCE)==p['source_sha256'] and sha(E.PHYS)==p['physics_features_sha256']
    for path,digest in p['dependencies_sha256'].items():assert sha(path)==digest
    seal=read(BLOCK/'complete.json');assert seal['status']=='complete' and seal['signature']==p['signature'] and seal['task']==TASK
    for name,digest in seal['files'].items():assert sha(BLOCK/name)==digest
    data,x=E.load_data(p)
    matrix=p['design_matrix'];assert matrix['shape']==list(x.shape) and matrix['ordered_columns']==list(x)
    assert matrix['dtype']=='float32' and ah(x.to_numpy(dtype=np.float32))==matrix['values_sha256']
    calendar_report=audit_calendar(p,data)
    contexts={s['context']:s for s in p['contexts']};routes={};desc={};models=[];inners=[]
    for s in p['contexts']:
        parts=[audit_tree(data,x,s,fold,p,inners,models) for fold in p['outer_folds']]
        f=pd.concat(parts,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        np.testing.assert_array_equal(f.source_row,data.loc[eligible(data,s),'source_row'])
        assert f.source_row.is_unique
        key=route(s['context']);routes[key]=f;desc[key]={'task':TASK,'route_id':key,'context':s['context'],
            'family':'XGBoost','target':s['target'],'spec':s['spec'],'information_set':s['information_set']}
        if s['ridge_baseline']:
            r=pd.concat([audit_ridge(data,x,s,fold,p,models) for fold in p['outer_folds']],ignore_index=True).sort_values('source_row').reset_index(drop=True)
            np.testing.assert_array_equal(r.source_row,f.source_row)
            key=route(s['context'],'Ridge');routes[key]=r;desc[key]={**desc[route(s['context'])],'route_id':key,'family':'Ridge'}
        print('BLOCKED_AUDITED',s['context'],len(f),flush=True)
    full=audit_full_selections(data,p,inners)
    tree_index=read(BLOCK/'model_index.json');ridge_index=read(BLOCK/'ridge_model_index.json')
    assert len(tree_index)==45 and len(ridge_index)==15
    assert len({(v['context'],v['fold_id']) for v in tree_index})==45
    for entry in tree_index:
        s=contexts[entry['context']];folder=BLOCK/'outer'/str(entry['fold_id'])/s['context']
        assert entry['task']==TASK and entry['features']==s['features'] and entry['groups']==s['groups']
        assert Path(entry['model_path']).resolve()==(folder/'model.ubj').resolve()
        assert Path(entry['prediction_path']).resolve()==(folder/'predictions.parquet').resolve()
        assert Path(entry['selection_path']).resolve()==(folder/'selection.json').resolve()
    assert len({(v['context'],v['fold_id']) for v in ridge_index})==15
    for entry in ridge_index:
        s=contexts[entry['context']];assert s['ridge_baseline'] and entry['task']==TASK
        folder=BLOCK/'ridge'/str(entry['fold_id'])/s['context']
        assert Path(entry['model_path']).resolve()==(folder/'model.joblib').resolve()
        assert Path(entry['prediction_path']).resolve()==(folder/'predictions.parquet').resolve()
    # Check the complete producer aggregation, not just independent tables.
    stored=pd.read_parquet(BLOCK/'OOF_all_models.parquet')
    for key,f in routes.items():
        d=desc[key];z=stored.loc[stored.context.eq(d['context'])&stored.family.eq(d['family'])].sort_values('source_row').reset_index(drop=True)
        pd.testing.assert_frame_equal(z[KEYS],f[KEYS],check_exact=True);np.testing.assert_array_equal(z.prediction,f.prediction)
    old_metrics=pd.read_csv(BLOCK/'metrics_all_models.csv')
    for row in old_metrics.itertuples(index=False):
        f=routes[route(row.context,row.family)];s=contexts[row.context]
        if row.cohort=='forward2018_2024_common':f=f.loc[f.custom_year.between(2018,2024)]
        elif row.cohort=='season':f=f.loc[f.get_season.eq(row.group)]
        elif row.cohort=='research_year':f=f.loc[f.custom_year.eq(int(row.group))]
        else:assert row.cohort=='all_eligible'
        found=E.metrics(f[s['target']],f.prediction)
        for name in ['RMSE','MAE','R2','bias']:assert abs(found[name]-getattr(row,name))<1e-8
        assert found['n']==row.n
    csv(pd.DataFrame(models),'outer_model_independent_audit.csv');csv(pd.DataFrame(inners),'inner_cache_independent_audit.csv')
    csv(pd.DataFrame(desc.values()),'route_catalog.csv');table=record_metrics(routes,desc);intervals=gains(routes,desc)
    save(OUT/'independent_evaluation_complete.json',{'status':'passed','task':TASK,'signature':p['signature'],
        'evaluation_script_sha256':sha(__file__),'evaluation_utilities_sha256':sha(E.__file__),
        'contexts':len(contexts),'outer_models_checked':len(models),
        'XGBoost_models':sum(m['family']=='XGBoost' for m in models),'Ridge_models':sum(m['family']=='Ridge' for m in models),
        'all_saved_test_predictions_CPU_replayed':sum(m['all_test_rows_replayed'] for m in models),
        'maximum_prediction_replay_error':max(m['max_native_CPU_prediction_error'] for m in models),
        'calendar_role_files_checked':len(calendar_report),'inner_caches_checked':len(inners),
        'full_fit_selections_verified':len(full),'stored_metric_rows_reproduced':len(old_metrics),
        'metric_rows':len(table),'paired_gain_CI_rows':len(intervals),'bootstrap_repeats':2000,'block_days':[14,7,28],
        'all_cohorts_reported':['all eligible source','same 2018-2024 research-year keys','PM+O3 paired full115891 and common82991'],
        'high_value_reference':'same-fold weather training site-season P75, season fallback; no test labels in threshold',
        'no_forward_vs_interpolation_gain_computed':True,'no_training_or_CUDA_started':True,'seconds':time.perf_counter()-started})
    print('BLOCKED_INDEPENDENT_EVALUATION_COMPLETE',len(routes),'routes',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait-for-complete',action='store_true')
    parser.add_argument('--completed-contexts',action='store_true');parser.add_argument('--watch-completed-contexts',action='store_true')
    a=parser.parse_args()
    if a.completed_contexts or a.watch_completed_contexts:
        previous=None
        while True:
            p=read(BLOCK/'protocol.json')
            ready=tuple(s['context'] for s in p['contexts'] if all((BLOCK/'outer'/str(o)/s['context']/'complete.json').exists() for o in p['outer_folds'])
                and (not s['ridge_baseline'] or all((BLOCK/'ridge'/str(o)/s['context']/'complete.json').exists() for o in p['outer_folds'])))
            if ready!=previous:
                n=completed_context_reports();previous=ready
            if not a.watch_completed_contexts or len(ready)==len(p['contexts']):break
            time.sleep(30)
        raise SystemExit(0)
    if a.wait_for_complete:
        print('WAITING_FOR_FORWARD_AUDIT_AND_BLOCKED_TRAINING',flush=True)
        while not (BLOCK/'complete.json').exists() or not (E.OUT/'independent_evaluation_complete.json').exists():time.sleep(20)
        forward=read(E.OUT/'independent_evaluation_complete.json')
        assert forward['status']=='passed' and forward['gain_CI_rows']>0
        assert sha(E.__file__)==forward['evaluation_script_sha256']
        import importlib
        importlib.reload(E)
    main()
