"""Finite source-verified 53-vs-70 encoding sensitivity; no parameter reselection."""
from pathlib import Path
import sys,json,hashlib,argparse,gc,copy,time,ctypes
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_training_v2 as T
import numpy as np
import pandas as pd
OUT=ROOT/'outputs/beijing_optimization_20261117/station_identity_sensitivity'
PRIMARY=ROOT/'outputs/beijing_optimization_20261117/modeling'
KEYS=T.base.KEYS

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return T.base.sha(p)
def save(p,v):T.save(p,v)
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,default=T.base.native).encode()).hexdigest()

def prepare():
    identity=read(OUT/'identity_protocol.json')
    assert identity['canonical_identities']==53 and identity['source_verified_pairs']==17
    assert read(OUT/'identity_mapping_independent_audit.json')['status']=='passed'
    for name,h in identity['files_sha256'].items():assert sha(OUT/name)==h
    for name,h in identity['sources_sha256'].items():assert sha(ROOT/name)==h
    data,original_x,_=T.base.prepare()
    mapping=pd.read_csv(OUT/'station_identity_70_to53.csv')
    assert len(mapping)==70 and mapping.Site.is_unique and mapping.canonical_Site.nunique()==53
    mapper=dict(zip(mapping.Site,mapping.canonical_Site));mapped=data.Site.map(mapper)
    assert mapped.notna().all()
    rowmap=pd.read_parquet(OUT/'all70_source_row_canonical.parquet')
    rowmap.Date=pd.to_datetime(rowmap.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data[KEYS],rowmap[KEYS],check_exact=True)
    np.testing.assert_array_equal(mapped,rowmap.canonical_Site)
    fields=read(ROOT/'analysis/beijing_preprocessing_protocol.json')['non_site_weather_predictors']
    assert len(fields)==39
    dummy=pd.get_dummies(mapped,prefix='site',dtype=np.float32).reindex(columns=identity['canonical_feature_order'],fill_value=0)
    assert len(dummy.columns)==53 and np.array_equal(dummy.sum(axis=1),np.ones(len(data)))
    x=pd.concat([original_x[fields].astype(np.float32),dummy],axis=1)
    assert x.shape==(127225,92) and np.isfinite(x.to_numpy()).all()
    np.testing.assert_array_equal(x[fields],original_x[fields])
    data['canonical_Site']=mapped.to_numpy()
    primary=read(PRIMARY/'protocol.json');contexts=[]
    for target in ['CPM','CO3']:
        s=copy.deepcopy(next(s for s in primary['contexts'] if s['context']==target+'__weather__shared39'))
        assert s['features']==fields+[c for c in original_x if c.startswith('site_')]
        s['features']=list(x.columns);s['groups']['站点']=list(dummy.columns)
        s['trend_features']=[c for c in s.get('trend_features',[]) if not c.startswith('site_')]+list(dummy.columns)
        s['station_encoding']='53_source_verified_identities'
        assert sorted(s['features'])==sorted(c for cols in s['groups'].values() for c in cols)
        contexts.append(s)
    del original_x;gc.collect()
    return data,x,contexts,identity,primary

def freeze(data,x,contexts,identity,primary):
    tasks=[]
    for s in contexts:
        context=s['context']
        for year in range(2018,2025):
            selection_path=PRIMARY/'outer'/str(year)/context/'selection.json'
            selection=read(selection_path);choice=selection['choices']['uniform'];seed=primary['seed']
            assert choice['policy']=='uniform'
            reference=selection_path.parent/'models'/T.model_key(choice,seed)
            seal=read(reference/'complete.json')
            assert seal['choice']==choice and seal['seed']==seed and seal['parameters']==T.params(choice,seed)
            for name,h in seal['files'].items():assert sha(reference/name)==h
            tr,te=T.masks(data,s,year,choice);weights=T.weights(data,tr,year,choice)
            assert np.array_equal(weights,np.ones(tr.sum())) and tr.sum()==seal['n_train'] and te.sum()==seal['n_test']
            tasks.append({'context':context,'target':s['target'],'year':year,'choice':choice,'seed':seed,
                'parameters':seal['parameters'],'setting':s,'output_folder':str(OUT/'outer'/str(year)/context),
                'reference_folder':str(reference),'reference_selection_sha256':sha(selection_path),
                'reference_model_seal_sha256':sha(reference/'complete.json'),
                'reference_prediction_sha256':seal['files']['predictions.parquet'],
                'train_source_rows_sha256':hashlib.sha256(data.loc[tr,'source_row'].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
                'test_source_rows_sha256':hashlib.sha256(data.loc[te,'source_row'].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
                'training_weights_sha256':hashlib.sha256(weights.tobytes()).hexdigest(),'n_train':int(tr.sum()),'n_test':int(te.sum())})
    body={'version':'beijing-station-identity-fixed-uniform-v3','producer_sha256':sha(__file__),
        'primary_trainer_sha256':sha(Path(T.__file__)),'primary_protocol_sha256':sha(PRIMARY/'protocol.json'),
        'primary_protocol_signature':primary['signature'],'source_sha256':sha(T.base.SOURCE),
        'identity_protocol_sha256':sha(OUT/'identity_protocol.json'),'identity_signature':identity['signature'],
        'identity_mapping_independent_audit_sha256':sha(OUT/'identity_mapping_independent_audit.json'),
        'mapping_sha256':sha(OUT/'station_identity_70_to53.csv'),'identity_files_sha256':identity['files_sha256'],
        'n_source_rows':len(data),'n_original_site_encodings':70,'n_canonical_encodings':53,'n_non_site_inputs':39,
        'feature_order':list(x.columns),'matrix_float32_C_order_sha256':hashlib.sha256(x.to_numpy(dtype=np.float32).tobytes(order='C')).hexdigest(),
        'context_settings':contexts,'tasks':tasks,'n_true_new_models':14,'device':'cuda:0','threads':4,
        'no_reselection':True,'original_primary_experiments_unmodified':True,'no_spatial_averaging_or_target_imputation':True,
        'fixed_comparison':'Original70 uniform vs canonical53; same39 original values, target, dates, rows, parameters, rounds, weights and seed per fold. Site-onehot identity is the only changed input design.',
        'interpretation':'Encoding-route sensitivity at fixed fitting configuration. Total inputs109->92 and column order change, so colsample_bytree=.9 changes sampled feature paths even at the same seed. Do not assign every score difference solely to2021 station identity restoration.',
        'evaluation_predefined':{'metrics':['RMSE','MAE','R2','bias'],'groups':['all','research_year','season','original70_unseen_test','canonical_inherited_within_original70_unseen','still_unseen_within_original70_unseen','season_within_original70_unseen'],
            'unseen_reference':'2020 research-year test original-period Site absent from original70 training; expected1245 per target,606 inherited,639 retained unseen',
            'paired_CI':'2000 fixed OOF prediction whole-date blocks,14day primary and7/28day sensitivity,reference70 minus new53; all zero/negative results retained',
            'route_adoption':'No main-route change from these test scores; independent encoding sensitivity only'}}
    protocol={**body,'signature':digest(body)};path=OUT/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:save(path,protocol)
    return protocol

def available_gib():
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(k,ctypes.c_ulonglong) for k in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    m=Memory();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.available/1024**3

def run(do_fit=False):
    OUT.mkdir(exist_ok=True);data,x,contexts,identity,primary=prepare();p=freeze(data,x,contexts,identity,primary)
    print('STATION_IDENTITY_PROTOCOL_FROZEN',p['signature'],14,flush=True)
    if not do_fit:return
    seals=[]
    for task in p['tasks']:
        while available_gib()<2.5:time.sleep(15)
        folder=Path(task['output_folder'])
        seal=T.fit_outer(data,x,task['setting'],task['year'],task['choice'],folder,p['signature'],seed=task['seed'])
        assert seal['parameters']==task['parameters']
        assert seal['n_train']==task['n_train'] and seal['n_test']==task['n_test']
        assert np.load(folder/'train_weights.npy').tobytes()==np.ones(task['n_train'],dtype=np.float64).tobytes()
        seals.append({'context':task['context'],'year':task['year'],'path':str(folder/'complete.json'),'sha256':sha(folder/'complete.json')})
        save(OUT/'progress.json',{'models_completed':len(seals),'models_required':14,'protocol_signature':p['signature']})
    save(OUT/'complete.json',{'status':'complete','protocol_signature':p['signature'],'identity_protocol_sha256':p['identity_protocol_sha256'],
        'n_true_new_models':14,'model_seals':seals,'no_reselection':True,'original_primary_experiments_unmodified':True})
    print('STATION_IDENTITY_14_FITS_COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');a=parser.parse_args();run(a.run)
