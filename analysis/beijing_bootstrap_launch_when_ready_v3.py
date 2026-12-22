"""One authorized launch: wait for real conditional selection and free RAM.

No timer/automation service is installed. This is a foreground job monitored
through the current exec session; a separate Windows lock prevents duplicates.
"""
from pathlib import Path
import sys,json,hashlib,time,subprocess,ctypes,os
ROOT=Path(__file__).resolve().parents[1]
SELECTION=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation/full_fit_selection.json'
OUT=ROOT/'outputs/beijing_optimization_20261117/retrospective_bootstrap'
LOCK=ROOT/'tmp/beijing_retrospective_bootstrap_launch.lock'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,body):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)

class MemoryStatus(ctypes.Structure):
    _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),('ullTotalPhys',ctypes.c_ulonglong),
        ('ullAvailPhys',ctypes.c_ulonglong),('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),
        ('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),('ullAvailExtendedVirtual',ctypes.c_ulonglong)]

def free_gib():
    status=MemoryStatus();status.dwLength=ctypes.sizeof(status)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys/1024**3

def require_ram(stage):
    while free_gib()<1.0:
        save(OUT/'launch_status.json',{'stage':stage,'reason':'waiting_for_at_least_1GiB_available_physical_RAM',
            'free_RAM_GiB':free_gib(),'selection_exists':SELECTION.exists()})
        time.sleep(20)

def call_logged(arguments):
    log_path=OUT/'execution.log'
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1')
    with log_path.open('a',encoding='utf-8') as log:
        with subprocess.Popen(arguments,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf-8',errors='replace',env=env) as process:
            for line in process.stdout:
                log.write(line);log.flush();sys.stdout.write(line);sys.stdout.flush()
            code=process.wait()
            if code:raise subprocess.CalledProcessError(code,arguments)

def audit_real_selection():
    # Only load scientific libraries once the true selection is available.
    sys.path.insert(0,str(ROOT/'.analysis_libs'));sys.path.insert(0,str(ROOT/'.beijing_data_libs'))
    import numpy as np
    import pandas as pd
    selection=json.loads(SELECTION.read_text(encoding='utf-8'))
    assert selection['task']=='buffered_month_interpolation' and selection['target']=='CPM'
    assert selection['spec']=='conditional_O3' and selection['information_set']=='shared39'
    choice=selection['choice'];assert choice['policy']=='uniform' and choice['seed']==20261116
    assert len(selection['features'])==len(set(selection['features']))==110
    protocol_path=Path(selection['parent_protocol_path']);protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    assert sha(protocol_path)==selection['parent_protocol_sha256']
    assert protocol['signature']=='98d40b1d9d6aa98daeedcfb7303d23cdbb4a94a89376ec1e6afe8fe4e743363b'
    assert sha(protocol['source_path'])==selection['source_sha256']==protocol['source_sha256']
    assert sha(ROOT/'analysis/beijing_blocked_interpolation_v3.py')==protocol['producer_script_sha256']
    details_path=Path(selection['selection_details_path'])
    assert sha(details_path)==selection['selection_details_sha256']
    details=json.loads(details_path.read_text(encoding='utf-8'))
    assert details['uses_outer_errors'] is False and details['scored_round_contributors']==15
    assert len(details['inner_folds'])==15 and len({tuple(v) for v in details['inner_folds']})==15
    assert set(tuple(v) for v in details['inner_folds'])=={(o,i) for o in range(5) for i in range(3)}
    assert len(details['curves_sources'])==45
    oracle=pd.read_csv(ROOT/'outputs/beijing_optimization_20261117/methods_review/独立月块日历与逐键指纹.csv')
    oracle=oracle.loc[(oracle.cohort=='paired')&oracle.inner_fold.ge(0)]
    pool=protocol['candidate_catalog'];means=[];score_rows=[];source_hashes=[]
    budget=int(details['budget'])
    assert budget in [1000,2000,4000]
    for candidate in pool:
        sources=[s for s in details['curves_sources'] if s['candidate']==candidate['id']]
        assert len(sources)==15 and {(s['fold_id'],s['inner_id']) for s in sources}=={(o,i) for o in range(5) for i in range(3)}
        per=[]
        for record in sources:
            path=Path(record['path']);seal_path=path.parent/'complete.json'
            assert sha(path)==record['sha256'] and sha(seal_path)==record['seal_sha256']
            seal=json.loads(seal_path.read_text(encoding='utf-8'))
            assert seal['signature']==protocol['signature'] and seal['candidate']==candidate and seal['budget']==budget
            assert seal['context']==selection['context'] and seal['parameters']==protocol['parameters_by_candidate'][candidate['id']]
            expected=oracle.loc[(oracle.outer_fold==record['fold_id'])&(oracle.inner_fold==record['inner_id'])]
            assert len(expected)==1;expected=expected.iloc[0]
            assert seal['train_rows_sha256']==expected.train_source_rows_sha256
            assert seal['validation_rows_sha256']==expected.validation_source_rows_sha256
            assert seal['n_train']==expected.n_train and seal['n_validation']==expected.n_validation
            with np.load(path) as array:curve=array['RMSE'].copy()
            assert curve.shape==(budget,) and np.isfinite(curve).all();per.append(curve)
            source_hashes.append(record)
        mean=np.mean(np.stack(per),axis=0);index=int(np.argmin(mean));means.append(mean)
        score_rows.append({**candidate,'rounds':index+1,'score':float(mean[index])})
    winner=sorted(score_rows,key=lambda s:(s['score'],s['order'],s['rounds']))[0]
    for field in ['depth','child','rounds','policy']:assert choice[field]==winner[field]
    assert selection['parameters']==protocol['parameters_by_candidate'][winner['id']]
    np.testing.assert_allclose(details['choice']['score'],winner['score'],rtol=1e-14,atol=1e-14)
    with np.load(details_path.parent/'candidate_mean_curves.npz') as curves:
        np.testing.assert_array_equal(curves['candidate_ids'],np.asarray([c['id'] for c in pool]))
        np.testing.assert_array_equal(curves['contributors'],np.full(budget,15,dtype=np.int16))
        np.testing.assert_allclose(curves['RMSE'],np.stack(means),rtol=1e-14,atol=1e-14)
    if choice['rounds']>=budget-50:assert budget==4000
    body={'status':'passed','selection_path':str(SELECTION),'selection_sha256':sha(SELECTION),
        'parent_protocol_sha256':sha(protocol_path),'parent_signature':protocol['signature'],
        'choice':choice,'recomputed_winner':winner,'actual_inner_curves_verified':45,
        'contributors_at_every_round':15,'common_budget':budget,'source_row_hashes_match_independent_oracle':True,
        'source_sha256':protocol['source_sha256'],'selection_origin':selection['selection_origin'],
        'outer_prediction_files_read':0,'model_fits':0,'auditor_launcher_sha256':sha(__file__),
        'curve_sources':source_hashes}
    save(OUT/'selection_prelaunch_audit.json',body)
    return body

def execute():
    OUT.mkdir(parents=True,exist_ok=True)
    while not SELECTION.exists():
        save(OUT/'launch_status.json',{'stage':'waiting_for_real_conditional_full_fit_selection',
            'selection_path':str(SELECTION),'free_RAM_GiB':free_gib(),'model_fits_started_by_launcher':False})
        time.sleep(20)
    require_ram('waiting_before_independent_selection_audit')
    checked=audit_real_selection()
    print('REAL_FULL_FIT_SELECTION_AUDITED',json.dumps(checked['choice']),flush=True)
    generic=ROOT/'analysis/beijing_model_bootstrap_adapter_v3.py'
    # First freeze its actual source/weights/reference on CPU, no training.
    call_logged([sys.executable,str(generic),'--selection-json',str(SELECTION)])
    require_ram('waiting_before_single_generic_bootstrap_launch')
    save(OUT/'launch_status.json',{'stage':'running_single_new_generic_bootstrap',
        'selection_sha256':checked['selection_sha256'],'choice':checked['choice'],'free_RAM_GiB':free_gib(),
        'GPU_scheduling':'existing shared gpu_lock per fit/explanation','additional_regime_model_fits':0})
    print('START_UNIQUE_GENERIC_BOOTSTRAP',flush=True)
    call_logged([sys.executable,str(generic),'--selection-json',str(SELECTION),'--run'])
    print('NEW_GENERIC100_AUDITED; START_FIXED_REGIME_POSTPROCESSING',flush=True)
    require_ram('waiting_before_CPU_regime_postprocessing')
    call_logged([sys.executable,str(ROOT/'analysis/beijing_regime_thresholds_v3.py'),'--run'])
    save(OUT/'launch_status.json',{'stage':'new100_and_regime_postprocessing_completed_and_audited',
        'selection_sha256':checked['selection_sha256'],'choice':checked['choice'],
        'new100_actual_refits':100,'additional_regime_model_fits':0,'MATLAB_render_started':False})
    print('BOOTSTRAP_AND_FIXED_REGIME_PIPELINE_COMPLETE',flush=True)

def main():
    import msvcrt
    sys.stdout.reconfigure(encoding='utf-8')
    LOCK.parent.mkdir(parents=True,exist_ok=True)
    with LOCK.open('a+b') as handle:
        if handle.seek(0,2)==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('Another retrospective bootstrap launcher already owns the unique launch lock')
        try:execute()
        except BaseException as exc:
            save(OUT/'launch_failure.json',{'status':'failed','exception':repr(exc),'launcher_sha256':sha(__file__)})
            raise
        finally:
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)

if __name__=='__main__':main()
