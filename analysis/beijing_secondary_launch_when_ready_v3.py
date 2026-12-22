"""Unique queued launch of the already-frozen forward matched controls.

The process may coexist with the bootstrap watcher; all CUDA work uses the
same existing gpu_lock, so fitting/explanation operations are serialized.
"""
from pathlib import Path
import sys,json,time,subprocess,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from beijing_bootstrap_launch_when_ready_v3 import sha,save,free_gib
MAIN=ROOT/'outputs/beijing_optimization_20261117/modeling'
OUT=ROOT/'outputs/beijing_optimization_20261117/secondary_controls'
LOCK=ROOT/'tmp/beijing_secondary_controls_launch.lock'

def require_ram(stage):
    while free_gib()<1.0:
        save(OUT/'launch_status.json',{'stage':stage,'reason':'waiting_for_at_least_1GiB_available_physical_RAM',
            'free_RAM_GiB':free_gib(),'primary_complete':(MAIN/'complete.json').exists()})
        time.sleep(20)

def call_logged(arguments):
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1')
    with (OUT/'execution.log').open('a',encoding='utf-8') as log:
        with subprocess.Popen(arguments,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf-8',errors='replace',env=env) as process:
            for line in process.stdout:
                log.write(line);log.flush();sys.stdout.write(line);sys.stdout.flush()
            code=process.wait()
            if code:raise subprocess.CalledProcessError(code,arguments)

def execute():
    OUT.mkdir(parents=True,exist_ok=True)
    while not (MAIN/'complete.json').exists():
        save(OUT/'launch_status.json',{'stage':'waiting_for_complete_frozen_forward_modeling',
            'primary_path':str(MAIN),'free_RAM_GiB':free_gib(),'supplementary_fits_started':False})
        time.sleep(20)
    original=json.loads((MAIN/'protocol.json').read_text(encoding='utf-8'))
    completed=json.loads((MAIN/'complete.json').read_text(encoding='utf-8'))
    secondary=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert completed['status']=='complete' and completed['signature']==original['signature']
    assert sha(MAIN/'protocol.json')==secondary['primary_protocol_sha256']
    assert original['signature']==secondary['primary_protocol_signature']
    assert sha(ROOT/'analysis/beijing_optimization_training_v2.py')==secondary['primary_trainer_sha256']
    program=ROOT/'analysis/beijing_secondary_controls_v2.py'
    assert sha(program)==secondary['producer_sha256']
    require_ram('waiting_before_secondary_CPU_plan')
    print('FORWARD_COMPLETE; FREEZE_SECONDARY_SELECTED_CONFIGURATIONS',flush=True)
    call_logged([sys.executable,str(program),'--plan-only'])
    plan=json.loads((OUT/'frozen_plan.json').read_text(encoding='utf-8'))
    assert plan['protocol_signature']==secondary['signature'] and plan['requested_routes']==112
    require_ram('waiting_before_single_secondary_GPU_launch')
    save(OUT/'launch_status.json',{'stage':'running_single_secondary_controls',
        'primary_complete_sha256':sha(MAIN/'complete.json'),'frozen_plan_signature':plan['signature'],
        'requested_routes':112,'distinct_fitting_configurations':plan['distinct_fit_configurations'],
        'launcher_sha256':sha(__file__),'free_RAM_GiB':free_gib(),
        'GPU_scheduling':'same shared gpu_lock as forward, blocked, bootstrap and explanations; no concurrent CUDA operations',
        'selection_repeated':False})
    print('START_UNIQUE_SECONDARY_CONTROLS',112,plan['distinct_fit_configurations'],flush=True)
    call_logged([sys.executable,str(program),'--run'])
    done=json.loads((OUT/'complete.json').read_text(encoding='utf-8'))
    assert done['status']=='complete' and done['protocol_signature']==secondary['signature']
    assert done['frozen_plan_signature']==plan['signature']
    save(OUT/'launch_status.json',{'stage':'secondary_controls_complete','completion_sha256':sha(OUT/'complete.json'),
        'requested_model_routes':done['requested_model_routes'],'distinct_fitted_models':done['distinct_fitted_models'],
        'extra_seed_reselection':False,'launcher_sha256':sha(__file__)})
    print('SECONDARY_MATCHED_CONTROLS_COMPLETE',flush=True)

def main():
    import msvcrt
    sys.stdout.reconfigure(encoding='utf-8');LOCK.parent.mkdir(parents=True,exist_ok=True)
    with LOCK.open('a+b') as handle:
        if handle.seek(0,2)==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('Another secondary-control launcher already owns the unique launch lock')
        try:execute()
        except BaseException as exc:
            save(OUT/'launch_failure.json',{'status':'failed','exception':repr(exc),'launcher_sha256':sha(__file__)})
            raise
        finally:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)

if __name__=='__main__':main()
