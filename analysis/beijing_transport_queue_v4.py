"""Explicit root scheduling; standard-library wait until A/B training finishes."""
from pathlib import Path
import json, sys, time, subprocess, hashlib, ctypes, os
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/beijing_refinement_20261118'
PARENT_SIGNATURE = '9b1ae8a9d22497a9b83a1261b13852a3978b394548626fcc2553d65f721b24fb'
C_SIGNATURE = 'd56a9dd2592326a1fad87f55db57b7a981fe2882af3b066e9904f3d811fe392c'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def available_gib():
    if os.name != 'nt':
        return 100.
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
            *[(k, ctypes.c_ulonglong) for k in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    info = Memory(); info.length = ctypes.sizeof(info)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info))
    return info.available / 1024**3

def main():
    directory = OUT / 'transport_models'
    plan = read(directory / 'protocol.json')
    assert plan['signature'] == C_SIGNATURE
    assert sha(ROOT / 'analysis/beijing_transport_models_v4.py') == plan['producer_sha256']
    producer_gate = directory / 'independent_preflight_audit.json'
    asset_gate = OUT / 'transport_features/independent_asset_audit.json'
    assert read(producer_gate)['status'] == read(asset_gate)['status'] == 'passed'
    assert read(producer_gate)['protocol_signature'] == C_SIGNATURE
    authorization = {'status':'explicitly_scheduled_by_root', 'scheduled_utc':datetime.now(timezone.utc).isoformat(),
        'C_protocol_signature':C_SIGNATURE, 'A_B_protocol_signature':PARENT_SIGNATURE,
        'queue_script_sha256':sha(__file__),
        'root_authorized_scope':'Both predeclared C matched/nested routes, 7 forward and 5 historical outer folds, no additional selection routes',
        'start_condition':'All A/B actual training complete with observed successful process exit and RAM >=3.5 GiB; independent C producer and asset gates passed',
        'independent_producer_gate_sha256':sha(producer_gate), 'independent_asset_gate_sha256':sha(asset_gate)}
    (directory / 'root_queue_authorization.json').write_text(json.dumps(authorization,ensure_ascii=False,indent=2),encoding='utf-8')
    while not all((OUT / name).exists() for name in ['training_complete.json','training_process_exited.json']) or available_gib() < 3.5:
        print('C_SCHEDULED_WAITING_FOR_AB_TRAINING',round(available_gib(),3),flush=True)
        time.sleep(30)
    assert read(OUT / 'training_complete.json')['signature'] == PARENT_SIGNATURE
    assert read(OUT / 'training_complete.json')['actual_outer_fits'] == 24
    parent_plan=read(OUT/'protocol.json');parent_exit=read(OUT/'training_process_exited.json')
    assert parent_plan['signature']==PARENT_SIGNATURE
    assert parent_exit['status']=='exited_successfully' and parent_exit['exit_code']==0
    assert parent_exit['signature']==PARENT_SIGNATURE
    assert parent_exit['protocol_sha256']==sha(OUT/'protocol.json')
    assert parent_exit['producer_sha256']==parent_plan['producer_sha256']==sha(ROOT/'analysis/beijing_refinement_v4.py')
    assert parent_exit['training_complete_sha256']==sha(OUT/'training_complete.json')
    assert sha(producer_gate)==authorization['independent_producer_gate_sha256']
    assert sha(asset_gate)==authorization['independent_asset_gate_sha256']
    assert sha(ROOT/'analysis/beijing_transport_models_v4.py')==plan['producer_sha256']
    log = ROOT / 'tmp/beijing_transport_models_v4_training.log'
    command = [sys.executable,'-X','utf8','-u',str(ROOT / 'analysis/beijing_transport_models_v4.py'),
        '--run','--scheduled-by-parent','--review-qa',str(producer_gate),'--asset-qa',str(asset_gate),
        '--tasks','forward','historical']
    print('C_ACTUAL_TRAINING_START',datetime.now(timezone.utc).isoformat(),flush=True)
    with log.open('w',encoding='utf-8') as stream:
        run = subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert run.returncode == 0,(run.returncode,str(log))
    complete = read(directory / 'training_complete.json')
    assert complete['status'] == 'complete' and complete['signature'] == C_SIGNATURE
    assert complete['actual_outer_fits'] == 24
    marker={'status':'exited_successfully','signature':C_SIGNATURE,'exit_code':run.returncode,
        'protocol_sha256':sha(directory/'protocol.json'),'producer_sha256':plan['producer_sha256'],
        'training_complete_sha256':sha(directory/'training_complete.json'),
        'observed_exit_utc':datetime.now(timezone.utc).isoformat(),'queue_script_sha256':sha(__file__)}
    (directory/'training_process_exited.json').write_text(json.dumps(marker,ensure_ascii=False,indent=2),encoding='utf-8')
    print('C_ACTUAL_TRAINING_COMPLETE',datetime.now(timezone.utc).isoformat(),flush=True)

if __name__ == '__main__':
    main()
