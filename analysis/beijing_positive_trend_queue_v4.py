"""Root-authorized final finite family, after C's training and CPU review exit."""
from pathlib import Path
import argparse, ctypes, hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'outputs/beijing_refinement_20261118'
OUT = REF / 'positive_trend_models'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def available_gib():
    if os.name != 'nt':
        return 100.
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
            *[(name,ctypes.c_ulonglong) for name in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    state=Memory();state.length=ctypes.sizeof(state)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))
    return state.available/1024**3

def verify_audit(parent):
    protocol=read(parent/'protocol.json');report=read(parent/'evaluation/complete.json')
    assert report['status']=='passed' and report['sequential_children_exited'] is True
    assert report['signature']==protocol['signature']
    for task in ['forward','historical']:
        path=parent/'evaluation'/task/'independent_evaluation_complete.json'
        assert sha(path)==report['task_reports'][task]
        task_report=read(path)
        assert task_report['status']=='passed' and task_report['signature']==protocol['signature']
        assert task_report['protocol_sha256']==sha(parent/'protocol.json')
        assert task_report['producer_sha256']==protocol['producer_sha256']
        for filename,digest in task_report['outputs_sha256'].items():
            assert sha(path.parent/filename)==digest
    return report

def main(expected_signature):
    plan = read(OUT / 'protocol.json')
    gate = OUT / 'independent_preflight_audit.json'
    assert plan['signature'] == expected_signature
    assert sha(ROOT / 'analysis/beijing_positive_trend_v4.py') == plan['producer_sha256']
    audit = read(gate)
    assert audit['status'] == 'passed' and audit['protocol_signature'] == expected_signature
    assert audit['producer_sha256'] == plan['producer_sha256']
    assert audit['source_sha256'] == plan['source_sha256']
    authorization = {'status':'explicitly_scheduled_by_root',
        'scheduled_utc':datetime.now(timezone.utc).isoformat(), 'D_protocol_signature':expected_signature,
        'queue_script_sha256':sha(__file__),
        'preflight_sha256':sha(gate),'parent_authorized_scope':'Only six registered positive-trend candidates and 12 actual outer fits',
        'start_condition':'C24 training and both sequential CPU review children complete, A/B CPU review complete, available RAM>=3.5GiB',
        'exploratory_after_AB_external_errors_inspected':True}
    (OUT / 'root_queue_authorization.json').write_text(json.dumps(authorization,ensure_ascii=False,indent=2),encoding='utf-8')
    gates=[REF/'transport_models/training_complete.json',REF/'transport_models/evaluation/complete.json',
        REF/'evaluation/complete.json',REF/'transport_models/training_process_exited.json']
    while not all(path.exists() for path in gates) or available_gib()<3.5:
        print('D_SCHEDULED_STDLIB_WAIT_C_AND_AB',[path.exists() for path in gates],round(available_gib(),3),flush=True)
        time.sleep(30)
    assert read(gates[0])['status']=='complete' and read(gates[0])['actual_outer_fits']==24
    c_plan=read(REF/'transport_models/protocol.json');c_exit=read(gates[3])
    assert c_exit['status']=='exited_successfully' and c_exit['exit_code']==0
    assert c_exit['signature']==c_plan['signature']
    assert c_exit['protocol_sha256']==sha(REF/'transport_models/protocol.json')
    assert c_exit['producer_sha256']==c_plan['producer_sha256']==sha(ROOT/'analysis/beijing_transport_models_v4.py')
    assert c_exit['training_complete_sha256']==sha(gates[0])
    verify_audit(REF/'transport_models');verify_audit(REF)
    assert sha(gate)==authorization['preflight_sha256']
    assert sha(ROOT/'analysis/beijing_positive_trend_v4.py')==plan['producer_sha256']
    log=ROOT/'tmp/beijing_positive_trend_v4_training.log'
    command=[sys.executable,'-X','utf8','-u',str(ROOT/'analysis/beijing_positive_trend_v4.py'),
        '--run','--scheduled-by-parent','--preflight',str(gate),'--tasks','forward','historical']
    print('D_ACTUAL_TRAINING_START',datetime.now(timezone.utc).isoformat(),flush=True)
    with log.open('w',encoding='utf-8') as stream:
        result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert result.returncode==0,(result.returncode,str(log))
    completed=read(OUT/'training_complete.json')
    assert completed['signature']==expected_signature and completed['actual_outer_fits']==12
    marker={'status':'exited_successfully','signature':expected_signature,'exit_code':result.returncode,
        'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':plan['producer_sha256'],
        'training_complete_sha256':sha(OUT/'training_complete.json'),
        'observed_exit_utc':datetime.now(timezone.utc).isoformat(),'queue_script_sha256':sha(__file__)}
    (OUT/'training_process_exited.json').write_text(json.dumps(marker,ensure_ascii=False,indent=2),encoding='utf-8')
    print('D_ACTUAL_TRAINING_COMPLETE',datetime.now(timezone.utc).isoformat(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--expected-signature',required=True)
    main(parser.parse_args().expected_signature)
