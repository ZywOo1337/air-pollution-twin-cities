"""Root's explicit finite48 scheduling and observed producer-exit receipt."""
from pathlib import Path
import ctypes,hashlib,json,os,subprocess,sys,time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/beijing_refinement_20261118/paired_chemistry_models'
SIGNATURE='b3c533248ac20824a8dd8c4f149ac89be8e8f902f3043de6391f73af95bbd9f0'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def ram():
    if os.name!='nt':return 100.
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(k,ctypes.c_ulonglong) for k in ['total','avail','page','pageavail','virtual','virtualavail','extended']]]
    m=M();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.avail/1024**3
def main():
    p=read(OUT/'protocol.json');gate=OUT/'independent_preflight_audit.json';q=read(gate)
    assert p['signature']==q['protocol_signature']==SIGNATURE and q['status']=='passed'
    assert q['protocol_sha256']==sha(OUT/'protocol.json')
    producer=ROOT/'analysis/beijing_paired_chemistry_v5.py'
    assert q['producer_sha256']==p['producer_sha256']==sha(producer)
    authorization={'status':'explicitly_scheduled_by_root','signature':SIGNATURE,
        'scope':'Only48 actual outer fits, four common-cohort information sets, fixed12 A configurations, ZERO new hyperparameter search',
        'reason':'New independently verified joint-high underprediction motivates the O3 and chemical-background information comparison',
        'same_day_conditional_estimation_not_weather_only_explanation_or_future_forecast':True,
        'protocol_sha256':sha(OUT/'protocol.json'),'preflight_sha256':sha(gate),
        'producer_sha256':sha(producer),'root_wrapper_sha256':sha(__file__),
        'scheduled_utc':datetime.now(timezone.utc).isoformat()}
    save(OUT/'root_run_authorization.json',authorization)
    while ram()<3.5:
        print('PAIRED48_STDLIB_RAM_WAIT',round(ram(),3),flush=True);time.sleep(20)
    assert sha(gate)==authorization['preflight_sha256']
    log=ROOT/'tmp/beijing_paired_chemistry_v5_training.log'
    print('PAIRED48_ACTUAL_START',datetime.now(timezone.utc).isoformat(),flush=True)
    with log.open('w',encoding='utf-8') as stream:
        r=subprocess.run([sys.executable,'-X','utf8','-u',str(producer),'--run','--scheduled-by-parent',
            '--preflight',str(gate),'--tasks','forward','historical'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert r.returncode==0,(r.returncode,str(log))
    completed=read(OUT/'training_complete.json')
    assert completed['status']=='complete' and completed['signature']==SIGNATURE and completed['actual_outer_fits']==48 and completed['actual_inner_fits']==0
    save(OUT/'training_process_exited.json',{'status':'exited_successfully','exit_code':r.returncode,
        'signature':SIGNATURE,'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':sha(producer),
        'training_complete_sha256':sha(OUT/'training_complete.json'),
        'observed_exit_utc':datetime.now(timezone.utc).isoformat(),'root_wrapper_sha256':sha(__file__)})
    print('PAIRED48_ACTUAL_FINISHED',datetime.now(timezone.utc).isoformat(),flush=True)
if __name__=='__main__':main()
