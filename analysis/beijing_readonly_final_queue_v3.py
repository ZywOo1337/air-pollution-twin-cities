"""Standard-library-only queue; heavy independent audits run once, serially."""
from pathlib import Path
import sys,json,time,subprocess,os,ctypes
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/beijing_optimization_20261117'
BLOCK=BASE/'blocked_interpolation'
LOG=BLOCK/'evaluation'
REPORTS=BLOCK/'completed_context_reports'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def wait_passed(path):
    while not Path(path).exists():time.sleep(30)
    assert read(path)['status'] in ['passed','complete']
def available_gib():
    if os.name!='nt':return 100.
    class MemoryStatus(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
            ('total_phys',ctypes.c_ulonglong),('avail_phys',ctypes.c_ulonglong),
            ('total_page',ctypes.c_ulonglong),('avail_page',ctypes.c_ulonglong),
            ('total_virtual',ctypes.c_ulonglong),('avail_virtual',ctypes.c_ulonglong),
            ('avail_extended',ctypes.c_ulonglong)]
    m=MemoryStatus();m.length=ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail_phys/(1024**3)
def run_once(name,args):
    # Allow the model/Bootstrap workers to finish instead of competing for RAM.
    while available_gib()<3.0:time.sleep(30)
    path=LOG/(name+'_final_once.log')
    print('RUNNING_READONLY_ONCE',name,'available_GiB',available_gib(),flush=True)
    with path.open('w',encoding='utf-8') as stream:
        result=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert result.returncode==0,(name,result.returncode,str(path))
    print('READONLY_ONCE_FINISHED',name,flush=True)

if __name__=='__main__':
    print('WAITING_STDLIB_FOR_FORMAL_BLOCKED_GATE',flush=True)
    wait_passed(BLOCK/'evaluation/independent_evaluation_complete.json')
    run_once('measurement_policy',['analysis/beijing_measurement_policy_evaluation_v3.py'])
    print('WAITING_STDLIB_FOR_FINAL_SHAP_GATE',flush=True)
    wait_passed(BASE/'retrospective_explanations/complete.json')
    run_once('attribution_audit',['analysis/beijing_retrospective_attribution_audit_v3.py'])
    policy=read(REPORTS/'independent_measurement_policy_evaluation_status.json')
    attribution=read(REPORTS/'independent_attribution_audit_status.json')
    assert policy['formal_forward'] and policy['formal_historical']
    assert attribution['all_weather_contexts_complete']
    save(LOG/'read_only_postprocessing_final_queue_complete.json',{'status':'passed',
        'single_run_stages_serial':True,'no_model_fitting_or_GPU_started':True,
        'all_7_SHAP_attribution_contexts_audited':True,'both_tasks_policy_period_metrics_complete':True})
    print('READONLY_FINAL_QUEUE_COMPLETE',flush=True)
