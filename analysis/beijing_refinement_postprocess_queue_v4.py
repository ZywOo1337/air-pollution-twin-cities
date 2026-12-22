"""After all model reviews: four-state diagnostics and explicit A explanations."""
from pathlib import Path
import ctypes, hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/beijing_refinement_20261118'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def available_gib():
    if os.name!='nt':return 100.
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
            *[(k,ctypes.c_ulonglong) for k in ['total','available','page','page_available','virtual','virtual_available','extended']]]
    s=Memory();s.length=ctypes.sizeof(s)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.available/1024**3

def verify_review(parent):
    p=read(parent/'protocol.json');r=read(parent/'evaluation/complete.json')
    assert r['status']=='passed' and r['signature']==p['signature'] and r['sequential_children_exited'] is True
    for task in ['forward','historical']:
        path=parent/'evaluation'/task/'independent_evaluation_complete.json'
        assert sha(path)==r['task_reports'][task]
        report=read(path)
        assert report['status']=='passed' and report['signature']==p['signature']
        assert report['protocol_sha256']==sha(parent/'protocol.json') and report['producer_sha256']==p['producer_sha256']

def main():
    selected=OUT/'explanations/A_leafwise'
    review=OUT/'evaluation/historical/independent_evaluation_complete.json'
    assert read(review)['status']=='passed'
    save(OUT/'postprocess_root_authorization.json',{
        'status':'explicitly_scheduled_by_root','scheduled_utc':datetime.now(timezone.utc).isoformat(),
        'route':'A_leafwise','model_historical_review_sha256':sha(review),
        'explanation_protocol_signature':read(selected/'protocol.json')['signature'],
        'selection_reason':'Retain the 39 original non-site predictors and original K-means labels for the common two-city SHAP information set; A improves historical RMSE under all7/14/28 date-block lengths. Forward gain remains small and uncertain. C/D are separately reported Beijing sensitivity routes.',
        'selection_stage':'A/B results inspected; C/D audited performance not yet inspected. This is an explicitly exploratory interpretation choice, not a claim of an untouched model selection test.',
        'scope':'Only registered four-state descriptive diagnostics and exact full-OOF A TreeSHAP; no new model fit, no new clustering, no threshold bootstrap',
        'queue_script_sha256':sha(__file__)})
    parents=[OUT,OUT/'transport_models',OUT/'positive_trend_models']
    while not all((parent/'evaluation/complete.json').exists() for parent in parents) or available_gib()<3.5:
        print('POSTPROCESS_STDLIB_WAIT_ALL_MODEL_REVIEWS',[(parent/'evaluation/complete.json').exists() for parent in parents],round(available_gib(),3),flush=True)
        time.sleep(30)
    for parent in parents:verify_review(parent)
    for name,arguments,destination,complete_name in [
        ('compound_diagnostics',['analysis/beijing_compound_diagnostics_v4.py','--run'],OUT/'compound_diagnostics','complete.json'),
        ('A_full_OOF_SHAP',['analysis/beijing_refinement_explanations_v4.py','--route','A_leafwise','--run','--scheduled-by-parent'],selected,'complete.json')]:
        log=ROOT/'tmp'/('beijing_refinement_'+name+'_actual.log')
        print('POSTPROCESS_ACTUAL_START',name,flush=True)
        with log.open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-X','utf8','-u',*arguments],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        assert result.returncode==0,(name,result.returncode,str(log))
        complete=read(destination/complete_name)
        assert complete['status'] in ['complete_descriptive_only','complete']
        if name=='A_full_OOF_SHAP':
            assert complete['route']=='A_leafwise' and complete['n_all_PM_OOF_rows']==118344
        save(destination/'postprocess_process_exited.json',{'status':'exited_successfully','exit_code':result.returncode,
            'signature':read(destination/'protocol.json')['signature'],
            'protocol_sha256':sha(destination/'protocol.json'),
            'complete_sha256':sha(destination/complete_name),
            'producer_sha256':sha(ROOT/arguments[0]),'observed_exit_utc':datetime.now(timezone.utc).isoformat(),
            'queue_script_sha256':sha(__file__)})
        print('POSTPROCESS_ACTUAL_FINISHED',name,flush=True)
    save(OUT/'postprocess_complete.json',{'status':'complete','sequential_children_exited':True,
        'no_new_model_fits':True,'explanation_route':'A_leafwise','explanation_rows':118344,
        'compound_diagnostics_complete_sha256':sha(OUT/'compound_diagnostics/complete.json'),
        'A_explanations_complete_sha256':sha(selected/'complete.json')})

if __name__=='__main__':main()
