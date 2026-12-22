"""Continue actual dependent postprocessing after sealed producer stages."""
from pathlib import Path
import sys,json,time,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/beijing_optimization_20261117'
LOG=OUT/'finalization';LOG.mkdir(parents=True,exist_ok=True)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(name,script):
    path=ROOT/'analysis'/script
    before=sha(path)
    with (LOG/(name+'.log')).open('w',encoding='utf-8') as handle:
        completed=subprocess.run([sys.executable,'-X','utf8','-u',str(path)],cwd=ROOT,
                                 stdout=handle,stderr=subprocess.STDOUT)
    assert completed.returncode==0,(name,completed.returncode)
    assert sha(path)==before
    record={'stage':name,'status':'complete','script_sha256':before}
    (LOG/(name+'.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FINALIZATION_STAGE',name,flush=True)

def main():
    stages=set()
    while True:
        if 'full_models_first_pass' not in stages and (OUT/'blocked_interpolation/complete.json').exists():
            run('full_models_first_pass','beijing_historical_full_models_v3.py')
            stages.add('full_models_first_pass')
        if (OUT/'retrospective_explanations/complete.json').exists():
            for name,script in [('class_sampling_stability','beijing_retrospective_attribution_stability_v3.py'),
                                ('observation_locked_case_validation','beijing_retrospective_cases_v3.py')]:
                if name not in stages:
                    run(name,script);stages.add(name)
        if 'full_models_including_conditional' not in stages and 'full_models_first_pass' in stages and (OUT/'retrospective_bootstrap/baseline/complete.json').exists():
            run('full_models_including_conditional','beijing_historical_full_models_v3.py')
            final=json.loads((OUT/'historical_full_models/complete.json').read_text(encoding='utf-8'))
            assert final['status']=='complete' and final['n_contexts_completed']==9
            stages.add('full_models_including_conditional')
        if len(stages)==4:break
        time.sleep(20)
    (LOG/'complete.json').write_text(json.dumps({'status':'complete','stages':sorted(stages),
        'includes_actual_full_models':9,'producer_sha256':sha(__file__)},indent=2),encoding='utf-8')

if __name__=='__main__':main()
