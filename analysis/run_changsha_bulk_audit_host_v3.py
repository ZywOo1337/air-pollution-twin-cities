"""Independent current-task host for the reviewed, all-row Exact-SHAP auditor."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/changsha_optimization_20261112'
STATE = OUT/'独立宿主运行'
AUDIT = ROOT/'analysis/evaluate_changsha_optimization_v3_bulk.py'
AMENDMENT = OUT/'独立评价/批处理等价执行修订_20261113.json'
DONE = OUT/'独立评价/独立评价计算元数据_v3.json'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def now():
    return datetime.now().astimezone().isoformat()

def save(value):
    value['updated_at'] = now()
    temporary = STATE/'批处理审计接续状态.tmp'
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, STATE/'批处理审计接续状态.json')

def main():
    amendment = json.loads(AMENDMENT.read_text(encoding='utf-8'))
    assert amendment['review_status'] == 'PASS'
    assert amendment['active_evaluator_sha256'] == sha(AUDIT)
    assert amendment['legacy_evaluator_sha256'] == sha(ROOT/'analysis/evaluate_changsha_optimization_v3.py')
    assert not DONE.exists(), 'Do not rerun a completed final audit.'
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    stdout = STATE/f'bulk_全量精确审计日志_{stamp}.txt'
    stderr = STATE/f'bulk_全量精确审计错误_{stamp}.txt'
    python = Path(sys.executable).with_name('python.exe')
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(ROOT/'.analysis_libs')+';'+str(ROOT/'.optimization_libs_20261112')
    environment['PYTHONIOENCODING'] = 'utf-8'
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
        environment[key] = '1'
    with stdout.open('w', encoding='utf-8') as log, stderr.open('w', encoding='utf-8') as errors:
        proc = subprocess.Popen([str(python),'-X','utf8','-B',str(AUDIT),'--watch-complete'],
            cwd=ROOT,env=environment,stdout=log,stderr=errors,creationflags=subprocess.CREATE_NO_WINDOW)
        state = {'supervisor_PID': os.getpid(),'auditor_PID': proc.pid,'status':'running',
                 'started_at':now(),'stdout':str(stdout),'stderr':str(stderr),
                 'amendment':str(AMENDMENT),'amendment_sha256':sha(AMENDMENT),
                 'active_evaluator_sha256':sha(AUDIT),
                 'stopped_legacy_auditor_PID':amendment['stopped_legacy_auditor_PID'],
                 'scope':'all-row native Exact SHAP, same science; batching execution revision only'}
        save(state)
        while proc.poll() is None:
            time.sleep(15)
            save(state)
        state['exit_code'] = proc.returncode
        state['status'] = 'complete' if proc.returncode == 0 and DONE.exists() else 'failed'
        state['ended_at'] = now()
        if DONE.exists():state['final_metadata_sha256'] = sha(DONE)
        save(state)

if __name__ == '__main__':
    main()
