"""Run disjoint fold replays while the sole evaluator prepares final scores."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/changsha_optimization_20261112/独立宿主运行'
AUDIT_STATE = OUT / '批处理审计接续状态.json'
STATE = OUT / '并行精确复核状态.json'
YEARS = (2020, 2021, 2022, 2023, 2024)


def write_state(jobs, status):
    data = {'supervisor_PID': os.getpid(), 'updated_at': datetime.now().astimezone().isoformat(),
            'status': status, 'training_fits': 0, 'final_score_writers_added': 0,
            'jobs': [{k: v for k, v in j.items() if k != 'proc'} for j in jobs]}
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(STATE)


def main():
    audit_state = json.loads(AUDIT_STATE.read_text(encoding='utf-8'))
    assert audit_state['status'] == 'running'
    assert not STATE.exists(), 'Parallel replay already owns these folds.'
    python = Path(sys.executable).with_name('python.exe')
    worker = ROOT / 'analysis/replay_changsha_catboost_fold_v3.py'
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = '1'
    jobs = []
    for year in YEARS:
        out_path = OUT / f'全量复核_CO3_{year}_{stamp}.txt'
        err_path = OUT / f'全量复核_CO3_{year}_{stamp}_错误.txt'
        with out_path.open('w', encoding='utf-8') as stdout, err_path.open('w', encoding='utf-8') as stderr:
            proc = subprocess.Popen([str(python), '-X', 'utf8', '-B', str(worker), 'CO3', str(year)],
                                    cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        jobs.append({'target': 'CO3', 'year': year, 'PID': proc.pid, 'proc': proc,
                     'stdout': str(out_path), 'stderr': str(err_path), 'status': 'running'})
    while True:
        for job in jobs:
            code = job['proc'].poll()
            if code is not None:
                job['exit_code'] = code
                job['status'] = 'complete' if code == 0 else 'failed'
        if all(j['status'] != 'running' for j in jobs):
            write_state(jobs, 'complete' if all(j['status'] == 'complete' for j in jobs) else 'failed')
            return
        write_state(jobs, 'running')
        time.sleep(10)


if __name__ == '__main__':
    main()
