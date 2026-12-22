"""Restore the pure CNY wait controller with its plotting dependency paths.

Execution-only helper. The original controller and every scientific script stay
unchanged; all science and continuation ordering remain owned by that controller.
"""
from pathlib import Path
import datetime
import hashlib
import json
import msvcrt
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/changsha_optimization_20261112'
RUN = BASE / '独立宿主运行'
STATE = RUN / 'CNY等待控制器环境修复状态.json'
PREFLIGHT = RUN / 'CNY等待控制器环境修复_替换前验证.json'
CONTROLLER = ROOT / 'analysis/run_changsha_cny_after_main_v3.py'
CONTROLLER_STATE = BASE / '春节消融/自动接续运行状态.json'
PYTHON = Path(sys.executable).with_name('python.exe')


def stamp():
    return datetime.datetime.now().astimezone().isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(value):
    temp = STATE.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(STATE)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / 'CNY等待控制器环境修复.lock').open('a+b')
    lock.seek(0)
    lock.write(b'1')
    lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    preflight = json.loads(PREFLIGHT.read_text(encoding='utf-8-sig'))
    assert preflight['replacement_authorized_by_root'] is True
    assert preflight['old_controller_PID'] == 37892
    assert preflight['old_state']['status'] == 'waiting_for_all14_main_folds'
    assert preflight['main_metadata_exists'] is False
    assert preflight['scientific_CNY_processes'] == []
    assert preflight['old_controller_stopped'] is True
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONPATH'] = os.pathsep.join([
        str(ROOT / '.analysis_libs'), str(ROOT / '.optimization_libs_20261112')])
    for field in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[field] = '1'
    tag = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    stdout = RUN / ('CNY_waiter_环境修复日志_' + tag + '.txt')
    stderr = RUN / ('CNY_waiter_环境修复错误_' + tag + '.txt')
    handles = [stdout.open('w', encoding='utf-8'), stderr.open('w', encoding='utf-8')]
    process = subprocess.Popen(
        [str(PYTHON), '-X', 'utf8', '-B', str(CONTROLLER)],
        cwd=ROOT, env=env, stdout=handles[0], stderr=handles[1],
        creationflags=subprocess.CREATE_NO_WINDOW)
    state = {
        'supervisor_PID': os.getpid(), 'controller_PID': process.pid,
        'replaced_waiting_controller_PID': 37892,
        'started_at': stamp(), 'status': 'running',
        'scope': 'Only the verified pure waiting CNY controller was replaced; no live fit was stopped.',
        'independent_host': 'WMI-created pythonw; original controller with CREATE_NO_WINDOW',
        'PYTHONPATH': env['PYTHONPATH'], 'stdout': str(stdout), 'stderr': str(stderr),
        'preflight': str(PREFLIGHT), 'preflight_sha256': sha(PREFLIGHT),
        'original_controller_script_sha256': sha(CONTROLLER),
        'scientific_scripts_changed': False,
    }
    while True:
        code = process.poll()
        state['updated_at'] = stamp()
        if CONTROLLER_STATE.exists():
            state['controller_state'] = json.loads(CONTROLLER_STATE.read_text(encoding='utf-8-sig'))
        if code is not None:
            state['exit_code'] = code
            state['status'] = 'complete' if code == 0 and state.get('controller_state', {}).get('status') == 'complete' else 'failed'
            state['ended_at'] = stamp()
        publish(state)
        if code is not None:
            for handle in handles:
                handle.close()
            break
        time.sleep(15)


if __name__ == '__main__':
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'CNY等待控制器环境修复_宿主错误.txt').open('a', encoding='utf-8') as errors:
        sys.stderr = errors
        try:
            main()
        except Exception:
            traceback.print_exc()
            errors.flush()
            raise
