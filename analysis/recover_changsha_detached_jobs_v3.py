"""Repair execution-only failures without disturbing any live scientific owner."""
from pathlib import Path
import datetime
import json
import msvcrt
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/changsha_optimization_20261112'
RUN=BASE/'独立宿主运行';PYTHON=Path(sys.executable).with_name('python.exe')


def main():
    lock=(RUN/'recovery.lock').open('a+b');lock.write(b'1');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    env['PYTHONPATH']=str(ROOT/'.analysis_libs')+os.pathsep+str(ROOT/'.optimization_libs_20261112')
    for field in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[field]='1'
    tag=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    settings=[('CB_O3_early','run_changsha_catboost_partition_v3.py',['--worker','O3_early'],BASE/'CatBoost对照/O3_early_分片完成.json'),
              ('main_figures','plot_changsha_optimization_v3.py',['--wait-for-final'],BASE/'论文图_v3/论文图_v3_总元数据.json')]
    jobs=[]
    for name,script,args,done in settings:
        out=RUN/(name+'_恢复日志_'+tag+'.txt');err=RUN/(name+'_恢复错误_'+tag+'.txt')
        handles=[out.open('w',encoding='utf-8'),err.open('w',encoding='utf-8')]
        process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(ROOT/'analysis'/script),*args],cwd=ROOT,env=env,
                                  stdout=handles[0],stderr=handles[1],creationflags=subprocess.CREATE_NO_WINDOW)
        jobs.append({'name':name,'PID':process.pid,'process':process,'handles':handles,'status':'running','stdout':str(out),'stderr':str(err),'done':str(done)})
    while True:
        for job in jobs:
            if job['status']=='running':
                code=job['process'].poll()
                if code is not None:
                    job['exit_code']=code;job['status']='complete' if code==0 and Path(job['done']).exists() else 'failed'
                    for handle in job['handles']:handle.close()
        state={'recovery_supervisor_PID':os.getpid(),'scope':'Only the two previously failed execution jobs; no other owners changed.',
               'updated_at':datetime.datetime.now().astimezone().isoformat(),
               'cache_recovery':'One NUL inner checkpoint and sibling artifacts preserved before same-parameter recomputation.',
               'figure_recovery':'Explicit workspace PYTHONPATH for matplotlib; plotting/scientific source unchanged.',
               'jobs':[{k:v for k,v in job.items() if k not in ['process','handles']} for job in jobs]}
        temp=RUN/'恢复运行状态.json.tmp';temp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(RUN/'恢复运行状态.json')
        if all(job['status']!='running' for job in jobs):break
        time.sleep(15)


if __name__=='__main__':main()
