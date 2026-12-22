"""Current experiment supervisor, hosted independently of the chat process tree.

No scheduling service and no changes to model code. All fits retain the frozen
scientific implementation; this only owns disjoint process execution/logs.
"""
import datetime
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/changsha_optimization_20261112'
RUN=BASE/'独立宿主运行'
PYTHON=Path(sys.executable).with_name('python.exe')


def stamp():return datetime.datetime.now().astimezone().isoformat()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'current_task.lock').open('a+b');lock.seek(0);lock.write(b'1');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    os.environ['PYTHONIOENCODING']='utf-8'
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
    tag=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    jobs=[]
    def add(name,script,args,folder,done,deps=()):
        jobs.append({'name':name,'script':script,'args':args,'folder':BASE/folder,'done':BASE/done,
                     'deps':[BASE/d for d in deps],'prerequisites':[],'status':'pending','process':None})
    main_done='模型训练/优化训练计算元数据.json';cb_done='CatBoost对照/CatBoost计算元数据.json'
    core_done='独立评价/独立评价计算元数据_v3.json'
    ridge_done='独立评价/同输入Ridge49补充/Ridge49补充评价计算元数据.json'
    cny_done='春节消融/自动接续运行状态.json';fig_done='论文图_v3/论文图_v3_总元数据.json'
    add('main','train_changsha_weather_optimization_v3.py',['--threads','4','--workers','2'],'模型训练',main_done)
    for worker in ['PM_all','O3_early','O3_late']:
        add('CB_'+worker,'run_changsha_catboost_partition_v3.py',['--worker',worker],'CatBoost对照',f'CatBoost对照/{worker}_分片完成.json')
    add('CB_aggregate','run_changsha_catboost_partition_v3.py',['--aggregate-only'],'CatBoost对照',cb_done)
    add('CNY_controller','run_changsha_cny_after_main_v3.py',[],'春节消融',cny_done)
    add('independent_audit','evaluate_changsha_optimization_v3.py',['--watch-complete'],'独立评价',core_done)
    add('Ridge_supplement','evaluate_changsha_ridge49_supplement_v3.py',['--watch-complete'],'独立评价/同输入Ridge49补充',ridge_done)
    add('main_figures','plot_changsha_optimization_v3.py',['--wait-for-final'],'论文图_v3',fig_done)
    add('CB_special_audit','audit_changsha_catboost_v3.py',[],'CatBoost对照','CatBoost对照/独立数值核验.json',[cb_done])
    add('CNY_special_audit','audit_changsha_cny_fixed_routes_v3.py',[],'春节消融','春节消融/独立真实产物QA_20261113.json',
        ['春节消融/春节固定选择消融计算元数据.json'])
    add('budget_diagnostic','diagnose_changsha_boosting_budget_v3.py',[],'独立评价','独立评价/主模型预算诊断元数据_v3.json',[main_done])
    add('audit_summary','report_changsha_optimization_audit_v3.py',[],'独立评价','独立评价/最终独立统计汇总_含Ridge49.md',[core_done,ridge_done])
    jobs[-1]['prerequisites']=['budget_diagnostic']
    add('advisor_tables','report_changsha_optimization_v3.py',[],'导师结果_v3','导师结果_v3/长沙优化结果说明.md',[core_done,ridge_done,fig_done])
    started=stamp()
    def valid_done(job):
        path=job['done']
        if not path.exists():return False
        if path.suffix=='.json':
            value=json.loads(path.read_text(encoding='utf-8-sig'))
            if job['name']=='CNY_controller':return value.get('status')=='complete'
            if job['name']=='budget_diagnostic':return value.get('sealed_main_folds')==14
        return True
    def publish():
        snapshot={'supervisor_PID':os.getpid(),'started_at':started,'updated_at':stamp(),
                  'supervisor_sha256':sha(__file__),'independent_host':'WMI-created pythonw, children with CREATE_NO_WINDOW',
                  'scientific_model_code_changed':False,
                  'jobs':[{k:str(v) if isinstance(v,Path) else v for k,v in j.items() if k not in ['process','handles','deps']}
                          |{'deps':[str(p) for p in j['deps']]} for j in jobs]}
        temp=RUN/'运行状态.json.tmp';temp.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(RUN/'运行状态.json')
    while True:
        for job in jobs:
            if job['status']=='running':
                code=job['process'].poll()
                if code is not None:
                    job['exit_code']=code;job['ended_at']=stamp();job['status']='complete' if code==0 else 'failed'
                    for handle in job['handles']:handle.close()
            elif job['status']=='pending':
                if valid_done(job):job['status']='reused_complete';continue
                if not all(p.exists() for p in job['deps']):continue
                if not all(next(j for j in jobs if j['name']==name)['status'] in ['complete','reused_complete'] for name in job['prerequisites']):continue
                job['folder'].mkdir(parents=True,exist_ok=True)
                stdout=job['folder']/(job['name']+'_独立宿主日志_'+tag+'.txt')
                stderr=job['folder']/(job['name']+'_独立宿主错误_'+tag+'.txt')
                handles=[stdout.open('w',encoding='utf-8'),stderr.open('w',encoding='utf-8')]
                command=[str(PYTHON),'-X','utf8','-B',str(ROOT/'analysis'/job['script']),*job['args']]
                process=subprocess.Popen(command,cwd=ROOT,stdout=handles[0],stderr=handles[1],env=os.environ.copy(),
                    creationflags=subprocess.CREATE_NO_WINDOW)
                job.update(process=process,handles=handles,PID=process.pid,started_at=stamp(),stdout=str(stdout),stderr=str(stderr),status='running')
        publish()
        if all(j['status'] in ['complete','reused_complete'] for j in jobs):break
        if any(j['status']=='failed' for j in jobs) and not any(j['status']=='running' for j in jobs):break
        time.sleep(15)
    publish()


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'宿主异常日志.txt').open('a',encoding='utf-8') as error_stream:
        sys.stderr=error_stream
        try:main()
        except Exception:
            import traceback
            traceback.print_exc();error_stream.flush();raise
