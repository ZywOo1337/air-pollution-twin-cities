"""Continue the authorized fixed-calendar ablation once main14 is complete."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/changsha_optimization_20261112'
OUT=BASE/'春节消融'
EXPECTED_MAIN='417ccc2cb3dd9f2887c4aa752f920c19eec6737512c61de1c8916c898cb9b110'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state(status,**extra):
    path=OUT/'自动接续运行状态.json';temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps({'process_id':os.getpid(),'status':status,**extra},ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['PYTHONIOENCODING']='utf-8'
    watched=BASE/'模型训练/优化训练计算元数据.json'
    state('waiting_for_all14_main_folds')
    while not watched.exists():time.sleep(30)
    metadata=json.loads(watched.read_text(encoding='utf-8'))
    assert metadata['completed_folds']==14 and metadata['signature']==EXPECTED_MAIN
    for name,expected in metadata['output_sha256'].items():assert sha(BASE/'模型训练'/name)==expected
    steps=[('running_fixed_route_CNY_ablation','ablate_changsha_cny_fixed_routes.py',['--threads','4'],OUT/'春节固定选择消融计算元数据.json'),
           ('evaluating_CNY_ablation','evaluate_changsha_cny_ablation_v3.py',[],OUT/'春节消融评价元数据.json'),
           ('plotting_fixed_old_failure_windows','plot_changsha_cny_failures_v3.py',[],BASE/'论文图_v3/Fig07_原最差春节过程_新旧模型与固定春节消融_QA元数据.json')]
    for status,script,args,done in steps:
        if done.exists():continue
        state(status,script=script)
        print('CNY_CONTINUATION_STEP',script,flush=True)
        subprocess.run([sys.executable,'-X','utf8','-B',str(ROOT/'analysis'/script),*args],cwd=ROOT,check=True)
        assert done.exists(), 'Expected completion artifact was not created: '+str(done)
    state('complete',main_metadata_sha256=sha(watched),ablation_metadata_sha256=sha(OUT/'春节固定选择消融计算元数据.json'))
    print('CNY_CONTINUATION_ALL_COMPLETE',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        state('failed',error=str(error));raise
