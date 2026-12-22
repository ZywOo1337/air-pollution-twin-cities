"""Disjoint execution partitions; unchanged per-fit scientific implementation."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
import argparse
import hashlib
import json
from pathlib import Path
import time
import train_changsha_catboost_comparison_v3 as model


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(worker,aggregate_only=False):
    data,features,settings,audit,reference=model.setup()
    signature=model.assert_protocol(model.make_protocol(data,features,settings))
    plans={'PM_all':[('CPM',y) for y in model.YEARS],
           'O3_early':[('CO3',y) for y in [2018,2019,2020]],
           'O3_late':[('CO3',y) for y in [2021,2022,2023,2024]]}
    if aggregate_only:
        while not all((model.OUT/'完成折'/t/str(y)/'checkpoint.json').exists() for t in model.TARGETS for y in model.YEARS):
            time.sleep(30)
        if not (model.OUT/'CatBoost计算元数据.json').exists():
            assert model.aggregate(data,features,settings,reference,signature)
        print('CB_SINGLE_AGGREGATOR_COMPLETE',flush=True);return
    for target,year in plans[worker]:model.complete_fold(data,features,settings,target,year,signature)
    (model.OUT/(worker+'_分片完成.json')).write_text(json.dumps({'worker':worker,'pairs':plans[worker],
        'scientific_protocol_sha256':signature,'wrapper_sha256':sha(__file__),'PID':os.getpid(),
        'per_fit_threads':2,'model_implementation_changed':False},ensure_ascii=False,indent=2),encoding='utf-8')
    print('CB_PARTITION_COMPLETE',worker,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['PM_all','O3_early','O3_late'],default='PM_all')
    parser.add_argument('--aggregate-only',action='store_true');args=parser.parse_args();run(args.worker,aggregate_only=args.aggregate_only)
