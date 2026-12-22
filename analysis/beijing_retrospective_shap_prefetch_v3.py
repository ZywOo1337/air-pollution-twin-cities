"""Explain immutable completed outer folds while other contexts still train.

No partial collection is labelled a completed experiment. Final aggregation
uses the full producer index only after its sealed completion record exists.
"""
from pathlib import Path
import sys,json,time,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_retrospective_explanations_v3 as S
import pandas as pd

def main():
    parent=S.PARENT
    protocol=json.loads((parent/'protocol.json').read_text(encoding='utf-8'))
    assert protocol['task']=='buffered_month_interpolation'
    assert S.source.base.sha(S.source.base.SOURCE)==protocol['source_sha256']
    data,x,_=S.source.prepare()
    labels=pd.read_parquet(S.LABELS,columns=['Date','Site','Regime_code'])
    labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    S.OUT.mkdir(parents=True,exist_ok=True)
    completed=set()
    while True:
        for context in protocol['contexts']:
            if not any(S.feature_kind(g)=='weather' for g in context['groups']):continue
            for fold in protocol['outer_folds']:
                key=(context['context'],fold)
                if key in completed:continue
                folder=parent/'outer'/str(fold)/context['context']
                if not (folder/'complete.json').exists():continue
                seal=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
                assert seal['signature']==protocol['signature'] and seal['task']==protocol['task']
                for name,digest in seal['files'].items():
                    assert S.source.base.sha(folder/name)==digest
                entry={k:context[k] for k in ['context','target','spec','information_set','features','groups']}
                entry.update(fold_id=fold,model_path=str(folder/'model.ubj'),
                             prediction_path=str(folder/'predictions.parquet'),
                             selection_path=str(folder/'selection.json'))
                frame=S.one(entry,data,x,labels)
                completed.add(key)
                del frame;gc.collect()
        if (parent/'complete.json').exists():break
        time.sleep(20)
    del data,x,labels;gc.collect()
    S.run()

if __name__=='__main__':main()
