"""Compute the fully completed conditional context's exact pair effects early.

This seals the interaction context only, never the other models or the full
SHAP batch. The final producer reuses and verifies these identical artifacts.
"""
from pathlib import Path
import time,json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation'
EX=ROOT/'outputs/beijing_optimization_20261117/retrospective_explanations'
CONTEXT='CPM__conditional_O3__shared39'

def main():
    while not all((EX/'folds'/str(i)/CONTEXT/'complete.json').exists() for i in range(5)):
        time.sleep(20)
    # Import data libraries only when the complete input context is ready.
    sys.path.insert(0,str(ROOT/'analysis'))
    import beijing_retrospective_explanations_v3 as S
    protocol=json.loads((PARENT/'protocol.json').read_text(encoding='utf-8'))
    setting=next(s for s in protocol['contexts'] if s['context']==CONTEXT)
    entries=[]
    for i in range(5):
        folder=PARENT/'outer'/str(i)/CONTEXT
        seal=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        assert seal['signature']==protocol['signature']
        for name,digest in seal['files'].items():assert S.source.base.sha(folder/name)==digest
        entry={k:setting[k] for k in ['context','target','spec','information_set','features','groups']}
        entry.update(fold_id=i,model_path=str(folder/'model.ubj'),prediction_path=str(folder/'predictions.parquet'),
                     selection_path=str(folder/'selection.json'))
        entries.append(entry)
    data,x,_=S.source.prepare()
    S.exact_interactions(entries,x)
    print('FULL_CONDITIONAL_INTERACTION_CONTEXT_COMPLETE',115891,flush=True)

if __name__=='__main__':main()
