"""Summarize only complete five-fold SHAP contexts without sealing the batch."""
from pathlib import Path
import sys,json,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_retrospective_explanations_v3 as S
import pandas as pd

def main():
    protocol=json.loads((S.PARENT/'protocol.json').read_text(encoding='utf-8'))
    data,x,_=S.source.prepare()
    ranks=[];classes=[];draws=[];done=[]
    for s in protocol['contexts']:
        if not any(S.feature_kind(g)=='weather' for g in s['groups']):continue
        folders=[S.OUT/'folds'/str(fold)/s['context'] for fold in protocol['outer_folds']]
        if not all((p/'complete.json').exists() for p in folders):continue
        pieces=[]
        for fold,folder in zip(protocol['outer_folds'],folders):
            seal=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
            assert seal['context']==s['context'] and seal['fold_id']==fold
            original=S.PARENT/'outer'/str(fold)/s['context']
            assert seal['identity']['model_sha256']==S.source.base.sha(original/'model.ubj')
            assert seal['identity']['parent_protocol_sha256']==S.source.base.sha(S.PARENT/'protocol.json')
            for name,digest in seal['files'].items():assert S.source.base.sha(folder/name)==digest
            pieces.append(pd.read_parquet(folder/'grouped_shap.parquet'))
        frame=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        expected=data[s['target']].notna()
        if s['spec'] in ['conditional_O3','chemical_controls','chemical_plus_O3']:expected &= data.CO3.notna()
        assert frame.source_row.is_unique
        assert frame.source_row.tolist()==data.loc[expected,'source_row'].tolist()
        frame.to_parquet(S.OUT/('OOF_grouped_'+s['context']+'.parquet'),index=False)
        r,c,d=S.summaries(frame,s,x)
        ranks+=r;classes+=c;draws+=d;done.append({'context':s['context'],'n':len(frame)})
        del pieces,frame;gc.collect()
    assert done
    S.source.csv(pd.DataFrame(ranks),S.OUT/'全OOF总体与分季贡献.csv')
    S.source.csv(pd.DataFrame(classes),S.OUT/'各气象类别内贡献_完整与共同队列.csv')
    S.source.csv(pd.DataFrame(draws),S.OUT/'SHAP摘要绘图_完整OOF排名与颜色分位.csv')
    S.source.save(S.OUT/'ready_context_summary_status.json',{'status':'completed contexts only; overall batch not yet complete',
        'contexts':done,'parent_protocol_sha256':S.source.base.sha(S.PARENT/'protocol.json'),
        'producer_sha256':S.source.base.sha(__file__),'scatter_only_subsampled':True})
    print(done,flush=True)

if __name__=='__main__':main()
