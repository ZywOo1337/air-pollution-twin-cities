"""Date-block sampling stability of fixed held-month OOF class attribution.

This resamples existing out-of-fold contributions, not models. It therefore
does not replace the separate 100-refit main-effect threshold experiment.
"""
from pathlib import Path
import os,sys,json,time,argparse,hashlib
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'2')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_retrospective_explanations_v3 as S
import numpy as np
import pandas as pd
OUT=S.OUT/'attribution_sampling_stability'

def main(available_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((S.PARENT/'protocol.json').read_text(encoding='utf-8'))
    rows=[];identities=[]
    for setting in protocol['contexts']:
        groups=[g for g in setting['groups'] if S.feature_kind(g)=='weather']
        if not groups:continue
        path=S.OUT/('OOF_grouped_'+setting['context']+'.parquet')
        if available_only and not path.exists():continue
        frame=pd.read_parquet(path)
        frame=frame.loc[frame.CPM.notna()&frame.CO3.notna()].copy()
        assert len(frame)==115891 and frame.source_row.is_unique
        identities.append({'context':setting['context'],'sha256':S.source.base.sha(path)})
        for regime,part in frame.groupby('Regime_code'):
            part=part.reset_index(drop=True)
            dates=part.Date.sort_values().unique()
            # Regimes belong to one season, but span ten research years.
            months=part.get_season.map(dict(zip(S.source.SEASONS,[3,6,9,12])))
            starts=pd.to_datetime({'year':part.custom_year,'month':months,'day':1})
            values=np.abs(part[groups].to_numpy(dtype=float))
            point=values.mean(axis=0);point_pct=100*point/point.sum()
            for days in [14,7,28]:
                key=pd.DataFrame({'year':part.custom_year,'block':((part.Date-starts).dt.days//days).astype(int)})
                ids,blocks=pd.factorize(pd.MultiIndex.from_frame(key),sort=True)
                catalog=pd.DataFrame(list(blocks),columns=['year','block'])
                size=len(catalog);counts=np.bincount(ids,minlength=size)
                totals=np.zeros((size,len(groups)))
                np.add.at(totals,ids,values)
                seed=20261121+days
                rng=np.random.default_rng(seed);multiplicity=np.zeros((2000,size),dtype=float)
                for _,p in catalog.groupby('year'):
                    j=p.index.to_numpy()
                    multiplicity[:,j]=rng.multinomial(len(j),np.full(len(j),1/len(j)),size=2000)
                denominator=multiplicity@counts
                assert np.all(denominator>0)
                means=(multiplicity@totals)/denominator[:,None]
                pct=100*means/means.sum(axis=1,keepdims=True)
                lo,hi=np.quantile(pct,[.025,.975],axis=0)
                top=means==means.max(axis=1,keepdims=True)
                top_probability=(top/top.sum(axis=1,keepdims=True)).mean(axis=0)
                ranks=1+(means[:,:,None]>means[:,None,:]).sum(axis=1)
                # Each column gets one plus the number of larger contributions.
                for j,group in enumerate(groups):
                    rows.append({'context':setting['context'],'target':setting['target'],
                        'information_set':setting['information_set'],'Regime_code':regime,
                        'cohort':'paired_PM_O3_full_115891','feature_group':group,
                        'n':len(part),'n_dates':len(dates),'n_date_blocks':size,'block_days':days,
                        'repeats':2000,'seed':seed,'mean_abs_SHAP':point[j],
                        'contribution_pct_weather':point_pct[j],'contribution_pct_lo95':lo[j],
                        'contribution_pct_hi95':hi[j],'rank_one_probability':top_probability[j],
                        'top_three_probability':float((ranks[:,j]<=3).mean()),
                        'median_rank':float(np.median(ranks[:,j])),
                        'uncertainty_kind':'date-block sampling of fixed OOF explanations; no model refits'})
        print('CLASS_STABILITY',setting['context'],len(frame),flush=True)
    table=pd.DataFrame(rows)
    S.source.csv(table,OUT/'类别内气象贡献与排序_日期块抽样稳定性.csv')
    top=(table.loc[table.block_days.eq(14)].sort_values('mean_abs_SHAP',ascending=False)
         .groupby(['context','Regime_code'],sort=False).head(3))
    S.source.csv(top,OUT/'各类别前三项_95区间与首位概率.csv')
    expected=sum(any(S.feature_kind(g)=='weather' for g in s['groups']) for s in protocol['contexts'])
    complete=len(identities)==expected
    status_path=OUT/('complete.json' if complete else 'ready_context_summary_status.json')
    S.source.save(status_path,{'status':'complete' if complete else 'completed contexts only',
        'n_contexts':len(identities),'expected_contexts':expected,
        'n_rows':len(table),'cohort':115891,'repeats':2000,'block_days':[14,7,28],
        'same_date_stations_resampled_together':True,'within_research_year_season':True,
        'fixed_model_contributions_not_retrained':True,'input_identities':identities,
        'producer_sha256':S.source.base.sha(__file__),
        'output_sha256':S.source.base.sha(OUT/'类别内气象贡献与排序_日期块抽样稳定性.csv')})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait-for-complete',action='store_true')
    parser.add_argument('--available-only',action='store_true')
    args=parser.parse_args()
    if args.wait_for_complete:
        while not (S.OUT/'complete.json').exists():time.sleep(20)
    main(args.available_only)
