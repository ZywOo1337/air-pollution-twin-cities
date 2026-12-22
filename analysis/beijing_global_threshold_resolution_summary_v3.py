"""Describe actual20-bin roots and15/25-bin resolution dependence.

Interpretive postprocessing only, after the new100-refit independent audit.
No model fitting, parameter choice or threshold-acceptance rule is changed.
"""
from pathlib import Path
import sys,json,hashlib,argparse,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_libs'))
import numpy as np
import pandas as pd
BOOT=ROOT/'outputs/beijing_optimization_20261117/retrospective_bootstrap'
OUT=BOOT/'global_resolution_diagnostics'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def yes(value):return str(value).lower() in ['true','1']

def raw_roots(x,y):
    roots=[];at=0
    while at<len(x):
        if not (np.isfinite(x[at]) and np.isfinite(y[at])):at+=1;continue
        end=at
        while end+1<len(x) and np.isfinite(x[end+1]) and np.isfinite(y[end+1]):end+=1
        knots=[j for j in range(at,end+1) if y[j]!=0]
        for left,right in zip(knots[:-1],knots[1:]):
            if np.signbit(y[left])==np.signbit(y[right]):continue
            direction='negative_to_positive' if y[left]<0 else 'positive_to_negative'
            if right-left==1:
                point=(x[left]*y[right]-x[right]*y[left])/(y[right]-y[left]);lo=hi=point;kind='linear'
            elif right-left==2:point=lo=hi=x[left+1];kind='exact_zero'
            else:point=np.nan;lo=x[left+1];hi=x[right-1];kind='zero_plateau'
            roots.append({'raw_root_id':len(roots)+1,'root_kind':kind,'direction':direction,'threshold':point,'zero_left':lo,'zero_right':hi})
        at=end+1
    return roots

def inside(root,anchor):
    return root['zero_right']>=anchor['window_left'] and (root['zero_left']<anchor['window_right'] or
        (yes(anchor['window_right_closed']) and root['zero_left']==anchor['window_right']))

def run():
    audit=read(BOOT/'bootstrap_audit.json');adapter=read(BOOT/'selection_adapter_audit.json');protocol=read(BOOT/'protocol.json')
    assert audit['status']==adapter['status']=='passed' and audit['actual_refits']==100 and audit['signature']==protocol['signature']
    roots=pd.read_csv(BOOT/'thresholds.csv');curves=pd.read_csv(BOOT/'main_effect_curves.csv')
    raw=[];by={}
    for (feature,bins),part in curves.groupby(['feature','n_bins_requested']):
        part=part.sort_values('bin');values=raw_roots(part.x_median.to_numpy(),part.baseline_median.to_numpy())
        by[(feature,int(bins))]=values
        raw.extend({'feature':feature,'n_bins_requested':int(bins),**r} for r in values)
    rows=[]
    for feature in ['Day_RH','CO3']:
        anchors=roots.loc[roots.feature.eq(feature)&roots.n_bins_requested.eq(20)]
        if anchors.empty:
            for bins in [20,15,25]:rows.append({'feature':feature,'anchor_id_20':np.nan,'n_bins_requested':bins,
                'status':'no_20_bin_anchor','raw_roots_in_anchor':np.nan,'all_raw_roots_this_resolution':len(by[(feature,bins)]),
                'point':np.nan,'matched':0,'total':100,'match_fraction':np.nan,'lo95':np.nan,'hi95':np.nan,'reportable':False})
        for anchor in anchors.to_dict('records'):
            for bins in [20,15,25]:
                candidates=[r for r in by[(feature,bins)] if inside(r,anchor)]
                row={'feature':feature,'anchor_id_20':int(anchor['candidate_id']),'anchor_direction':anchor['direction'],
                    'anchor_kind':anchor['root_kind'],'anchor_point20':anchor['threshold'],'window_left':anchor['window_left'],
                    'window_right':anchor['window_right'],'n_bins_requested':bins,'raw_roots_in_anchor':len(candidates),
                    'all_raw_roots_this_resolution':len(by[(feature,bins)]),'raw_root_values_in_anchor':json.dumps(candidates,ensure_ascii=False),
                    'point':np.nan,'point_shift_from20':np.nan,'matched':0,'total':100,'match_fraction':np.nan,
                    'lo95':np.nan,'hi95':np.nan,'reportable':False}
                if anchor['root_kind']=='zero_plateau':status='baseline20_zero_interval'
                elif not candidates:status='no_root_in_fixed_anchor'
                elif len(candidates)>1:status='multiple_roots_in_fixed_anchor'
                elif candidates[0]['root_kind']=='zero_plateau':status='zero_interval_in_fixed_anchor'
                elif candidates[0]['direction']!=anchor['direction']:status='direction_changed_in_fixed_anchor'
                else:
                    part=roots.loc[roots.feature.eq(feature)&roots.n_bins_requested.eq(bins)]
                    part=part.loc[part.candidate_id.eq(anchor['candidate_id'])] if bins==20 else part.loc[part.anchor_id_20.eq(anchor['candidate_id'])]
                    assert len(part)==1
                    r=part.iloc[0];np.testing.assert_allclose(r.threshold,candidates[0]['threshold'],rtol=2e-10,atol=2e-8)
                    row.update(point=float(r.threshold),point_shift_from20=float(r.threshold-anchor['threshold']),matched=int(r.matched),
                        total=int(r.total),match_fraction=float(r.match_fraction),lo95=float(r.lo95),hi95=float(r.hi95),reportable=yes(r.reportable))
                    status='unique_same_direction_and_80_match' if yes(r.reportable) else 'unique_same_direction_below_80_match'
                row['status']=status;rows.append(row)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(raw,columns=['feature','n_bins_requested','raw_root_id','root_kind','direction','threshold','zero_left','zero_right']).to_csv(
        OUT/'all_unanchored_baseline_roots.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    table=pd.DataFrame(rows);table.to_csv(OUT/'same20_anchor_resolution_comparison.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    body={'status':'completed_from_audited_new100','protocol_signature':protocol['signature'],'actual_refits':100,'choice':protocol['choice'],
        'source_files_sha256':{name:sha(BOOT/name) for name in ['thresholds.csv','main_effect_curves.csv','bootstrap_audit.json','selection_adapter_audit.json']},
        'producer_sha256':sha(__file__),'analysis_scope':'Interpretive resolution summary after results; no new training, selection or acceptance rule.',
        'interpretation':'80/100 concerns matching stability conditional on fixed20-bin anchors. Missing or multiple roots inside an anchor do not mean no roots across the full feature range.',
        'primary20':roots.loc[roots.n_bins_requested.eq(20)].astype(object).where(roots.loc[roots.n_bins_requested.eq(20)].notna(),None).to_dict('records'),
        'resolution_rows':table.astype(object).where(table.notna(),None).to_dict('records')}
    (OUT/'summary.json').write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8')
    print(table[['feature','anchor_id_20','n_bins_requested','point','matched','lo95','hi95','status']].to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    if args.wait:
        while not (BOOT/'selection_adapter_audit.json').exists():time.sleep(20)
    run()
