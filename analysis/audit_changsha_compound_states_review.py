"""Read-only model review plus retrospective four-state pollution counts.

Reuses the previously specified quantile conventions. No model is fitted;
the full-period thresholds are descriptive and unsuitable as future-test labels.
"""

import hashlib
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT,SOURCE,load_records,write_csv,SEASONS
import numpy as np
import pandas as pd

OUT=ROOT/'outputs/changsha_workflow_review_20261111'
PRIOR=ROOT/'outputs/changsha_episode_analysis_20261108/个例筛选'
QC=PRIOR.parent/'质控/需核查的原始站点记录.csv'
LABELS=['均未达相对高值','仅PM相对高值','仅O3相对高值','PM与O3同站同日双高']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    OUT.mkdir(exist_ok=True)
    data=load_records(SOURCE)
    flags=pd.read_csv(QC)
    data['source_flag']=data.source_excel_row.isin(flags.source_excel_row)
    data['valid_weather']=data.Day_RH.between(0,100)&data.Day_BLH.gt(0)&data.Day_SSR.ge(0)
    kept=data[['source_excel_row','Site','Date','get_season','custom_year','Regime_code','CPM','CO3',
               'source_flag','valid_weather']].copy()
    summary=[];thresholds=[]
    for mode in ['all_years','within_year']:
        keys=['Site','get_season'] if mode=='all_years' else ['Site','custom_year','get_season']
        for q in [.75,.90]:
            groups=data.groupby(keys,sort=False,observed=True)
            cut_pm=groups.CPM.transform('quantile',q=q)
            cut_o3=groups.CO3.transform('quantile',q=q)
            high_pm=data.CPM.ge(cut_pm)
            high_o3=data.CO3.ge(cut_o3)
            state=(high_pm.astype(int)+2*high_o3.astype(int)).to_numpy()
            prefix=f'{mode}_P{int(q*100)}'
            kept[prefix+'_state']=state
            kept[prefix+'_PM_threshold']=cut_pm
            kept[prefix+'_O3_threshold']=cut_o3
            unique=data[keys].copy()
            unique['reference_mode']=mode;unique['quantile']=q
            unique['PM_threshold']=cut_pm;unique['O3_threshold']=cut_o3
            thresholds.append(unique.drop_duplicates(keys))
            for quality,mask in [('all_source',np.ones(len(data),dtype=bool)),
                                 ('unflagged_and_valid_weather',(~data.source_flag&data.valid_weather).to_numpy())]:
                subsets=[('overall','ALL',mask)]
                subsets += [('season',season,mask&data.get_season.eq(season).to_numpy()) for season in SEASONS]
                subsets += [('regime',code,mask&data.Regime_code.eq(code).to_numpy()) for code in data.Regime_code.drop_duplicates()]
                for group_type,group,m in subsets:
                    n=int(m.sum())
                    date_count=data.loc[m,'Date'].nunique()
                    for number,label in enumerate(LABELS):
                        chosen=m&(state==number)
                        summary.append({'reference_mode':mode,'quantile':q,'quality_scope':quality,
                                        'group_type':group_type,'group':group,'n_reference_records':n,
                                        'n_reference_dates':date_count,'state_code':number,'state_label':label,
                                        'n_records':int(chosen.sum()),'n_dates':data.loc[chosen,'Date'].nunique(),
                                        'station_day_fraction':float(chosen.sum()/n) if n else np.nan,
                                        'n_sites':data.loc[chosen,'Site'].nunique()})
            if mode=='all_years' and q==.75:
                old=pd.read_csv(PRIOR/'逐站逐日判定.csv',parse_dates=['Date'],float_precision='round_trip')
                old=old.set_index('source_excel_row').loc[data.source_excel_row].reset_index()
                assert old.Site.eq(data.Site).all() and old.Date.eq(data.Date).all()
                np.testing.assert_allclose(old.PM_threshold,cut_pm,rtol=0,atol=1e-7)
                np.testing.assert_allclose(old.O3_threshold,cut_o3,rtol=0,atol=1e-7)
                assert old.compound.eq(high_pm&high_o3&data.valid_weather).all()
    summary=pd.DataFrame(summary)
    for _,part in summary.groupby(['reference_mode','quantile','quality_scope','group_type','group']):
        assert len(part)==4 and part.n_records.sum()==part.n_reference_records.iloc[0]
    write_csv(kept,OUT/'复核_全部35646行双污染物状态.csv')
    write_csv(summary,OUT/'复核_各季气象类四状态频数.csv')
    write_csv(pd.concat(thresholds,ignore_index=True),OUT/'复核_相对高值参考阈值.csv')
    broad=summary[summary.reference_mode.eq('all_years')&summary['quantile'].eq(.75)
                  &summary.quality_scope.eq('all_source')&summary.group_type.eq('overall')]
    regimes=summary[summary.reference_mode.eq('all_years')&summary['quantile'].eq(.75)
                    &summary.quality_scope.eq('all_source')&summary.group_type.eq('regime')&summary.state_code.eq(3)]
    intro='\n'.join(f'- {r.state_label}：{r.n_records:,}条，{r.station_day_fraction*100:.2f}%。' for r in broad.itertuples())
    class_rows='\n'.join(f'| {r.group} | {r.n_records} | {r.n_dates} | {r.station_day_fraction*100:.2f}% |' for r in regimes.itertuples())
    note=f'''# 双污染物四状态的补充只读复核

这次没有训练新模型，按此前已使用的站点×季节跨年P75相对高值口径，将全部35,646条源记录分成四个互斥状态。PM与O3高值均定义为达到或超过各自阈值；两者均未达到不等于法规意义的清洁。阈值由全期观测构造，是回顾性描述，不可冒充未来年份预测验证标签。单位与O3时段未确认，不能称实际超标频率。

{intro}

| 原气象类别 | 同站同日双高记录 | 含双高的日期 | 类内双高记录比例 |
|---|---:|---:|---:|
{class_rows}

表中比例以各类全部原始站点日为分母，日期在类间可重叠。各类有不同变量分布、年份构成及记录覆盖，频率差异不代表气象类别的因果风险；这里只给描述性点估计。全部异常标记记录仍在源表，另列‘无源标记且天气值有效’敏感性，不静默删样本。quality_scope两口径使用同一套全源阈值，避免同时变更参考分布。

另计算站点×研究年×季节分位参考，以及P90敏感性，见完整CSV。现有筛选主结果的PM/O3阈值和compound布尔值已逐行复现（原compound还要求valid_weather）。这份新增四状态计数不等于新增独立验证，未按哪个结果更符合假设来挑主阈值，也没有与原多站至少半数、至少2天的67个并发过程计数混用。

下一阶段若预测或分类，分位阈值必须只由相应训练期确定并保存，验证集保持该阈值；按已确定法规阈值分类则需先确认数据单位和臭氧口径。天气输入模型不得包含定义同日双高标签的当日CPM和CO3，否则会形成目标泄漏。
'''
    (OUT/'双污染物状态复核说明.md').write_text(note,encoding='utf-8')
    outputs=['复核_全部35646行双污染物状态.csv','复核_各季气象类四状态频数.csv','复核_相对高值参考阈值.csv','双污染物状态复核说明.md']
    meta={'script_sha256':sha(__file__),'source_sha256':sha(SOURCE),'source_records':len(data),
          'source_sites':data.Site.nunique(),'quality_flags':int(data.source_flag.sum()),
          'model_fits':0,'all_source_rows_retained':True,'retrospective_quantile_labels':True,
          'existing_P75_primary_thresholds_and_compound_flags_reproduced':True,
          'output_sha256':{name:sha(OUT/name) for name in outputs}}
    (OUT/'双污染物状态复核元数据.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(note,flush=True)


if __name__=='__main__':run()
