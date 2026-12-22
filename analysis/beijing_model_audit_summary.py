"""Compact numerical tables for the independent audit and pure-tree comparison."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
for name in ['.analysis_libs','.beijing_data_libs']:sys.path.insert(0,str(ROOT/name))
import numpy as np
import pandas as pd
OUT=ROOT/'outputs/beijing_analysis_20261116'


def csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')
def scores(y,p):
    e=p-y
    return {'n':len(y),'RMSE':float(np.sqrt((e**2).mean())),'MAE':float(abs(e).mean()),
        'bias':float(e.mean()),'R2':float(1-(e**2).sum()/((y-y.mean())**2).sum()),'nonpositive_predictions':int((p<=0).sum())}


def run():
    p=pd.read_parquet(OUT/'evaluation/OOF观测预测及高值标签_完整作图数据.parquet')
    high=[];epochs=[]
    for (target,spec),f in p.groupby(['target','spec']):
        for strategy in ['xgb_global','xgb_season_gate','global','season_gate','ridge']:
            for state,g in f.groupby('high_training_P75'):
                high.append({'target':target,'spec':spec,'strategy':strategy,'high_training_P75':state,
                    **scores(g[target].to_numpy(),g['pred_'+strategy].to_numpy())})
            for (epoch,seen),g in f.groupby(['network_epoch','station_seen_in_training']):
                epochs.append({'target':target,'spec':spec,'strategy':strategy,'network_epoch':epoch,
                    'station_seen_in_training':seen,**scores(g[target].to_numpy(),g['pred_'+strategy].to_numpy())})
    csv(pd.DataFrame(high),OUT/'evaluation/训练期阈值定义的高值误差_跨年合并.csv')
    csv(pd.DataFrame(epochs),OUT/'evaluation/站网版本与新站误差_跨年合并.csv')
    a=pd.read_csv(OUT/'comparison/长沙总体与分季_纯XGB全量贡献排序.csv')
    a=a.loc[a.strategy.eq('xgb_expanding')].copy()
    a['original_strategy']=a.strategy;a['strategy']='xgb_global'
    a=a.rename(columns={'contribution_pct_all':'contribution_pct'})
    b=pd.read_csv(OUT/'explanations/总体与分季SHAP排序.csv')
    b=b.loc[b.spec.eq('weather')&b.strategy.eq('xgb_global')].copy()
    b['city']='北京';b['original_strategy']='xgb_global'
    b['rank_weather']=b.loc[b.is_weather].groupby(['target','season']).mean_abs_SHAP.rank(ascending=False,method='min')
    b['contribution_pct_weather']=np.nan
    for _,g in b.loc[b.is_weather].groupby(['target','season']):
        b.loc[g.index,'contribution_pct_weather']=g.mean_abs_SHAP/g.mean_abs_SHAP.sum()*100
    fields=['city','target','strategy','original_strategy','season','feature_group','mean_abs_SHAP','mean_signed_SHAP',
        'contribution_pct','contribution_pct_weather','rank_all','rank_weather','is_weather','n','n_dates']
    both=pd.concat([a[fields],b[fields]],ignore_index=True)
    assert len(both)==2*2*5*26
    for (city,target,season),g in both.groupby(['city','target','season']):
        assert len(g)==26 and g.is_weather.sum()==21
        assert np.isclose(g.contribution_pct.sum(),100)
        assert np.isclose(g.contribution_pct_weather.sum(),100)
    csv(both,OUT/'comparison/双城纯XGB同信息组_整体与分季贡献对照.csv')
    wide=both.loc[both.is_weather].pivot(index=['target','season','feature_group'],columns='city',
        values=['mean_abs_SHAP','contribution_pct_weather','rank_weather','n'])
    wide.columns=['__'.join(c) for c in wide.columns]
    csv(wide.reset_index(),OUT/'comparison/双城21气象组_统一作图宽表.csv')
    cscatter=pd.read_csv(OUT/'comparison/长沙SHAP摘要_固定展示抽样.csv')
    bscatter=pd.read_csv(OUT/'explanations/SHAP摘要_散点绘图数据.csv')
    bscatter=bscatter.loc[bscatter.spec.eq('weather')&bscatter.strategy.eq('xgb_global')].copy()
    bscatter['city']='北京';bscatter['original_strategy']='xgb_global'
    scatter=pd.concat([cscatter,bscatter],ignore_index=True)
    csv(scatter,OUT/'comparison/双城纯XGB_SHAP摘要散点_仅展示抽样.csv')
    top=both.loc[both.season.eq('全部')&both.is_weather].sort_values(['target','city','rank_weather']).groupby(['target','city']).head(5)
    csv(top,OUT/'comparison/双城纯XGB_前五气象贡献.csv')
    readme='''# 独立核验与双城对照说明

北京21个外层折均通过；471个完成文件、原始数据、生产脚本与冻结协议哈希一致。133条预测路线共重放6384条真实样本，最大误差1.55×10⁻¹²。2015—2017研究年度为起始训练，2018—2024研究年度（每年3月1日至次年2月末）逐年向前验证；各折模型只使用该折之前的日期训练，超参数仅由之前两个研究年度决定。所有127225条源记录均保留用途标记，目标缺测行不填补、不进入该目标的有标签拟合和评分。

北京PM₂.₅纯XGBoost总体R²=0.3862，RMSE=27.363；O₃总体R²=0.8476，RMSE=21.129。PM₂.₅夏季R²=−0.2394，2019年度R²=0.0588，整体有+10.757的偏差。训练期站点×季节P75以上的PM₂.₅记录RMSE=35.058、bias=−8.801；较低记录RMSE=25.465、bias=+14.841。表现为较低浓度高估、高污染低估。高值界限仅由每一外折之前的训练期计算；新站采用该训练期季节P75回退，因此并非把测试数据自身最高25%作为高值。

配对增益95%区间为2000次14日整日期块重抽样，在研究年度×季节内抽块，同一日期所有站点一起保留；这量化固定OOF预测误差比较的不确定性，没有重新训练模型，不等同于另行开展的100次SHAP阈值重拟合Bootstrap。纯XGBoost比Ridge的PM₂.₅ RMSE改善2.321[0.868,3.846]，O₃改善7.206[6.435,7.986]；PM₂.₅季节门控比global改善0.409[−0.110,0.938]，O₃改善−0.282[−0.571,−0.031]。混合路线单独标记为树加线性，未冒充纯XGBoost。82991条共同键上加入同日O₃的PM₂.₅ global模型RMSE改善1.789[1.165,2.413]；这是条件统计贡献，不能解释为已证实臭氧对颗粒物的因果作用。

源O₃异常高值标记的两条记录均属于2015年，实际OOF标记数为零。因此排除OOF标记后的误差不变只说明评估集中没有这些标记，未测试删除它们之后训练模型的变化。

长沙对照恢复了原始纯树xgb_expanding模型，禁止把原策略global（可能为Ridge加树）作为纯XGBoost。两城均使用39个同名非站点特征及5类控制变量，长沙另有10个站点指示列，北京有70个站名版本指示列。长沙各目标24974条OOF记录，归因从已封存的exact native TreeSHAP读取；全量原树预测重放及逐折48条native SHAP复算均通过。signed feature SHAP先在预定义组内求和，再取绝对值平均；21类气象组和5类控制组彼此区分。全量OOF用于排名，散点抽样仅用于展示。direct策略额外选择训练时效policy，仅作为敏感性列出。

双城主对照仅比较贡献结构和排序。长沙原始SSR与日窗口口径未补作未经证实的同化，故不将两城SHAP差异解释为已经分离的物理效应差异，也不把历史27变量模型的阈值CI套用于当前39变量模型。
'''
    (OUT/'evaluation/独立核验与双城对照说明.md').write_text(readme,encoding='utf-8')
    print(top.to_json(orient='records',force_ascii=True))
    print('EVALUATION_COMPARISON_SUMMARY_READY',flush=True)


if __name__=='__main__':run()
