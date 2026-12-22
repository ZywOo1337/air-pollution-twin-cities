"""Join the six frozen observation cases to model errors and the WRF-Chem input checklist."""
import hashlib
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT
import pandas as pd


BASE = ROOT / 'outputs/changsha_optimization_20261112'
OLD = ROOT / 'outputs/changsha_stage2_stage3_20261111/第三步个例'
DIAG = BASE / '固定六例峰值诊断_v3'
OUT = BASE / '第三步个例交接_v3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_meta(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    for name, expected in value['output_sha256'].items():
        assert sha(path.parent / name) == expected, name
    return value


def run():
    third_meta = OLD / '第三步计算元数据_v2.json'
    diagnostic_meta = DIAG / '固定六例峰值诊断元数据.json'
    third = read_meta(third_meta)
    diagnostic = read_meta(diagnostic_meta)
    assert diagnostic['status'] == 'complete' and diagnostic['case_or_control_reselections'] == 0
    original = OLD / 'WRF-Chem资料准备清单.csv'
    assert original.name in third['output_sha256']
    windows = pd.read_csv(original)
    selected = windows[windows.selection_status.eq('recommended')].sort_values('priority_rank', kind='stable').copy()
    assert len(selected) == 6 and set(selected.event_id) == set(diagnostic['event_ids'])
    detailed = pd.read_csv(DIAG / '固定18窗_双目标逐站日误差与峰值.csv')
    for target, label in [('CPM','PM₂.₅'), ('CO3','O₃')]:
        subset = detailed[detailed.target.eq(label)&detailed.model.eq('main_season_gate')&detailed.match_rank.eq(0)]
        assert len(subset) == 6
        fields = ['event_id','RMSE','bias_pred_minus_obs','observed_peak_date','observed_peak',
                  'predicted_peak_date','predicted_peak','error_at_observed_peak']
        values = subset[fields].rename(columns={name:target+'_'+name for name in fields[1:]})
        selected = selected.merge(values,on='event_id',validate='one_to_one')
    selected['节庆核查'] = selected.event_id.map({'HUM-20230205':'首日为元宵节。两个天气对照处于不同节庆相位。'}).fillna('见原过程与对照的节庆覆盖表')
    selected['准备状态'] = '观测候选已复核，待小时观测与模拟输入'
    OUT.mkdir(parents=True,exist_ok=True)
    csv_path = OUT / '长沙六个WRF-Chem候选_观测窗口及输入核对.csv'
    selected.to_csv(csv_path,index=False,encoding='utf-8-sig',float_format='%.10g')
    lines = ['# 长沙 WRF-Chem 观测个例准备', '',
             '六个核心窗口沿用观测筛选。日期前后的缓冲范围用于核查资料覆盖，正式预热和输出日期按模拟配置确定。下表的峰日误差为新季节模型在观测峰日的预测减观测，取同日可用站点的中位数。', '',
             '| 观测类别 | 核心起止 | 原气象类 | 资料核查窗 | PM₂.₅峰日误差 | O₃峰日误差 |',
             '|---|---|---|---|---:|---:|']
    labels={'compound':'双高','humid_pm':'高湿低边界层PM₂.₅高值','photo_o3':'偏暖强辐射O₃高值'}
    for row in selected.itertuples(index=False):
        lines.append(f'| {labels[row.category]} | {row.event_start} 至 {row.event_end} | {row.event_dominant_regime} | '
                     f'{row.data_check_start} 至 {row.data_check_end} | {row.CPM_error_at_observed_peak:+.1f} | {row.CO3_error_at_observed_peak:+.1f} |')
    lines += ['', 'HUM-20230205 起始于元宵节。两个原天气对照的节庆相位不同，进入机制对比前应补该时段小时观测和排放信息。', '',
              '准备基准模拟需要小时站点观测、气象与化学初边界、逐年排放清单、网格域和化学辐射设置。原表的浓度单位、臭氧日统计口径及本地日界线仍待核定。', '',
              '各项输入状态和原对照核查信息见同目录CSV及原第三步材料。当前成果为候选过程和资料清单。']
    note = OUT / '长沙第三步候选过程与资料核查.md'
    note.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    metadata = {'status':'complete_observation_case_handoff','frozen_cases':6,'matched_controls':12,
                'new_model_fits':0,'simulation_runs':0,'model_used_for_error_diagnostics_only':'main_season_gate',
                'input_sha256':{str(p):sha(p) for p in [third_meta, diagnostic_meta]},
                'output_sha256':{p.name:sha(p) for p in [csv_path,note]}}
    (OUT/'第三步个例交接元数据.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('CHANGSHA_WRF_CASE_HANDOFF_COMPLETE',OUT,flush=True)


if __name__ == '__main__':
    run()
