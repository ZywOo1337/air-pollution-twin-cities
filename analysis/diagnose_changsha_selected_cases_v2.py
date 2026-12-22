"""Join locked observed cases/controls to verified OOF models after selection."""
from pathlib import Path
import hashlib
import json

from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, write_csv
from validate_changsha_models_extended import metrics
from met_benchmark_common import style
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = ROOT / 'outputs/changsha_stage2_stage3_20261111'
THIRD = BASE / '第三步个例'
MODELS = BASE / '双目标验证'
OUT = BASE / '第三步模型诊断'
FIG = BASE / '论文图'
KEYS = ['source_excel_row', 'Site', 'Date']
SPECS = ['weather', 'weather_history', 'conditional_current']
LABELS = {'humid_pm': '高湿低边界层PM相对高值', 'photo_o3': '季内偏暖强辐射O₃相对高值', 'compound': '同站同日PM₂.₅–O₃相对双高'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_keys(frame, reference):
    if frame[KEYS].duplicated().any():
        raise ValueError('Duplicate model/source station-day keys.')
    a = frame[KEYS].sort_values(KEYS).reset_index(drop=True)
    b = reference[KEYS].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def check_prediction(frame, predictions, target, spec):
    check_keys(frame, predictions)
    joined = frame.merge(predictions[KEYS+[target, f'pred_{target}__{spec}__XGB']], on=KEYS,
                         how='left', validate='one_to_one', suffixes=('', '_verified'))
    np.testing.assert_allclose(joined.target_value, joined[target], atol=1e-6, rtol=0)
    np.testing.assert_allclose(joined.prediction, joined[f'pred_{target}__{spec}__XGB'], atol=1e-6, rtol=0)
    assert frame.target.eq(target).all() and frame.spec.eq(spec).all()


def windows(events, controls):
    result = []
    for event in events.itertuples(index=False):
        common = {'event_id': event.event_id, 'category': event.category, 'selection_status': event.selection_status,
                  'priority_rank': event.priority_rank, 'case_start': event.start, 'case_end': event.end,
                  'case_dominant_regime': event.dominant_regime}
        result.append({**common, 'window_id': event.event_id + '__case', 'window_role': 'case', 'match_rank': 0,
                       'window_start': event.start, 'window_end': event.end})
        for control in controls[(controls.event_id == event.event_id) & (controls.match_status == 'matched')].itertuples(index=False):
            result.append({**common, 'window_id': event.event_id + '__control' + str(int(control.match_rank)),
                           'window_role': 'control', 'match_rank': int(control.match_rank),
                           'window_start': control.control_start, 'window_end': control.control_end,
                           'weather_distance': control.weather_distance,
                           'regime_composition_L1': control.regime_composition_L1,
                           'matching_distance': control.matching_distance})
    return pd.DataFrame(result)


def map_records(windows, data, expand=0):
    parts = []
    for item in windows.to_dict('records'):
        part = data[data.Date.between(item['window_start'] - pd.Timedelta(days=expand),
                                     item['window_end'] + pd.Timedelta(days=expand))].copy()
        for key, value in item.items():
            part[key] = value
        part['is_core'] = part.Date.between(item['window_start'], item['window_end'])
        part['day_relative_to_window_start'] = (part.Date - item['window_start']).dt.days
        parts.append(part)
    if not parts:
        empty = data.iloc[0:0].copy()
        for key in windows.columns:
            empty[key] = pd.Series(dtype=windows[key].dtype)
        empty['is_core'] = pd.Series(dtype=bool)
        empty['day_relative_to_window_start'] = pd.Series(dtype='int64')
        return empty
    return pd.concat(parts, ignore_index=True)


def score_windows(records):
    result = []
    for window_id, part in records.groupby('window_id', sort=False):
        identity = part[['event_id', 'window_role', 'match_rank', 'selection_status', 'category', 'window_start',
                         'window_end']].iloc[0].to_dict()
        for target in ['CPM', 'CO3']:
            peak_index = part[target].idxmax()
            for spec in SPECS:
                for model in ['XGB', 'Ridge']:
                    column = f'pred_{target}__{spec}__{model}'
                    valid = part[column].notna() & np.isfinite(part[column])
                    subset = part[valid]
                    row = {**identity, 'window_id': window_id, 'target': target, 'spec': spec, 'model': model,
                           'n_source_records': len(part), 'n_dates': part.Date.nunique(),
                           'n_OOF_records': len(subset), 'OOF_record_fraction': len(subset) / len(part),
                           'observed_peak': part.loc[peak_index, target], 'peak_Date': part.loc[peak_index, 'Date'],
                           'peak_Site': part.loc[peak_index, 'Site'],
                           'prediction_at_observed_peak': part.loc[peak_index, column],
                           'model_version': 'dual-target-weather-first-v2-20261111',
                           'used_for_case_selection': False}
                    if len(subset):
                        row.update(metrics(subset[target].to_numpy(), subset[column].to_numpy()))
                        row['site_season_baseline_RMSE'] = metrics(subset[target].to_numpy(),
                            subset[f'pred_{target}__site_season_median'].to_numpy())['RMSE']
                        row['model_minus_observed_peak'] = row['prediction_at_observed_peak'] - row['observed_peak']
                        row['nonpositive_count'] = int(subset[column].le(0).sum())
                    result.append(row)
    return pd.DataFrame(result)


def shap_windows(windows, descriptors, predictions):
    summaries, pair_summaries = [], []
    mappings = windows[['window_id', 'event_id', 'window_role', 'match_rank', 'selection_status', 'window_start', 'window_end']]
    for target in ['CPM', 'CO3']:
        for spec in SPECS:
            items = [d for d in descriptors if d['target'] == target and d['spec'] == spec]
            groups = list(items[0]['groups'])
            data = pd.concat([pd.read_csv(i['SHAP_path'], parse_dates=['Date']) for i in items], ignore_index=True)
            check_prediction(data, predictions, target, spec)
            assert np.max(np.abs(data[groups].sum(axis=1)+data.SHAP_bias-data.prediction)) < .002
            for item in mappings.to_dict('records'):
                part = data[data.Date.between(item['window_start'], item['window_end'])]
                if not len(part):
                    continue
                for group in groups:
                    summaries.append({**item, 'target': target, 'spec': spec, 'feature_group': group,
                                      'n_records': len(part), 'n_dates': part.Date.nunique(),
                                      'mean_abs_signed_group_SHAP': part[group].abs().mean(),
                                      'mean_signed_group_SHAP': part[group].mean(),
                                      'positive_fraction': part[group].gt(0).mean(),
                                      'mean_fold_model_bias': part.SHAP_bias.mean(),
                                      'used_for_case_selection': False})
            if spec == 'conditional_current':
                pairs = pd.concat([pd.read_csv(i['conditional_interaction_path'], parse_dates=['Date']) for i in items], ignore_index=True)
                check_prediction(pairs, predictions, target, spec)
                np.testing.assert_allclose(pairs.pair2Phi_RH_other, pairs.Phi_RH_other+pairs.Phi_other_RH,
                                           atol=2e-6, rtol=1e-6)
                for item in mappings.to_dict('records'):
                    part = pairs[pairs.Date.between(item['window_start'], item['window_end'])]
                    if not len(part):
                        continue
                    row = {**item, 'target': target, 'spec': spec, 'n_records': len(part), 'n_dates': part.Date.nunique(),
                           'used_for_case_selection': False}
                    for c in ['pair2Phi_RH_other', 'ordinary_RH', 'main_RH', 'ordinary_other', 'main_other',
                              'ordinary_ws10', 'main_ws10', 'ordinary_BLH', 'main_BLH']:
                        row['mean_' + c] = part[c].mean()
                        row['mean_abs_' + c] = part[c].abs().mean()
                    pair_summaries.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(pair_summaries)


def preparation(windows):
    chosen = windows[windows.selection_status.isin(['recommended', 'backup'])].copy()
    chosen['retrieval_start'] = chosen.window_start - pd.Timedelta(days=4)
    chosen['retrieval_end'] = chosen.window_end + pd.Timedelta(days=2)
    for column in ['hourly_observations', 'station_coordinates', 'units_and_MDA8', 'meteorological_boundaries',
                   'chemical_boundaries', 'emissions_and_species_mapping', 'chemical_process_configuration',
                   'spinup_stability_test', 'simulation_validation']:
        chosen[column + '_status'] = '待核资料；未运行WRF-Chem'
    chosen['window_note'] = '提前4日/延后2日为资料检索范围，不是已验证预热长度。'
    shared = chosen[chosen.window_role == 'control'].groupby(['window_start', 'window_end']).window_id.transform('size')
    chosen['exact_control_window_use_count'] = np.nan
    chosen.loc[shared.index, 'exact_control_window_use_count'] = shared
    return chosen


def draw(events, source):
    chosen = []
    for category in LABELS:
        part = events[(events.category == category) & (events.selection_status == 'recommended')].sort_values('priority_rank')
        if len(part):
            chosen.append(part.iloc[0])
    if not chosen:
        return
    fig, axes = plt.subplots(2, len(chosen), figsize=(4 * len(chosen), 6.0), squeeze=False)
    colors = {'weather': '#176aa6', 'weather_history': '#d95f02', 'conditional_current': '#7746a6'}
    for col, event in enumerate(chosen):
        part = source[source.Date.between(event.start - pd.Timedelta(days=2), event.end + pd.Timedelta(days=2))]
        for row, target in enumerate(['CPM', 'CO3']):
            ax = axes[row,col]
            daily = part.groupby('Date')[target]
            med, q1, q3 = daily.median(), daily.quantile(.25), daily.quantile(.75)
            xx = (med.index - event.start).days.to_numpy()
            ax.fill_between(xx, q1, q3, color='#c9c9c9', alpha=.7, lw=0)
            ax.plot(xx, med, '-o', color='#222222', lw=1.4, ms=3.5, label='观测站点中位数')
            for spec in SPECS:
                pred = part.groupby('Date')[f'pred_{target}__{spec}__XGB'].median()
                ax.plot((pred.index - event.start).days, pred, '--' if spec == 'conditional_current' else '-',
                        color=colors[spec], lw=1.05, ms=2.5, marker='s',
                        label={'weather':'当日气象', 'weather_history':'当日＋前期气象',
                               'conditional_current':'气象＋同日另一污染物'}[spec])
            ax.axvspan(-.45, (event.end-event.start).days+.45, color='#c6dcf2', alpha=.24, zorder=-5)
            ax.set_xticks(xx)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y', color='#dddddd', lw=.4)
            ax.set_ylabel(('PM₂.₅' if target=='CPM' else 'O₃') + '（原始浓度尺度）',fontsize=8)
            if row==0:
                ax.set_title(f'({chr(97+col)}) {LABELS[event.category]}\n{event.start:%Y-%m-%d} - {event.end:%m-%d}',
                             fontsize=9,loc='left')
            else:
                ax.set_xlabel('相对核心起始日（日；阴影为核心过程）',fontsize=8)
            ax.tick_params(labelsize=8)
    handles, labels = axes[0,0].get_legend_handles_labels()
    handles.append(Patch(color='#c9c9c9', alpha=.7)); labels.append('站点间四分位区间')
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5,.025), ncol=3, frameon=False, fontsize=8)
    fig.text(.065,.012,'各模型均含时间及站点控制；跨类型过程可能重叠，不能视为独立重复。每日统计仅用于展示。',fontsize=7)
    fig.subplots_adjust(left=.065,right=.985,bottom=.19,top=.90,hspace=.25,wspace=.28)
    fig.savefig(FIG/'Fig04_推荐个例双目标观测与OOF响应.png',dpi=450,bbox_inches='tight')
    fig.savefig(FIG/'Fig04_推荐个例双目标观测与OOF响应.svg',bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((THIRD/'第三步计算元数据_v2.json').read_text(encoding='utf-8'))
    assert metadata['selection_uses_SHAP_or_model_errors'] is False and metadata['actual_WRF_runs'] == 0
    for filename in ['全部过程资格与优先级.csv','全部过程_严格匹配对照.csv']:
        assert sha(THIRD/filename)==metadata['output_sha256'][filename]
    events = pd.read_csv(THIRD/'全部过程资格与优先级.csv',parse_dates=['start','end'])
    controls = pd.read_csv(THIRD/'全部过程_严格匹配对照.csv',parse_dates=['control_start','control_end'])
    original = load_records(SOURCE)
    gate = json.loads((BASE/'第二步验收gate.json').read_text(encoding='utf-8'))
    assert gate['allow_observational_screening'] is True and sha(SOURCE)==gate['source_sha256']
    accepted_path = Path(gate['oof_keys_path'])
    if not accepted_path.is_absolute(): accepted_path = BASE/accepted_path
    assert sha(accepted_path)==gate['oof_keys_sha256']
    accepted = pd.read_csv(accepted_path,parse_dates=['Date'])
    reference = original[original.custom_year.between(2018,2024)]
    check_keys(accepted, reference)
    model_metadata = json.loads((MODELS/'双目标验证计算元数据.json').read_text(encoding='utf-8'))
    assert sha(MODELS/'OOF_双目标各规格逐站日预测.csv')==model_metadata['output_sha256']['OOF_双目标各规格逐站日预测.csv']
    predictions = pd.read_csv(MODELS/'OOF_双目标各规格逐站日预测.csv',parse_dates=['Date'])
    check_keys(predictions,reference)
    observed = predictions[KEYS+['CPM','CO3']].merge(reference[KEYS+['CPM','CO3']],on=KEYS,
                how='left',validate='one_to_one',suffixes=('_saved','_source'))
    for target in ['CPM','CO3']:
        np.testing.assert_allclose(observed[target+'_saved'],observed[target+'_source'],atol=0,rtol=0)
    columns = [c for c in predictions if c.startswith('pred_')]
    required = [f'pred_{target}__{spec}__{model}' for target in ['CPM','CO3'] for spec in SPECS for model in ['XGB','Ridge']]
    required += [f'pred_{target}__{baseline}' for target in ['CPM','CO3'] for baseline in ['season_median','site_season_median']]
    assert set(columns)==set(required) and np.isfinite(predictions[columns].to_numpy()).all()
    source = original.merge(predictions[KEYS+columns],on=KEYS,how='left',validate='one_to_one',sort=False)
    assert len(source)==35646 and source.source_excel_row.equals(original.source_excel_row)
    window_table = windows(events,controls)
    records = map_records(window_table,source)
    assert not records[['window_id',*KEYS]].duplicated().any()
    chosen_windows = window_table[window_table.selection_status.isin(['recommended','backup'])]
    extended = map_records(chosen_windows,source,expand=2)
    score = score_windows(records)
    descriptions = json.loads((MODELS/'输出schema与模型描述.json').read_text(encoding='utf-8'))['descriptors']
    locked_files = [BASE/'第二步验收gate.json', accepted_path, MODELS/'双目标验证计算元数据.json',
                    MODELS/'OOF_双目标各规格逐站日预测.csv', MODELS/'输出schema与模型描述.json']
    for item in descriptions:
        checkpoint = json.loads(Path(item['checkpoint_path']).read_text(encoding='utf-8'))
        locked_files.append(Path(item['checkpoint_path']))
        for key in ['SHAP_path','prediction_path','metadata_path','model_path','conditional_interaction_path']:
            if not item.get(key): continue
            path = Path(item[key])
            assert sha(path)==checkpoint['artifact_sha256'][path.name]
            locked_files.append(path)
    locked_hashes = {str(p):sha(p) for p in locked_files}
    contributions,pairs = shap_windows(window_table,descriptions,predictions)
    tables = {'全部过程及对照_窗口主表.csv':window_table,'全部过程及对照_源行与OOF预测.csv':records,
              '推荐候补及对照_前后2日源行.csv':extended,'全部窗口_双目标同样本误差.csv':score,
              '全部窗口_双目标分组SHAP.csv':contributions,'全部窗口_条件模型精确配对项.csv':pairs,
              '推荐候补及各自对照_逐窗资料准备表.csv':preparation(window_table)}
    assert all(sha(THIRD/n)==h for n,h in metadata['output_sha256'].items())
    assert all(sha(p)==h for p,h in locked_hashes.items())
    for name,data in tables.items(): write_csv(data,OUT/name)
    style(); draw(events,source)
    (OUT/'个例模型诊断元数据.json').write_text(json.dumps({
        'script_sha256':sha(__file__),'source_sha256':sha(SOURCE),'source_records':35646,
        'OOF_records':24974,'selection_metadata_sha256':sha(THIRD/'第三步计算元数据_v2.json'),
        'selection_tables_unchanged':all(sha(THIRD/n)==h for n,h in metadata['output_sha256'].items()),
        'n_cases':len(events),'n_windows':len(window_table),'source_record_memberships':len(records),
        'source_membership_note':'Same station-day may occur in overlapping events/shared controls; memberships are not independent samples.',
        'plot_aggregation':'Daily station medians/IQR are display only. Source rows, model fits and case flags remain station-day.',
        'case_selection_used_model_errors_or_SHAP':False,'actual_WRF_runs':0,
        'verified_input_sha256':locked_hashes,
        'output_sha256':{n:sha(OUT/n) for n in tables},
    },ensure_ascii=False,indent=2),encoding='utf-8')
    print('CASE_MODEL_DIAGNOSTICS_COMPLETE',len(events),len(window_table),len(records),flush=True)


if __name__=='__main__':main()
