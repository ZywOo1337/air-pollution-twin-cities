"""Audit-preserving OOF explanation summaries; no model fitting or case selection."""
from pathlib import Path
import hashlib
import json
import sys

from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, write_csv
from met_benchmark_common import style
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE = ROOT / 'outputs/changsha_stage2_stage3_20261111'
MODELS = BASE / '双目标验证'
OUT = BASE / '解释复核'
FIG = BASE / '论文图'
KEYS = ['source_excel_row', 'Site', 'Date']
METEO = ['近地面风速', '近地面风向', '高空风速', '高空风向', '气温', '边界层高度',
         '相对湿度', '海平面气压', '太阳辐射', '总云量', '降水']
CONTROLS = ['年内季节周期', '长期时间趋势', '站点']
LABELS = ['10 m\n风速', '10 m\n风向', '高空\n风速', '高空\n风向', '气温', '边界层\n高度',
          '相对\n湿度', '海平面\n气压', '太阳\n辐射', '云量', '降水', '年内\n周期', '长期\n趋势', '站点']
REGIMES = [f'{s}-C{i}' for s, k in [('SPR', 3), ('SUM', 2), ('AUT', 3), ('WIN', 3)] for i in range(1, k+1)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contexts(data):
    yield 'overall', 'all', data
    for field, label in [('outer_year', 'year'), ('get_season', 'season'), ('Regime_code', 'regime'), ('Site', 'site')]:
        for value, part in data.groupby(field, sort=True):
            yield label, str(value), part


def save_figure(fig, name):
    fig.savefig(FIG / (name + '.png'), dpi=450, bbox_inches='tight')
    fig.savefig(FIG / (name + '.svg'), bbox_inches='tight')
    plt.close(fig)


def load():
    metadata = json.loads((MODELS / '双目标验证计算元数据.json').read_text(encoding='utf-8'))
    descriptors = json.loads((MODELS / '输出schema与模型描述.json').read_text(encoding='utf-8'))
    assert metadata['signature'] == descriptors['protocol_signature']
    assert metadata['configuration_years'] == 42
    ordinary, interactions, fingerprints = [], [], []
    for item in descriptors['descriptors']:
        checkpoint = json.loads(Path(item['checkpoint_path']).read_text(encoding='utf-8'))
        assert checkpoint['signature'] == descriptors['protocol_signature']
        for pathkey in ['SHAP_path', 'prediction_path', 'metadata_path', 'model_path']:
            path = Path(item[pathkey])
            assert sha(path) == checkpoint['artifact_sha256'][path.name]
            fingerprints.append({'year': item['outer_year'], 'target': item['target'], 'spec': item['spec'],
                                 'path': str(path), 'sha256': sha(path)})
        data = pd.read_csv(item['SHAP_path'], parse_dates=['Date'])
        assert len(data) == checkpoint['n_test'] if 'n_test' in checkpoint else len(data) > 0
        groups = list(item['groups'])
        assert np.isfinite(data[groups].to_numpy()).all()
        assert np.max(np.abs(data[groups].sum(axis=1) + data.SHAP_bias - data.prediction)) < .002
        ordinary.append((item['target'], item['spec'], groups, data))
        path = item.get('conditional_interaction_path')
        if path:
            path = Path(path)
            assert sha(path) == checkpoint['artifact_sha256'][path.name]
            pairs = pd.read_csv(path, parse_dates=['Date'])
            np.testing.assert_allclose(pairs.pair2Phi_RH_other, pairs.Phi_RH_other + pairs.Phi_other_RH,
                                       atol=2e-6, rtol=1e-6)
            interactions.append(pairs)
    return metadata, ordinary, interactions, fingerprints


def summarize(ordinary):
    records, combined = [], {}
    for target in ['CPM', 'CO3']:
        for spec in ['weather', 'weather_history', 'conditional_current']:
            items = [(g, d) for t, s, g, d in ordinary if t == target and s == spec]
            assert len(items) == 7
            groups = items[0][0]
            data = pd.concat([d for _, d in items], ignore_index=True)
            assert len(data) == 24974 and not data[KEYS].duplicated().any()
            combined[(target, spec)] = data
            for kind, value, part in contexts(data):
                magnitude = part[groups].abs().mean()
                total = magnitude.sum()
                ranks = magnitude.rank(method='min', ascending=False)
                met_ranks = magnitude.reindex(METEO).rank(method='min', ascending=False)
                for group in groups:
                    records.append({'target': target, 'spec': spec, 'context': kind, 'context_value': value,
                                    'feature_group': group, 'n_records': len(part), 'n_dates': part.Date.nunique(),
                                    'mean_abs_signed_group_SHAP': magnitude[group],
                                    'mean_signed_group_SHAP': part[group].mean(),
                                    'positive_fraction': part[group].gt(0).mean(),
                                    'share_of_all_groups_pct': 100 * magnitude[group] / total,
                                    'rank_among_all_groups': int(ranks[group]),
                                    'rank_among_current_weather': met_ranks.get(group, np.nan)})
    result = pd.DataFrame(records)
    write_csv(result, OUT / 'OOF_全部分组贡献_按目标规格与情境.csv')
    yearly = []
    for (target, spec), data in combined.items():
        for (year, regime), part in data.groupby(['outer_year', 'Regime_code']):
            mag = part[METEO].abs().mean().sort_values(ascending=False, kind='stable')
            yearly.append({'target': target, 'spec': spec, 'outer_year': year, 'Regime_code': regime,
                           'n_records': len(part), 'n_dates': part.Date.nunique(), 'weather_top1': mag.index[0],
                           'weather_top1_mean_abs': mag.iloc[0], 'weather_top2': mag.index[1],
                           'weather_top3': mag.index[2]})
    write_csv(pd.DataFrame(yearly), OUT / '逐外年逐类别_气象贡献前3.csv')
    return result, combined


def heatmap(result, combined, spec, filename):
    conditional = spec == 'conditional_current'
    fig, axes = plt.subplots(2, 1, figsize=(11.9, 9.7), gridspec_kw={'hspace': .32})
    for panel, (target, ax) in enumerate(zip(['CPM', 'CO3'], axes)):
        other = '同日O₃' if target == 'CPM' else '同日PM₂.₅'
        groups = METEO + ([other] if conditional else []) + CONTROLS
        labels = LABELS[:11] + (['同日\nO₃' if target == 'CPM' else '同日\nPM₂.₅'] if conditional else []) + LABELS[11:]
        part = result[(result.target == target) & (result.spec == spec) & (result.context == 'regime')]
        matrix = part.pivot(index='context_value', columns='feature_group', values='share_of_all_groups_pct').reindex(
            index=REGIMES, columns=groups)
        data = combined[(target, spec)]
        counts = data.groupby('Regime_code').agg(n=('Site', 'size'), d=('Date', 'nunique'))
        image = ax.imshow(matrix.to_numpy(), cmap='viridis', vmin=0, vmax=30, aspect='auto')
        ax.set_xticks(range(len(groups)), labels, fontsize=8)
        ax.set_yticks(range(11), [f'{reg}  {counts.loc[reg,"n"]:,}/{counts.loc[reg,"d"]}' for reg in REGIMES], fontsize=8)
        ax.tick_params(axis='both', length=0)
        ax.set_ylabel('气象类别   站点日/日期数', fontsize=9)
        ax.axvline(len(groups) - 3.5, color='#cc3d32', lw=1.2)
        for i, reg in enumerate(REGIMES):
            top3 = part[(part.context_value == reg) & part.feature_group.isin(METEO)].nsmallest(
                3, 'rank_among_current_weather').feature_group.to_list()
            for j, group in enumerate(groups):
                v = matrix.loc[reg, group]
                ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if v < 18 else '#182326', fontweight='bold' if group in top3 else 'normal')
                if group in top3:
                    ax.add_patch(Rectangle((j - .46, i - .43), .92, .86, fill=False, ec='white', lw=.8))
        pollutant = 'PM₂.₅' if target == 'CPM' else 'O₃'
        ax.set_title(f'({chr(97+panel)}) {pollutant}  |  ' + ('气象＋同日另一污染物' if conditional else '当日气象'),
                     loc='left', fontsize=10, pad=9)
    fig.subplots_adjust(left=.185, right=.88, top=.97, bottom=.085)
    cax = fig.add_axes([.90, .27, .014, .47])
    fig.colorbar(image, cax=cax, label='占全部分组 mean |SHAP| 的比例（%）', ticks=[0, 5, 10, 15, 20, 25, 30])
    fig.text(.185, .022, '白框：11项当日气象变量中贡献前3；红线右侧：时间与站点控制。数值为占比，颜色在30%截顶。',
             fontsize=8)
    save_figure(fig, filename)


def interaction_tables(pairs):
    rows = []
    for target in ['CPM', 'CO3']:
        data = pd.concat([p for p in pairs if p.target.iloc[0] == target], ignore_index=True)
        other = 'CO3' if target == 'CPM' else 'CPM'
        assert len(data) == 24974 and not data[KEYS].duplicated().any()
        for column in ['Day_RH', other]:
            edges = np.unique(np.quantile(data[column], np.linspace(0, 1, 11)))
            data[column + '_bin'] = pd.cut(data[column], edges, include_lowest=True, labels=False)
            for number, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                rows.append({'target': target, 'row_type': 'edge', 'variable': column, 'bin': number,
                             'lower': lo, 'upper': hi})
        for (rhbin, obin), group in data.groupby(['Day_RH_bin', other + '_bin'], observed=True):
            yearly = group.groupby('outer_year').pair2Phi_RH_other.mean()
            enough_years = group.groupby('outer_year').agg(n=('Site','size'), d=('Date','nunique'))
            supported_years = enough_years.query('n >= 30 and d >= 10').index
            rows.append({'target': target, 'row_type': 'cell', 'RH_bin': int(rhbin), 'other_bin': int(obin),
                         'n_records': len(group), 'n_dates': group.Date.nunique(), 'n_years': len(yearly),
                         'supported': len(group) >= 30 and group.Date.nunique() >= 10,
                         'mean_pair2Phi': group.pair2Phi_RH_other.mean(),
                         'median_pair2Phi': group.pair2Phi_RH_other.median(),
                         'positive_record_fraction': group.pair2Phi_RH_other.gt(0).mean(),
                         'supported_year_count': len(supported_years),
                         'positive_supported_year_count': int(yearly.reindex(supported_years).gt(0).sum())})
    result = pd.DataFrame(rows)
    write_csv(result, OUT / '条件模型_RH与另一污染物_精确配对交互分箱.csv')
    cells = result[result.row_type == 'cell'].copy()
    limit = max(abs(cells.loc[cells.supported, 'mean_pair2Phi']).max(), .1)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 5.0))
    for panel, (target, ax) in enumerate(zip(['CPM', 'CO3'], axes)):
        part = cells[cells.target == target]
        matrix = part.pivot(index='RH_bin', columns='other_bin', values='mean_pair2Phi').reindex(index=range(10), columns=range(10))
        support = part.pivot(index='RH_bin', columns='other_bin', values='supported').reindex(index=range(10), columns=range(10)).fillna(False)
        image = ax.imshow(np.ma.masked_where(~support.to_numpy(bool), matrix), cmap='RdBu_r', vmin=-limit, vmax=limit,
                          origin='lower', aspect='equal')
        ax.set_facecolor('#e1e1e1')
        for r in range(10):
            for c in range(10):
                if not support.iloc[r,c]:
                    ax.text(c,r,'×',ha='center',va='center',color='#666666',fontsize=9)
        ax.set_xticks(range(10), [str(i + 1) for i in range(10)])
        ax.set_yticks(range(10), [str(i + 1) for i in range(10)])
        ax.set_xlabel(('O₃' if target == 'CPM' else 'PM₂.₅') + '浓度十分位组（低 → 高）')
        ax.set_ylabel('相对湿度十分位组（低 → 高）')
        ax.set_title(f'({chr(97+panel)}) ' + ('PM₂.₅响应：RH × O₃' if target == 'CPM' else 'O₃响应：RH × PM₂.₅'),
                     loc='left', fontsize=10)
    fig.subplots_adjust(left=.07, right=.86, top=.90, bottom=.15, wspace=.26)
    cax = fig.add_axes([.89, .22, .017, .6])
    fig.colorbar(image, cax=cax, label='平均精确配对贡献 2Φ（各目标原始浓度尺度）')
    fig.text(.07,.035,'灰色×：不足30站点日或10个日期；仅展示条件关联，不表示化学反应速率或因果协同。', fontsize=8)
    save_figure(fig, 'Fig03_双目标条件交互_支持掩膜')
    return result


def performance():
    data = pd.read_csv(MODELS / 'OOF_双目标各规格逐站日预测.csv')
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), sharex=True)
    colors = ['#176aa6', '#d95f02', '#357b4a']
    specs = ['weather', 'weather_history', 'conditional_current']
    labels = ['当日气象', '当日＋前期气象', '气象＋同日另一污染物']
    from validate_changsha_models_extended import metrics
    for row, target in enumerate(['CPM', 'CO3']):
        for spec, color, label in zip(specs, colors, labels):
            values = []
            linear = []
            for year, part in data.groupby('custom_year', sort=True):
                values.append((year, metrics(part[target], part[f'pred_{target}__{spec}__XGB'])))
                linear.append((year, metrics(part[target], part[f'pred_{target}__{spec}__Ridge'])))
            years = [y for y, m in values]
            axes[row,0].plot(years, [m['RMSE'] for y,m in values], '-o', color=color, ms=3.5, label=label)
            axes[row,1].plot(years, [m['R2'] for y,m in values], '-o', color=color, ms=3.5)
        baseline = [metrics(p[target], p[f'pred_{target}__site_season_median']) for _, p in data.groupby('custom_year')]
        axes[row,0].plot(years, [m['RMSE'] for m in baseline], '--s', color='#666666', ms=3, label='训练期站点×季节中位数')
        axes[row,1].plot(years, [m['R2'] for m in baseline], '--s', color='#666666', ms=3)
        for col, (metric, ylabel) in enumerate([('RMSE','RMSE（原始浓度尺度）'),('R2','R²')]):
            ax = axes[row,col]
            ax.set_title(f'({chr(97+row*2+col)}) ' + ('PM₂.₅' if target=='CPM' else 'O₃'), loc='left', fontsize=10)
            ax.set_ylabel(ylabel)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y', alpha=.2, lw=.5)
            ax.set_xticks(years, [str(y) for y in years], fontsize=8)
            if col==1: ax.axhline(0, color='#666666', lw=.7)
            if row==1: ax.set_xlabel('独立外测研究年（当年3月至次年2月）')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5,-.005),
               ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.08,right=.98,top=.96,bottom=.18,hspace=.28,wspace=.23)
    save_figure(fig,'Fig01_双目标逐年时间外验证')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    metadata, ordinary, pairs, fingerprints = load()
    summaries, combined = summarize(ordinary)
    heatmap(summaries, combined, 'weather', 'Fig02a_气象类别内双目标贡献_纯气象规格')
    heatmap(summaries, combined, 'conditional_current', 'Fig02b_气象类别内双目标贡献_条件规格')
    interaction_tables(pairs)
    performance()
    (OUT / '解释汇总元数据.json').write_text(json.dumps({
        'script_sha256': sha(__file__), 'model_signature': metadata['signature'],
        'source_sha256': sha(SOURCE), 'n_configuration_years': 42, 'oof_per_configuration': 24974,
        'group_definition': 'Sum signed SHAP over component columns, then take absolute value per row before averaging.',
        'shares_denominator': 'Sum of mean absolute signed grouped SHAP over ALL groups, including time and site controls.',
        'meteo_top3_definition': '11 contemporary meteorological groups only; time/site and other pollutant not ranked as weather.',
        'case_selection_performed_here': False, 'new_threshold_bootstrap_performed': False,
        'pooled_zero_crossing_inferred': False, 'input_fingerprints': fingerprints,
        'output_sha256': {p.name: sha(p) for p in OUT.glob('*.csv')},
        'figure_sha256': {p.name: sha(p) for p in FIG.glob('Fig0[123]*')},
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('EXPLANATION_SUMMARY_COMPLETE', len(summaries), 'rows', flush=True)


if __name__ == '__main__':
    main()
