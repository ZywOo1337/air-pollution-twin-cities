"""Plot the frozen 19-group weather-history OOF contributions and class profiles.

No fits, no reinterpretation of contribution signs, no changes to the owning
summary/metadata.  Weather rankings exclude controls and the conditional other
pollutant, while every share keeps the complete model-group denominator.
"""

import hashlib
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT, write_csv
from met_benchmark_common import plt, style
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


BASE = ROOT / 'outputs/changsha_stage2_stage3_20261111'
INPUT = BASE / '解释复核/OOF_全部分组贡献_按目标规格与情境.csv'
SUMMARY_META = BASE / '解释复核/解释汇总元数据.json'
PROTOCOL = BASE / '双目标验证/运行协议.json'
TRAINING_META = BASE / '双目标验证/双目标验证计算元数据.json'
PROFILES = ROOT / 'outputs/changsha_kmeans_for_advisor_annotated_20261106/类别特征与占比.csv'
FIGURES = BASE / '论文图'
ADVISOR = BASE / '导师材料'
STEM = 'Fig02c_气象类别内双目标贡献_前期气象扩展'
CURRENT = ['近地面风速', '近地面风向', '高空风速', '高空风向', '气温', '边界层高度',
           '相对湿度', '海平面气压', '太阳辐射', '总云量', '降水']
PAST = ['前期相对湿度', '前期边界层高度', '前期气温', '前期太阳辐射', '前期降水']
CONTROLS = ['年内季节周期', '长期时间趋势', '站点']
DISPLAY = CURRENT + PAST + CONTROLS
SEASON_CODES = [('春季', 'SPR', 3), ('夏季', 'SUM', 2), ('秋季', 'AUT', 3), ('冬季', 'WIN', 3)]
REGIMES = [f'{prefix}-C{number}' for _, prefix, k in SEASON_CODES for number in range(1, k + 1)]
PALETTE = ['#0072B2', '#D55E00', '#008267']
TARGET_NAMES = {'CPM': 'PM₂.₅', 'CO3': 'O₃'}
SPEC_NAMES = {'weather': '当日气象26列', 'weather_history': '当日与前期气象35列',
              'conditional_current': '气象与同日另一污染物27列'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ordered_weather(frame, include_past=False):
    groups = CURRENT + (PAST if include_past else [])
    selected = frame.set_index('feature_group').reindex(groups)
    if selected.mean_abs_signed_group_SHAP.isna().any():
        raise ValueError('Missing a prespecified weather attribution group.')
    return selected.sort_values('mean_abs_signed_group_SHAP', ascending=False, kind='stable')


def class_table(summary, profiles):
    rename = {'season': '季节', 'cluster': '季内类别编号', 'code': '气象类别代码', 'description': '原气象类别描述',
              'n': '原聚类全期站点日数', 'fraction': '原聚类占本季比例', 'site_n': '原聚类站点数',
              'date_n': '原聚类日期数', 'WS_mean': '合成风速均值_m每秒', 'BLH_mean': '边界层高度均值_m',
              'WD_circular_mean_deg': '来向圆均值_度', 'direction_R': '来向集中度R'}
    for prefix, label, unit in [('WS', '合成风速', 'm每秒'), ('BLH', '边界层高度', 'm')]:
        for suffix, quantile in [('min', '最小值'), ('q25', '下四分位数'), ('median', '中位数'),
                                 ('q75', '上四分位数'), ('max', '最大值')]:
            rename[prefix + '_' + suffix] = f'{label}{quantile}_{unit}'
    for sector, chinese in zip(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'], ['北', '东北', '东', '东南', '南', '西南', '西', '西北']):
        rename['p_' + sector] = chinese + '来向比例'
    if set(profiles.columns) != set(rename):
        raise ValueError('The original class-profile schema changed; do not silently omit physical fields.')
    profile = profiles.rename(columns=rename).set_index('气象类别代码')
    records = []
    regimes = summary.loc[summary.context.eq('regime')]
    for target in ['CPM', 'CO3']:
        for spec in ['weather', 'weather_history', 'conditional_current']:
            for code in REGIMES:
                rows = regimes.loc[regimes.target.eq(target) & regimes.spec.eq(spec) & regimes.context_value.eq(code)]
                expected_groups = {'weather': 14, 'weather_history': 19, 'conditional_current': 15}[spec]
                if len(rows) != expected_groups or rows.feature_group.duplicated().any():
                    raise ValueError('Every target/spec/class requires exactly the full group set.')
                np.testing.assert_allclose(rows.share_of_all_groups_pct.sum(), 100., rtol=0, atol=1e-6)
                if rows.n_records.nunique() != 1 or rows.n_dates.nunique() != 1:
                    raise ValueError('A class attribution summary has inconsistent sample counts.')
                ranked = ordered_weather(rows, spec == 'weather_history')
                record = {'响应污染物': TARGET_NAMES[target], '原目标字段': target, '模型规格': SPEC_NAMES[spec],
                          '原规格代码': spec, '气象类别代码': code,
                          **profile.loc[code].to_dict(), '本轮OOF站点日数': int(rows.n_records.iloc[0]),
                          '本轮OOF日期数': int(rows.n_dates.iloc[0]), '模型全部分组数': expected_groups,
                          '参与气象排名组数': len(ranked),
                          '气象排名口径': '当日11组与前期5组合并排名' if spec == 'weather_history' else '仅当日11组气象排名',
                          '贡献占比分母': '本目标本规格本类全部分组的平均绝对贡献之和，包含控制及条件污染物组'}
                for rank, (feature, value) in enumerate(ranked.head(3).iterrows(), 1):
                    record[f'气象Top{rank}变量'] = feature
                    record[f'气象Top{rank}平均绝对SHAP_目标原表量纲'] = value.mean_abs_signed_group_SHAP
                    record[f'气象Top{rank}占全部分组贡献_百分比'] = value.share_of_all_groups_pct
                records.append(record)
    result = pd.DataFrame(records)
    if len(result) != 66 or result.duplicated(['原目标字段', '原规格代码', '气象类别代码']).any():
        raise AssertionError('Expected 2 targets × 3 specifications × 11 class-profile rows.')
    return result


def history_figure(summary):
    style()
    selected = summary.loc[summary.context.eq('regime') & summary.spec.eq('weather_history')].copy()
    if len(selected) != 418:
        raise ValueError('Expected both 19×11 weather-history attribution matrices.')
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 9.3), sharey=True)
    fig.subplots_adjust(left=.168, right=.918, top=.876, bottom=.194, wspace=.065)
    norm, cmap = Normalize(0, 40), plt.get_cmap('viridis')
    if selected.share_of_all_groups_pct.max() > 40:
        raise ValueError('The predeclared display range would clip a value; extend it explicitly.')
    annotations, top_records = [], []
    for panel, (target, ax) in enumerate(zip(['CPM', 'CO3'], axes)):
        part = selected.loc[selected.target.eq(target)]
        matrix = part.pivot(index='feature_group', columns='context_value', values='share_of_all_groups_pct').reindex(index=DISPLAY, columns=REGIMES)
        if matrix.isna().any().any():
            raise ValueError('Missing contribution cells must not be presented as zero.')
        np.testing.assert_allclose(matrix.sum(axis=0), 100., rtol=0, atol=1e-6)
        image = ax.imshow(matrix.to_numpy(), cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
        ax.set_xticks(range(11), [code.split('-')[1] for code in REGIMES], fontsize=9.5)
        ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=5)
        for label, code in zip(ax.get_xticklabels(), REGIMES):
            label.set_color(PALETTE[int(code[-1]) - 1])
            label.set_fontweight('bold')
        labels = [name.replace('近地面风速', '近地面合成风速') for name in DISPLAY]
        ax.set_yticks(range(19), labels, fontsize=9.4)
        ax.tick_params(axis='y', length=0, pad=7)
        ax.set_xticks(np.arange(-.5, 11, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 19, 1), minor=True)
        ax.tick_params(which='minor', length=0)
        ax.grid(which='minor', color='white', linewidth=.35)
        for y in [10.5, 15.5]:
            ax.axhline(y, color='white', lw=3)
        for x in [2.5, 4.5, 7.5]:
            ax.axvline(x, color='white', lw=2.4)
        begin = 0
        for season, _, k in SEASON_CODES:
            ax.text((begin + (k - 1) / 2 + .5) / 11, 1.058, season,
                    transform=ax.transAxes, ha='center', va='bottom', fontsize=10.4)
            begin += k
        ax.set_title(f'({chr(97 + panel)}) {TARGET_NAMES[target]} 响应', loc='left', fontsize=13.0, pad=50, weight='bold')
        for column, code in enumerate(REGIMES):
            rows = part.loc[part.context_value.eq(code)]
            ranked = ordered_weather(rows, include_past=True)
            top = ranked.head(3).index.tolist()
            for rank, feature in enumerate(top, 1):
                top_records.append({'target': target, 'Regime_code': code, 'weather_rank': rank, 'feature_group': feature})
            for row, feature in enumerate(DISPLAY):
                value = float(matrix.iloc[row, column])
                rgb = cmap(norm(value))[:3]
                lightness = float(np.dot(rgb, [.2126, .7152, .0722]))
                ink = '#111111' if lightness > .52 else 'white'
                ax.text(column, row, f'{value:.1f}', ha='center', va='center', fontsize=8.2,
                        color=ink, fontweight='bold' if feature in top else 'normal')
                if feature in top:
                    ax.add_patch(Rectangle((column - .45, row - .43), .90, .86, fill=False, edgecolor='white', linewidth=1.45))
                    ax.add_patch(Rectangle((column - .45, row - .43), .90, .86, fill=False, edgecolor='#131D24', linewidth=.45))
                annotations.append({'target': target, 'spec': 'weather_history', 'Regime_code': code,
                                    'feature_group': feature, 'share_of_all_19_groups_pct': value,
                                    'mean_abs_signed_group_SHAP': float(rows.set_index('feature_group').loc[feature, 'mean_abs_signed_group_SHAP']),
                                    'top3_among_16_weather_groups': feature in top})
            n, days = int(rows.n_records.iloc[0]), int(rows.n_dates.iloc[0])
            ax.text((column + .5) / 11, -.034, f'{n:,}\n{days}', transform=ax.transAxes,
                    ha='center', va='top', fontsize=7.3, color='#333333', linespacing=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].text(-.024, -.034, 'n\nd', transform=axes[0].transAxes, ha='right', va='top', fontsize=7.3, linespacing=1.5)
    for y in [11, 12, 13, 14, 15]:
        axes[0].get_yticklabels()[y].set_color('#81452C')
    for y in [16, 17, 18]:
        axes[0].get_yticklabels()[y].set_color('#555555')
    cax = fig.add_axes([.941, .23, .013, .61])
    bar = fig.colorbar(image, cax=cax, ticks=[0, 5, 10, 15, 20, 30, 40])
    bar.ax.tick_params(labelsize=8.4, length=2)
    bar.set_label('占本类全部19组 mean |SHAP| 之和（%）', fontsize=9.2, labelpad=8)
    fig.text(.168, .119, '边框标出当日11组与前期5组合并后的气象Top3；控制3组仍计入占比分母。', fontsize=9.0)
    fig.text(.168, .085, '前期湿度、边界层、气温、辐射组各含前1日与前3日均值；前期降水为前3日累计。', fontsize=8.5)
    fig.text(.168, .052, 'n / d 为2018—2024研究年OOF站点日数 / 日期数；类编号在各季内定义。颜色为线性0—40%，未截顶。', fontsize=8.3)
    fig.text(.168, .020, '各目标均解释本年度未见记录，模型基准随外年变化；比例是预测归因幅度，不是方差份额或因果效应。', fontsize=8.3)
    return fig, pd.DataFrame(annotations), pd.DataFrame(top_records)


def run():
    guarded = [INPUT, SUMMARY_META, PROTOCOL, TRAINING_META, PROFILES]
    before = {str(path): sha(path) for path in guarded}
    summary_meta = json.loads(SUMMARY_META.read_text(encoding='utf-8'))
    if summary_meta['output_sha256'][INPUT.name] != before[str(INPUT)]:
        raise ValueError('The owning explanation summary no longer matches its completed metadata.')
    summary = pd.read_csv(INPUT, float_precision='round_trip')
    profiles = pd.read_csv(PROFILES, float_precision='round_trip')
    if profiles.code.tolist() != REGIMES or len(profiles) != 11:
        raise ValueError('The original 11-class profile order/identity changed.')
    advisor = class_table(summary, profiles)
    fig, values, top = history_figure(summary)
    FIGURES.mkdir(parents=True, exist_ok=True)
    ADVISOR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (STEM + '.png'), dpi=450, facecolor='white')
    fig.savefig(FIGURES / (STEM + '.svg'), facecolor='white')
    plt.close(fig)
    write_csv(values, FIGURES / (STEM + '_绘图数值.csv'))
    advisor_path = ADVISOR / '原气象类别特征与双目标三规格_气象Top1和Top3.csv'
    write_csv(advisor, advisor_path)
    if any(sha(path) != before[str(path)] for path in guarded):
        raise AssertionError('A frozen input/owning metadata was modified.')
    notes = '''图为weather_history规格的年度时间外预测归因，11当日气象、5前期气象与3控制组全部保留。
每格是该目标、规格和原气象类别内mean|有符号分组SHAP|占全部19组之和的百分比，每列合计100%。
Top3在16个当日与前期气象组内重排，不复用仅含当日11组的旧排名；控制组不参加气象排名。
导师CSV保留原类别表全部物理字段，并合并2目标×3规格×11类共66行。原聚类计数/占比来自全部10年，OOF计数来自7个未见年度，分别命名。
26列与27列规格的气象排名只含11项当日气象；35列包含16项当日/前期气象。条件模型的同日另一污染物不作为气象排名，但仍在完整贡献占比分母中。
风速是原日均U/V矢量的模；方向是来向圆均值，R低时应结合原八方位比例。贡献幅度排名不表示促进/抑制、化学机制或R²份额。
本脚本只读冻结汇总，不重训练、不改写训练结果或解释汇总元数据。
'''
    (ADVISOR / '类别特征与贡献排名口径.txt').write_text(notes, encoding='utf-8')
    metadata = {'script_sha256': sha(__file__), 'input_sha256': before,
                'model_signature': summary_meta['model_signature'], 'figure_spec': 'weather_history',
                'figure_groups': DISPLAY, 'groups_in_denominator': 19, 'weather_groups_ranked': 16,
                'figure_cells': len(values), 'top3_marked_cells': int(values.top3_among_16_weather_groups.sum()),
                'advisor_rows': len(advisor), 'colormap': 'viridis', 'normalization': 'linear 0..40 percent, no clipping',
                'dpi': 450, 'models_refitted': False, 'frozen_inputs_unmodified': True,
                'output_sha256': {str(path.relative_to(BASE)): sha(path) for path in
                                  [FIGURES / (STEM + '.png'), FIGURES / (STEM + '.svg'),
                                   FIGURES / (STEM + '_绘图数值.csv'), advisor_path]}}
    (FIGURES / (STEM + '_新增图元数据.json')).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print('HISTORY_FIGURE_READY', FIGURES / (STEM + '.png'), 'cells', len(values), 'advisor_rows', len(advisor), flush=True)
    print(top.groupby('target').feature_group.value_counts().to_string(), flush=True)
    return metadata


if __name__ == '__main__':
    run()
