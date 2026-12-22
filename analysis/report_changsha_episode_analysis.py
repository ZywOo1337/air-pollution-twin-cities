"""Join the independent experiments and export the Changsha process report."""

import argparse
import hashlib
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS, load_records, write_csv
from met_benchmark_common import plt, style
from report_changsha_shap_comparison import verify_sha
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from matplotlib.dates import DateFormatter, DayLocator
import numpy as np
import pandas as pd


OUT = ROOT / 'outputs' / 'changsha_episode_analysis_20261108'
EP = OUT / '个例筛选'
VALIDATION = OUT / '模型验证'
PDF = '长沙_严格验证与典型污染过程筛选报告.pdf'
TYPE_NAMES = {'humid_pm': '高湿低边界层', 'photo_o3': '偏暖强辐射', 'compound': '颗粒物–臭氧并发'}
TYPE_COLORS = {'humid_pm': '#0072B2', 'photo_o3': '#D55E00', 'compound': '#7B3294'}
MODEL_NAMES = {'weather': '气象、时间、站点', 'weather_o3': '气象、时间、站点 + O₃',
               'weather_no_calendar': '气象、站点（无时间）*', 'weather_o3_no_calendar': '无时间 + O₃*',
               'gases': '气象、时间、站点 + 其他气体*', 'gases_o3': '其他气体 + O₃*',
               'season_median': '训练期季节中位数参照'}
REGIME_DIR = ROOT / 'outputs' / 'changsha_kmeans_for_advisor_annotated_20261106'
PLAN = Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-11/基于可解释机器学习的PM₂.₅-O₃复合污染气象驱动机制典型城市研究——以长沙与北京为例.docx')


def read_csv(folder, name, dates=()):
    return pd.read_csv(folder / name, parse_dates=list(dates))


def header(fig, title, subtitle):
    fig.text(.06, .95, title, fontsize=19, weight='bold', va='top')
    fig.text(.06, .89, subtitle, fontsize=10.1, color='#454545', va='top')


def table(fig, rows, columns, box, widths=None, size=9.2):
    ax = fig.add_axes(box)
    ax.set_axis_off()
    result = ax.table(cellText=rows, colLabels=columns, bbox=[0, 0, 1, 1], cellLoc='center', colWidths=widths)
    result.auto_set_font_size(False)
    result.set_fontsize(size)
    for (i, _), cell in result.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#DAEAF3' if i == 0 else ('#F0F5F8' if i % 2 else '#FAFBFC'))
        if i == 0:
            cell.get_text().set_weight('bold')
    return result


def prepare_context():
    qc = json.loads((OUT / '质控/个例输入质控.json').read_text(encoding='utf-8'))
    vm = json.loads((VALIDATION / '严格嵌套年度验证元数据.json').read_text(encoding='utf-8'))
    for name, digest in vm['output_sha256'].items():
        verify_sha(VALIDATION / name, digest)
    data = load_records(SOURCE)
    oof = read_csv(VALIDATION, '年度时间外OOF_全部站点日预测.csv', ['Date'])
    check = data[['source_excel_row', 'Date', 'Site']].merge(oof[['source_excel_row', 'Date', 'Site']],
             on='source_excel_row', how='inner', suffixes=('', '_oof'), validate='one_to_one')
    assert check.Date.eq(check.Date_oof).all() and check.Site.eq(check.Site_oof).all()
    data = data.merge(oof[['source_excel_row', 'pred_weather', 'pred_weather_o3', 'pred_gases_o3', 'outer_year']],
                      on='source_excel_row', how='left', validate='one_to_one')
    explanation = VALIDATION / 'OOF解释'
    explanation_meta = json.loads((explanation / 'OOF解释计算元数据.json').read_text(encoding='utf-8'))
    for name, digest in explanation_meta['output_sha256'].items():
        verify_sha(explanation / name, digest)
    oof_shap = read_csv(explanation, '逐站逐日_OOF分组SHAP_weather_o3.csv', ['Date'])
    shap_columns = {'相对湿度': 'OOF_SHAP_RH', 'O₃': 'OOF_SHAP_O3', '近地面风速': 'OOF_SHAP_ws', '边界层高度': 'OOF_SHAP_BLH'}
    data = data.merge(oof_shap[['source_excel_row', *shap_columns]].rename(columns=shap_columns),
                      on='source_excel_row', how='left', validate='one_to_one')
    daily = read_csv(EP, '逐日个例判定.csv', ['Date'])
    recommended = read_csv(EP, '推荐模拟候选.csv', ['start', 'end', 'peak_date'])
    events = read_csv(EP, '全部连续候选过程.csv', ['start', 'end', 'peak_date'])
    controls = read_csv(EP, '匹配对照.csv')
    sensitivity = read_csv(EP, '候选过程敏感性逐项.csv')
    profiles = read_csv(REGIME_DIR, '类别特征与占比.csv')
    descriptions = profiles.set_index('code').description
    context_rows, raw_rows, explanation_rows = [], [], []
    for event in recommended.itertuples():
        core = data[data.Date.between(event.start, event.end)]
        independent = core[core.pred_weather_o3.notna()]
        window = daily[daily.Date.between(event.start - pd.Timedelta(days=4), event.end + pd.Timedelta(days=2))]
        rows = sensitivity[sensitivity.event_id.eq(event.event_id) & sensitivity.station_fraction.eq(.5) & sensitivity.min_days.eq(2)]
        year_row = rows[rows.reference_mode.eq('within_year') & rows['quantile'].eq(.75)].iloc[0]
        stronger = rows[rows.reference_mode.eq('all_years') & rows['quantile'].eq(.80)].iloc[0]
        matches = controls[controls.event_id.eq(event.event_id) & controls.match_status.eq('matched')]
        row = event._asdict()
        row.pop('Index', None)
        core_daily = daily[daily.Date.between(event.start, event.end)]
        row.update({'regime_description': descriptions[event.dominant_regime], 'n_source_records': len(core),
                    'n_OOF_records': len(independent), 'OOF_coverage_fraction': len(independent) / len(core),
                    'year_adjusted_P75_core_coverage': year_row.max_core_coverage,
                    'P80_core_coverage': stronger.max_core_coverage, 'n_matched_controls': len(matches),
                    'data_window_start': event.start - pd.Timedelta(days=4),
                    'data_window_end': event.end + pd.Timedelta(days=2),
                    'data_window_expected_days': event.days + 6, 'data_window_observed_days': len(window),
                    'data_window_all_days_8_sites': len(window) == event.days + 6 and window.n_sites.ge(8).all()})
        row['PM_peak_date'] = core_daily.loc[core_daily.PM_median.idxmax(), 'Date']
        row['O3_peak_date'] = core_daily.loc[core_daily.O3_median.idxmax(), 'Date']
        row['reference_status'] = '年内参考仍保留' if year_row.max_core_coverage >= .5 else '对跨年参考期敏感'
        row['control_status'] = '有匹配对照' if len(matches) else '尚缺匹配低值对照'
        row['OOF_status'] = '全部核心有时间外预测' if len(independent) == len(core) else '早期训练起步期，暂无时间外预测'
        if len(independent):
            error = independent.pred_weather_o3 - independent.CPM
            row.update(OOF_MAE=float(error.abs().mean()), OOF_RMSE=float(np.sqrt((error ** 2).mean())), OOF_bias=float(error.mean()))
            for field, display in shap_columns.items():
                values = independent[display]
                explanation_rows.append({'event_id': event.event_id, 'model': 'strict_time_OOF_weather_o3',
                                         'feature': field, 'mean_SHAP': values.mean(), 'median_SHAP': values.median(),
                                         'positive_share': values.gt(0).mean(), 'n_records': len(independent)})
        context_rows.append(row)
        records = data[data.Date.between(row['data_window_start'], row['data_window_end'])].copy()
        records['event_id'] = event.event_id
        records['in_event_core'] = records.Date.between(event.start, event.end)
        raw_rows.append(records)
    context = pd.DataFrame(context_rows)
    write_csv(context, EP / '推荐候选综合核查.csv')
    write_csv(pd.DataFrame(explanation_rows), EP / '候选核心严格时间外归因.csv')
    write_csv(pd.concat(raw_rows, ignore_index=True), EP / '候选资料窗全部站点原始记录与独立预测.csv')
    chinese = context[['category_label', 'event_id', 'start', 'end', 'days', 'peak_date', 'mean_support_fraction',
                       'PM_median', 'O3_median', 'dominant_regime', 'regime_description', 'n_matched_controls',
                       'reference_status', 'OOF_status', 'PM_peak_date', 'O3_peak_date', 'data_window_start', 'data_window_end',
                       'data_window_observed_days', 'data_window_expected_days', 'data_window_all_days_8_sites']].rename(columns={
        'category_label': '探索类型', 'event_id': '过程编号', 'start': '核心开始', 'end': '核心结束', 'days': '连续天数',
        'peak_date': '联合增强指标最强日', 'mean_support_fraction': '平均达标站点比例（%）', 'PM_median': '逐日PM中位数的中位数',
        'O3_median': '逐日O3中位数的中位数', 'dominant_regime': '最常见日主导气象类', 'regime_description': '原气象类说明',
        'n_matched_controls': '可用匹配对照数', 'reference_status': '参考期核查', 'OOF_status': '时间外预测核查',
        'data_window_start': '资料核查开始', 'data_window_end': '资料核查结束',
        'PM_peak_date': 'PM站点中位数峰值日', 'O3_peak_date': 'O3站点中位数峰值日',
        'data_window_observed_days': '资料窗实际观测日', 'data_window_expected_days': '资料窗应有日',
        'data_window_all_days_8_sites': '资料窗全部日期至少8站'})
    chinese['平均达标站点比例（%）'] = (100 * chinese['平均达标站点比例（%）']).round(1)
    write_csv(chinese, OUT / '给导师的长沙典型过程清单.csv')
    return {'qc': qc, 'validation_meta': vm, 'source': data, 'daily': daily, 'recommended': context,
            'events': events, 'controls': controls, 'sensitivity': sensitivity,
            'scores': read_csv(VALIDATION, 'OOF_年度季节气象类别与站点指标.csv'),
            'intervals': read_csv(VALIDATION, 'OOF_臭氧增量配对日期块置信区间.csv'),
            'profiles': profiles}


def overview(ctx):
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '长沙研究下一步的实证结果', '按方案第三步筛选过程，同时补充逐年时间外验证  |  2026年11月8日')
    items = [
        ['数据核对', '35,646条 / 10站 / 3,600个观测日', '原xlsx与分析表逐字段、逐行一致'],
        ['独立验证', '7个外层研究年 / 24,974条时间外预测', '336次内层选参训练 + 42次外层训练'],
        ['模型比较', '主比较、无时间与加入其他气体敏感性', '各季、原11气象类、10站分别评价'],
        ['解释核查', '14个外折模型 / 每模型24,974条精确SHAP', '原全量与时间外解释严格按相同行比较'],
        ['过程初筛', '150个分类连续过程 / 9个展示候选', '11个高湿型 + 72个辐射型 + 67个并发型'],
        ['稳定性', '72组过程筛选设置 / 100次已有全局重训', '独立重算全部过程及10,800项覆盖判定'],
        ['对照', '14个匹配低值窗，4个对照缺位', '同年同季、同持续期、同最常见类别'],
    ]
    table(fig, items, ['已完成环节', '范围', '核查'], [.06, .43, .88, .39], [.14, .43, .43], 9.7)
    fig.text(.06, .36, '需要带入论文的三条结论', fontsize=13, weight='bold')
    paragraphs = [
        '加入O₃的总体RMSE改善较小且区间跨零，年度差异明显；单一末期留出结果不足以代表全部年份。',
        '高湿PM过程可筛出；主P75高湿且PM/O₃同站增强仅3个孤立日，没有持续2日过程。',
        '150个过程按相对分位数识别。部分类型可重叠，浓度单位和臭氧平均时段核实后方可对照污染判据。',
    ]
    for y, text in zip([.295, .225, .155], paragraphs):
        fig.text(.07, y, text, fontsize=11)
    fig.text(.06, .067, '当前清单用于后续资料核查与WRF-Chem试验设计。每个候选保留原气象类别、观测支持、对照及资料状态。', fontsize=9.7)
    return fig


def validation_figure(ctx):
    scores, intervals = ctx['scores'], ctx['intervals']
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 9))
    header(fig, '臭氧增量需要按年份核对', '严格嵌套逐年验证  |  主模型两规格各自只用过去两年验证选参  |  全部站点同日共同留出')
    fig.subplots_adjust(left=.09, right=.95, bottom=.23, top=.80, wspace=.30)
    years = list(range(2018, 2025))
    for model, color, name in [('weather', '#727272', '气象、时间、站点'), ('weather_o3', '#0072B2', '加入同日O₃')]:
        selected = scores[scores.scope.eq('annual') & scores.group_type.eq('overall') & scores.model.eq(model)].copy()
        selected['year'] = selected.outer_year.astype(int)
        selected = selected.set_index('year').reindex(years)
        axes[0].plot(years, selected.RMSE, marker='o', color=color, linewidth=1.8, label=name)
    axes[0].set_title('(a) 每年独立检验的RMSE', loc='left', fontsize=12, weight='bold')
    axes[0].set_xlabel('研究年（当年3月至次年2月）', fontsize=10)
    axes[0].set_ylabel('RMSE（CPM原表量纲）', fontsize=10)
    axes[0].legend(frameon=False, fontsize=9)
    delta = intervals[intervals.group_type.eq('overall') & intervals.comparison.eq('主比较') & intervals.metric.eq('RMSE')].copy()
    delta['order'] = delta.outer_year.map({**{str(y): i for i, y in enumerate(years)}, 'ALL': 7})
    delta = delta.sort_values('order')
    for i, row in enumerate(delta.itertuples()):
        color = '#0072B2' if row.scope == 'pooled' else '#D55E00'
        axes[1].hlines(i, row.gain_lo95, row.gain_hi95, color=color, linewidth=2)
        axes[1].plot(row.gain_baseline_minus_added, i, 'o', color=color, markersize=6)
    axes[1].set_yticks(range(8), [*map(str, years), '总体'], fontsize=10)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color='#555555', linestyle='--', linewidth=1)
    axes[1].set_xlabel('RMSE改善值（基线 − 加O₃，正值更好）', fontsize=10)
    axes[1].set_title('(b) 日期块配对95%区间', loc='left', fontsize=12, weight='bold')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E4E7E9', linewidth=.6)
    fig.text(.06, .15, '总体RMSE 24.20 → 24.05，改善0.152，日期块95%区间 [−0.170, 0.466]。', fontsize=11)
    fig.text(.06, .105, 'MAE改善0.282 [0.010, 0.547]（14日块）；28日块区间跨零。7/14/28日块的RMSE区间均跨零。', fontsize=10)
    fig.text(.06, .06, '同日观测量用于回顾性估计。2015—2017为最早训练起步段，10,672条记录保留，未伪造时间外预测。', fontsize=9.5)
    return fig


def specifications_figure(ctx):
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '模型结构与气象类别共同影响验证表现', '各规格使用同一批24,974条时间外记录  |  原聚类标签用于分层评价')
    ax = fig.add_axes([.30, .23, .34, .56])
    part = ctx['scores'].query('scope == "pooled" and group_type == "overall"').set_index('model')
    order = list(MODEL_NAMES)
    values = part.loc[order, 'RMSE']
    ax.barh(range(len(order)), values, color=['#7D8B93', '#0072B2', '#A6BAC5', '#74A9CF', '#D5A68B', '#D55E00', '#B6B6B6'])
    ax.set_yticks(range(len(order)), [MODEL_NAMES[k] for k in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 29)
    ax.set_xlabel('总体时间外RMSE（原表量纲）', fontsize=10)
    for i, value in enumerate(values):
        ax.text(value + .25, i, f'{value:.2f}', va='center', fontsize=9.5)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='x', color='#E6E6E6', linewidth=.6)
    ax.set_axisbelow(True)
    right = fig.add_axes([.75, .23, .19, .56])
    delta = ctx['intervals'].query('scope == "pooled" and group_type == "regime" and comparison == "主比较" and metric == "RMSE"').set_index('group').reindex(ctx['profiles'].code)
    right.barh(range(len(delta)), delta.gain_baseline_minus_added, color=np.where(delta.gain_baseline_minus_added.ge(0), '#0072B2', '#D55E00'))
    right.set_yticks(range(len(delta)), delta.index, fontsize=8.5)
    right.invert_yaxis()
    right.axvline(0, color='#555555', linewidth=.8)
    right.set_xlabel('加入O₃后的RMSE改善', fontsize=9.1)
    right.set_title('按原气象类别', fontsize=10.5, weight='bold')
    right.spines[['top', 'right']].set_visible(False)
    fig.text(.06, .15, '* 四种敏感性规格使用该外折主模型的共同参数和轮数；主比较两规格独立内层调优。', fontsize=9.8)
    fig.text(.06, .105, '其他气体为CO、NO₂、SO₂，同日代理量可改善回顾性估计；其贡献包含相关排放与化学状态信息。', fontsize=9.8)
    fig.text(.06, .06, '右图蓝色为误差降低，橙色为误差增加。类内记录仍按站点日逐条评价，日期块区间和站点分层见CSV。', fontsize=9.5)
    return fig


def episode_distribution(ctx):
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '连续多站过程与原气象分型对照', '主方案采用相对分位数  |  至少8站可用，至少一半站点同日满足联合条件，连续至少2日')
    definitions = [
        ['高湿低边界层', '同一站点 PM≥该站该季P75，RH≥季内P75，边界层≤季内P25', '11'],
        ['偏暖强辐射', '同一站点 O₃≥该站该季P75，气温与辐射均≥季内P75', '72'],
        ['颗粒物–臭氧并发', '同一站点同一天 PM与O₃均≥各自站点季节P75', '67'],
    ]
    table(fig, definitions, ['探索类型', '站点日联合条件', '连续过程数'], [.06, .59, .88, .22], [.20, .68, .12], 10)
    ax = fig.add_axes([.10, .235, .82, .27])
    events = ctx['events']
    x = np.arange(2015, 2025)
    for offset, (category, label) in zip([-.25, 0, .25], TYPE_NAMES.items()):
        counts = events[events.category.eq(category)].groupby('custom_year').size().reindex(x, fill_value=0)
        ax.bar(x + offset, counts, width=.23, color=TYPE_COLORS[category], label=label)
    ax.set_xticks(x)
    ax.set_xlabel('研究年（3月至次年2月）', fontsize=10)
    ax.set_ylabel('分类过程数', fontsize=10)
    ax.legend(frameon=False, fontsize=9, ncol=3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E5E5E5', linewidth=.6)
    ax.set_axisbelow(True)
    fig.text(.06, .13, '过程排序只依赖持续天数、多站支持和观测分位水平。SHAP与预测误差作为筛选后的诊断信息。', fontsize=10)
    fig.text(.06, .085, '53个全站缺测日期和季节边界均中断过程。6个源值核查日期不进入候选，原35,646条记录仍完整保留。', fontsize=9.7)
    fig.text(.06, .04, '类型可重叠，150是分类过程数。季内相对高值与化学主导机制、法规超标的界定各有不同用途。', fontsize=9.7)
    return fig


def sensitivity_figure(ctx):
    scenarios = read_csv(EP, '筛选规则敏感性.csv')
    fig, axes = plt.subplots(3, 2, figsize=(12.6, 9))
    header(fig, '候选数量对筛选规则的敏感性', '共72组设置  |  2种污染物参考期 × 4个百分位 × 3个站点比例 × 3种最短持续期')
    fig.subplots_adjust(left=.15, right=.94, top=.79, bottom=.17, hspace=.55, wspace=.20)
    for i, (category, label) in enumerate(TYPE_NAMES.items()):
        for j, (mode, title) in enumerate([('all_years', '各站各季跨年参考'), ('within_year', '各站各季逐年参考')]):
            ax = axes[i, j]
            part = scenarios[scenarios.category.eq(category) & scenarios.reference_mode.eq(mode) & scenarios.min_days.eq(2)]
            grid = part.pivot(index='quantile', columns='station_fraction', values='n_events').reindex(index=[.70, .75, .80, .90], columns=[.5, .6, .7])
            ax.imshow(grid, cmap='Blues', aspect='auto', vmin=0, vmax=max(1, grid.to_numpy().max()))
            for y, x in np.ndindex(grid.shape):
                v = grid.iloc[y, x]
                ax.text(x, y, str(int(v)), ha='center', va='center', fontsize=11,
                        color='white' if v > grid.to_numpy().max() * .58 else '#222222')
            ax.set_xticks(range(3), ['≥50%', '≥60%', '≥70%'], fontsize=9)
            ax.set_yticks(range(4), ['P70', 'P75', 'P80', 'P90'], fontsize=9)
            ax.set_title(f'{label} · {title}', loc='left', fontsize=10.4, weight='bold')
            ax.spines[:].set_visible(False)
    fig.text(.06, .103, '每格为该规则下连续至少2日的过程数，数字用于横向核对；各面板色阶单独缩放。持续3/4日结果见CSV。', fontsize=9.5)
    fig.text(.06, .06, '逐年参考用于核查长期排放趋势对“相对高值”的影响。个例稳定性另按至少保留原核心一半日期逐项核对。', fontsize=9.5)
    return fig


def shortlist_figure(ctx):
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '九个展示候选的资料与稳定性核查', '每类按观测持续性推荐3个过程  |  原始候选全部保留，质量与参考期状态单独列出')
    rows = []
    for r in ctx['recommended'].itertuples():
        year = '保留' if r.year_adjusted_P75_core_coverage >= .5 else '敏感'
        rows.append([TYPE_NAMES[r.category], r.start.strftime('%Y-%m-%d') + '\n至' + r.end.strftime('%m-%d'), str(r.days),
                     f'{r.PM_median:.1f}', f'{r.O3_median:.1f}', r.dominant_regime,
                     f'{r.mean_support_fraction:.0%}', year, str(r.n_matched_controls),
                     '完整' if r.OOF_coverage_fraction == 1 else '起步期', f'{r.data_window_observed_days}/{r.data_window_expected_days}'])
    table(fig, rows, ['类型', '核心日期', '天数', 'PM代表值', 'O₃代表值', '最常见气象类', '站点支持', '年内参考', '对照数', '时间外', '资料窗'],
          [.045, .22, .915, .58], [.13, .17, .04, .075, .075, .13, .08, .075, .05, .095, .08], 8.5)
    fig.text(.06, .14, 'PM和O₃代表值为逐日全站中位数再取事件中位数；完整原站点记录与分位信息见CSV。', fontsize=9.7)
    fig.text(.06, .105, '“年内参考保留”表示改用逐年站点季节P75后，至少一半原核心日期仍被同类连续过程覆盖。', fontsize=9.3)
    fig.text(.06, .07, '“起步期”表示2015/2016个例早于年度OOF验证起点；对照缺位保留，后续排放与组分资料需要核查。', fontsize=9.3)
    fig.text(.06, .035, '资料窗列为核心前4日至后2日的实际观测日数/应有日数。逐小时气象、化学驱动与排放仍需另行准备。', fontsize=9.3)
    return fig


def case_figure(ctx, event):
    daily = ctx['daily']
    full_dates = pd.date_range(event.start - pd.Timedelta(days=4), event.end + pd.Timedelta(days=2))
    window = daily.set_index('Date').reindex(full_dates).rename_axis('Date').reset_index()
    source = ctx['source'][ctx['source'].Date.isin(window.Date)]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9))
    header(fig, f'{TYPE_NAMES[event.category]}代表过程  {event.event_id}',
           f'核心 {event.start:%Y-%m-%d} 至 {event.end:%Y-%m-%d}  |  {event.days}日  |  最常见日主导类 {event.dominant_regime}')
    description = event.regime_description.replace('BLH', '边界层高度')
    fig.text(.06, .835, f'原聚类含义为{description}。核心包含{event.n_source_records}条原站点日记录。', fontsize=9.5)
    fig.subplots_adjust(left=.09, right=.91, top=.80, bottom=.21, hspace=.46, wspace=.36)
    x = window.Date.to_numpy()
    for ax, name, label, color in [(axes[0, 0], 'PM', 'PM₂.₅', '#0072B2'), (axes[0, 1], 'O3', 'O₃', '#D55E00')]:
        ax.fill_between(x, window[name + '_Q1'], window[name + '_Q3'], color=color, alpha=.18)
        ax.plot(x, window[name + '_median'], color=color, marker='o', markersize=3.5, label='观测站点中位数')
        ax.axvspan(event.start, event.end + pd.Timedelta(hours=23), color='#D5D5D5', alpha=.25)
        ax.set_title(label + '逐日变化', loc='left', fontsize=11.4, weight='bold')
        ax.set_ylabel('原表浓度数值', fontsize=9)
        if name == 'PM':
            prediction = source.groupby('Date').pred_weather_o3.median().reindex(window.Date)
            if prediction.notna().any():
                ax.plot(x, prediction.to_numpy(), color='#222222', linestyle='--', marker='s', markersize=2.8, label='严格时间外预测')
        ax.legend(frameon=False, fontsize=8)
    weather = axes[1, 0]
    second = weather.twinx()
    if event.category == 'photo_o3':
        left_name, right_name, left_label, right_label = 'T', 'SSR', '气温（原表数值）', '辐射（原表数值）'
    else:
        left_name, right_name, left_label, right_label = 'RH', 'BLH', '相对湿度（原表数值）', '边界层高度（原表数值）'
    weather.plot(x, window[left_name + '_median'], color='#0072B2', marker='o', markersize=3, label=left_label)
    second.plot(x, window[right_name + '_median'], color='#7B3294', marker='^', markersize=3, label=right_label)
    weather.set_ylabel(left_label, color='#0072B2', fontsize=8.5)
    second.set_ylabel(right_label, color='#7B3294', fontsize=8.5)
    second.tick_params(labelsize=8)
    weather.axvspan(event.start, event.end + pd.Timedelta(hours=23), color='#D5D5D5', alpha=.25)
    weather.set_title('气象背景与原分型', loc='left', fontsize=11.4, weight='bold')
    for ax in [axes[0, 0], axes[0, 1], weather]:
        ax.set_xlim(full_dates.min(), full_dates.max())
        ax.xaxis.set_major_locator(DayLocator(interval=max(1, len(window) // 6)))
        ax.xaxis.set_major_formatter(DateFormatter('%m-%d'))
        ax.tick_params(labelsize=8.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E7E7E7', linewidth=.6)
    shap = read_csv(EP, '推荐个例SHAP重训区间.csv')
    shap = shap[shap.event_id.eq(event.event_id) & shap.effect.eq('total')].set_index('feature').reindex(['Day_RH', 'CO3', 'ws10', 'Day_BLH'])
    ax = axes[1, 1]
    for i, row in enumerate(shap.itertuples()):
        ax.hlines(i, row.refit_mean_lo95, row.refit_mean_hi95, color='#0072B2', linewidth=2)
        ax.plot(row.baseline_mean, i, 'o', color='#0072B2', markersize=5)
    ax.set_yticks(range(4), ['相对湿度', '臭氧', '合成风速', '边界层高度'], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color='#555555', linestyle='--', linewidth=.8)
    ax.set_xlabel('事件全部记录的平均普通SHAP', fontsize=9)
    ax.set_title('原全量模型的事件归因', loc='left', fontsize=11.4, weight='bold')
    ax.tick_params(labelsize=8.5)
    ax.spines[['top', 'right']].set_visible(False)
    support = daily[daily.Date.between(event.start, event.end)][event.category + '_n_sites']
    fig.text(.06, .135, f'核心每日联合支持 {int(support.min())}–{int(support.max())}站，平均比例{event.mean_support_fraction:.0%}。最常见日主导类别占{event.regime_persistence:.0%}。', fontsize=9.3)
    fig.text(.06, .095, '阴影为各站浓度的中间50%与核心日期背景。SHAP线段为100次固定全量参考记录下重训的均值分位区间。', fontsize=9.3)
    status = '该例有完整严格时间外预测' if event.OOF_coverage_fraction == 1 else '该例处于早期训练起步段，时间外预测留空'
    fig.text(.06, .055, f'{status}；观测条件标签用于提出待检验路径，化学过程仍需组分与模式检验。', fontsize=9.3)
    return fig


def readiness_figure(ctx):
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '把候选清单转为可验证的WRF-Chem试验', '核心过程前4日至后2日先作资料覆盖核查；正式预热时段由配置与收敛检验确定')
    rows = [
        ['观测口径', 'CPM、CO3单位；臭氧是否MDA8；日表日期时区', '当前仅有数值与列名，单位/时段待核实'],
        ['逐小时观测', '污染物、风场、湿度、气温、降水；有条件补组分', '当前日表可定位日期，小时资料待补'],
        ['三维气象输入', '原生时次、垂直层、气象初始与侧边界、地表数据', '日均ERA5列不足以直接完成模式驱动'],
        ['化学与排放', '化学初始/边界、物种映射、分部门排放、年份', '逐候选在资料准备清单中标记待补'],
        ['基准模拟', '先检验天气、边界层和两种污染物的过程演变', '保留峰前积累、峰值及消散阶段'],
        ['路径检验', '再设计与液相、光化学、输送问题相对应的过程诊断', 'SHAP关联与模式机理证据分别报告'],
    ]
    table(fig, rows, ['准备环节', '需要核查的输入与输出', '当前状态'], [.06, .38, .88, .43], [.15, .47, .38], 10)
    fig.text(.06, .30, '参考文献的实际用途', fontsize=13, weight='bold')
    fig.text(.07, .24, 'Dai等（ACP 2023）提示共污染需核查化学生成与垂直输送；Zong等（ACP 2021）支持天气背景分层。', fontsize=10)
    fig.text(.07, .19, 'Zhang等（EST 2024）强调持续事件内的阶段演变；Qiu等（ACP 2026）展示长沙组分证据的条件依赖。', fontsize=10)
    fig.text(.07, .14, 'Chen等（ACP 2022）的4日预热是具体配置实例；官方WRF-Chem指南说明化学初始/边界的准备需求。', fontsize=10)
    fig.text(.06, .07, '核对过的6项原始或官方来源、适用范围、DOI与链接见参考文献核对.md。论文设想中的城市差异保留为待检验问题。', fontsize=9.5)
    return fig


def oof_explanation_figure(ctx):
    folder = VALIDATION / 'OOF解释'
    rankings = read_csv(folder, 'OOF及相同样本全量解释_分组重要性.csv')
    ranks = rankings[rankings.scope.eq('pooled') & rankings.group_type.eq('overall')]
    full = ranks[ranks.model.eq('full_weather_o3_same_OOF_rows')].set_index('feature')
    external = ranks[ranks.model.eq('weather_o3')].sort_values('rank').set_index('feature')
    names = external.index[:8]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 9))
    header(fig, '在未见年份中核查SHAP解释', '14个外折模型重放  |  精确SHAP与交互  |  两套重要性对照都限定在同24,974条参考记录')
    fig.subplots_adjust(left=.16, right=.95, top=.79, bottom=.25, wspace=.38)
    y = np.arange(len(names))
    axes[0].barh(y - .17, full.loc[names, 'mean_abs_SHAP'], height=.30, color='#9AA6AC', label='原全量拟合内解释')
    axes[0].barh(y + .17, external.loc[names, 'mean_abs_SHAP'], height=.30, color='#0072B2', label='严格时间外解释')
    axes[0].set_yticks(y, names, fontsize=10)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('平均绝对SHAP（前8组输入量）', fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].set_title('(a) 重要性集合较一致，次序有变化', loc='left', fontsize=11.3, weight='bold')
    directions = read_csv(folder, 'OOF及相同样本全量解释_RH_O3方向.csv')
    part = directions[directions.scope.eq('annual') & directions.group_type.eq('overall')
                      & directions.model.eq('weather_o3') & directions.effect.eq('ordinary_SHAP')
                      & directions.feature.eq('相对湿度')].sort_values('outer_year')
    values = part.raw_value_SHAP_spearman
    axes[1].barh(range(len(part)), values, color=np.where(values.ge(0), '#0072B2', '#D55E00'))
    axes[1].set_yticks(range(len(part)), part.outer_year, fontsize=10)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color='#555555', linestyle='--', linewidth=.8)
    axes[1].set_xlim(-.65, .65)
    axes[1].set_xlabel('原湿度值与普通SHAP的秩相关', fontsize=9.5)
    axes[1].set_title('(b) 湿度归因关系存在年度异质性', loc='left', fontsize=11.3, weight='bold')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', color='#E6E6E6', linewidth=.6)
        ax.set_axisbelow(True)
    fig.text(.06, .165, '15组重要性秩相关0.886，前5集合一致。O₃在同样本全量中排第2、时间外排第4，RH均排第5。', fontsize=10)
    fig.text(.06, .12, '年内周期、长期趋势和站点为控制量。时间外气象与O₃子集前5为气温、O₃、RH、边界层高度、近地面风向。', fontsize=9.7)
    fig.text(.06, .075, '秩相关用于描述且不涵盖全部非线性形状。各折模型与归因基准不同，合并结果用于方向/排名核查。', fontsize=9.7)
    fig.text(.06, .03, '每折原生普通贡献、对角主效应与RH–O₃配对项均已保存；本次未将跨折SHAP混合计算统一过零阈值。', fontsize=9.7)
    return fig


def humid_compound_figure(ctx):
    data = read_csv(EP, '高湿并发增强诊断.csv')
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '直接核查高湿与两种污染物并发的设想', '附加诊断  |  同站同日PM、O₃与RH都达相应分位  |  至少8站、半数站点、连续至少2日')
    rows = []
    for row in data.itertuples():
        rows.append(['跨年站点季节参考' if row.reference_mode == 'all_years' else '逐年站点季节参考',
                     f'P{int(row.quantile * 100)}', str(row.nqualifyingdays), str(row.nevents), str(row.nstationrows)])
    table(fig, rows, ['污染物参考期', '分位门槛', '达标日期数', '连续过程数', '这些日期的支持站点日'],
          [.06, .32, .88, .49], [.30, .14, .16, .16, .24], 10)
    fig.text(.06, .245, '主P75跨年参考只有3个孤立日，逐年参考有2个孤立日；两者都没有持续至少2日的过程。', fontsize=11)
    fig.text(.06, .19, 'P70下，两种参考期都定位到2020-07-25至26。这是降低门槛后的诊断候选，单独保存。', fontsize=10)
    fig.text(.06, .135, '更严格P90高湿低边界层颗粒物过程在跨年参考下为0；逐年参考下为2021-06-10至11。', fontsize=10)
    fig.text(.06, .08, '稀少性取决于参考期和联合条件。湿度正贡献、配对交互与化学生成路径需要分别检验。', fontsize=10)
    fig.text(.06, .035, '本页属于附加规则核查，未混入主方案150个分类过程与9个展示候选。完整P90过程与支持源行见CSV。', fontsize=9.7)
    return fig


def write_research_notes(ctx):
    scores = ctx['scores'].query('scope == "pooled" and group_type == "overall"').set_index('model')
    primary = ctx['intervals'].query('scope == "pooled" and group_type == "overall" and comparison == "主比较"').set_index('metric')
    models = '\n'.join(f'| {MODEL_NAMES[name]} | {row.MAE:.3f} | {row.RMSE:.3f} | {row.R2:.3f} |' for name, row in scores.iterrows())
    cases = '\n'.join(f'| {TYPE_NAMES[r.category]} | {r.start:%Y-%m-%d}至{r.end:%Y-%m-%d} | {r.days} | {r.PM_median:.1f} | {r.O3_median:.1f} | {r.dominant_regime} | {r.n_matched_controls} | {r.reference_status} |'
                      for r in ctx['recommended'].itertuples())
    text = f'''# 长沙严格验证与典型过程筛选实验记录

## 本次完成的研究步骤

按用户提供方案的第三步，筛选长沙可用于后续WRF-Chem检验的持续污染增强过程。沿用原11个季内物理扩散气象类，全部35,646条站点日记录保留，源xlsx和派生表原字段逐行一致。方案列出的高湿、光化学与协同主导属于研究假设。本轮用观测条件与模型诊断提出候选，把路径验证交给后续组分资料及化学输送试验。

目前仅有长沙。全量记录覆盖2015-03-01至2025-02-28，共3,600个观测日，跨10个3月至次年2月研究年。使用全量10年是根据此前用户全部记录纳入的要求确定。

## 先核查资料口径

与原xlsx逐字段比对，原值、站点日键和35,646个source_excel_row均一致。完整10站日3,312天，部分站覆盖288天，另有53个全站无记录日期。9个站共享一套日气象序列，1342A为另一套，因而站点数量与独立气象背景数量应分别记录。原Unix_time实际等于Python日期序数，时间处理统一用Date。

RH有25条数值略高于100，另有2条既有臭氧突变核查记录，均保留在原数据和主模型验证中。个例资格采用保守质量标记，这6个日期不进入候选。27条核查记录和相邻日期原值见质控目录。工作簿列头、注释、属性等未提供单位或时段证据，MDA8文件名只提供线索。CPM、CO3及Day_SSR使用原表数值，不换算辐射为W/m²。

## 严格嵌套逐年验证

以2018—2024研究年为7个外层检验期，每折只用外测开始之前的记录训练。内层用相邻前两研究年分别滚动验证，主模型的气象时间站点基线与加同日O₃规格各自做12组参数搜索。候选为深度2/3/4、学习率0.03/0.06和最小子权重12/30，最多1000轮、60轮早停。选择两内层最佳RMSE均值最低者，外层树数取两内层最佳轮数中位数。外层测试只预测，全部10站同一日期共同划到一侧。336次内层拟合及42次外层拟合已完成，14个最终所选候选均未触轮数上限。

24,974条记录获得严格时间外预测，最早2015—2017的10,672条作为训练起步段保留，未构造伪时间外预测。主比较两模型独立内层调优。无时间特征与加入CO、NO₂、SO₂的四个敏感性规格共享该折加O₃模型选参，便于控制规格比较，未声称各自最优。气象类仅用于分层评价。此任务是在已知同日观测天气/污染物的条件下回顾估计PM₂.₅。

| 模型 | MAE | RMSE | R² |
|---|---|---|---|
{models}

主比较RMSE改善为{primary.loc['RMSE','gain_baseline_minus_added']:.3f}，14日日期块配对95%区间为[{primary.loc['RMSE','gain_lo95']:.3f}, {primary.loc['RMSE','gain_hi95']:.3f}]。MAE改善为{primary.loc['MAE','gain_baseline_minus_added']:.3f}，区间[{primary.loc['MAE','gain_lo95']:.3f}, {primary.loc['MAE','gain_hi95']:.3f}]。配对重抽2000次，按研究年与季节分层，同日各站共同抽取，部分尾块保留。区间条件于固定OOF预测误差，不含重新选参变异。7/28日块长和核查行敏感性另见表。

2018—2020主比较误差上升，2022—2024下降。主RMSE改善在7、14、28日块下的区间均跨零；主MAE在28日块下也跨零，区间为[-0.025,0.573]。去掉25条落入OOF的源核查评分行后结论几乎不变，该项只做评分敏感性并未重训。总体RMSE增量证据较弱，O₃的贡献和预测收益随年份、协变量结构和气象类别变化。新的滚动年度检验与先前固定训练段末期留出属于不同验证任务，数值大小不直接用来宣称模型改进。

## 多站持续过程及稳定性

主方案先逐站判定，再汇总日期。污染物采用各站各季跨年P75，气象采用全季P75与边界层P25。三类联合条件分别为PM高+RH高+BLH低；O₃高+气温高+辐射高；同一站同一天PM与O₃均高。每天至少8站可用、至少50%当日可用站满足联合条件，连续至少2天。全站缺测日、季节和研究年边界均中断过程。日中位数仅用于展示，站点日原值、站点阈值、支持数和全部标签有完整导出。

主方案识别150个分类连续过程，其中高湿型11、辐射型72、同站并发型67，类型时间可重叠。按持续日数、多站比例、观测分位强度排序，每类取3个相隔至少2天的展示候选。排序不使用SHAP或预测误差。原peak_date指日站点支持比例乘目标污染百分位指标的最大日，可能与浓度最大日不同，综合表另列PM及O₃站点中位数峰值日期。候选名称中的高/低均相对于参考分布。气温原表16.3附近也可成为冬季偏暖情形，标签须连同季节解读。

敏感性组合为2种污染物参考期（跨年、各研究年）×P70/P75/P80/P90×50%/60%/70%站点比例×2/3/4日持续，共72种。216项类型过程计数和10,800项原核心覆盖率经独立重算。改用逐年P75后，2个2016高湿展示过程不保留，说明其选中依赖参考期；2023高湿过程仍保留。稳定性计数是规则敏感性，不解释为置信概率。

| 类型 | 核心日期 | 天数 | PM代表值 | O₃代表值 | 最常见日主导类 | 对照数 | 参考期状态 |
|---|---|---|---|---|---|---|---|
{cases}

HUM-20230205、SUN-20190903和DUAL-20151013分别作为三类排名第一的观测展示个例，区间说明和对照情况均需同行查看。前者原模型湿度普通SHAP为负，而低边界层贡献为正，说明按高湿条件筛到过程并不自动给出湿度正向化学促进证据。两类2015/2016候选缺乏年度OOF覆盖的状态单独标记，共4例。

事件SHAP取先前固定全量主模型及其100次全局日期块重训，在同一事件核心全部原站点记录中计算均值分位区间。它与新嵌套验证各外折重新选参的模型属于不同分析层次。区间条件于固定事件/原记录/参数，后置归因不参与候选排名。

## 未见年份中的解释核查

另重放7个外折各2个模型（主weather_o3及gases_o3），共14次额外拟合。原选参和轮数直接重用，在未见的外测年度逐条计算精确普通SHAP、4变量对角主效应及RH–O₃两对称项之和，各模型覆盖24,974条。预测重放与原OOF值、普通贡献、分组贡献和完整交互矩阵加总均经核验，原全量解释仅在完全相同的24,974行上汇总比较。

15组重要性秩相关为0.886，前5集合一致。时间外全部输入量前5为年内周期、长期趋势、气温、O₃和RH；时间项是控制量。限定气象与O₃的12组后，时间外前5为气温、O₃、RH、BLH、近地面风向。同样本全量中O₃排第2、时间外排第4，RH均排第5。加入其他气体后，O₃为18组中的第5，RH第7。

时间外RH正贡献记录约70.4%，但原值与普通SHAP的pooled秩相关为−0.151，分年度从约−0.475到+0.380变化。正贡献占比表示相对于相应模型基准上调预测，不能据此概括RH增加时始终向上。对角主效应也存在上下文依赖。各折训练分布、模型和基准不同，本次不把跨折SHAP合成统一过零阈值。HUM-20230205的时间外RH平均SHAP约−10.08、BLH约+11.34，与原全量模型的方向相符，仍属于预测归因。

## 极端与高湿并发的专门核查

按同一多站和持续性规则额外检查P90极端条件。跨年参考的极端高湿低BLH颗粒物过程为0，逐年参考为1个2021-06-10至11过程，支持为每日9/10站。全部三类、两参考期的64个P90分类过程单列保存。

同时检查PM、O₃和RH在同一站同一天共同达分位的条件。主P75跨年参考仅3个孤立日，逐年参考仅2个孤立日，均没有持续2日的过程。P70两种参考期才都出现2020-07-25至26这一个过程。该过程原全量模型配对贡献中位约−0.36，亦不支持直接贴“正协同主导”标签。这些附加诊断不混入主150过程数，完整规则和源行支持另存。

## 匹配对照和模拟准备

同一研究年、季节、持续天数和窗口最常见日主导类别下，寻找质量及覆盖达标、目标污染相对低值且不与9候选核心前后2天重叠的窗口。按季内IQR标准化后的非目标天气距离，加1倍类别组成L1距离排序，最多选2个互不重叠对照。高湿型匹配风速/BLH/温度/辐射，辐射型匹配风速/BLH/RH，并发型匹配风速/BLH/温度/RH；目标污染窗口百分位中位≤0.5，并发型逐日双高比例≤0.2。

得到14个匹配窗，4个对照位置无解并保留no_match。对照尚未控制排放、前体物和输送历史，适合提出进一步检验问题。候选资料核查窗先取核心前4日至后2日，长度借鉴具体模拟实例作资料准备，正式预热和分析期由模式配置与收敛检验确定。现有日均列不能直接替代WRF所需原生时次、三维气象和化学边界/排放输入。

WRF-Chem资料表逐例列出单位、臭氧时段、小时观测、气象/化学初始侧边界、排放年份物种、区域网格、化学方案、组分验证及时间对齐的待补状态。后续基准模拟先核对天气及污染过程，再用适当过程诊断和敏感性试验检验液相、光化学和输送假设。

## 原始文献核对

天气分型与共污染背景参考Zong等的原始区域研究；化学及垂直输送条件参考Dai等；持续过程分阶段诊断参考Zhang等；长沙组分证据的条件依赖参考Qiu等。候选百分位、站点比例和持续期为本项目明确设定并做敏感性的探索规则。

- Zong et al., 2021, ACP. https://doi.org/10.5194/acp-21-9105-2021
- Dai et al., 2023, ACP. https://doi.org/10.5194/acp-23-23-2023
- Zhang et al., 2024, EST. https://doi.org/10.1021/acs.est.3c03884
- Qiu et al., 2026, ACP. https://doi.org/10.5194/acp-26-2411-2026
- Chen et al., 2022, ACP. https://doi.org/10.5194/acp-22-1825-2022
- NOAA/GSL, WRF-Chem4.4官方指南. https://ruc.noaa.gov/wrf/wrf-chem/Users_guide.pdf

各原文实际支持的结论与访问局限见参考文献核对.md。未用参考论文中的机制预期替代长沙实测结果。

## 复现入口

```powershell
python analysis/audit_changsha_episode_inputs.py
python analysis/validate_changsha_models_extended.py
python analysis/check_changsha_oof_robustness.py
python analysis/explain_changsha_oof.py
python analysis/screen_changsha_episodes.py
python analysis/check_changsha_extreme_episodes.py
python analysis/match_changsha_episode_controls.py
python analysis/report_changsha_episode_analysis.py
```

继续使用既有原始工作簿、完整聚类结果与原100次全量Bootstrap数组；本包保存本轮全部新增代码、逐站判定、OOF预测、完整调参轨迹、全部过程、敏感性、对照及资料表。
'''
    (OUT / '长沙完整实验记录与论文表述.md').write_text(text, encoding='utf-8')


def run(plan=PLAN):
    ctx = prepare_context()
    write_research_notes(ctx)
    style()
    figures = OUT / '图件'
    figures.mkdir(exist_ok=True)
    pages = [('01_实验覆盖与主要结论', overview(ctx)), ('02_严格逐年验证与臭氧增量', validation_figure(ctx)),
             ('03_模型结构和原气象类验证', specifications_figure(ctx)), ('04_过程规则与年度分布', episode_distribution(ctx)),
             ('05_筛选规则敏感性', sensitivity_figure(ctx)), ('06_九个候选综合核查', shortlist_figure(ctx))]
    for i, category in enumerate(TYPE_NAMES, 7):
        event = next(ctx['recommended'][ctx['recommended'].category.eq(category)].sort_values('rank').itertuples())
        pages.append((f'{i:02d}_{TYPE_NAMES[category]}代表个例', case_figure(ctx, event)))
    pages.append(('10_WRF-Chem资料与验证准备', readiness_figure(ctx)))
    pages.append(('11_未见年份SHAP解释核查', oof_explanation_figure(ctx)))
    pages.append(('12_极端与高湿并发专门核查', humid_compound_figure(ctx)))
    with PdfPages(OUT / PDF, metadata={'Title': '长沙严格验证与典型污染过程筛选', 'Author': ''}) as pdf:
        for name, fig in pages:
            fig.savefig(figures / (name + '.png'), dpi=400)
            pdf.savefig(fig, dpi=400)
            plt.close(fig)
    metadata = {'data_source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                'research_plan_sha256': hashlib.sha256(plan.read_bytes()).hexdigest(), 'pages': len(pages),
                'cases': ctx['recommended'].event_id.to_list(), 'report_scope': 'Changsha only',
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / '报告元数据.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print('CHANGSHA_COMPLETE_REPORT_EXPORTED', OUT / PDF, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=PLAN)
    args = parser.parse_args()
    run(args.plan)
