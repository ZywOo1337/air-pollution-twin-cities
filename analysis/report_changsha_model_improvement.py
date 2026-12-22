"""Report measured defects, controlled model revisions, and their limits."""

import hashlib
import json
from pathlib import Path

from model_changsha_pm25_ozone import ROOT, SOURCE, write_csv
from met_benchmark_common import plt, style
from report_changsha_episode_analysis import header, table
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


OUT = ROOT / 'outputs/changsha_model_improvement_20261108'
RESULTS = OUT / '结果汇总'
PDF = '长沙_模型缺陷诊断与改进实验报告.pdf'
NAMES = {'old_weather_o3': '旧主模型', 'new_weather_o3': '内层优选管线',
         'ensemble_weather_o3': '优选管线10种子均值', 'roundfix_weather_o3': '只改共同轮数',
         'expanding_no_history': '同协议无历史气象', 'weather_history': '增加过去气象',
         'pollutant_history': '再加已观测污染历史', 'persistence': '前日PM持久性',
         'history_mean': '前三日均值与回退', 'new_gases_o3': '同日其他气体参照',
         'old_gases_o3': '旧同日其他气体参照', 'new_weather_o3__xgb': '改进XGB家族',
         'new_weather_o3__hybrid': '改进混合家族', 'new_weather_o3__ridge': '趋势站点线性基线',
         'tail_weight2': '高值训练权重×2', 'tail_weight4': '高值训练权重×4',
         'tail_balanced_strict': '高值混合：内层总体不增误差',
         'tail_balanced_5pct': '高值混合：内层容许增加5%'}


def read(name, folder=RESULTS, dates=()):
    return pd.read_csv(folder / name, parse_dates=list(dates))


def select_scores(scores, scope='pooled', group_type='overall', group='全部', tail='all'):
    return scores[scores.scope.eq(scope) & scores.group_type.eq(group_type) & scores.group.eq(group)
                  & scores['tail'].eq(tail)].set_index('model')


def lookup_model(scores, alternatives):
    for name in alternatives:
        if name in scores.index:
            return name
    raise ValueError(f'Missing model from {alternatives}')


def score_text(row):
    return f'{row.MAE:.3f}', f'{row.RMSE:.3f}', f'{row.R2:.3f}', f'{row.bias:+.3f}'


def intro(ctx):
    scores = ctx['overall']
    old, new = scores.loc['old_weather_o3'], scores.loc['ensemble_weather_o3']
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '长沙模型实验的缺陷与实测改进', '相同24,974条年度时间外记录  |  全部35,646条源记录保留  |  后验方法改进回测')
    items = [
        ['划分条件', '随机行R²约0.70；整日随机约0.58–0.62；末两年约0.53', '对应不同的插值与外推问题'],
        ['时间外推', '改变超出历史范围的时间值，14个旧树模型预测不变', '趋势基线、近期窗与时间加权'],
        ['高值表现', '旧主模型训练P90以上段平均低估约42.51', '单列高值误差及训练高值权重消融'],
        ['轮数口径', '原各内折分别最优，再取两轮数中位', '同轮平均曲线联合选择并做隔离消融'],
        ['信息范围', '过去气象与过去污染物提供不同增量', '真实日历滞后、持久性及同协议参照'],
        ['解释范围', '趋势/站点线性部分与气象残差分别建模', '完整可加分解及10种子重放核验'],
    ]
    table(fig, items, ['关注点', '已经核对的证据', '本轮检验'], [.06, .40, .88, .41], [.13, .53, .34], 9.7)
    fig.text(.06, .32, f'主候选信息集的RMSE  {old.RMSE:.3f} → {new.RMSE:.3f}；R²  {old.R2:.3f} → {new.R2:.3f}。', fontsize=12, weight='bold')
    fig.text(.06, .265, '重要限制：总体误差降低，高值段反而低估更多；改进效果在年份之间也不一致。', fontsize=11, color='#B24218', weight='bold')
    fig.text(.06, .21, '主预测按每折历史内层选完整管线，再固定10个种子取均值。不同家族及不改善的实验全部保留。', fontsize=10.3)
    fig.text(.06, .155, '数据已经历原回测，本轮属于方法修订后的同样本回测；新增年份或北京资料可再提供独立验证。', fontsize=10.3)
    fig.text(.06, .10, '浓度单位及日内统计时段待核实，误差沿用CPM原表量纲。原K-means类别只用于分层评价与解释。', fontsize=9.7)
    return fig


def literature_page(ctx):
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '核对文献中的高分来自什么条件', '对照原文的数据粒度、信息集、划分和指标  |  指标含义和检验任务需同时匹配')
    rows = [
        ['Grange 2018 ACP', '瑞士31站日PM₁₀；天气、时间与输送', 'R² 0.54–0.71', '80/20留出；测试集参与选参'],
        ['Vu 2019 ACP', '北京小时污染与气象、时间', '补充指标口径有差异', '明确随机70/30；差异如实列出'],
        ['Petetin 2020 ACP', 'ERA5天气、时间；近期3年训练', 'PCC 0.86，nRMSE29%', '时间滚动调参，随后月份检验'],
        ['Zhang 2024 ACP', '历史污染、预报天气、数值污染预报', 'O₃一日R² 0.65', '时间划分、TimeSeriesSplit、10种子'],
        ['Dai 2025 ACP', '小时NOₓ；天气归一化与已知扰动', 'IOA 0.84/0.82', '短期效应恢复也需要单独检验'],
        ['Roberts 2017 Ecography', '结构化数据的分块验证方法', '方法研究', '验证设计对应实际预测距离与任务'],
    ]
    table(fig, rows, ['原始文献', '数据和信息集', '原文指标示例', '验证或适用边界'], [.05, .34, .90, .47], [.20, .35, .19, .26], 9.0)
    fig.text(.06, .26, '迁移到长沙的做法包括近期训练窗、真实过去日期过程、共同时间验证、高值误差及随机种子核查。', fontsize=10.7)
    fig.text(.06, .20, 'PCC、相关平方、IOA和R²按原文定义分别记录。不同污染物、聚合时段和测试分布的误差不能直接排名。', fontsize=10.1)
    fig.text(.06, .14, '文献使用的具体3/5年窗口或5次时间滚动在本项目中需要适应现有历史长度，效益由长沙数据验证。', fontsize=10.1)
    fig.text(.06, .075, '全文核查位置、访问链接、DOI及Vu补充指标差异见文献实验设计核对.md。', fontsize=9.7)
    return fig


def split_page(ctx):
    data = read('分割方式固定模型对照.csv', OUT / '缺陷诊断')
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 9))
    header(fig, '相同模型换一种切分，分数会怎样变化', '固定516轮、深度3及其余参数  |  两种信息集  |  随机方案3个划分种子、时间方案一次')
    fig.subplots_adjust(left=.10, right=.95, top=.79, bottom=.25, wspace=.24)
    splits = ['random_row', 'random_date', 'temporal_last2']
    known = data['split'].unique().tolist()
    if 'random_date' not in known:
        splits[1] = next(x for x in known if x not in ['random_row'] and 'random' in x)
    splits[2] = next(x for x in known if x not in splits[:2])
    for j, metric in enumerate(['R2', 'RMSE']):
        for offset, model, color, label in [(-.16, 'weather_o3', '#0072B2', '气象时间站点+O₃'),
                                             (.16, 'gases_o3', '#D55E00', '再加入同日其他气体')]:
            groups = [data[data.split.eq(split) & data.model.eq(model)][metric] for split in splits]
            means = np.array([group.mean() for group in groups])
            low = np.array([group.min() for group in groups])
            high = np.array([group.max() for group in groups])
            axes[j].bar(np.arange(3) + offset, means, width=.29, color=color, label=label)
            axes[j].errorbar(np.arange(3) + offset, means, yerr=np.vstack([means - low, high - means]), fmt='none', color='#333333', capsize=3)
            for i, value in enumerate(means):
                label_height=high[i]+(.012 if metric=='R2' else .25)
                axes[j].text(i + offset, label_height, f'{value:.3f}' if metric == 'R2' else f'{value:.2f}', ha='center', va='bottom', fontsize=9)
        axes[j].set_xticks(range(3), ['随机站点日行', '整日随机分组', '末两年时间留出'], fontsize=9.6)
        axes[j].set_ylabel('R²' if metric == 'R2' else 'RMSE（原表量纲）', fontsize=10)
        axes[j].spines[['top', 'right']].set_visible(False)
        axes[j].grid(axis='y', color='#E7E7E7', linewidth=.6)
        axes[j].set_axisbelow(True)
        axes[j].set_ylim(0, max(data[metric]) * 1.18)
    axes[0].legend(frameon=False, fontsize=9)
    fig.text(.06, .16, '随机行方案几乎全部测试行在训练侧有同日其他站记录；整日随机消除同日交集，但仍是时间范围内插值。', fontsize=10)
    fig.text(.06, .11, '柱上误差线为3个随机划分种子的范围。测试分布不同，图中差异并非某个新算法的净提升。', fontsize=10)
    fig.text(.06, .06, '末两年固定模型与7年嵌套年度协议也有不同训练长度和调参口径，分别报告。', fontsize=9.7)
    return fig


def main_scores(ctx):
    scores = ctx['overall']
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '同一批时间外记录上的改进结果', '所有模型完整覆盖24,974条  |  主管线、历史过程与丰富协变量按信息范围分别展示')
    keys = ['old_weather_o3', 'roundfix_weather_o3', 'new_weather_o3', 'ensemble_weather_o3',
            'expanding_no_history', 'weather_history', 'pollutant_history', ctx['persistence'], 'new_gases_o3']
    rows = [[NAMES.get(k, '前日PM持久性'), *score_text(scores.loc[k]), str(int(scores.loc[k].nonpositive_count))] for k in keys]
    table(fig, rows, ['模型或参照', 'MAE', 'RMSE', 'R²', '偏差', '非正原生预测'], [.06, .25, .88, .55], [.36, .12, .12, .12, .14, .14], 10)
    fig.text(.06, .17, '主管线内层选择：5个外年为Ridge趋势＋残差XGB，2022/2023为纯XGB；没有按外测反选家族。', fontsize=10)
    fig.text(.06, .12, '历史污染模型按天获得已经发生的实测历史，其他气体参照含同日状态代理，信息量与主模型不同。', fontsize=10)
    fig.text(.06, .07, '原生值保留用于诊断和加性核验。统一非负约束max(原生值,0)的评分敏感性另附CSV。', fontsize=9.7)
    return fig


def annual_page(ctx):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 9))
    header(fig, '总体改善与年份差异一起报告', '原模型、内层优选和10种子均值  |  95%日期块配对区间条件于已拟合OOF误差')
    fig.subplots_adjust(left=.10, right=.95, top=.79, bottom=.23, wspace=.25)
    annual = ctx['scores'][ctx['scores'].scope.eq('annual') & ctx['scores'].group_type.eq('overall') & ctx['scores']['tail'].eq('all')]
    for model, color, label in [('old_weather_o3', '#8C8C8C', '旧模型'), ('new_weather_o3', '#56B4E9', '内层优选单种子'),
                               ('ensemble_weather_o3', '#0072B2', '10种子均值')]:
        part = annual[annual.model.eq(model)].copy().sort_values('outer_year')
        axes[0].plot(part.outer_year.astype(int), part.RMSE, color=color, marker='o', label=label)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].set_xlabel('研究年（3月至次年2月）', fontsize=10)
    axes[0].set_ylabel('时间外RMSE', fontsize=10)
    intervals = ctx['intervals']
    part = intervals[intervals.metric.eq('RMSE') & intervals.baseline_model.eq('old_weather_o3')
                     & intervals.comparison_model.eq('ensemble_weather_o3') & intervals.block_days.eq(14)].copy()
    order = {str(y): y - 2018 for y in range(2018, 2025)}
    order['ALL'] = 7
    part['order'] = part.outer_year.astype(str).map(order)
    part = part.sort_values('order')
    for i, row in enumerate(part.itertuples()):
        axes[1].hlines(i, row.gain_lo95, row.gain_hi95, color='#0072B2', linewidth=2)
        axes[1].plot(row.gain_baseline_minus_comparison, i, 'o', color='#0072B2')
    axes[1].set_yticks(range(len(part)), [str(y) if str(y) != 'ALL' else '总体' for y in part.outer_year], fontsize=10)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color='#555555', linestyle='--', linewidth=.8)
    axes[1].set_xlabel('RMSE改善值（旧 − 新，正值更好）', fontsize=9.7)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E5E5E5', linewidth=.6)
    fig.text(.06, .14, '每个外测年份单独训练、选历史策略与参数。2000次日期块重抽同日保留所有站点，另核查7/28日块。', fontsize=10)
    fig.text(.06, .09, '这是查看过旧回测结果后设计的改进实验。内部日期界线严格，后续新增资料仍是重要独立核验。', fontsize=10)
    return fig


def tail_and_regime(ctx):
    scores = ctx['scores']
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '高浓度段与原气象类别中的表现', '高值阈值只取每外折以前的训练CPM分位数，所有模型共用  |  原站点日等权评价')
    keys = ['old_weather_o3', 'ensemble_weather_o3', 'weather_history', 'pollutant_history']
    rows = []
    for tail, label in [('all', '全部记录'), ('training_P75', '训练P75及以上'), ('training_P90', '训练P90及以上')]:
        part = select_scores(scores, tail=tail)
        for k in keys:
            r = part.loc[k]
            rows.append([label, NAMES[k], str(int(r.n_records)), f'{r.RMSE:.2f}', f'{r.bias:+.2f}', f'{100*r.underestimation_share:.1f}%'])
    table(fig, rows, ['评价范围', '模型', '记录数', 'RMSE', '平均偏差', '低估比例'], [.05, .30, .56, .50], [.22, .31, .13, .12, .12, .14], 8.7)
    ax = fig.add_axes([.76, .30, .19, .50])
    selected = scores[scores.scope.eq('pooled') & scores.group_type.eq('regime') & scores['tail'].eq('all')]
    pivot = selected.pivot(index='group', columns='model', values='RMSE')
    profiles = pd.read_csv(ROOT/'outputs/changsha_kmeans_for_advisor_annotated_20261106/类别特征与占比.csv')
    gain = (pivot.old_weather_o3 - pivot.ensemble_weather_o3).reindex(profiles.code)
    ax.barh(range(len(gain)), gain, color=np.where(gain.ge(0), '#0072B2', '#D55E00'))
    ax.set_yticks(range(len(gain)), gain.index, fontsize=8.4)
    ax.invert_yaxis()
    ax.axvline(0, color='#555555', linewidth=.8)
    ax.set_title('各原气象类别的RMSE改善', fontsize=10.1, loc='left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('旧 − 新', fontsize=9)
    tail_intervals=read('训练P90高值段_配对日期块区间.csv')
    interval=tail_intervals[tail_intervals.baseline_model.eq('old_weather_o3')
                            &tail_intervals.comparison_model.eq('ensemble_weather_o3')
                            &tail_intervals.metric.eq('RMSE')&tail_intervals.block_days.eq(14)].iloc[0]
    fig.text(.06,.235,f'主均值模型P90段RMSE恶化 {-interval.gain_baseline_minus_comparison:.2f}；14日块95%差异区间 [{-interval.gain_hi95:.2f}, {-interval.gain_lo95:.2f}]。',
             fontsize=10.1,color='#B24218',weight='bold')
    fig.text(.06, .19, '偏差为预测减观测；负值表示低估。高值条件取自训练参考，未根据外测结果重新划分浓度段。', fontsize=10)
    fig.text(.06, .14, '右图沿用春3类、夏2类、秋3类、冬3类编号；类内原始站点记录完整保留。', fontsize=10)
    fig.text(.06, .09, '具体风速、风向与边界层类别描述见原类别表。每年、每站及高值加权消融结果均有完整CSV。', fontsize=9.7)
    return fig


def interventions_page(ctx):
    scores = ctx['overall']
    keys = ['old_weather_o3', 'roundfix_weather_o3', 'expanding_no_history', 'weather_history', 'pollutant_history',
            ctx['persistence'], 'new_weather_o3__xgb', 'tail_weight2', 'tail_weight4']
    rows = []
    for key in keys:
        if key not in scores.index:
            raise ValueError(f'Missing predefined intervention {key}')
        r = scores.loc[key]
        rows.append([NAMES.get(key, '前日PM持久性'), f'{r.RMSE:.3f}', f'{r.MAE:.3f}', f'{r.R2:.3f}'])
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '隔离修改，保留没有改善的实验', '轮数规则、历史信息和目标高值权重分别核查  |  加权倍率固定为2和4，两者都完整报告')
    table(fig, rows, ['对照或修改', 'RMSE', 'MAE', 'R²'], [.07, .30, .85, .50], [.46, .18, .18, .18], 10)
    fig.text(.06, .21, '只改轮数未改善总体外测表现；对共同轮数口径的修正与预测收益分别判断。', fontsize=10.5)
    fig.text(.06, .155, '过去气象相对同协议无历史参照，信息范围更可比。污染历史还与前日持久性对照。', fontsize=10.5)
    fig.text(.06, .10, '高值权重仅在训练资料内改变损失侧重，沿用XGB家族已选参数；总体与高值偏差的权衡同时保存。', fontsize=9.8)
    return fig


def history_explanation(ctx):
    folder = OUT / '历史过程参照/解释核查'
    importance = read('历史模型分组重要性.csv', folder)
    pooled = importance[importance.scope.eq('pooled') & importance.group_type.eq('overall')]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 9))
    header(fig, '较高预测分数中包含多少污染历史信息', '精确时间外TreeSHAP  |  当前气象、时间控制与过去过程分组  |  每模型完整24,974条')
    fig.text(.06,.83,'两种历史信息规格分别独立在内层调优。',fontsize=9.5,color='#555555')
    fig.subplots_adjust(left=.17, right=.95, top=.79, bottom=.24, wspace=.47)
    for ax, model, title in [(axes[0], 'weather_history', '过去气象参照'), (axes[1], 'pollutant_history', '再加入已观测污染历史')]:
        part = pooled[pooled.model.eq(model)].sort_values('rank_all').head(8)
        colors = ['#D55E00' if name == '前期PM₂.₅' else '#0072B2' for name in part.feature]
        ax.barh(range(len(part)), part.mean_abs_SHAP, color=colors)
        ax.set_yticks(range(len(part)), part.feature, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel('平均绝对分组SHAP', fontsize=10)
        ax.set_title(title, loc='left', fontsize=11.5, weight='bold')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', color='#E5E5E5', linewidth=.6)
        ax.set_axisbelow(True)
    fig.text(.06, .16, '前期PM组在7个年度都排名第1，总体占22组平均绝对贡献和的31.13%；这不是R²的份额。', fontsize=10.2)
    fig.text(.06, .11, '历史特征仅来自真实过去日期，缺日保留NaN；前日PM缺失的406条持久性参照用严格训练期中位数回退。', fontsize=9.8)
    fig.text(.06, .06, '允许当日估计时获得此前已经发生的观测。历史信息模型的高分不能直接替代气象驱动机制证据。', fontsize=9.8)
    return fig


def additive_explanation(ctx):
    data = read('集成完整可加归因.csv', OUT/'种子稳定性', ['Date'])
    groups = ['近地面风速', '近地面风向', '高空风速', '高空风向', '气温', '边界层高度',
              '相对湿度', '海平面气压', '太阳辐射', '总云量', '降水', '年内季节周期', '长期时间趋势', '站点', 'O₃']
    selected = data[data.infoset.eq('weather_o3')]
    values = selected[groups].abs().mean().sort_values(ascending=False)
    fig = plt.figure(figsize=(12.6, 9))
    header(fig, '改进管线的完整加性归因核查', '混合折的中心化线性贡献 + 各折原生树SHAP  |  10成员均值  |  逐行重构完整预测')
    ax = fig.add_axes([.16, .24, .36, .55])
    top = values.head(10)
    ax.barh(range(len(top)), top, color=['#999999' if name in ['年内季节周期','长期时间趋势','站点'] else '#0072B2' for name in top.index])
    ax.set_yticks(range(len(top)), top.index, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('平均绝对完整分组贡献', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    physical = ['O₃','相对湿度','气温','边界层高度','近地面风速','近地面风向']
    profile = pd.read_csv(ROOT/'outputs/changsha_kmeans_for_advisor_annotated_20261106/类别特征与占比.csv')
    heat = selected.groupby('Regime_code')[physical].agg(lambda x: x.abs().mean()).reindex(profile.code)
    right = fig.add_axes([.64, .24, .28, .55])
    image = right.imshow(heat, cmap='Blues', aspect='auto')
    right.set_xticks(range(len(physical)), physical, rotation=40, ha='right', fontsize=8.5)
    right.set_yticks(range(len(heat)), heat.index, fontsize=8.3)
    right.spines[:].set_visible(False)
    colorbar = fig.colorbar(image, cax=fig.add_axes([.931,.24,.01,.55]))
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label('平均绝对贡献', fontsize=8.5)
    fig.text(.06, .15, '灰色为控制项。混合折的线性项以其训练均值中心化；树分量依各折为完整XGB或残差XGB，均用原生路径背景。', fontsize=9.4)
    fig.text(.06, .105, '本图展示可加分解，不把两类背景合称统一背景的完整模型SHAP；各折及每个种子的求和误差均有核查。', fontsize=9.7)
    fig.text(.06, .06, '右图与原11气象类对应。模型、训练历史和归因方式改变后，贡献幅度差异用于模型诊断。', fontsize=9.7)
    return fig


def seed_stability(ctx):
    folder = OUT / '种子稳定性'
    source = read('全部种子逐项预测.csv', folder, ['Date'])
    ensemble = read('集成逐站日预测.csv', folder, ['Date'])
    pd.testing.assert_frame_equal(source[['source_excel_row','Date','Site']],
                                  ensemble[['source_excel_row','Date','Site']])
    rows = []
    for year in ['ALL', *range(2018, 2025)]:
        mask = np.ones(len(source), dtype=bool) if year == 'ALL' else ensemble.outer_year.eq(year).to_numpy()
        truth = ensemble.loc[mask,'CPM'].to_numpy()
        for info in ['weather','weather_o3']:
            columns = [c for c in source if c.startswith(info + '_seed_')]
            assert len(columns) == 10
            values = source.loc[mask,columns].to_numpy()
            error = np.sqrt(np.mean((values - truth[:,None])**2, axis=0))
            mean_prediction = ensemble.loc[mask,'pred_ensemble_' + info].to_numpy()
            np.testing.assert_allclose(values.mean(axis=1), mean_prediction, rtol=0, atol=1e-6)
            rows.append({'outer_year':year,'infoset':info,'n_records':len(truth),
                         'seed_RMSE_min':error.min(),'seed_RMSE_max':error.max(),
                         'seed_RMSE_mean':error.mean(),
                         'ensemble_RMSE':np.sqrt(np.mean((mean_prediction-truth)**2))})
    summary = pd.DataFrame(rows)
    write_csv(summary, folder/'十种子RMSE范围及均值.csv')
    fig, axes = plt.subplots(1,2,figsize=(12.6,9))
    header(fig,'固定参数后，随机种子带来多大波动','10个预设种子全部报告  |  外层预测取均值  |  参数、历史策略与轮数不按种子重选')
    fig.subplots_adjust(left=.10,right=.95,top=.79,bottom=.25,wspace=.25)
    for ax,info,title in zip(axes,['weather','weather_o3'],['气象候选信息集','气象 + O₃候选信息集']):
        selected = summary[summary.infoset.eq(info)&summary.outer_year.ne('ALL')]
        for i,row in enumerate(selected.itertuples()):
            ax.vlines(i,row.seed_RMSE_min,row.seed_RMSE_max,color='#777777',linewidth=2)
        ax.plot(range(7),selected.ensemble_RMSE,'o',color='#0072B2',label='10成员均值的RMSE')
        ax.plot([],[],color='#777777',linewidth=2,label='10个单种子的最小—最大值')
        ax.set_xticks(range(7),selected.outer_year.astype(str),rotation=35,ha='right')
        ax.set_xlim(-.3,6.3)
        ax.set_ylabel('年度时间外RMSE')
        ax.set_title(title,loc='left',weight='bold')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#E5E5E5',linewidth=.6)
        ax.legend(frameon=False,fontsize=8.5)
    fig.text(.06,.16,'集成较选中单种子的总体RMSE改善约0.040，14日配对区间跨0：尚不能宣称稳定提升预测能力。',fontsize=10.2)
    fig.text(.06,.11,'灰线是固定数据和管线下的种子范围，不是95%置信区间，也不包含重新调参、取样或聚类不确定性。',fontsize=10.2)
    fig.text(.06,.06,'保留每种子的预测与贡献加性核查。种子重复和固定OOF误差区间均不替代阈值的重拟合Bootstrap。',fontsize=10)
    return fig


def balanced_tail_page(ctx):
    scores=ctx['overall']
    keys=['new_weather_o3','tail_weight2','tail_weight4','tail_balanced_strict','tail_balanced_5pct']
    tail=select_scores(ctx['scores'],tail='training_P90')
    rows=[]
    for key in keys:
        if key not in scores.index:
            raise ValueError(f'Missing bounded follow-up result {key}')
        r,t=scores.loc[key],tail.loc[key]
        rows.append([NAMES[key],f'{r.RMSE:.3f}',f'{t.RMSE:.3f}',f'{t.bias:+.3f}',str(int(r.nonpositive_count))])
    fig=plt.figure(figsize=(12.6,9))
    header(fig,'针对高值缺陷，再检验受约束的混合','事后明确提出的有限补充消融  |  内层选择混合系数  |  两种误差容许度均完整报告')
    table(fig,rows,['对照或混合方案','总体RMSE','P90段RMSE','P90段偏差','非正原生预测'],
          [.06,.40,.88,.38],[.43,.14,.14,.15,.14],9.5)
    fig.text(.06,.31,'混合预测 = (1−λ)×内层优选单种子主模型 + λ×高值加权XGB模型。',fontsize=11)
    fig.text(.06,.25,'λ取0、0.25、0.5、0.75、1；加权倍率为2或4，λ=0去重后共9个候选。',fontsize=10.5)
    fig.text(.06,.19,'各外折在过去两内年重拟合组件：两内年平均总体RMSE不增加或最多增加5%，再在可行项中减小高值RMSE。',fontsize=10)
    fig.text(.06,.13,'组件参数固定为该外折历史内选配置，外层直接混合已有预测。没有按外测结果挑选两种容许度。',fontsize=10)
    fig.text(.06,.07,'内层约束能否迁移到外测需由结果检验。该补充不改变预先定义的主比较，也不保证高浓度过程已被解决。',fontsize=9.8)
    return fig


def cluster_reference(ctx):
    profiles=pd.read_csv(ROOT/'outputs/changsha_kmeans_for_advisor_annotated_20261106/类别特征与占比.csv')
    rows=[]
    for row in profiles.itertuples():
        rows.append([row.season,row.code,row.description,str(row.n),f'{row.fraction*100:.1f}%',
                     f'{row.WS_mean:.2f}',f'{row.BLH_mean:.0f}'])
    fig=plt.figure(figsize=(12.6,9))
    header(fig,'与前期季节K-means聚类保持同一条研究主线','纯物理扩散分类：近地面风速、来向的圆周编码及边界层高度  |  全部35,646条站点日')
    table(fig,rows,['季节','类别编号','原类别气象描述','站点日数','季内占比','均风速','均BLH'],
          [.05,.28,.90,.53],[.07,.12,.39,.10,.10,.10,.10],9.0)
    fig.text(.06,.20,'春3类、夏2类、秋3类、冬3类；C1/C2/C3只在各季内部编号，不代表跨季同一气象类型。',fontsize=10.3)
    fig.text(.06,.145,'类别用于比较同类天气下的模型误差与输入贡献，没有作为预测输入。RH未参与原聚类，不能按编号命名“高湿型”。',fontsize=9.9)
    fig.text(.06,.09,'所有站点记录逐条参与。9站共享一个气象序列，另1站有另一序列；站点日数不能作为独立天气样本数。',fontsize=10)
    fig.text(.06,.045,'表中描述及风速、BLH沿用原类别结果与源气象尺度。少数风向分散的类别不宜用单个平均来向概括。',fontsize=9.5)
    return fig


def advisor_figure(ctx):
    scores=ctx['overall']
    tails=select_scores(ctx['scores'],tail='training_P90')
    fig,axes=plt.subplots(2,2,figsize=(13.5,10.5))
    header(fig,'长沙模型改进：总体收益与高值不足','全部10站逐条保留  |  同一批24,974条年度时间外记录  |  先用历史内层选管线，再在外年评价')
    fig.subplots_adjust(left=.10,right=.95,top=.81,bottom=.18,wspace=.34,hspace=.55)
    keys=['old_weather_o3','ensemble_weather_o3','pollutant_history']
    labels=['旧气象+O₃','改进气象+O₃\n10种子均值','增加已观测\n过去污染历史']
    colors=['#999999','#0072B2','#D55E00']
    ax=axes[0,0]
    values=[scores.loc[k].RMSE for k in keys]
    ax.bar(range(3),values,color=colors,width=.56)
    for i,k in enumerate(keys):
        ax.text(i,values[i]+.6,f'RMSE {values[i]:.2f}\nR² {scores.loc[k].R2:.3f}',ha='center',fontsize=9)
    ax.set_xticks(range(3),labels,fontsize=9)
    ax.set_ylabel('总体RMSE（CPM原表量纲）',fontsize=10)
    ax.set_ylim(0,32)
    ax.set_title('(a) 同气象候选信息集改善；历史模型另有额外信息',loc='left',fontsize=10.3,weight='bold')
    ax=axes[0,1]
    tailkeys=['old_weather_o3','ensemble_weather_o3','tail_balanced_strict','tail_balanced_5pct','pollutant_history']
    taillabels=['旧模型','改进10种子均值','混合：内层不增误差','混合：内层容许+5%','再加过去污染历史']
    for i,k in enumerate(tailkeys):
        r=tails.loc[k]
        ax.barh(i,r.RMSE,color='#D55E00' if k=='pollutant_history' else '#0072B2',height=.6)
        ax.text(r.RMSE+.6,i,f'{r.RMSE:.2f}',va='center',fontsize=9)
    ax.set_yticks(range(5),taillabels,fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0,max(tails.loc[tailkeys].RMSE)*1.19)
    ax.set_xlabel('高值记录RMSE：观测≥外折训练PM的P90',fontsize=9)
    ax.set_title('(b) 高浓度段并未随总体误差同步改善',loc='left',fontsize=10.5,weight='bold')
    ax=axes[1,0]
    annual=ctx['scores'][ctx['scores'].scope.eq('annual')&ctx['scores'].group_type.eq('overall')&ctx['scores']['tail'].eq('all')]
    for key,color,label in [('old_weather_o3','#999999','旧模型'),('ensemble_weather_o3','#0072B2','改进10种子均值')]:
        part=annual[annual.model.eq(key)].sort_values('outer_year')
        ax.plot(part.outer_year.astype(int),part.RMSE,'o-',color=color,label=label)
    ax.set_ylabel('年度时间外RMSE',fontsize=10)
    ax.set_xlabel('研究年（当年3月至次年2月）',fontsize=9)
    ax.set_xticks(range(2018,2025))
    ax.legend(frameon=False,fontsize=9)
    ax.set_title('(c) 年际收益不一致，保留退步年份',loc='left',fontsize=10.5,weight='bold')
    ax=axes[1,1]
    selected=ctx['scores'][ctx['scores'].scope.eq('pooled')&ctx['scores'].group_type.eq('regime')&ctx['scores']['tail'].eq('all')]
    pivot=selected.pivot(index='group',columns='model',values='RMSE')
    profiles=pd.read_csv(ROOT/'outputs/changsha_kmeans_for_advisor_annotated_20261106/类别特征与占比.csv')
    gain=(pivot.old_weather_o3-pivot.ensemble_weather_o3).reindex(profiles.code)
    ax.barh(range(11),gain,color=np.where(gain.ge(0),'#0072B2','#D55E00'),height=.65)
    ax.set_yticks(range(11),[f'{r.season[0]}C{r.cluster}' for r in profiles.itertuples()],fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0,color='#555555',linewidth=.7)
    ax.set_xlabel('旧RMSE − 改进RMSE（正值为改善）',fontsize=9)
    ax.set_title('(d) 与前期11种季节气象类别对应',loc='left',fontsize=10.5,weight='bold')
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y' if ax in [axes[0,0],axes[1,0]] else 'x',color='#E7E7E7',linewidth=.6)
        ax.set_axisbelow(True)
    fig.text(.06,.11,'气象候选信息集含天气、时间和站点控制；加O₃后的预测增量不等同于因果效应。混合两种容许度均报告，未按外测择优。',fontsize=9.6)
    fig.text(.06,.075,'全部35,646条源记录保留，早期10,672条用于训练起步。各类C编号只在季内有效，风向、风速及边界层定义见完整报告第6页。',fontsize=9.6)
    fig.text(.06,.04,'本轮为看过旧回测后的方法改进，仍需新增资料独立验证。原生预测评分；浓度单位与日内口径待确认。',fontsize=9.6)
    fig.savefig(OUT/'导师汇报_改进效果与不足.png',dpi=400)
    plt.close(fig)


def write_notes(ctx):
    scores = ctx['overall']
    models = ['old_weather_o3','new_weather_o3','ensemble_weather_o3','roundfix_weather_o3','expanding_no_history',
              'weather_history','pollutant_history',ctx['persistence'],'new_gases_o3','tail_weight2','tail_weight4',
              'tail_balanced_strict','tail_balanced_5pct']
    rows = '\n'.join('| ' + ' | '.join([NAMES.get(k, '前日PM持久性'), *score_text(scores.loc[k])]) + ' |' for k in models)
    tail_scores = select_scores(ctx['scores'],tail='training_P90')
    tail_rows = '\n'.join('| ' + ' | '.join([NAMES[k],f'{tail_scores.loc[k].RMSE:.3f}',
                           f'{tail_scores.loc[k].bias:+.3f}',f'{100*tail_scores.loc[k].underestimation_share:.1f}%']) + ' |'
                           for k in ['old_weather_o3','ensemble_weather_o3','tail_weight2','tail_weight4',
                                     'tail_balanced_strict','tail_balanced_5pct','pollutant_history'])
    intervals=ctx['intervals']
    comparisons=[('old_weather_o3','ensemble_weather_o3','旧主模型 → 10种子均值'),
                 ('new_weather_o3','ensemble_weather_o3','单种子主模型 → 10种子均值'),
                 ('ensemble_weather','ensemble_weather_o3','主候选信息集增加同日O₃'),
                 ('expanding_no_history','weather_history','同协议增加过去气象'),
                 ('weather_history','pollutant_history','再增加过去污染物'),
                 (ctx['persistence'],'pollutant_history','前日持久性 → 污染历史模型')]
    interval_rows=[]
    for before,after,label in comparisons:
        result=intervals[intervals.baseline_model.eq(before)&intervals.comparison_model.eq(after)
                         &intervals.outer_year.astype(str).eq('ALL')&intervals.block_days.eq(14)&intervals.metric.eq('RMSE')]
        if len(result)!=1:
            raise ValueError(f'Expected one pooled interval for {before} versus {after}')
        r=result.iloc[0]
        interval_rows.append(f'| {label} | {r.gain_baseline_minus_comparison:.3f} | [{r.gain_lo95:.3f}, {r.gain_hi95:.3f}] |')
    pipelines=pd.DataFrame(json.loads((OUT/'改进验证/全部外层family管线.json').read_text(encoding='utf-8')))
    chosen=pipelines[pipelines.infoset.eq('weather_o3')&pipelines.selected_overall_inside_inner.eq(True)].copy()
    chosen=chosen.sort_values('outer_year')
    assert len(chosen)==7
    write_csv(chosen[['outer_year','family','policy','alpha','depth','child','selected_rounds','n_training','n_test']],
              OUT/'逐年内层选中的模型规格.csv')
    chosen_rows='\n'.join(f'| {r.outer_year} | {r.family} | {r.policy} | {r.depth} | {r.child} | {r.selected_rounds} |' for r in chosen.itertuples())
    tail_intervals=read('训练P90高值段_配对日期块区间.csv')
    tail_interval_rows='\n'.join(f'| {NAMES[r.baseline_model]} → {NAMES[r.comparison_model]} | {r.gain_baseline_minus_comparison:.3f} | [{r.gain_lo95:.3f}, {r.gain_hi95:.3f}] |'
                              for r in tail_intervals[tail_intervals.metric.eq('RMSE')&tail_intervals.block_days.eq(14)].itertuples())
    text = f'''# 长沙模型缺陷诊断与改进实验

本轮根据既有年度回测定位问题，并逐项核对6篇原始研究的方法。全部35,646条原始站点日记录保留，主比较始终使用相同24,974条年度时间外记录。2015—2017作为最早训练起步段。本轮已经看过旧回测结果，属于后验方法改进，不宣称新增盲测。各折参数与历史策略仍只用外测以前的两内层年份选择。

## 为什么其他研究分数可能更高

文献中天气归一化、回顾插值与未来年份/小时预报的任务不同。Grange2018报告日PM10站点R² 0.54—0.71；Vu2019明确随机70/30，其补充材料r²口径差异已保留；Petetin2020的0.86是PCC；Dai2025的0.84/0.82是IOA。Zhang2024的信息集还包含历史污染和数值模式预报，并使用时间划分和10种子重复。详细原文事实及DOI见文献实验设计核对.md。

固定长沙同一个516轮模型做了14次切分对照。weather_o3在随机行下R²约0.70—0.71，整日随机约0.58—0.62，末两年约0.53。随机行几乎每个测试记录在训练侧有同日其他站，整日随机消除日期交集但允许时间范围内插值。这些分数对应不同测试分布与信息条件，不能当作算法本身的净改进。

## 缺陷和实测修正

旧树模型对超历史范围的elapsed_years保持同样预测，且训练目标分布随年份漂移并出现反转。2018/2019加O3模型偏差分别+12.62/+15.94，2020又低估约9.12。训练P90以上1723条记录平均低估约42.51，低估比例约89.4%。高值误差既受预测收缩、缺少状态信息影响，也受按观测高值条件化的评价性质影响，不能仅从该偏差反推化学路径。

新主实验在每个外折、每个主候选信息集中各比较39条完整管线。18个XGB候选为深度2/4/6、child12/30与扩展/最近3年/两年半衰期加权历史；3个Ridge时间年周期站点基线；18个Ridge加气象残差树。两种主候选信息集为天气时间站点±同日O3，另对含CO、NO2、SO2的规格独立比较18个XGB候选；7外折共672条候选摘要。所有变换只在当前训练部分拟合，原Kmeans标签仅用于分层。

主管线逐年内层实际选择如下。hybrid为Ridge线性趋势、两阶年周期与站点基线加上气象残差XGBoost，xgb为纯XGBoost；这两者并非同一个拟合模型。O3候选信息集7年都选择扩展历史，均使用各折全部先前站点日；最近3年作为候选保留而未在该信息集胜出。

| 外测研究年 | 家族 | 历史策略 | 树深度 | 最小子叶权重 | 树轮数 |
|---|---|---|---|---|---|
{chosen_rows}

共同轮数按两内折同一轮次原PM RMSE均值选择，1000轮最佳达到950时按事先规则扩至2000。单独固定旧候选只改轮数没有改善外测表现，因此修正规范与实测收益分别报告。历史气象与污染模型另各6个候选，按真实日历构造过去输入，目标当日CPM没有进入输入。

## 同样本总体结果

| 模型 | MAE | RMSE | R² | 平均偏差 |
|---|---|---|---|---|
{rows}

### 改善量的条件区间

正数表示RMSE降低；负数表示退步。14日日期块、2000次重抽，7/28日敏感性见CSV。

| 比较 | RMSE改善 | 95%百分位区间 |
|---|---|---|
{chr(10).join(interval_rows)}

统一种子、候选和扩轮规则后，过去气象增量的区间仍跨零，未确认稳定收益。初版无历史参照的种子和扩轮口径存在差别，已完整保留在无历史旧参照_种子不同，本表使用实际修复并重新拟合的参照结果。

主结果是每折在内层先选管线后再外测，未用外测最低分反选家族。10个种子预先固定为20261106—20261115，参数不随种子重选、预测取均值，未挑最好种子。日期块配对区间用固定OOF误差在研究年与季节内重抽2000次，分别报告7/14/28日块长，包含年度、气象类和高值段的点指标。其区间不涵盖重新调参/拟合/聚类的全部不确定性。

这项主比较同时修改了候选参数、历史策略、模型家族和轮数选择流程，衡量的是完整流程的总体变化，不能把全部收益归于单一修改。候选搜索范围也有限，未宣称得到所有算法中的最优模型。

种子均值相对单种子的改善区间跨零，不把重复训练本身当作显著改进。集成相对旧模型总体有改善，P90高值段却退步，且2021/2022/2023的年度RMSE点估计并未改善。内层选中家族与实际各年结果完整记录，不能从外测家族最低分反选论文主模型。

近期窗候选在训练时有意只取该折过去3年，半衰期策略仍使用全部历史并改变权重。原始记录与全部外测记录完整保留，具体选中哪种历史策略在每折元数据中记录。较旧年份的资料并未从源数据删除。

## 历史信息和高值损失的含义

过去污染模型允许每日估计时得到此前已经发生的观测。前期PM三列先求逐行贡献和再取绝对值，在每外年均列第一，总体占分组平均绝对贡献和31.13%。这是归因幅度份额，不能解释为R²份额。前一日持久性用同一信息协议，406条缺前日PM的记录仅回退到该折训练站点季节中位数，全部24,974条保留。前三日均值参照也只用历史日期。

高值加权消融固定XGB家族的已选参数和轮数，仅把训练P90以上样本权重乘2或4、再归一。两倍率都报告，不用外测选倍率；总体误差与高值偏差可能有权衡。所有原生负预测均保存并计数，另对每模型统一计算max(预测,0)的物理非负输出敏感性。加性解释对应原生模型值。

### 高值不足和最后一项有限补充检验

| 模型 | P90段RMSE | P90段平均偏差 | P90段低估比例 |
|---|---|---|---|
{tail_rows}

以下是P90段专属的14日日期块区间。正数表示高值RMSE改善；条件于固定OOF预测和已观察高值记录。重抽保留全部日期块，块内只累计高值记录的损失和计数，每次按真实高值计数归一。

| 高值段比较 | RMSE改善 | 95%百分位区间 |
|---|---|---|
{tail_interval_rows}

这些高值记录是以真实观测达到或超过训练期参考分位数为条件筛选，天然也检验预测对尾部的收缩，不把负偏差单独视作化学机制证据。整体优选均值模型未解决尾部问题。

在发现高值与总体损失权衡后，另明确加入最后一个受约束混合消融。每外折固定原历史内选出的单种子主组件和XGB家族配置，重新在过去两个内年拟合主组件与高值权重2/4组件；候选混合系数0、0.25、0.5、0.75、1，λ=0去重后共9项。分别要求内层平均总体RMSE不高于主组件的1.00或1.05倍，在可行项中最小化内层平均P90段RMSE。平局依次偏向低总体RMSE、较小λ和较小倍率。内层高值评价门槛用该内年以前全部源PM参考，加权训练门槛则用该模型训练窗。

两种容许度全部外测、全部报告；不根据外测表现择一作为主模型。外层只混合已保存的原生预测，未新增窥视外测标签的拟合。内层约束并不保证未来年份也满足相同误差约束。这是一项后验提出的有限补充，与原主比较及其因果/新增盲测边界分别陈述。

## 改进模型的解释

混合模型由线性时间、两阶年周期、站点贡献与气象残差树相加。线性系数按其训练均值中心化，树用原生TreeSHAP，完整贡献加基准可逐条重构预测。两部分的背景语义不同，使用‘完整可加归因’术语，不把求和成立当作统一条件SHAP的证明。各外年模型基准不同，合并贡献用于描述输入依赖，未混成一个统一过零阈值。

历史污染参照和丰富同日气体参照的高分说明额外状态信息有用，不能将其输入贡献直接解释为气象因果作用。原全量100次Bootstrap阈值属于旧模型版本，与本轮管线区分。污染物单位、MDA8口径、Day气象统计时段仍待核实。

本轮10种子重复检验拟合随机性，固定OOF误差重抽检验预测误差差异；两者都不是老师所述“固定超参数、每次重新拟合并重新求SHAP过零点”的阈值Bootstrap。没有将旧版本阈值区间搬到改进管线，也没有把混合模型跨折贡献汇成一个统一零点。新版本的阈值若作为论文结论，需要在确定完整模型与背景定义后另作对应重拟合检验。

## 复现与资料

缺陷诊断、轮数消融、历史过程、主改进验证、独立worker、10种子、完整加性归因、持久性、高值权重和同协议无历史参照各有独立代码、参数及结果。全部候选学习曲线、选择依据、训练日期和原始预测保留。每次运行所需依赖和输入指纹随包交付，旧结果原目录保留。未来新增年份或北京资料可以进一步验证改进的跨期/跨城市适用性。
'''
    (OUT / '模型改进完整说明与论文写法.md').write_text(text, encoding='utf-8')
    columns = ['model','n_records','MAE','RMSE','R2','bias','nonpositive_count']
    summary = scores.loc[models].reset_index()[columns]
    write_csv(summary, OUT / '给导师的模型改进结果.csv')


def run():
    result_meta=json.loads((RESULTS/'共同样本比较元数据.json').read_text(encoding='utf-8'))
    for filename,expected in result_meta['output_sha256'].items():
        actual=hashlib.sha256((RESULTS/filename).read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(f'Score input has changed: {filename}')
    scores = read('总体年季类别站点与高值段误差.csv')
    overall = select_scores(scores)
    persistence = lookup_model(overall, ['persistence','history_persistence','persistence_baseline'])
    intervals = read('固定OOF误差_配对日期块区间.csv')
    ctx = {'scores': scores, 'overall': overall, 'persistence': persistence, 'intervals': intervals}
    write_notes(ctx)
    style()
    advisor_figure(ctx)
    pages = [('01_缺陷与改进总览', intro(ctx)), ('02_文献高分的条件', literature_page(ctx)),
             ('03_切分方式固定模型对照', split_page(ctx)), ('04_同样本改进结果', main_scores(ctx)),
             ('05_逐年效果与配对区间', annual_page(ctx)), ('06_原气象类别说明', cluster_reference(ctx)),
             ('07_高值段和原气象类', tail_and_regime(ctx)), ('08_轮数历史与高值加权消融', interventions_page(ctx)),
             ('09_高值受约束混合检验', balanced_tail_page(ctx)), ('10_随机种子稳定性', seed_stability(ctx)),
             ('11_历史污染的信息贡献', history_explanation(ctx)), ('12_完整加性归因与原气象类', additive_explanation(ctx))]
    figures = OUT / '图件'
    figures.mkdir(exist_ok=True)
    with PdfPages(OUT / PDF, metadata={'Title': '长沙模型缺陷诊断与改进实验', 'Author': ''}) as pdf:
        for number,(name, fig) in enumerate(pages,1):
            fig.text(.94,.02,f'{number:02d} / {len(pages):02d}',ha='right',fontsize=8.5,color='#666666')
            fig.savefig(figures / (name + '.png'), dpi=400)
            pdf.savefig(fig, dpi=400)
            plt.close(fig)
    record={'report_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'evaluation_metadata_sha256':hashlib.sha256((RESULTS/'共同样本比较元数据.json').read_bytes()).hexdigest(),
            'source_labels_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'PDF_pages':len(pages),'PNG_pages':len(pages),'PNG_dpi':400,
            'output_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in [OUT/PDF,OUT/'导师汇报_改进效果与不足.png',
                                          OUT/'模型改进完整说明与论文写法.md',OUT/'给导师的模型改进结果.csv']}}
    (OUT/'报告生成元数据.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('IMPROVEMENT_REPORT_EXPORTED', OUT / PDF, flush=True)


if __name__ == '__main__':
    run()
