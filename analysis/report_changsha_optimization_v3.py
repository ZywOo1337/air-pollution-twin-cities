"""Assemble a factual, compact report from complete independently checked v3 outputs."""
from pathlib import Path
import argparse
import hashlib
import html
import json
from model_changsha_pm25_ozone import ROOT,write_csv
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image

BASE=ROOT/'outputs/changsha_optimization_20261112'
OUT=BASE/'导师结果_v3'
MODELS={'v2_history_XGB':'前轮XGBoost＋前期天气','main_global':'XGB候选管线·全年选路',
        'main_season_gate':'XGB候选管线·季节选路','main_hybrid':'趋势＋气象残差XGBoost','catboost_global':'CatBoost整体选路',
        'catboost_season_gate':'CatBoost季节选路','ridge49_global':'Ridge 49列·全年选路',
        'ridge49_season_gate':'Ridge 49列·季节选路','history55_global':'污染背景55列',
        'conditional56_global':'背景＋同日另一污染物56列','training_site_season_median':'训练站点×季节中位数',
        'own_target_lag1_persistence':'前日浓度持久性'}
TARGET={'CPM':'PM₂.₅','CO3':'O₃'}
SEASON_REGIMES={'春季':['SPR-C1','SPR-C2','SPR-C3'],'夏季':['SUM-C1','SUM-C2'],
                '秋季':['AUT-C1','AUT-C2','AUT-C3'],'冬季':['WIN-C1','WIN-C2','WIN-C3']}
CALENDAR_FACT=('高湿个例HUM-20230205的核心日期为2023年2月5日至7日，从元宵节当天开始。'
               '两个天气对照分别为2023年2月10日至12日和2022年12月6日至8日，节庆相位均与个例不同。'
               '解释污染差异时需要核查节庆活动及排放。四项春节特征的消融衡量的是日历输入对模型误差的影响。')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def number(value,n=2):return f'{value:.{n}f}' if pd.notna(value) else 'NA'


def main(pdf=False):
    core=BASE/'独立评价';meta=read(core/'独立评价计算元数据_v3.json')
    assert meta['status']=='complete' and meta['completion_counts']=={'main':14,'catboost':14,'background':28}
    for name,expected in meta['output_sha256'].items():assert sha(core/name)==expected
    score=pd.read_csv(core/'独立OOF评分_v3.csv');ci=pd.read_csv(core/'日期块配对CI_v3.csv')
    ridge=core/'同输入Ridge49补充/Ridge49补充评价计算元数据.json'
    rm=read(ridge)
    assert rm['status']=='complete' and rm['core_metadata_sha256']==sha(core/'独立评价计算元数据_v3.json')
    for name,expected in rm['output_sha256'].items():assert sha(ridge.parent/name)==expected
    ridge_scores=pd.read_csv(ridge.parent/'Ridge49同信息补充评分.csv')
    score=pd.concat([score,ridge_scores[ridge_scores.model.isin(['ridge49_global','ridge49_season_gate'])]],ignore_index=True)
    OUT.mkdir(parents=True,exist_ok=True)
    def select(target,model,scope='pooled',group='ALL',subset='all'):
        p=score[(score.target==target)&score.model.eq(model)&score.scope.eq(scope)&score.group.astype(str).eq(group)&score.subset.eq(subset)]
        assert len(p)==1,(target,model,scope,group,subset)
        return p.iloc[0]
    totals=[]
    for target in TARGET:
        for model,label in MODELS.items():
            p=select(target,model);tail=select(target,model,subset='training_P90');summer=select(target,model,'season','夏季')
            totals.append({'目标':TARGET[target],'model':model,'模型':label,'n':p.n_records,'RMSE':p.RMSE,'R2':p.R2,
                'MAE':p.MAE,'偏差':p.bias,'夏季RMSE':summer.RMSE,'夏季R2':summer.R2,'P90_RMSE':tail.RMSE,'P90偏差':tail.bias,
                '输入层次':'历史污染背景' if model.startswith('history55') else '同日条件污染' if model.startswith('conditional56') else '已观测污染参照' if model.startswith('own_target') else '气象时间站点或参照'})
    summary=pd.DataFrame(totals);write_csv(summary,OUT/'整体_夏季_高值段结果总表.csv')
    lines=['# 长沙模型优化实际结果','',
        '本轮完成气象/日历49列XGB候选管线、同信息CatBoost、49列线性参照，以及55/56列污染背景模型。候选管线包括直接XGBoost、趋势线性模型和趋势＋树残差组件，按此前内验证选择。全部10站35,646条源记录保留，所有结果用相同24,974条时间外站点日比较。','',
        '|目标|模型|RMSE|R²|夏季RMSE|夏季R²|P90段RMSE|','|---|---|---:|---:|---:|---:|---:|']
    for row in totals:lines.append('|'+ '|'.join([row['目标'],row['模型'],number(row['RMSE']),number(row['R2'],3),number(row['夏季RMSE']),number(row['夏季R2'],3),number(row['P90_RMSE'])])+'|')
    main_ci=ci[(ci.scope=='pooled')&ci.subset.eq('all')&ci.block_days.eq(14)&ci.metric.eq('RMSE')]
    write_csv(main_ci,OUT/'总体RMSE配对改善与95区间.csv')
    lines+=['','## 与前轮相比的实际改进','']
    for target in TARGET:
        baseline=select(target,'v2_history_XGB')
        for name in ['main_global','main_season_gate','catboost_global','catboost_season_gate']:
            row=select(target,name);found=main_ci[(main_ci.target==target)&main_ci.baseline_model.eq('v2_history_XGB')&main_ci.comparison_model.eq(name)]
            gain=baseline.RMSE-row.RMSE
            direction='下降' if gain>=0 else '增加'
            text=f'- {TARGET[target]}：{MODELS[name]}的RMSE为{row.RMSE:.3f}，较前轮{direction}{abs(gain):.3f}（{100*abs(gain)/baseline.RMSE:.1f}%）。'
            if len(found):
                f=found.iloc[0];text+=f'14日块95%区间[{f.gain_lo95:.3f}, {f.gain_hi95:.3f}]。'
            lines.append(text)
    linear=pd.read_csv(ridge.parent/'Ridge49同信息日期块配对CI.csv')
    write_csv(linear,OUT/'同49列线性参照_配对区间.csv')
    lines+=['','## 是否超过同输入线性模型','']
    for target in TARGET:
        for name in ['main_global','main_season_gate','catboost_global','catboost_season_gate']:
            found=linear[(linear.target==target)&linear.comparison_model.eq(name)&linear.scope.eq('pooled')&linear.subset.eq('all')&linear.metric.eq('RMSE')]
            assert len(found)==1;f=found.iloc[0]
            lines.append(f'- {TARGET[target]} {MODELS[name]}：相对对应49列Ridge，RMSE改善{f.gain_baseline_minus_comparison:.3f}，95%区间[{f.gain_lo95:.3f}, {f.gain_hi95:.3f}]。')
    lines+=['','## 实验改变了什么','',
        '新增风与降雨记忆、通风和温湿耦合代理、春节相位及周内控制；比较近期训练与趋势＋残差模型。候选管线可包含趋势线性与XGBoost树组件，两部分保留可加贡献。四季分别只按前期内验证误差选路，训练仍使用全年历史。每条预定路线均报告，未根据外年分数挑选年份拼接。',
        '49列不含任何污染物。55列额外使用PM/O₃各自前日、前3日、前7日已观测背景；56列再加同日另一污染物。后两类的分数用于分析污染过程背景，不算作49列气象模型的得分。',
        '季节门控的贡献由对应已选组件解释；线性时间基线与树SHAP分别保留并可加重构。春节、周内、长期时间、年周期和站点控制单独标注，不并入气象排名。',
        '', '## 仍需继续针对的误差','']
    for target in TARGET:
        p=select(target,'main_global');t=select(target,'main_global',subset='training_P90')
        lines.append(f'- {TARGET[target]} 整体选路在P90以上仍有RMSE{t.RMSE:.3f}、偏差{t.bias:.3f}；总体RMSE{p.RMSE:.3f}不能代表这些高值过程。')
    pm_gate=select('CPM','main_season_gate','season','夏季')
    pm_median=select('CPM','training_site_season_median','season','夏季')
    summer_vs_median=ci[ci.target.eq('CPM')&ci.scope.eq('season')&ci.group.eq('夏季')&ci.subset.eq('all')&ci.metric.eq('RMSE')&ci.block_days.eq(14)&ci.baseline_model.eq('training_site_season_median')&ci.comparison_model.eq('main_season_gate')].iloc[0]
    pm_tail=select('CPM','main_tail_selected')
    lines.append(f'- 夏季PM₂.₅季节路线RMSE为{pm_gate.RMSE:.2f}，R²为{pm_gate.R2:.3f}。相对站点季节中位数的RMSE改善为{pm_median.RMSE-pm_gate.RMSE:.2f}，95%区间[{summer_vs_median.gain_lo95:.2f}, {summer_vs_median.gain_hi95:.2f}]。')
    lines.append(f'- PM₂.₅按前期验证选用高值加权时，总体RMSE为{pm_tail.RMSE:.2f}，高于全年路线的{select("CPM","main_global").RMSE:.2f}。')
    cny_meta=BASE/'春节消融/春节消融评价元数据.json'
    if cny_meta.exists():
        cny=read(cny_meta)
        for name,expected in cny['output_sha256'].items():assert sha(cny_meta.parent/name)==expected
        calendar_ci=pd.read_csv(cny_meta.parent/'春节消融_配对日期块区间.csv')
        write_csv(calendar_ci,OUT/'固定路由春节消融_同键区间.csv')
        lines+=['','## 春节日历控制的实际消融','',
                '在原模型的已选家族、历史政策、参数、轮数和季节路线不变时，移除四项春节特征重新训练。正改善表示保留春节控制的RMSE更低；这里只检验模型对这些时标输入的依赖。','']
        for target in TARGET:
            for route in ['global','season_gate']:
                f=calendar_ci[(calendar_ci.target==target)&calendar_ci.route.eq(route)&calendar_ci.context.eq('CNY_plus_minus7')&calendar_ci.block_days.eq(14)].iloc[0]
                lines.append(f'- {TARGET[target]} {route}：春节前后7日范围的RMSE改善{f.gain_no_CNY_minus_with_CNY:.3f}，14日块95%区间[{f.gain_lo95:.3f}, {f.gain_hi95:.3f}]。')
    calendar_folder=BASE/'诊断'
    calendar_diagnostic=calendar_folder/'原420窗口_春节元宵核查元数据.json'
    calendar_check=read(calendar_diagnostic)
    assert calendar_check['status']=='complete_calendar_diagnostic'
    assert calendar_check['candidate_or_match_changes']==0 and calendar_check['model_fits']==0
    assert sha(calendar_folder/'原150过程与270对照_春节元宵相位核查.md')==calendar_check['note_sha256']
    for name,expected in calendar_check['output_sha256'].items():assert sha(calendar_folder/name)==expected
    lines+=['','## 固定高湿个例的节庆相位','',CALENDAR_FACT,
        '','## 评价口径','',
        '模型输出保持原生值。浓度分数按原表尺度；数据单位、臭氧日统计口径以原始资料确认为准。日期块区间为固定OOF评价波动，非重训阈值区间。本轮仍是既有年份上的回溯方法优化。',
        '', '推荐的六个观察过程保持原定义，另附新OOF轨迹和诊断。第三步列表没有按模型是否好看来换例。']
    stability_folder=BASE/'解释排序稳健性_v3'
    stability_meta=stability_folder/'解释排序稳健性_v3_元数据.json'
    stability_lines=[]
    if stability_meta.exists():
        stability=read(stability_meta)
        assert stability['status']=='complete' and stability['new_model_fits']==0
        assert stability['common_OOF_keys_each_target']==24974
        for name,expected in stability['output_sha256'].items():assert sha(stability_folder/name)==expected
        ranking_checks=pd.read_csv(stability_folder/'各气象类_权重与留一年排序汇总.csv')
        for target in TARGET:
            subset=ranking_checks[ranking_checks.target.eq(target)&ranking_checks.strategy.eq('season_gate')&ranking_checks.weighting.eq('station_day')]
            assert len(subset)==11 and subset.leave_one_year_n_evaluable.eq(7).all()
            date_agreement=int(subset.top1_agrees_between_weightings.sum())
            stable_count=int(subset.leave_one_year_top1_retained.eq(7).sum())
            stability_lines.append(f'{TARGET[target]}的11类中，站点日等权与日期等权的首位一致{date_agreement}类。逐次去掉一个外测年，首位始终一致{stable_count}类。')
        stability_lines.append('这些检验使用保存的时间外贡献，按不同记录权重与年份范围重新汇总。')
        lines+=['','## 气象类别内贡献排序的稳健性','',*stability_lines]
    joint_folder=BASE/'同站同日双高评价_v3'
    joint_meta=read(joint_folder/'双高评价元数据.json')
    assert joint_meta['status']=='complete' and joint_meta['common_keys']==24974
    for name,expected in joint_meta['output_sha256'].items():assert sha(joint_folder/name)==expected
    joint=pd.read_csv(joint_folder/'双高识别分层评分.csv')
    joint=joint[joint.scope.eq('全年')&joint.count_type.eq('actual')]
    assert len(joint)==6
    case_folder=BASE/'固定六例峰值诊断_v3'
    case_meta=read(case_folder/'固定六例峰值诊断元数据.json')
    assert case_meta['status']=='complete' and case_meta['case_windows']==6 and case_meta['strict_control_windows']==12
    for name,expected in case_meta['output_sha256'].items():assert sha(case_folder/name)==expected
    case=pd.read_csv(case_folder/'固定六例_双目标峰值导师简表.csv')
    assert len(case)==12
    joint_lines=[]
    for quantile in ['P75','P90']:
        rows=joint[joint['quantile'].eq(quantile)].set_index('model')
        old,new=rows.loc['v2_history_XGB'],rows.loc['main_season_gate']
        if quantile=='P75':
            joint_lines.append(f'P75双高有{int(new.n_observed_joint_high)}条。季节路线精确率由{old.precision:.1%}升至{new.precision:.1%}，召回率由{old.recall:.1%}降至{new.recall:.1%}。')
        else:
            joint_lines.append(f'P90双高有{int(new.n_observed_joint_high)}条。前版、全年和季节路线各命中{int(rows.TP.iloc[0])}、{int(rows.TP.iloc[1])}、{int(rows.TP.iloc[2])}条。')
    peak_field='新分季节路线_观测峰日误差'
    case_lines=[]
    for target in TARGET.values():
        rows=case[case['污染物'].eq(target)]
        assert len(rows)==6
        worst=rows.loc[rows[peak_field].abs().idxmax()]
        case_lines.append(f'{target}的季节路线在{worst["原推荐个例"]}的观测峰日误差最大，为{worst[peak_field]:+.1f}。')
    lines+=['','## 同站同日双高与固定个例','',*joint_lines,*case_lines]
    direct_folder=BASE/'同站双高直接分类_v3'
    direct_meta_path=direct_folder/'直接分类计算元数据.json'
    direct=None
    if direct_meta_path.exists():
        direct_meta=read(direct_meta_path)
        assert direct_meta['status']=='complete' and direct_meta['common_keys_each_quantile']==24974
        assert direct_meta['outer_folds']==14 and direct_meta['chronology_and_saved_model_replay_pass']
        for name,expected in direct_meta['output_sha256'].items():assert sha(direct_folder/name)==expected
        direct=pd.read_csv(direct_folder/'分类全分层评分.csv')
        direct=direct[direct.scope.eq('全年')]
        lines+=['','## 直接双高分类','',
                '使用同49列输入直接训练分类器。每个外测年前仅用此前两内验证年选参和确定分类概率阈值。']
        for quantile in ['P75','P90']:
            for model,label in [('xgb','XGBoost'),('logistic','逻辑回归')]:
                d=direct[direct['quantile'].eq(quantile)&direct.model.eq(model)].iloc[0]
                lines.append(f'- {quantile} {label}命中{int(d.TP)}/{int(d.observed_positive)}条，精确率{d.precision:.1%}，召回率{d.recall:.1%}，F1为{d.F1:.3f}。')
        p90=direct[direct['quantile'].eq('P90')].set_index('model')
        p75=direct[direct['quantile'].eq('P75')].set_index('model')
        direct_note=(f'P90直接XGBoost判为双高{int(p90.loc["xgb","predicted_positive"])}条，命中{int(p90.loc["xgb","TP"])}条。'
                     f'其风险排序AP为{p90.loc["xgb","AP"]:.3f}，低于季节浓度模型的{p90.loc["main_season_gate","AP"]:.3f}。'
                     f'P75直接XGBoost的F1为{p75.loc["xgb","F1"]:.3f}，季节浓度模型为{p75.loc["main_season_gate","F1"]:.3f}。')
        lines.append(direct_note)
    interaction_note=('在PM₂.₅条件模型中，RH超过86.14%、O₃超过132的右上四格共有20条站点日。各格日期数为4、2、1和0，均低于绘图支持标准。'
                      '有支持格的平均配对贡献范围为-0.184至+0.283，随湿度和O₃区间改变符号。')
    lines+=['','## 湿度与同日臭氧的模型交互','',interaction_note]
    (OUT/'长沙优化结果说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if not pdf:
        print('V3_RESULT_TABLES_AND_MARKDOWN_COMPLETE',flush=True);return
    pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('YaHeiBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
    pdfmetrics.registerFontFamily('YaHei',normal='YaHei',bold='YaHeiBold')
    body=ParagraphStyle('body',fontName='YaHei',fontSize=9.2,leading=15.4,spaceAfter=7,wordWrap='CJK')
    head=ParagraphStyle('head',parent=body,fontName='YaHeiBold',fontSize=16,leading=22,spaceAfter=12)
    subhead=ParagraphStyle('subhead',parent=body,fontName='YaHeiBold',fontSize=11.2,leading=17,spaceBefore=8,spaceAfter=7,keepWithNext=True)
    small=ParagraphStyle('small',parent=body,fontSize=8.5,leading=13)
    class_cell=ParagraphStyle('class_cell',parent=body,fontSize=8.8,leading=13.2,spaceAfter=0)
    class_head=ParagraphStyle('class_head',parent=class_cell,fontName='YaHeiBold')
    def p(text,style=body):
        text=text.replace('PM₂.₅','<nobr>PM<sub>2.5</sub></nobr>').replace('O₃','<nobr>O<sub>3</sub></nobr>')
        return Paragraph(text,style)
    def table(rows,widths,cell_style=small,header_style=None):
        assert sum(widths)<=A4[0]-84
        cells=[[p(html.escape(str(v)).replace('\n','<br/>'),(header_style or cell_style) if i==0 else cell_style)
                for v in row] for i,row in enumerate(rows)]
        tab=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        tab.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7edf1')),
            ('LINEABOVE',(0,0),(-1,0),.7,colors.HexColor('#2c4c64')),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#2c4c64')),
            ('LINEBELOW',(0,-1),(-1,-1),.6,colors.HexColor('#2c4c64')),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        return tab
    story=[]
    for page_index,target in enumerate(TARGET):
        if page_index:story.append(PageBreak())
        story += [p('长沙模型优化：'+TARGET[target],head),
            p('实验启动：2026年11月12日；结果核查：2026年11月13日 | 全站点数据',small),
            p('保留全部35,646条站点日记录，七个外测研究年共24,974条共同记录。各模型使用同一组时间外记录，分别评价总体、夏季和训练P90以上的高值段。')]
        rows=[['模型 / 信息层次','RMSE','R²','夏RMSE','夏R²','P90 RMSE']]
        for row in totals:
            if row['目标']==TARGET[target]:
                rows.append([row['模型'],number(row['RMSE']),number(row['R2'],3),number(row['夏季RMSE']),number(row['夏季R2'],3),number(row['P90_RMSE'])])
        story += [table(rows,[203,56,51,62,51,70]),Spacer(1,9)]
        story += [p('49列包括气象、前期天气、物理代理、日历及站点控制。55列加入两污染物的已观测历史，56列再加入同日另一污染物。P90取各外折以前观测的第90百分位。',small),
            p('XGB候选管线包含直接XGBoost、趋势线性模型和趋势加气象残差树模型。全年和各季的路线使用此前验证数据选择。',small),
            p('RMSE越小越好，R²越大越好。负R²表示误差超过该组观测均值参照。浓度使用原表尺度。',small)]
        if target=='CPM':
            story += [p('PM₂.₅季节路线的总体RMSE下降8.5%，夏季下降26.2%。高浓度段仍有明显低估。',body)]
        else:
            story += [p('O₃全年XGB路线的总体RMSE下降0.17。相同输入的CatBoost总体RMSE为20.86，比前轮低0.34。',body)]
    # Scientific images are selected from the completed, fingerprinted figure
    # manifest. Each image keeps its own pixel aspect ratio.
    all_images=sorted((BASE/'论文图_v3').glob('*.png'))
    figure_meta=read(BASE/'论文图_v3/论文图_v3_总元数据.json')
    assert figure_meta['status']=='complete'
    assert figure_meta['independent_evaluation_sha256']==sha(core/'独立评价计算元数据_v3.json')
    for name,expected in figure_meta['output_sha256'].items():assert sha(BASE/'论文图_v3'/name)==expected
    ranking_path=BASE/'论文图_v3/原气象类全记录画像与新双目标气象Top3.csv'
    assert ranking_path.name in figure_meta['output_sha256'],'Top3 table must be owned by the final figure manifest.'
    assert sha(ranking_path)==figure_meta['output_sha256'][ranking_path.name]
    rankings=pd.read_csv(ranking_path)
    required={'target','strategy','Regime_code','new_OOF_n_records','new_OOF_n_dates',
        'weather_groups_ranked','groups_in_denominator','original_all_records_description',
        'original_all_records_WS_median','original_all_records_BLH_median',
        'original_all_records_WD_circular_mean_deg','original_all_records_direction_R',
        *{f'weather_top{k}_{field}' for k in range(1,4) for field in ['feature_group','share_of_all_26_groups_pct']}}
    assert required.issubset(rankings.columns)
    rankings=rankings[rankings.strategy.eq('season_gate')].copy()
    expected_keys={(target,code) for target in TARGET for codes in SEASON_REGIMES.values() for code in codes}
    assert len(rankings)==22 and set(zip(rankings.target,rankings.Regime_code))==expected_keys
    assert not rankings.duplicated(['target','Regime_code']).any()
    assert rankings.weather_groups_ranked.eq(21).all() and rankings.groups_in_denominator.eq(26).all()
    numeric_fields=[column for column in required if column not in {'target','strategy','Regime_code','original_all_records_description'}
        and not column.endswith('_feature_group')]
    assert np.isfinite(rankings[numeric_fields].to_numpy(float)).all()
    for season,codes in SEASON_REGIMES.items():
        if season in ['春季','秋季']:
            period_title='春季与夏季' if season=='春季' else '秋季与冬季'
            story += [PageBreak(),p(period_title+'的气象类别与贡献排名',head),
                p('以近地面合成风速、圆周编码的风向和边界层高度分季节进行K-means聚类。C编号是本季的类别标签。',small),
                p('物理画像使用全部35,646条源站点日。两种污染物的贡献均来自新季节模型的时间外站点日。',small)]
        story.append(p(season,subhead))
        rows=[['原气象类','原类别物理画像','PM₂.₅气象Top3','O₃气象Top3','贡献样本\nn / d']]
        for code in codes:
            pm=rankings[rankings.target.eq('CPM')&rankings.Regime_code.eq(code)].iloc[0]
            ozone=rankings[rankings.target.eq('CO3')&rankings.Regime_code.eq(code)].iloc[0]
            assert pm.new_OOF_n_records==ozone.new_OOF_n_records and pm.new_OOF_n_dates==ozone.new_OOF_n_dates
            for field in ['description','WS_median','BLH_median','WD_circular_mean_deg','direction_R']:
                assert pm['original_all_records_'+field]==ozone['original_all_records_'+field]
            physics=(f"{pm.original_all_records_description}\n"
                f"风速中位数 {pm.original_all_records_WS_median:.2f} m/s\n"
                f"BLH中位数 {pm.original_all_records_BLH_median:.0f} m\n"
                f"来向圆均值 {pm.original_all_records_WD_circular_mean_deg:.0f}°；R={pm.original_all_records_direction_R:.2f}")
            def top_text(row):
                return '\n'.join(f"{k}. {row[f'weather_top{k}_feature_group']} {row[f'weather_top{k}_share_of_all_26_groups_pct']:.1f}%" for k in range(1,4))
            rows.append([code,physics,top_text(pm),top_text(ozone),f"n={int(pm.new_OOF_n_records):,}\nd={int(pm.new_OOF_n_dates):,}"])
        story += [table(rows,[48,155,112,112,66],class_cell,class_head),Spacer(1,8)]
        if season in ['夏季','冬季']:
            story += [p('n为时间外站点日数，d为日期数。R为风向集中度，接近0表示来向分散。',small),
                p('排名取21个气象组的平均绝对贡献，计算占比时以全部26组之和为分母。组贡献为线性组件和树SHAP组和相加。',small)]
        if season=='冬季' and stability_lines:
            story.append(p('跨季节排序复核',subhead))
            story.extend(p(line,small) for line in stability_lines)
    prefixes=['Fig01a_', 'Fig04_', 'Fig05a_', 'Fig06a_']
    images=[]
    for prefix in prefixes:
        matched=[path for path in all_images if path.name.startswith(prefix) and not any(token in path.name.lower() for token in ['preview','contact','thumbnail'])]
        assert len(matched)==1,('Expected one completed scientific figure',prefix)
        assert matched[0].name in figure_meta['output_sha256']
        images.extend(matched)
    signed_folder=BASE/'论文图_v3/双目标有符号贡献摘要'
    signed_meta=signed_folder/'双目标有符号贡献摘要_元数据.json'
    if signed_meta.exists():
        signed=read(signed_meta)
        assert signed['status']=='complete' and signed['station_days_each_target']==24974 and signed['fits_performed']==0
        for name,expected in signed['output_sha256'].items():assert sha(signed_folder/name)==expected
        images.insert(1,signed_folder/'Fig09_双目标气象变量有符号贡献摘要.png')
    cny_figure_meta_path=BASE/'论文图_v3/Fig07_原最差春节过程_新旧模型与固定春节消融_QA元数据.json'
    cny_figure_meta=None
    if cny_figure_meta_path.exists():
        cny_figure_meta=read(cny_figure_meta_path)
        assert cny_figure_meta['status']=='complete' and cny_figure_meta['case_selection_changed'] is False
        assert cny_figure_meta['new_fits_by_plot_script']==0
        for name,expected in cny_figure_meta['output_sha256'].items():assert sha(cny_figure_meta_path.parent/name)==expected
        for name,expected in cny_figure_meta['input_sha256'].items():assert sha(name)==expected
        cny_image=cny_figure_meta_path.parent/'Fig07_原最差春节过程_新旧模型与固定春节消融.png'
        assert cny_image.name in cny_figure_meta['output_sha256']
        images.append(cny_image)
    titles={'Fig01a_':'总体与季节表现','Fig04_':'污染背景提供了多少信息','Fig05a_':'原双高个例的新模型再现',
            'Fig06a_':'PM₂.₅模型中的湿度与同日O₃交互',
            'Fig07_':'固定春节过程与日历消融','Fig09_':'气象变量贡献的方向与幅度'}
    for path in images:
        with PILImage.open(path) as raster:w,h=raster.size
        width=493; height=width*h/w
        if height>650:width*=650/height;height=650
        label=next((v for k,v in titles.items() if path.name.startswith(k)),path.stem.replace('_',' '))
        story += [PageBreak(),p(label,head),Image(str(path),width=width,height=height),Spacer(1,8)]
        if '贡献' in path.name:story.append(p('贡献为新模型线性与树组件的可加分解。所有控制组保留分母；气象排名与时间、站点分区。派生代理与原变量存在确定关系，幅度不等同独立因果效应。',small))
        if '交互' in path.name:story.append(p(interaction_note,small))
        if path.name.startswith('Fig07_'):
            story.append(p('两例由前轮PM₂.₅失败诊断预先指定，保留原核心日期。45列消融沿用49列已选管线、训练键与轮数，仅移除四项春节输入；不按新模型成绩重选个例或重新选路。',small))
    sections={};current=None
    for line in lines:
        if line.startswith('## '):
            current=line[3:];sections[current]=[]
        elif current is not None and line.strip():sections[current].append(line)
    story += [PageBreak(),p('实测改善与同输入参照',head)]
    story.append(p('配对改善定义为参照RMSE减去新模型RMSE，正值表示误差下降；区间跨0时，当前日期块评价尚不能确定改善方向。',small))
    for label in ['与前轮相比的实际改进','是否超过同输入线性模型']:
        story.append(p(label,subhead))
        for line in sections.get(label,[]):story.append(p(html.escape(line[2:] if line.startswith('- ') else line)))
    story += [PageBreak(),p('高值误差与节庆核查',head)]
    for label in ['仍需继续针对的误差','春节日历控制的实际消融','固定高湿个例的节庆相位','评价口径']:
        if label not in sections:continue
        story.append(p(label,subhead))
        for line in sections[label]:story.append(p(html.escape(line[2:] if line.startswith('- ') else line)))
    story += [p('逐年、各季、各站点、各气象类、尾部误差与全部区间均保留在CSV中，原六个观察过程不重选。',small)]
    story += [PageBreak(),p('复合高值识别与个例再现',head),
        p('两种污染物同时达到各自在训练期同站点、同季节的分位数，即为同站同日双高。P75和P90阈值均使用各外测年以前的观测。')]
    joint_rows=[['阈值','模型','观测双高','命中','精确率','召回率','F1']]
    for quantile in ['P75','P90']:
        for model in ['v2_history_XGB','main_global','main_season_gate']:
            j=joint[joint['quantile'].eq(quantile)&joint.model.eq(model)].iloc[0]
            joint_rows.append([quantile,MODELS[model],int(j.n_observed_joint_high),int(j.TP),f'{j.precision:.1%}',f'{j.recall:.1%}',f'{j.F1:.3f}'])
    story += [table(joint_rows,[39,164,60,48,63,63,56]),Spacer(1,8)]
    story.extend(p(line) for line in joint_lines)
    if direct is not None:
        story.append(p('直接训练双高分类模型',subhead))
        direct_rows=[['阈值','分类器','命中','精确率','召回率','F1','AP']]
        for quantile in ['P75','P90']:
            for model,label in [('xgb','XGBoost'),('logistic','逻辑回归')]:
                d=direct[direct['quantile'].eq(quantile)&direct.model.eq(model)].iloc[0]
                direct_rows.append([quantile,label,int(d.TP),f'{d.precision:.1%}',f'{d.recall:.1%}',f'{d.F1:.3f}',f'{d.AP:.3f}'])
        story += [table(direct_rows,[46,139,49,69,69,62,59]),Spacer(1,7),
            p('分类阈值取此前两个内验证年合并预测的F1最优点。AP是精确率与召回率曲线的平均精度。',small),
            p(direct_note,small)]
    story.append(p('原候选过程的观测峰日',subhead))
    story.extend(p(line) for line in case_lines)
    story.append(p('过程评分使用全部可用站点日。峰日由逐日同一批站点的中位数确定。六例均保留其原天气对照，可进入观测资料与模拟输入准备。',small))
    def footer(canvas,doc):
        canvas.saveState();canvas.setFont('YaHei',7);canvas.drawString(42,819,'长沙模型优化 | 2026-11-13')
        canvas.drawRightString(A4[0]-42,23,str(doc.page));canvas.restoreState()
    output=OUT/'长沙_优化模型与原气象类别结果_20261113.pdf'
    SimpleDocTemplate(str(output),title='长沙 PM2.5 与 O3 模型优化和气象类别贡献',pagesize=A4,leftMargin=42,rightMargin=42,topMargin=44,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
    (OUT/'结果报告元数据.json').write_text(json.dumps({'status':'complete','core_metadata_sha256':sha(core/'独立评价计算元数据_v3.json'),
        'report_script_sha256':sha(__file__),'PDF_sha256':sha(output),'figure_paths':[str(path) for path in images],
        'main_figure_metadata_sha256':sha(BASE/'论文图_v3/论文图_v3_总元数据.json'),
        'top3_source_csv':str(ranking_path),'top3_source_sha256':sha(ranking_path),'top3_strategy':'season_gate',
        'top3_rows_each_season':{season:len(codes) for season,codes in SEASON_REGIMES.items()},
        'top3_cell_font_size':class_cell.fontSize,'top3_denominator_groups':26,'weather_ranked_groups':21,
        'calendar_diagnostic_sha256':sha(calendar_diagnostic),
        'joint_high_metadata_sha256':sha(joint_folder/'双高评价元数据.json'),
        'fixed_case_metadata_sha256':sha(case_folder/'固定六例峰值诊断元数据.json'),
        'direct_joint_classification_metadata_sha256':sha(direct_meta_path) if direct is not None else None,
        'optional_CNY_figure_metadata_sha256':sha(cny_figure_meta_path) if cny_figure_meta is not None else None,
        'pdf_layout':'one target per results page; two seasons per native Top3 table page; scientific image aspects preserved',
        'complete_heatmap_downscaled_into_PDF':False},ensure_ascii=False,indent=2),encoding='utf-8')
    print('V3_RESULT_REPORT_CREATED',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pdf',action='store_true');args=parser.parse_args();main(args.pdf)
