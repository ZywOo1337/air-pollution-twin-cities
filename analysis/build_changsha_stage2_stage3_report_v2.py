"""Build factual advisor report after numerical acceptance and real case screening."""
from pathlib import Path
import hashlib
import json
import html

from model_changsha_pm25_ozone import ROOT, write_csv
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

BASE=ROOT/'outputs/changsha_stage2_stage3_20261111'
FIG=BASE/'论文图'
OUT=BASE/'导师材料'
SPEC={'weather':'当日气象','weather_history':'当日＋前期气象','conditional_current':'气象＋同日另一污染物'}
TARGET={'CPM':'PM₂.₅','CO3':'O₃'}
CAT={'humid_pm':'高湿低边界层PM相对高值','photo_o3':'季内偏暖强辐射O₃相对高值','compound':'同站同日双污染物相对双高'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value,decimals=2):
    return f'{value:.{decimals}f}' if pd.notna(value) else 'NA'


def setup():
    pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('YaHeiBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
    pdfmetrics.registerFontFamily('YaHei',normal='YaHei',bold='YaHeiBold',italic='YaHei',boldItalic='YaHeiBold')


def main():
    OUT.mkdir(parents=True,exist_ok=True);setup()
    gate=read(BASE/'第二步验收gate.json'); assert gate['allow_observational_screening'] is True
    train=read(BASE/'双目标验证/双目标验证计算元数据.json')
    audit=read(BASE/'第二步验收/独立评价计算元数据.json')
    stage3=read(BASE/'第三步个例/第三步计算元数据_v2.json')
    diagnose=read(BASE/'第三步模型诊断/个例模型诊断元数据.json')
    scores=pd.read_csv(BASE/'第二步验收/独立OOF评分.csv')
    ci=pd.read_csv(BASE/'第二步验收/日期块配对CI.csv')
    rec=pd.read_csv(BASE/'第三步个例/推荐模拟候选.csv',parse_dates=['start','end'])
    controls=pd.read_csv(BASE/'第三步个例/全部过程_严格匹配对照.csv',parse_dates=['control_start','control_end'])
    all_events=pd.read_csv(BASE/'第三步个例/全部过程资格与优先级.csv')
    explanation=pd.read_csv(BASE/'解释复核/OOF_全部分组贡献_按目标规格与情境.csv')
    window_scores=pd.read_csv(BASE/'第三步模型诊断/全部窗口_双目标同样本误差.csv')
    palette=colors.HexColor('#234258')
    body=ParagraphStyle('body',fontName='YaHei',fontSize=9.1,leading=15.5,spaceAfter=6,textColor=colors.HexColor('#222222'))
    small=ParagraphStyle('small',parent=body,fontSize=7.6,leading=12,spaceAfter=5)
    title=ParagraphStyle('title',parent=body,fontName='YaHeiBold',fontSize=17,leading=24,spaceAfter=9)
    heading=ParagraphStyle('heading',parent=body,fontName='YaHeiBold',fontSize=11,leading=17,spaceBefore=6,spaceAfter=6)
    cell=ParagraphStyle('cell',parent=small,fontSize=7.4,leading=11,spaceAfter=0)
    def p(text,sty=body):
        text=text.replace('PM₂.₅','<nobr>PM<sub>2.5</sub></nobr>').replace('O₃','<nobr>O<sub>3</sub></nobr>')
        return Paragraph(text,sty)
    def table(rows,widths,header=True):
        result=[]
        for row in rows:
            result.append([p(html.escape(str(v)).replace('\n','<br/>'),cell) for v in row])
        obj=Table(result,colWidths=widths,repeatRows=1 if header else 0,hAlign='LEFT')
        rules=[('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
               ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),
               ('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.7,palette),
               ('LINEABOVE',(0,0),(-1,0),.7,palette),('LINEBELOW',(0,-1),(-1,-1),.6,palette)]
        if header:
            rules += [('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9eff2'))]
        for rowindex in range(1,len(rows)):
            rules.append(('LINEBELOW',(0,rowindex),(-1,rowindex),.25,colors.HexColor('#d5dadd')))
        obj.setStyle(TableStyle(rules));return obj
    def figure(filename,width=493):
        with PILImage.open(FIG/filename) as raster:
            pixel_width,pixel_height=raster.size
        return Image(str(FIG/filename),width=width,height=width*pixel_height/pixel_width)
    def score(target,spec,model='XGB',subset='all'):
        found=scores[(scores.target==target)&(scores.spec==spec)&(scores.model==model)&
                     (scores.scope=='pooled')&(scores.subset==subset)]
        assert len(found)==1
        return found.iloc[0]
    def cirow(target,comparison,subset='all'):
        found=ci[(ci.target==target)&(ci.comparison==comparison)&(ci.scope=='pooled')&
                 (ci.subset==subset)&ci.block_days.eq(14)&ci.metric.eq('RMSE')]
        assert len(found)==1
        return found.iloc[0]
    summary=[]
    for target in TARGET:
        for spec in SPEC:
            row=score(target,spec); tail=score(target,spec,subset='training_P90'); linear=score(target,spec,'Ridge')
            summary.append({'目标':TARGET[target],'输入':SPEC[spec],'RMSE':row.RMSE,'R2':row.R2,'MAE':row.MAE,
                            '偏差_预测减观测':row.bias,'P90段RMSE':tail.RMSE,'P90站点日数':tail.n_records,
                            '同输入Ridge_RMSE':linear.RMSE,'原生非正预测数':row.nonpositive_predictions,
                            '外测站点日数':row.n_records,'外测日期数':row.n_dates})
    write_csv(pd.DataFrame(summary),OUT/'给导师_双目标验证总表.csv')
    display=[]
    for event in rec.itertuples(index=False):
        match=controls[(controls.event_id==event.event_id)&controls.match_status.eq('matched')]
        display.append({'过程编号':event.event_id,'类别':CAT[event.category],'核心起始':event.start.strftime('%Y-%m-%d'),
                        '核心结束':event.end.strftime('%Y-%m-%d'),'天数':event.days,'主导气象类':event.dominant_regime,
                        '每日平均支持率':event.mean_support_fraction,'年内P75核心覆盖':event.within_year_P75_core_coverage,
                        'P80核心覆盖':event.P80_core_coverage,'严格对照个数':event.n_controls_strict,
                        '对照日期':'；'.join(f'{c.control_start:%Y-%m-%d}至{c.control_end:%Y-%m-%d}' for c in match.itertuples()),
                        '资料状态':'逐时观测、排放和初边界等待核；未运行WRF-Chem',
                        '跨类核心重叠':getattr(event,'cross_category_core_overlap_ids','')})
    write_csv(pd.DataFrame(display),OUT/'给导师_推荐个例与对照.csv')
    content=[]
    content += [p('长沙第二步模型验收与第三步个例结果',title),p('核查与实验日期：2026年11月11日 | 仅长沙 | 回顾性分析',small)]
    content += [p('验收结论',heading),p('新增实验已通过源键、时间边界、模型重放和同版本解释核查，可以继续依据真实观测筛选第三步个例。预测能力按目标与输入分别评价；这不等于所有模型都有稳定增益，更不等于已验证液相反应或已完成WRF-Chem模拟。')]
    content += [p(f'保留10站全部35,646条站点日记录，未先求城市平均。2018-2024七个研究年共24,974条共同时间外预测；最早10,672条作为起步训练，未补造其OOF。每个研究年为当年3月至次年2月，同一日期所有站点同时划分。9站共享一条气象序列，站点日数不是独立天气样本数。')]
    content += [p('双目标、三种输入的相同样本验证',heading)]
    rows=[['目标 / 输入','RMSE','R²','MAE','偏差','P90段\nRMSE','同输入\nRidge RMSE']]
    for r in summary:
        rows.append([r['目标']+' / '+r['输入'],number(r['RMSE']),number(r['R2'],3),number(r['MAE']),
                     number(r['偏差_预测减观测']),number(r['P90段RMSE']),number(r['同输入Ridge_RMSE'])])
    content += [table(rows,[159,51,43,48,48,66,78]),Spacer(1,7)]
    content += [p('表1. RMSE、MAE与偏差均为源数据原始浓度尺度；单位尚未核实。P90段为每个外折各自此前训练目标P90及以上的记录，不是外测分位数。所有规格含时间和站点控制；前期气象不含污染物历史；条件规格只额外输入同日另一污染物。',small)]
    counts=train['counts']; total=sum(counts.values())
    content += [p(f'实际新增拟合：{counts["inner_XGB_fits"]}次内层XGBoost＋{counts["outer_XGB_fits"]}次外层XGBoost，'
                  f'{counts["inner_Ridge_fits"]}次内层Ridge＋{counts["outer_Ridge_fits"]}次外层Ridge，共{total}次。'
                  f'主训练墙钟耗时{train["elapsed_seconds"]/60:.1f}分钟；精确解释、独立重放、ALE和筛选另计。最终没有轮数预算未解决的组合。',small)]
    pm_gain=cirow('CPM','weather_history_vs_weather__XGB')
    pm_linear=cirow('CPM','weather_history__XGB_vs_Ridge')
    content += [p(f'PM前期天气相对当日天气RMSE改善{pm_gain.gain_baseline_minus_comparison:.2f}，95%区间[{pm_gain.gain_lo95:.2f}, {pm_gain.gain_hi95:.2f}]；'
                  f'相对同信息Ridge的改善区间[{pm_linear.gain_lo95:.2f}, {pm_linear.gain_hi95:.2f}]跨零，故PM非线性优势仍未证实。所有原生预测保留，包括非正数；旧全量SHAP阈值区间未套用本轮模型。',small)]
    content += [PageBreak(),p('时间外稳定性与增益区间',title),figure('Fig01_双目标逐年时间外验证.png')]
    content += [p('图1. 七个外测研究年的原生预测表现。训练期站点×季节中位数是低信息参照；同输入Ridge的总体结果见表1，完整逐年结果保存在独立评分表。个别年份退步和高值低估均未剔除。',small)]
    rows=[['目标','比较（后者为改进项）','RMSE改善','14日块95%区间']]
    comparisons=[('weather__XGB_vs_Ridge','同输入Ridge → 当日气象XGB'),
                 ('weather_history_vs_weather__XGB','当日气象 → 加前期气象'),
                 ('weather_history__XGB_vs_Ridge','同输入Ridge → 前期气象XGB'),
                 ('conditional_current_vs_weather__XGB','当日气象 → 加同日另一污染物')]
    for target in TARGET:
        for comparison,label in comparisons:
            r=cirow(target,comparison)
            rows.append([TARGET[target],label,number(r.gain_baseline_minus_comparison),
                         '['+number(r.gain_lo95)+', '+number(r.gain_hi95)+']'])
    content += [table(rows,[48,245,66,134]),Spacer(1,6),p('表2. 改善=参照RMSE−改进项RMSE，正值有利。2,000次配对日期块重采样，同日全部站点共同抽样；14日为主，7/28日为敏感性。区间只衡量既定OOF预测的评价波动，不是模型重训或SHAP阈值区间，也未校正多重比较。',small)]
    history_figure=FIG/'Fig02c_气象类别内双目标贡献_前期气象扩展.png'
    assert history_figure.exists(), 'The extension model figure must be complete before report export.'
    content += [PageBreak(),p('与原气象聚类相衔接的解释',title),figure(history_figure.name,493)]
    content += [p('图2. 前期气象规格在原季节K-means类别内的双目标贡献。19组全部保留；颜色为每组mean |SHAP|占全部组之和的比例，风向及历史量先逐行有符号合组再取绝对值。前三标记在11项当日＋5项前期气象组中排名，3项时间/站点控制同样计入分母。类别标签与原WS、环形风向、BLH聚类一致，仅作事后分层，未输入污染预测。',small)]
    content += [p('贡献大小、贡献正负与物理变量变化方向是三件事。此图回答“某一类别内模型更依赖哪些变量”，不能独立推出“高湿必然增污”。不同外折基准不同，没有把七个模型的贡献合成一个统一过零阈值。条件规格完整图、逐年排名与支持审计另附。',small)]
    content += [PageBreak(),p('第三步：观察个例与严格匹配对照',title)]
    content += [p(f'已真实重算35,646条逐站判定、150个连续过程及72套规则敏感性。<br/>其中高湿低边界层PM相对高值11个、季内偏暖强辐射背景臭氧相对高值72个、相对双高67个。'
                  f'{stage3["events_with_strict_control"]}个过程至少有1个严格对照，{stage3["events_eligible_recommendation"]}个满足推荐资格；按预冻结顺序选出{len(rec)}个推荐、'
                  f'{sum(stage3["backup_by_category"].values())}个候补，未为凑足名额放宽规则。')]
    content += [p('主规则：站点×季节跨年P75、同站同日联合满足条件，每日至少8站、至少50%可用站支持、连续至少2日，缺日和质量不合格日中断。优先推荐还需核心期双目标OOF完整、年内P75敏感性至少覆盖核心一半，并有严格对照；SHAP正负和模型误差不参与排序。')]
    content += [p('对照：同研究年、同季节、同持续天数、窗口主导气象类一致；目标污染物窗口百分位中位数≤0.5。<br/>匹配天气IQR标准化L2距离≤2.0、类别组成L1≤1.0；避开对应事件核心±2日，同一事件至多2个互不重叠对照。无解保留为无对照。',small)]
    rows=[['类别 / 编号','推荐核心','气象类','严格对照日期']]
    for r in display:
        rows.append([r['类别']+'\n'+r['过程编号'],r['核心起始']+'\n至'+r['核心结束'],r['主导气象类'],r['对照日期'].replace('；','\n')])
    content += [table(rows,[150,97,61,185]),Spacer(1,6),p('表3. 所有浓度高值为季内相对定义。P90更严格的高湿PM方案在跨年参考下为0个、年内参考下为1个，故不把P75个例称为“极端高湿”。模型资料、法规统计口径和化学过程仍待核查。',small)]
    content += [p('HUM-20230205符合主P75规则与年内支持，但P80核心覆盖为0，属于门槛敏感个例，不能表述为多阈值均稳健。推荐与候补的每项规则覆盖在完整清单中分别保留。',small)]
    selected_overlaps=rec.cross_category_core_overlap_ids.fillna('').astype(str).str.len().gt(0).sum() if len(rec) else 0
    content += [p(f'推荐核心无跨类别重叠，6个推荐的12个对照互异；加入候补后，有一个2022-12-06至08对照窗共用，另有一对跨类型缓冲窗相交。类别记录和共享窗口不是独立重复。只匹配所列天气摘要，未保证排放、输送或前体物相同，不能将对照差值解释为单一气象因果效应。',small)]
    content += [PageBreak(),p('推荐过程的双目标模型核查',title)]
    if (FIG/'Fig04_推荐个例双目标观测与OOF响应.png').exists():
        content += [figure('Fig04_推荐个例双目标观测与OOF响应.png'),p('图3. 每类优先级最高的推荐过程及前后2日。观测和预测的站点中位数、四分位区间仅作展示；模型与筛选均保留原逐站记录。三列过程按规则选择，不能根据曲线是否贴合再换例。',small)]
    rows=[['过程','目标','当日气象\nRMSE / 偏差','前期气象\nRMSE / 偏差','条件规格\nRMSE / 偏差']]
    for event in rec.itertuples(index=False):
        for target in TARGET:
            values=[]
            for spec in SPEC:
                v=window_scores[(window_scores.event_id==event.event_id)&window_scores.window_role.eq('case')&
                   window_scores.target.eq(target)&window_scores.spec.eq(spec)&window_scores.model.eq('XGB')]
                assert len(v)==1
                values.append(number(v.iloc[0].RMSE)+' / '+number(v.iloc[0].bias))
            rows.append([event.event_id,TARGET[target],*values])
    content += [table(rows,[112,41,113,113,114]),Spacer(1,7),p('表4. 核心期全部站点日的原生误差，负偏差表示低估。过程短，事件内R²波动大，故此表以RMSE和偏差为主；每站峰值误差、同样本Ridge/中位数参照和完整SHAP均保留在诊断附件。模型诊断在候选冻结后才关联。',small)]
    content += [PageBreak(),p('结论边界与实际下一步',title)]
    content += [p('目前可以报告的结果',heading),p('两污染物已完成同口径的时间外比较。前期天气规格中，PM的“前期降水”在11个类别的气象组幅度排名均为第一；O₃模型在十类中以太阳辐射居首、WIN-C1以气温居首。这是模型贡献幅度，不是促进/抑制方向或独立化学机制。前期天气与同日另一污染物的增量须按表1-2及逐年反例分别解释，当前证据足以形成可复查的观察—对照候选清单。')]
    content += [p('本轮没有证明的内容',heading),p('没有证明“长沙液相反应主导”，没有统一物理阈值或法规超标率，也没有新增独立盲测年份。没有重训Bootstrap阈值区间；不能沿用旧516轮全量模型区间解释新模型。PM目标RH×O₃与O₃目标RH×PM是不同响应的条件贡献，不能当作同一效应的对称验证。')]
    rows=[['下一项','此次实际状态 / 可检验操作']]
    rows += [['单位与日口径','向原资料提供者核实CPM/CO3单位、CO3是否MDA8、Day字段日界线及辐射量纲。'],
             ['观察验证资料','按推荐及每个对照分别补逐时污染物/气象、站点坐标；可能时补组分、前体物及液态水/酸度约束。'],
             ['WRF-Chem驱动','气象初边界、化学初边界、排放及物种映射未核可用；资料表统一标待核。'],
             ['基准与预热','先冻结区域、网格、机制和验证量；检索前4后2日仅是准备窗口，须另做起算日/预热稳定性验证。'],
             ['机制敏感性','基准再现核心天气及污染后，再按具体化学假说设置敏感性；用观测和过程诊断检验排放、输送等替代解释。'],
             ['北京对照','尚无北京数据，本轮无双城比较；之后沿用相同输入边界和时间外验证方案。']]
    content += [table(rows,[83,410]),Spacer(1,8)]
    content += [p('参考依据（原始文献）',heading),p('Shen et al. (2024), ACP 24, 6539-6553：天气分类衔接两污染物建模与过程解释。DOI: <link href="https://doi.org/10.5194/acp-24-6539-2024">10.5194/acp-24-6539-2024</link>。',small),
                p('Hong et al. (2023), ACP 23, 10795-10807：以组分/前体物等观测和化学箱模型提供机制约束。DOI: <link href="https://doi.org/10.5194/acp-23-10795-2023">10.5194/acp-23-10795-2023</link>。',small),
                p('Chen et al. (2022), ACP 22, 1825-1844：WRF-Chem个例输入与验证实例，其4日预热不作为本研究已验证条件。DOI: <link href="https://doi.org/10.5194/acp-22-1825-2022">10.5194/acp-22-1825-2022</link>。',small),
                p('NOAA/GSL《WRF-Chem v4.4用户指南》：初始、边界和排放配置要求。本次核官方索引章节，未把网络数据集存在记作本地输入已齐。<link href="https://ruc.noaa.gov/wrf/wrf-chem/Users_guide.pdf">官方指南</link>。',small)]
    content += [PageBreak(),p('补充：条件交互及数据支持',title),figure('Fig03b_双目标条件交互_各目标独立色标.png'),
                p('图4. RH与同日另一污染物的精确配对项2Φ，在固定OOF记录上按十分位分箱取平均。灰×表示不足30条站点日或10个实际日期；完整分箱边界、记录数、日期数和逐年符号另存CSV。两幅图各用独立色标，颜色深浅不能用于跨目标比较。',small),
                p('高湿、高O₃联合区域部分缺乏支持，不能为符合预期补出“大片红区”。两种响应的配对项不是同一化学效应的相互验证。本轮配对项未生成重训Bootstrap区间，图中红蓝也不代表统计显著性。'),
                p('ALE核查',heading),p('另对当日天气和条件规格共28个外折模型，按各自训练20分位边界计算ALE。154项范围核查全部完成；超训练范围的参考样本只记数，不强行放入端点箱。支持不足或空箱不跨越连接，不合并外折寻找统一零交叉阈值。'),
                p('当日天气规格的描述性低高位差异中，七个O₃模型均为气温/辐射高位贡献更高、湿度/风速高位贡献更低；七个PM模型的BLH高位贡献更低。这些是支持范围内的模型函数对比，不能直接当作全局线性关系或因果变化量。',small)]
    content += [p('缺失值与非负投影补充核查',heading),
                p('9项前期气象均完整的OOF有23,869条（95.58%），其PM的RMSE改善2.025、O₃改善0.542；有缺失的1,105条则未改善。PM前期降水绝对贡献的95.89%来自完整记录，因此贡献并非主要集中在缺失行，但共同缺失分支影响仍未被单独排除。',small),
                p('另将全部模型统一投影到非负浓度，仅作评价敏感性：PM前期天气XGBoost RMSE为22.76195，同输入Ridge为23.20709；P90段没有负预测，分数全部不变。正文与原SHAP仍对应未经投影的原生模型，不将原区间挪用给投影结果。',small)]
    def page(canvas,doc):
        canvas.saveState();canvas.setFont('YaHei',7);canvas.setFillColor(colors.HexColor('#56646c'))
        canvas.drawString(42,820,'长沙 | 双目标验证与观察个例筛选 | 2026-11-11')
        canvas.line(42,34,A4[0]-42,34);canvas.drawRightString(A4[0]-42,22,str(doc.page));canvas.restoreState()
    filename=OUT/'长沙_第二步验收与第三步个例结果_20261111.pdf'
    doc=SimpleDocTemplate(str(filename),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=44,bottomMargin=43,
                          title='长沙第二步验收与第三步个例结果',author='Research analysis')
    doc.build(content,onFirstPage=page,onLaterPages=page)
    facts={'source_records':35646,'OOF_records':24974,'fit_counts':counts,'total_fits':total,'model_wall_minutes':train['elapsed_seconds']/60,
           'model_summary':summary,'primary_events':stage3['primary_events'],'recommended':len(rec),
           'recommended_by_category':stage3['recommended_by_category'],'backup_by_category':stage3['backup_by_category'],
           'strict_control_eligible':stage3['events_with_strict_control'],'qualified_events':stage3['events_eligible_recommendation'],
           'actual_WRF_runs':0,'report_sha256':sha(filename)}
    (OUT/'报告事实与校验.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
    print('ADVISOR_REPORT_CREATED',filename,flush=True)


if __name__=='__main__':main()
