"""Build the teacher-facing paper-structured Beijing result companion."""
from pathlib import Path
import sys,re,json,copy
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
for folder in ['.analysis_libs','.beijing_data_libs']:
    sys.path.insert(0,str(ROOT/folder))
import pandas as pd
from lxml import etree
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
OUT=ROOT/'outputs/beijing_analysis_20261116'
FIG=OUT/'figures'
DOC=OUT/'北京分析结果_按导师论文流程.docx'
doc=Document();section=doc.sections[0]
section.page_width=Cm(21);section.page_height=Cm(29.7)
section.top_margin=Cm(1.9);section.bottom_margin=Cm(1.8)
section.left_margin=Cm(2);section.right_margin=Cm(2)
section.header_distance=Cm(.7);section.footer_distance=Cm(.7)
for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
    style=doc.styles[name];style.font.name='Times New Roman'
    style.font.color.rgb=RGBColor(0,0,0)
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
normal=doc.styles['Normal'];normal.font.size=Pt(10.5)
normal.paragraph_format.line_spacing=1.22
normal.paragraph_format.space_after=Pt(5)
normal.paragraph_format.first_line_indent=Pt(21)
for name,size in [('Title',17),('Heading 1',13),('Heading 2',11.5)]:
    st=doc.styles[name];st.font.size=Pt(size);st.font.bold=True
    st.paragraph_format.space_before=Pt(10);st.paragraph_format.space_after=Pt(6)
    st.paragraph_format.first_line_indent=Pt(0)
    st.paragraph_format.keep_with_next=True
doc.styles['Caption'].font.size=Pt(9)
doc.styles['Caption'].font.bold=False
doc.styles['Caption'].paragraph_format.first_line_indent=Pt(0)
doc.styles['Caption'].paragraph_format.line_spacing=1.05
doc.styles['Caption'].paragraph_format.space_after=Pt(5)
for s in doc.sections:
    # Keep ordinary page numbering and explicitly remove line numbers.
    for element in s._sectPr.findall(qn('w:lnNumType')):s._sectPr.remove(element)
footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)

def text(p,value):
    for part in re.split(r'(PM2\.5|O3)',str(value)):
        if not part:continue
        if part in ['PM2.5','O3']:
            head,sub=('PM','2.5') if part=='PM2.5' else ('O','3')
            p.add_run(head);p.add_run(sub).font.subscript=True
        else:p.add_run(part)
    return p
def para(value):return text(doc.add_paragraph(),value)
def heading(value,level=1):
    p=doc.add_paragraph(style=f'Heading {level}');text(p,value);return p
def newpage():doc.add_page_break()
def figure(path,label,caption,width=16.4):
    assert path.exists(),path
    p=doc.add_paragraph();p.paragraph_format.first_line_indent=Pt(0)
    p.paragraph_format.space_after=Pt(2);p.paragraph_format.keep_with_next=True
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(str(path),width=Cm(width))
    p=doc.add_paragraph(style='Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    text(p,label+'  '+caption)
def table(headers,rows,widths):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for cell,width in zip(t.columns,widths):cell.width=Cm(width)
    for cell,label in zip(t.rows[0].cells,headers):
        cell.text=str(label)
        pr=cell._tc.get_or_add_tcPr();shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'EDEFF1');pr.append(shade)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells=t.add_row().cells
        for cell,value in zip(cells,row):
            cell.text='';text(cell.paragraphs[0],value)
    for row in t.rows:
        trpr=row._tr.get_or_add_trPr();no_split=OxmlElement('w:cantSplit');trpr.append(no_split)
        for i,cell in enumerate(row.cells):
            cell.width=Cm(widths[i]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                v=OxmlElement('w:'+edge);v.set(qn('w:val'),'single');v.set(qn('w:sz'),'4');v.set(qn('w:color'),'D9D9D9');borders.append(v)
            pr.append(borders);margins=OxmlElement('w:tcMar')
            for edge in ['top','left','bottom','right']:
                v=OxmlElement('w:'+edge);v.set(qn('w:w'),'75');v.set(qn('w:type'),'dxa');margins.append(v)
            pr.append(margins)
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.space_after=Pt(1)
                p.paragraph_format.space_before=Pt(1);p.paragraph_format.line_spacing=1.08
                p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:run.font.size=Pt(9)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return t
def tablecaption(value):
    p=doc.add_paragraph(style='Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    text(p,value)

equation_source=etree.fromstring(ZipFile(ROOT/'outputs/论文写作/论文写作框架.docx').read('word/document.xml'))
ns={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math','w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
equations=equation_source.xpath('//w:p[.//m:oMath]',namespaces=ns)
def equation(index):
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.space_after=Pt(5)
    for math in equations[index].xpath('.//m:oMath',namespaces=ns):p._p.append(copy.deepcopy(math))

title=doc.add_paragraph(style='Title');title.alignment=WD_ALIGN_PARAGRAPH.CENTER
text(title,'北京气象分型与可解释机器学习分析结果')
meta=doc.add_paragraph('研究时段 2015年3月至2025年2月    分析更新 2026年11月17日')
meta.alignment=WD_ALIGN_PARAGRAPH.CENTER;meta.paragraph_format.first_line_indent=Pt(0)
heading('1 引言')
para('本分析沿用长沙研究路线，先按季节识别纯物理气象类别，再训练PM2.5与O3的XGBoost模型，解释同一气象类别内哪些变量的模型贡献较大，最后据观测和气象条件形成WRF-Chem模拟个例清单。当前结果显示，北京O3的气象关联较易被模型捕捉，PM2.5的跨年预测仍较弱；类别内归因和个例选择据此分别解释。')
heading('2 数据与方法')
heading('2.1 全部站点与日尺度数据',2)
para('北京保留35个同时运行站点、70个历史站名版本，共127225条真实站点日记录，未先做全市平均。研究期3653个日历日中实际来源覆盖3635日，18日缺档保留在缺测清单。PM2.5日均有效118344条，O3日最大8小时均值MDA8有效117657条，同时有效115891条。目标缺测值不填补，所有源记录保留用途标记。')
para('逐小时污染物来自北京市监测资料的公开历史归档，ERA5按站点最近0.25°网格逐小时匹配，共19个网格。主日界线为本地D日01时至次日00时，PM2.5日均至少20小时有效；O3 MDA8按日内17个结束时点计算，每窗至少6小时且全日至少14窗有效。下行短波辐射采用日平均通量W/m²，降水为日累计mm。')
heading('2.2 气象分型与风向处理',2)
para('将日U10与V10转换为合成风速W和气象来向D，结合边界层高度开展分季K-means。风向以正弦与余弦作圆周编码，并使用共同尺度；风速和边界层高度标准化。湿度及污染物不参与分型。各季候选K为2至8，50次初始化，并以全记录精确轮廓系数与日期块子抽样稳定性评价。')
equation(0)
para('式中u和v分别为日平均东西、南北风分量，i表示站点日记录。W是日平均风矢量的模，风向变化可造成矢量抵消，不能等同于逐小时风速的日平均值。C1和C2为各季独立编号，以边界层高度均值从低到高排列，跨季和跨城不直接对应。')

newpage();heading('2.3 双目标模型与向前时间验证',2)
para('主模型使用39个非站点气象及时间变量，加70个站名版本指示列，共109项输入；PM2.5同日O3条件模型为110项。气象历史变量仅由此前1至7个日历日计算，不含污染物历史或聚类标签。两地分别训练，不将北京站点平均后建模。')
para('2015至2017研究年用于初始训练，2018至2024研究年逐年向前验证；研究年均自3月1日起至次年2月末。每个外层测试年之前的两个研究年用于内层超参数与训练轮数选择，外层数据不参与选择。测试年所有有效站点日均参与预测与评分，得到真正的时间外预测OOF。')
para('纯XGBoost候选树深为2、4、6，min_child_weight为12、30，学习率0.05；初始1000轮，若内层最优接近上限则扩至2000轮。另比较Ridge、趋势加残差树及按季节选择路线。论文主SHAP采用全部历史训练的纯XGBoost，不把树加线性混合模型标作纯树解释。')
heading('2.4 SHAP归因与阈值不确定性',2)
para('对全部OOF记录计算精确TreeSHAP，风向正余弦及同一预定义历史组内的多个时窗先求有符号贡献之和，再计算平均绝对贡献。主气象模型有21个气象组和5个时间或站点控制组。类别内气象相对贡献的分母为21个气象组的平均绝对贡献之和；控制组另行保留。贡献百分比不等于污染浓度或解释方差的百分比。')
para('RH与同日O3的交互使用条件PM2.5纯树模型的精确SHAP交互矩阵，以对称两项之和2Φ表示共同交互贡献，单位仍为μg/m³。82991条OOF共同有效记录全部解释；热力格至少30条记录且覆盖10个日期才着色，其余显示灰色。')
equation(10)
para('阈值实验固定由历史内层验证确定的深度6、min_child_weight为30及190轮，在全部115891条联合有效记录上拟合条件模型。100次重抽样按研究年和季节分层，整14日日期块抽取，同一天所有站点一起保留；每次重新训练并对固定全部参考行计算精确对角主效应。零点采用相邻分箱主效应的线性插值，同向匹配的2.5%和97.5%分位数给出区间。根缺失和多根匹配均保留。')
para('主分析固定20个分位箱，采用每箱主效应中位数；重拟合根须在原20箱零点的锚定范围内唯一且方向相同，至少80/100次匹配才按规则报告为稳定。未匹配仍计入100次的分母。115891是每次固定解释的参考行数；日期块长度和缺测分布使每次训练行数实际为112377至119001，未逐行独立重抽样。')
equation(11)
para('式中x为箱内驱动变量中位数，m为相应主效应中位数，k为相邻箱序号。')
para('预测性能差异的区间另由2000次日期块重抽样固定OOF误差获得，不重新训练；它与100次阈值重拟合的区间属于不同实验。方法参考Chen和Guestrin（2016）、Lundberg等（2020）及Roberts等（2017）。')

newpage();heading('3 结果与讨论');heading('3.1 四季气象分型及污染分布',2)
para('北京四季均选出两类。C2在各季具有较高合成风速和边界层高度，春秋冬的西北来向较集中，夏季来向更分散；C1占各季约68%至81%。全记录轮廓系数为0.371至0.475，40次七日块子抽样的ARI中位数为0.964至0.986，类别划分较稳定。')
figure(OUT/'clustering/figures/Fig01_北京分季气象聚类雷达图.png','图1',
    '北京分季节气象类别特征。各轴为合成风速和边界层高度中位数及来向集中度R；归一化上限分别为5 m/s、1500 m及1。百分比为本季全部站点日占比。',16)
para('按同站同季全时段P75定义相对双高时，春、秋、冬的C1比例高于C2，分别为11.17%对2.03%、9.86%对0.37%、6.57%对2.38%；夏季则为C1的11.43%低于C2的14.67%。因此，较弱通风类别并非四季均有更高的相对双高比例。这是类别内观测分布，不是聚类输入，也不是固定浓度超标统计。')

newpage();heading('3.2 臭氧预测较好而颗粒物跨年预测较弱',2)
metrics=pd.read_csv(OUT/'evaluation/模型整体分季逐年独立复算指标.csv')
rows=[]
for target,spec,strategy,label in [('CPM','weather','xgb_global','PM2.5 纯XGBoost'),('CO3','weather','xgb_global','O3 纯XGBoost'),('CPM','conditional_O3','xgb_global','PM2.5 加同日O3')]:
    z=metrics[(metrics.target==target)&(metrics.spec==spec)&(metrics.scope=='all')&(metrics.strategy==strategy)].iloc[0]
    rows.append([label,f'{int(z.n):,}',f'{z.R2:.4f}',f'{z.RMSE:.3f}',f'{z.MAE:.3f}'])
tablecaption('表1  双目标模型时间外验证结果')
table(['模型','OOF记录数','R²','RMSE','MAE'],rows,[5.2,3.1,2.1,2.8,2.8])
para('表中RMSE和MAE单位均为μg/m³。纯XGBoost相对Ridge的RMSE改善为PM2.5的2.321［0.868，3.846］和O3的7.206［6.435，7.986］。PM2.5按季节选择模型相对于全历史纯XGBoost仅改善0.409［−0.110，0.938］，未显示稳定增益，因此主解释保留统一的全历史纯树路线。')
figure(FIG/'Fig05_北京双目标时间外预测.png','图2','全部站点日时间外预测与观测的二维密度。虚线为1∶1线，色标为分箱记录数的以10为底对数；两面板均保留全范围记录。',16.5)
para('PM2.5总体R²仅0.3862，夏季为−0.2394，2019研究年为0.0588；模型对较低浓度偏高估计，对训练期P75以上高值偏低估计。818个非正预测保留在评分中，未事后截为零。O3总体R²为0.8476，但高值仍低估，不能把总体高分等同于极端过程均被准确预测。')
para('在82991条共同有效键上，加入同日O3使PM2.5 RMSE改善1.789［1.165，2.413］。这一增益说明O3提供了额外的同时段统计信息，不构成臭氧引起颗粒物增加的因果检验。')

newpage();heading('3.3 同一气象类别内的主要模型贡献',2)
para('在相同的82991条双目标有效OOF记录上比较类别内归因，PM2.5的主要气象贡献随类别在湿度、边界层高度和风向之间重排。春季两类及秋C1均以相对湿度为首，夏C2与秋C2以近地面风向为首，冬C1以边界层高度为首。O3的8个类别则均以气温居首，太阳辐射与风向通常位列其后。')
figure(FIG/'Fig07_北京各气象类别内变量贡献.png','图3',
    '纯XGBoost在各气象类别内的相对气象贡献。分母包含全部21个气象组，图中展示各类前三名的并集；数字标示该类前三名，黑框标示第一名。同一列的图示项目不必加和为100%。春夏秋冬的C编号来自图1。',16.5)
para('平均绝对SHAP描述模型依赖某变量的程度，不给出单一促进或抑制方向。正负方向需结合摘要图的有符号SHAP和取值颜色判断。PM2.5的长期时间趋势与年内周期控制组也有较大贡献，正文不能把仅在气象组中居首写成全部输入中的第一。')

newpage();heading('3.4 长沙与北京的归因结构对照',2)
para('为保证解释对象一致，长沙恢复全部历史训练的纯XGBoost原模型，而不调用可能包含Ridge的混合路线。两城均按39个同名非站点字段与相同物理分组比较；站点编码分别为10列和70列。长沙两个目标各24974条OOF的原模型预测及归因已重放核对。')
figure(FIG/'Fig09_长沙北京纯XGB_SHAP摘要对照.png','图4',
    '两城纯XGBoost气象变量SHAP摘要。排名及平均绝对贡献由各城全部OOF计算；每变量最多1400个点仅用于展示。横轴为有符号贡献，红蓝为该展示变量样本内取值经验分位数，风向组灰色表示未用单一线性颜色表达圆周取值。',16)

newpage();heading('3.5 双城结构差异与湿度臭氧交互',2)
para('仅在21个气象组中归一化时，长沙PM2.5以前7日降水13.18%、前3日降水12.29%和相对湿度8.25%居前；北京以前三名相对湿度14.64%、当日边界层高度12.64%和前期边界层高度11.63%居前。长沙O3以温湿耦合代理VPD的34.85%及太阳辐射14.84%较突出，北京以气温37.50%、太阳辐射17.86%和近地面风向9.40%较突出。')
para('这些是模型归因结构差异。VPD与气温、湿度相关，派生变量之间会分摊贡献；长沙既有辐射和日界线尚未完成与北京同口径重算，因此当前比较结构与排序，不据此直接比较两城物理阈值或断定液相、光化学机制已被验证。')
figure(FIG/'Fig08_北京湿度与臭氧精确交互.png','图5',
    '北京同日O3条件PM2.5模型在全部OOF上的精确RH–O3交互。矩形边界为物理浓度和湿度分位边界，红色为正交互、蓝色为负交互；灰色斜线格为支持量不足。色标统一，包含总体与四季。',16.5)
para('全部OOF平均绝对交互贡献为0.613 μg/m³，低于RH和O3精确主效应的平均绝对值8.807及6.084 μg/m³。高O3下，中等湿度格存在弱正交互；低臭氧的秋冬部分湿度格偏负。结果没有出现预设的“极高湿加高臭氧大片强正交互区”。RH≥80%且O3≥160的记录仅566条、110日，且季节分布不均，不能把稀少组合外推为普遍机制。')

newpage();heading('3.6 固定超参数重拟合的零交叉阈值',2)
audit=json.loads((OUT/'bootstrap/bootstrap_audit.json').read_text(encoding='utf-8'))
para('100次日期块Bootstrap模型全部重新训练，并在每次重拟合后解释固定115891条完整参考记录。主效应使用精确SHAP交互矩阵的对角项，避免将普通SHAP中混入的交互一并称为主效应。下图同时展示基线曲线、逐箱重拟合区间和各个同向匹配零点；多零点保留为不同分支。')
bootfigs=sorted((OUT/'bootstrap/figures').glob('*.png'));assert bootfigs
figure(bootfigs[0],'图6','全量拟合条件PM2.5模型的RH与O3精确主效应及100次日期块重拟合不确定性。阴影为逐箱百分位区间；零点区间仅由成功且同向匹配的重拟合根计算，匹配率同时展示。该图属于全量拟合解释，不是OOF预测阈值。',16.5)
tablecaption('表2  固定20箱主效应零点及匹配根区间')
table(['主效应零点','点估计','95%匹配区间','成功匹配'],[
    ['RH 负转正 / %','53.45','51.28至56.06','100/100'],
    ['O3 低端正转负 / μg/m³','32.27','24.76至34.08','100/100'],
    ['O3 高端负转正 / μg/m³','132.65','113.28至149.30','85/100']], [6.2,2.3,4.5,3])
para('RH零点在15和25箱时分别为53.21%及53.23%，均100次匹配；O3低端零点分别为29.93及29.64 μg/m³，显示其数值对分箱有变化。高端零点分别为133.12及131.57 μg/m³，对应匹配率84%及81%。20箱高端区间条件于85次成功匹配的重拟合，15次未匹配保留，不能只报区间而省略这部分不稳定性。')
para('零点是该模型参考基准下贡献方向变化的位置。其区间量化本次固定超参数、抽样和分箱规则下的变动，不直接对应污染达标线、化学反应启动点或管理红线。O3曲线若出现低段正、中段负及高段再转正，应按非单调条件关联解释。')

newpage();heading('3.7 与气象分型衔接的模拟个例清单',2)
para('个例筛选先锁定气象与观测规则，再读取OOF解释；不是按模型预测最好的日期挑选。原规则为4至9月、同站同季合成风速≤P35、通风代理量W×BLH≤P50、气温≥25°C且≥P75、下行短波辐射≥P75、两污染物各≥同站同季P75。城市日需至少25个共同有效站，并有不少于3站且不少于20%的有效站同时满足全部条件。连续至少2日的严格主筛得到0例，单日补充得到4例。')
para('P75相对双高与固定浓度联合高值必须区分。两个2023年相对双高推荐日均没有PM2.5>75的站点，故将它们保留为强臭氧背景下的相对双高对照。另开展明确标注为补充实验的固定阈值筛选：气象和城市覆盖规则不变，将污染条件改为同站PM2.5>75 μg/m³且O3 MDA8>160 μg/m³，再独立形成真实联合高值清单。')
para('补充固定阈值筛选中，共53条站点日同时满足全部气象及联合浓度条件，只有2015年7月12日达到城市覆盖要求：7/32站，21.875%，夏季主导类别为SUM-C1。该日全部32个共同QC有效站中31站联合超过固定阈值；在这些共同有效站上PM2.5日均中位数105.04 μg/m³，O3 MDA8中位数262.69 μg/m³。没有连续至少2日的合格过程，也没有2018年以后满足同一完整规则的候选。该日作为真正固定阈值联合高值的WRF-Chem单日候选，严格天气匹配对照为0，保留空匹配结果。')
relative=pd.read_csv(OUT/'cases/北京WRF-Chem单日候选日期清单_BJT与UTC.csv')
absolute=pd.read_csv(OUT/'cases/4个单日_相对双高与固定阈值联合高值对照.csv') if (OUT/'cases/4个单日_相对双高与固定阈值联合高值对照.csv').exists() else None
tablecaption('表3  相对双高与固定浓度联合高值的区别')
table(['相对双高单日','气象类别','满足原全部条件','固定阈值联合高值','OOF归属'],[
    ['2015-07-12','夏C1','7/32站','31/32站','初始训练期'],
    ['2018-07-31','夏C1','11/32站','5/32站','时间外验证'],
    ['2023-06-15','夏C1','14/34站','0/34站','时间外验证'],
    ['2023-09-04','秋C1','16/31站','0/31站','时间外验证']], [3.1,2.4,3.8,4.3,2.4])
para('上表固定阈值人数是该日全部共同有效站中PM2.5>75且O3>160的数量，不要求这些站同时满足全部气象条件；正式补充候选另用同站全部条件重新计数。2015年候选可用于物理过程模拟，但没有外层OOF，不补造预测或时间外SHAP。模拟窗口统一为核心24小时加前48小时和后24小时，共96小时，已分别列出北京时间与UTC。')
para('第三步当前形成的是WRF-Chem输入日期清单及观测对照材料，尚未运行WRF-Chem。后续围绕真实联合高值个例配置模拟域、排放和化学机制，先验证控制模拟，再开展过程敏感性实验；2023年相对双高日用于比较强臭氧背景，不替代联合超阈值个例。')

newpage();heading('3.8 真实联合高值个例的小时演变',2)
para('2015年7月12日同时具有低日合成风速、低通风代理量、高温和较强下行短波辐射，以及广泛的同站固定阈值联合高值。96小时候选窗口为北京时间2015年7月10日00时至14日00时，对应UTC 7月9日16时至13日16时。该日属于初始训练期，图中只展示真实观测和ERA5，不展示不存在的OOF或WRF-Chem结果。')
fixedfigs=sorted((OUT/'cases/fixed_threshold_supplement/figures').glob('*.png'))
assert fixedfigs,'Fixed-threshold case figure must be generated before reporting'
figure(fixedfigs[0],'图7','2015年7月12日真实联合高值单日的观测与气象演变。曲线为有效站中位数，阴影为四分位范围，核心24小时以灰区标出。所有资格判定仍在同一站点逐日进行。',16.3)
para('该个例在预定低污染、同年同季同主导气象类别及天气距离条件下没有合格严格对照。因此保留为控制模拟验证与过程诊断候选，不将无匹配样本包装成已经完成的机制对照实验。')

newpage();heading('3.9 相对双高参照单日的小时演变',2)
para('2023年6月15日与9月4日保留为诊断对照，展示原始小时污染物与ERA5气象。低日合成风速存在风向抵消：合格站日矢量风与小时标量风日均的中位数分别约为0.773对2.095 m/s和0.462对1.313 m/s。因此，日尺度类别需结合小时演变解释，不能称为全天静风。')
casefigs=sorted((OUT/'cases/figures').glob('*.png'));assert casefigs
figure(casefigs[0],'图8','两个相对双高单日的真实小时演变。曲线为有效站中位数、阴影为四分位范围，仅用于展示，统计建模仍保留每个站点。灰区为核心24小时；风速面板采用真实逐小时标量风速。图中没有WRF-Chem模拟结果。',16.5)
para('按各目标独立有效站统计，6月15日O3观测中位数为282.125 μg/m³，纯XGBoost时间外预测中位数为248.517 μg/m³，极高值仍被低估；9月4日分别为174.277和171.791 μg/m³。两日PM2.5观测中位数分别为30.667和46.896 μg/m³，进一步表明相对双高不等同于固定阈值超标复合污染。')

newpage();heading('4 论文写作与后续实验安排')
para('论文结果主线可依次写为“气象分型及其季节分布—各类气象条件内的污染特征—双目标模型验证—类别内与双城SHAP结构—RH与O3非线性及不确定性—观测约束下的模拟个例”。图1给出类别来源，图3回答同类气象中哪些变量贡献较大，图4对应老师要求的双城SHAP摘要对照，图5与图6解释交互和阈值，最后由同一类别中的真实观测个例承接第三步。')
para('当前适合写入正文的结论是：北京各气象类别内PM2.5的主要气象贡献随类别在湿度、边界层高度和风向之间重排，O3则均以气温为首；湿度与臭氧交互具有季节差异，但未形成预设的极高湿高臭氧大片强正区。PM2.5跨年预测及夏季系统偏差仍是当前实质不足，需将机制表述控制在模型贡献和条件关联层面。')
para('后续先统一核对长沙与北京的日界线和辐射物理定义，再形成可直接比较的双城交互与阈值；不将旧变量体系的区间用于新模型。WRF-Chem围绕补充筛出的真实联合高值个例开展，并报告观测验证、输送与化学敏感性结果。选择模型或个例均以已记录规则为依据，不通过改测试集、截去高值或替换不利日期提高表面效果。')
heading('参考文献',2)
for ref in [
    'Chen T, Guestrin C. 2016. XGBoost A scalable tree boosting system. Proceedings of KDD, 785–794. DOI 10.1145/2939672.2939785.',
    'Lundberg S M, Erion G, Chen H, et al. 2020. From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2: 56–67. DOI 10.1038/s42256-019-0138-9.',
    'Roberts D R, Bahn V, Ciuti S, et al. 2017. Cross-validation strategies for data with temporal spatial hierarchical or phylogenetic structure. Ecography, 40: 913–929. DOI 10.1111/ecog.02881.',
    '环境保护部. 2013. HJ 663—2013 环境空气质量评价技术规范（试行）. 本研究历史观测统计口径依据。',
    '北京市监测资料公开历史归档 https://quotsoft.net/air/；ERA5公开云端副本 https://registry.opendata.aws/earthmover-era5/。原始字节、站点匹配和获取清单随数据保留。']:
    p=para(ref);p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.line_spacing=1.05
heading('复现文件',2)
para('全部结果位于outputs/beijing_analysis_20261116，各文件夹依次为clustering、modeling、evaluation、explanations、comparison、interactions、bootstrap和cases。MATLAB源代码与Python处理脚本位于analysis；模型权重、逐条OOF、全部SHAP、抽样索引、独立核验和源哈希均保留。')

# Remove accidental list/line numbering and set document language explicitly.
for p in doc.paragraphs:
    pr=p._p.get_or_add_pPr()
    for old in pr.findall(qn('w:numPr')):pr.remove(old)
    for run in p.runs:
        rp=run._r.get_or_add_rPr();fonts=rp.get_or_add_rFonts();fonts.set(qn('w:eastAsia'),'宋体')
        lang=OxmlElement('w:lang');lang.set(qn('w:val'),'en-US');lang.set(qn('w:eastAsia'),'zh-CN');rp.append(lang)
doc.core_properties.title='北京气象分型与可解释机器学习分析结果'
doc.core_properties.subject='长沙与北京PM2.5和O3复合污染课题的北京分析结果'
# The bundled base template has a blue Title border; remove inherited rules.
for root_element in [doc.element,doc.styles.element]:
    for border in root_element.findall('.//'+qn('w:pBdr')):
        border.getparent().remove(border)
doc.save(DOC);print(DOC)
