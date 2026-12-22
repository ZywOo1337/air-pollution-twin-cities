"""Meeting report from completed experiment artifacts only; no model training."""
from pathlib import Path
import csv,json,hashlib
from datetime import datetime
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/汇报材料_20261118';OUT.mkdir(exist_ok=True)
CS=ROOT/'outputs/changsha_optimization_20261112';BJ=ROOT/'outputs/beijing_refinement_20261118';F=BJ/'result_summary/figures'
DOC=OUT/'长沙与北京复合污染研究阶段汇报_附图.docx'
bindings={}
def bind(p):
    p=Path(p);assert p.exists();bindings[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def rows(p):
    with bind(p).open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
def read(p):return json.loads(bind(p).read_text(encoding='utf-8-sig'))
def one(t,**k):
    a=[r for r in t if all(str(r[x])==str(v) for x,v in k.items())];assert len(a)==1,(k,len(a));return a[0]
def num(r,k,n=3):return f'{float(r[k]):.{n}f}'
d=Document();s=d.sections[0];s.page_width=Cm(21);s.page_height=Cm(29.7)
s.top_margin=Cm(1.8);s.bottom_margin=Cm(1.8);s.left_margin=s.right_margin=Cm(2)
for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
    st=d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'黑体' if name in ['Title','Heading 1','Heading 2'] else '宋体')
    for border in st.element.xpath('./w:pPr/w:pBdr'):
        border.getparent().remove(border)
n=d.styles['Normal'];n.font.size=Pt(10.5);n.paragraph_format.line_spacing=1.18;n.paragraph_format.space_after=Pt(5);n.paragraph_format.first_line_indent=Pt(21)
for name,size in [('Title',18),('Heading 1',14),('Heading 2',11.5)]:
    st=d.styles[name];st.font.size=Pt(size);st.font.bold=True;st.paragraph_format.space_after=Pt(7)
    st.paragraph_format.keep_with_next=True;st.paragraph_format.first_line_indent=Pt(0)
d.styles['Caption'].font.size=Pt(9);d.styles['Caption'].font.bold=False;d.styles['Caption'].paragraph_format.line_spacing=1.05
d.styles['Caption'].paragraph_format.first_line_indent=Pt(0)
foot=s.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');foot._p.append(field)
def text(p,t):
    import re
    for a in re.split('(PM₂.₅|O₃|NO₂|SO₂)',t):
        if a in ['PM₂.₅','O₃','NO₂','SO₂']:
            pre,sub={'PM₂.₅':('PM','2.5'),'O₃':('O','3'),'NO₂':('NO','2'),'SO₂':('SO','2')}[a]
            p.add_run(pre);p.add_run(sub).font.subscript=True
        else:p.add_run(a)
    return p
def para(t):return text(d.add_paragraph(),t)
def heading(t,new=False):
    p=d.add_paragraph(style='Heading 1');p.paragraph_format.page_break_before=new;return text(p,t)
def fig(p,cap,maxh=15):
    p=bind(p)
    with Image.open(p) as im:w,h=im.size
    assert w>100 and h>100
    width=min(17,maxh*w/h)
    a=d.add_paragraph();a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.first_line_indent=Pt(0);a.paragraph_format.space_after=Pt(2);a.paragraph_format.keep_with_next=True
    a.add_run().add_picture(str(p),width=Cm(width))
    b=d.add_paragraph(style='Caption');b.alignment=WD_ALIGN_PARAGRAPH.CENTER;text(b,cap)
def table(headers,body,widths=None):
    t=d.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    widths=widths or [17/len(headers)]*len(headers)
    for c,v in zip(t.rows[0].cells,headers):text(c.paragraphs[0],v)
    for line in body:
        for c,v in zip(t.add_row().cells,line):text(c.paragraphs[0],str(v))
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','bottom','left','right','insideH','insideV']:
        e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single' if edge in ['top','bottom'] else 'nil');e.set(qn('w:sz'),'8');borders.append(e)
    t._tbl.tblPr.append(borders)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for i,row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for j,c in enumerate(row.cells):
            c.width=Cm(widths[j]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in c.paragraphs:
                p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4);p.paragraph_format.line_spacing=1.05
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:r.font.size=Pt(9);r.font.bold=i==0
    d.add_paragraph().paragraph_format.space_after=Pt(0)
    return t
def equation(t):
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0)
    m=OxmlElement('m:oMath');r=OxmlElement('m:r');tt=OxmlElement('m:t');tt.text=t;r.append(tt);m.append(r);p._p.append(m)

csmet=rows(CS/'独立评价/最终独立统计汇总_纯气象与Ridge49.csv')
bjmet=rows(BJ/'result_summary/总体性能_区分R与R2.csv')
paired={task:rows(BJ/f'paired_chemistry_models/evaluation/{task}/metrics_all_groups.csv') for task in ['historical','forward']}
for base in [BJ,BJ/'transport_models',BJ/'positive_trend_models',BJ/'paired_chemistry_models']:
    assert read(base/'evaluation/complete.json')['status']=='passed'
assert read(BJ/'explanations/A_leafwise/independent_explanation_audit.json')['status']=='passed'
title=d.add_paragraph(style='Title');title.alignment=WD_ALIGN_PARAGRAPH.CENTER;text(title,'长沙与北京复合污染研究阶段汇报')
p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0)
text(p,'基于可解释机器学习的PM₂.₅与O₃复合污染气象驱动机制研究')
heading('一 研究主线与目前进展')
para('研究围绕三个问题展开：两地有哪些典型扩散气象类别；同一气象类别内，哪些变量对PM₂.₅与O₃的模型贡献更大；如何据此筛选真实污染个例，供后续WRF-Chem检验。现已完成两地数据整理、分季聚类和机器学习分析，并补充时间验证、误差诊断及不确定性分析。')
table(['老师提出的步骤','目前完成内容','汇报结论'],[
['第一步 分季气象聚类','长沙11类、北京8类；站点日逐条保留','已完成，可展示类别特征'],
['第二步 XGBoost与SHAP','两地模型、类别内贡献、条件信息对照；部分既有模型完成交互与阈值重抽样','已形成结果，双城同口径对照需继续统一'],
['第三步 WRF-Chem个例','观测候选过程与资料清单','已完成个例准备，模拟运行尚未开展']], [4,7.8,5.2])
para('目前最清楚的结果是：长沙PM₂.₅优化后时间外误差下降，但夏季与极端双高仍较难；北京纯气象模型的小幅改善已得到验证，加入同日CO、NO₂、SO₂后，PM₂.₅条件估计明显改善。O₃自身的额外预测信息较小，需要结合化学背景分析。')
para('解释与聚类始终衔接：先以风速、圆周风向和边界层高度确定气象类别，再在这些固定类别内汇总留出预测的贡献；没有按污染等级重新分群，也没有把类别贡献大小当作浓度组成。')
para('本报告按实际完成顺序展示图与结果。主要图表来自已保存并核验的实验产物；本次整理不新增模型训练。')

heading('二 数据与分季聚类 长沙',True)
para('长沙原始数据覆盖2015年3月至2025年2月，共10个站点、35,646条站点日记录。全部站点保留，未先求城市平均。模型2018—2024研究年的共同时间外评价队列为24,974条；原始记录数与测试记录数的含义不同。')
para('由日水平风矢量得到合成风速和气象来向。风向使用正余弦圆周编码参与K-means，避免把0°与360°当成相距很远的方向；春夏秋冬分别聚类，得到3、2、3、3类。湿度与污染物不参与这一步聚类。')
equation('WS = √(U₁₀² + V₁₀²)    WD = mod[atan2(−U₁₀, −V₁₀) × 180/π, 360°]')
fig(ROOT/'outputs/论文写作/MATLAB图件/Fig01_长沙分季气象聚类雷达图.png','图1 长沙原分季K-means聚类。雷达图概括类别特征；来向集中度为圆周统计量，图中比例是该季站点日占比。C编号只在本季有效。',12.5)
para('长沙春秋冬均可区分弱风与相对强风类别，部分弱风类别再按来向分开；夏季主要分为较弱风、来向较分散与偏南较强风两类。“高湿型”需要在聚类完成后结合湿度分布描述，不能说聚类直接使用了湿度。')

heading('三 数据与分季聚类 北京',True)
para('北京补取污染与ERA5气象资料，研究期与长沙对应。原始127,225条站点日来自3,635个有观测日期、同日35站；70是跨时期站名版本数。PM₂.₅有效118,344条、O₃有效117,657条，共同有效115,891条。气象与污染数据按站点、日期及北京时间日界线对齐。')
fig(F/'Fig00_原分季气象聚类.png','图2 北京原分季聚类。四季均分2类；风速和边界层高度用中位数表示，来向集中度R与模型相关系数r不同。',12.8)
para('北京每季C1为边界层高度相对较低的一类，C2相对较高。春季C1以南向较弱风为主、C2偏西北强风；秋冬C2的西北来向也更集中。长沙11类与北京8类均为各季独立分型，跨城不能凭同名C1或C2直接对应。')

heading('四 长沙模型效果与实际改进',True)
para('在完全相同的24,974条时间外站点日上，比较原XGBoost、新XGB候选管线及同信息CatBoost和Ridge。外测研究年只用此前数据训练；管线可包含直接树模型或时间基线与残差组件，不能把所有管线都称为单一纯树模型。')
fig(CS/'论文图_v3/Fig01a_双目标总体与四季表现.png','图3 长沙双目标总体及四季时间外表现。各路线使用同一评价队列；RMSE和偏差保留原数据浓度尺度。',13.2)
body=[]
for target,label in [('CPM','PM₂.₅'),('CO3','O₃')]:
    for model,name in [('v2_history_XGB','原XGBoost'),('main_global','新管线 全年'),('main_season_gate','新管线 季节')]:
        r=one(csmet,target=target,model=model,scope='pooled',group='ALL',subset='all')
        body.append([label,name,num(r,'R2'),num(r,'RMSE',2),num(r,'bias',2)])
table(['目标','路线','R²','RMSE','偏差'],body,[2,5.5,2.5,3.5,3.5])
para('PM₂.₅季节路线RMSE由22.76降至20.82，下降约8.5%；O₃全年路线R²约0.770，总体提升较小。PM₂.₅夏季R²仍约−0.026，说明总体改善没有解决全部季节难点。')

heading('五 长沙同一气象类别内的贡献',True)
para('图4沿用图1的11个气象类别。先把同组原始贡献有符号相加，再取绝对值平均；包含线性组件的管线同时保留线性贡献和残差树SHAP。')
bind(CS/'论文图_v3/Fig02b_季节条件选路_气象类别原生贡献_绘图数值.csv')
fig(OUT/'长沙类别贡献_汇报图.png','图4 长沙季节选路的类别内双目标贡献。仅显示天气组前三名的并集，数字标前三、黑框标第一；份额以全部26组贡献为分母，含时间与站点控制。',15)
para('PM₂.₅在10/11类以前期3日或7日降水贡献居首，冬季C1为相对湿度；O₃在11类均以温湿耦合代理居首，辐射次之。日期等权后两目标首位均11/11不变；逐次移除一外测年，PM₂.₅首位7/11类始终一致，O₃为11/11类。排序表示模型关联强弱，不直接说明促进或抑制。')

heading('六 北京模型与类别内解释',True)
para('北京分别完成逐年向前验证和带14日缓冲的五折留月块历史重建。前者检验跨年应用，后者检验历史时期内未参与训练的月份；二者不混称同一个测试分数。')
ozhist=one(rows(ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation/evaluation/metrics_all_groups.csv'),context='CO3__weather__shared39',family='XGBoost',cohort='all_eligible_source',scope='all',group='all')
ozforward=one(rows(ROOT/'outputs/beijing_optimization_20261117/evaluation/metrics_all_groups.csv'),route_id='new_CUDA::CO3__weather__shared39::uniform',cohort='all_route_valid_OOF',scope='all',group='all')
para(f'北京O₃气象模型也已完成：历史留月块n={int(ozhist["n"]):,}，R²={num(ozhist,"R2")}；逐年向前n={int(ozforward["n"]):,}，R²={num(ozforward,"R2")}、RMSE={num(ozforward,"RMSE",2)} μg/m³。下面重点展示本轮PM₂.₅优化。')
body=[]
for task,label in [('historical','历史留月块'),('forward','逐年向前')]:
    for route,name in [('original39_XGB','原气象'),('leafwise_XGB','叶优先气象'),('transport_matched','加输送 原配置')]:
        r=one(bjmet,task=task,route=route);body.append([label,name,r['n'],num(r,'R2'),num(r,'RMSE',2)])
table(['验证任务','路线','站点日数','R²','RMSE'],body,[3.5,4.5,3.5,2.5,3])
para('叶优先模型历史R²由0.654升至0.667，RMSE降低约0.54 μg/m³，14日日期块95%区间为[0.17,0.88]；跨年R²由0.455升至0.474，但主改善区间跨零。固定原配置增加高空及上游输送信息，跨年R²为0.485；历史重建基本持平。')
fig(F/'Fig03_A_leafwise_原气象类别内贡献.png','图5 北京叶优先气象模型的原8类贡献。全部118,344条留出记录；天气份额分母含21个天气组，黑框标第一。',8.4)
para('北京6/8类以相对湿度贡献首位，夏季C2为气温、冬季C1为边界层高度。此图分母仅含天气组，与长沙图4的全部26组分母不同；两图不能直接比较百分比大小。北京新模型的每行贡献加和及分组统计已复核。')

heading('七 北京污染物条件对照与复合高值',True)
para('纯气象模型对PM₂.₅高值仍低估，因此在相同训练和测试键上重新训练四种信息集：气象、气象加O₃、气象加CO与NO₂及SO₂、气象加四种气体。12折参数和轮数全部锁定叶优先模型的既定配置，实际重训48个模型，不另调参；气体缺失保留原生缺失处理。')
fig(F/'Fig05_固定A配置的污染物条件信息比较.png','图6 北京固定配置的同日条件信息对照。历史115,891条，跨年82,991条；联合高值为既定PM₂.₅>75及O₃ MDA8>160 μg/m³。',14)
para('历史共同队列R²：气象0.665，加O₃为0.671，加三气体0.812，加三气体与O₃为0.815；逐年向前对应0.478、0.493、0.702和0.708。主要改善来自背景气体；单独加O₃的历史RMSE改善区间跨零。')
para('历史联合高值3,538条、317日期：共同气象模型RMSE为38.12，全部气体模型为28.66 μg/m³，平均低估由26.62减至17.10 μg/m³。高值低估仍存在。0.815是加入同日污染物后的条件估计得分，不是气象解释率，也不证明O₃造成PM₂.₅升高。')

heading('八 交互与阈值的不确定性工作',True)
para('按照老师提出的“固定超参数并重新抽样训练”的思路，既有北京PM₂.₅加O₃条件模型已完成100次实际Bootstrap重拟合，每次重新计算SHAP曲线和零交叉点。采用日期块而非把同日多站记录当作独立样本；固定完整参考队列为115,891条。')
audit=read(ROOT/'outputs/beijing_optimization_20261117/retrospective_bootstrap/bootstrap_audit.json');assert audit['status']=='passed' and audit['actual_refits']==100
thresholds=rows(ROOT/'outputs/beijing_optimization_20261117/retrospective_bootstrap/thresholds.csv')
t=one(thresholds,feature='Day_RH',n_bins_requested='20')
table(['既有模型中的曲线位置','点估计','95%区间','匹配次数'],[['相对湿度零交叉',num(t,'threshold',2)+'%',f"[{num(t,'lo95',2)}%, {num(t,'hi95',2)}%]",'100/100']], [6,3,5,3])
para('这个位置表示模型主效应相对训练基准由负转正，并非空气质量标准、真实反应启动浓度或管理硬红线。不同气象类与分箱仍需分别检查；旧条件模型的阈值区间不能套用于本轮叶优先气象模型或新四气体条件模型。')
para('既有北京RH—O₃精确交互分析中，加入CO、NO₂、SO₂后，交互形态明显改变；全局有符号交互均值的区间跨零。因此当前结果不支持直接写“高湿与高O₃在所有情景下均显著协同升高PM₂.₅”。长沙已有条件交互结果，但两地输入和分组仍需统一后再作机制差异结论。')
table(['目前的统计量','回答的问题','不能混用的量'],[
['固定OOF预测的日期块区间','新旧模型误差差值是否稳定','不是模型重训后的阈值区间'],
['100次重拟合阈值区间','零交叉位置对重采样是否稳定','不是污染物法定浓度阈值'],
['类别内平均绝对贡献','同类中哪些变量模型贡献大','不是因果方向或浓度来源比例']], [4.7,6.2,6.1])
para('R表示相关系数、R²使用1−SSE/SST评价误差，二者分别报告。所有模型保留高污染、沙尘记录和原始负预测，没有靠随机拆分、删极值或截零提高主评分。')

heading('九 个例准备与下一步安排',True)
para('第三步目前完成的是观测个例筛查与输入资料准备，尚无WRF-Chem模拟结果。长沙六个候选包括高湿低边界层PM₂.₅高值、偏暖强辐射O₃高值和相对双高过程；北京另有固定浓度阈值联合高值日。相对分位数双高与固定浓度双高应分开命名。')
table(['城市','候选时间窗','类型与说明'],[
['长沙','2021-06-10至06-11','高湿、低边界层与PM₂.₅高值'],
['长沙','2022-09-09至09-13','偏暖、强辐射与O₃高值'],
['长沙','2020-08-28至08-31','相对双高候选'],
['长沙','2024-12-31至2025-01-04','相对双高候选，需结合季节分位解释'],
['北京','2015-07-12','固定阈值联合高值单日，尚非连续多日模拟过程']], [2,6,9])
para('长沙原模型相对双高回测中，P75季节路线F1为0.263，P90的155条双高记录零命中；直接双高分类也未全面优于连续模型。这说明个例应由真实观测筛选，不能只挑模型拟合好的过程。')
heading('后续优先完成三项工作')
para('第一，统一双城比较口径：核定长沙CO3字段的臭氧日统计定义和单位，统一北京时间日界线、共同输入、评价年份及SHAP分母，形成真正可并列的双城图。北京明确使用MDA8，不能直接默认长沙字段完全相同。')
para('第二，补完本轮条件模型解释：对北京新O₃及四气体条件模型重新计算SHAP、RH—O₃交互及按类别的稳健性；保留纯气象主模型作为气象贡献对照，随后决定是否重新进行阈值Bootstrap。新条件模型的SHAP、交互和阈值尚未完成。')
para('第三，落实WRF-Chem个例：先确认连续污染过程与观测支持，准备小时验证、气象和化学初边界及排放清单，开展基准模拟验证，再设计湿度、辐射或排放敏感性试验。长沙2023年2月候选涉及元宵节，需单独检查排放背景。')
heading('本次汇报的核心结论')
para('已建立“分季气象聚类—时间外机器学习—类别内贡献—真实个例准备”的完整分析链条。长沙PM₂.₅优化有效但极端双高仍较弱；北京纯气象模型有小幅改善，污染背景信息显著降低条件估计误差。当前可以汇报统计规律和模型贡献，下一阶段重点是统一双城口径、补新条件解释，并用WRF-Chem检验过程机制。')
d.core_properties.title='长沙与北京复合污染研究阶段汇报';d.core_properties.author='';d.core_properties.subject='研究进展与已完成实验结果'
d.save(DOC)
(OUT/'数据与图件来源.json').write_text(json.dumps({'generated_utc':datetime.utcnow().isoformat(),'docx':str(DOC),'sources_sha256':bindings,'new_training':False,'figure_count':6},ensure_ascii=False,indent=2),encoding='utf-8')
print(DOC)
