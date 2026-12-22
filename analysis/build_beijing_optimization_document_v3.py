"""Paper-structured Beijing optimization report from sealed experiment outputs.

The earlier accepted document and data are preserved. All numerical prose is
read from the new independent evaluation, not copied from the earlier model.
"""
from pathlib import Path
import sys,re,json,copy,hashlib
from datetime import datetime,timezone,timedelta
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
# Document authoring uses the workspace loader's bundled packages exclusively.
import pandas as pd
from lxml import etree
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT

OUT=ROOT/'outputs/beijing_optimization_20261117'
OLD=ROOT/'outputs/beijing_analysis_20261116'
RET=OUT/'retrospective_figures'
EX=OUT/'retrospective_explanations'
BOOT=OUT/'retrospective_bootstrap'
CONTROL=OUT/'chemical_interaction_sensitivity'
LEGACY=OUT/'legacy_figures_verified'
IDENTITY=OUT/'station_identity_sensitivity'
DOC=OUT/'北京模型优化结果_历史验证与跨年对照.docx'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()
def select(frame,**filters):
    mask=pd.Series(True,index=frame.index)
    for key,value in filters.items():mask &= frame[key].eq(value)
    result=frame.loc[mask]
    assert len(result)==1,(filters,len(result))
    return result.iloc[0]
def number(value,n=3):return f'{float(value):.{n}f}'
def gain_text(frame,contrast,target,cohort,label):
    v=select(frame,contrast=contrast,target=target,cohort=cohort,scope='all',group='all',block_days=14)
    return f'{label}的配对RMSE差值为{v.RMSE_gain:+.3f} μg/m³，95%区间为［{v.RMSE_gain_lo95:+.3f}，{v.RMSE_gain_hi95:+.3f}］'

# Reuse only the accepted typography/helpers, never execute the old builder's
# report body or save command. This preserves the user's existing Word file.
style_source=(ROOT/'analysis/build_beijing_results_document.py').read_text(encoding='utf-8')
style_code=style_source[style_source.index('doc=Document();'):style_source.index("title=doc.add_paragraph(style='Title')")]
exec(compile(style_code,'accepted_beijing_document_helpers','exec'),globals())

def text(p,value):
    compounds={'PM2.5':('PM','2.5'),'PM10':('PM','10'),'O3':('O','3'),
               'NO2':('NO','2'),'SO2':('SO','2')}
    for part in re.split(r'(PM2\.5|PM10|NO2|SO2|O3)',str(value)):
        if not part:continue
        if part in compounds:
            head,sub=compounds[part];p.add_run(head);p.add_run(sub).font.subscript=True
        else:p.add_run(part)
    return p

def tablecaption(value):
    p=doc.add_paragraph(style='Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True
    return text(p,value)

_accepted_table=table
def table(headers,rows,widths):
    result=_accepted_table(headers,rows,widths)
    # Keep each short results table complete on one page.
    for index,row in enumerate(result.rows):
        for cell in row.cells:
            for p in cell.paragraphs:p.paragraph_format.keep_with_next=index<len(result.rows)-1
    return result

def result_rows(frame,definitions,cohort='all_eligible_source'):
    output=[]
    for context,family,label in definitions:
        v=select(frame,context=context,family=family,cohort=cohort,scope='all',group='all')
        output.append([label,f'{int(v.n):,}',number(v.R2),number(v.RMSE),number(v.MAE),f'{v.bias:+.3f}'])
    return output

def report():
    gates={OUT/'evaluation/independent_evaluation_complete.json':'passed',
           OUT/'blocked_interpolation/evaluation/independent_evaluation_complete.json':'passed',
           EX/'complete.json':'complete',BOOT/'selection_adapter_audit.json':'passed',
           BOOT/'bootstrap_audit.json':'passed',BOOT/'regime_thresholds/independent_audit.json':'passed',
           OUT/'historical_full_models/complete.json':'complete',
           OUT/'secondary_controls/independent_audit.json':'passed',
           OUT/'secondary_controls/paired_gain_CI_read_only_audit.json':'passed',
           OUT/'figure_QA/final_figures_manifest.json':'passed',
           IDENTITY/'complete.json':'complete',IDENTITY/'identity_mapping_independent_audit.json':'passed',
           IDENTITY/'independent_audit.json':'passed',IDENTITY/'evaluation_complete.json':'passed',
           CONTROL/'complete.json':'complete',CONTROL/'independent_audit.json':'passed',
           OUT/'cases/complete.json':'complete',EX/'attribution_sampling_stability/complete.json':'complete',
           OUT/'blocked_interpolation/evaluation/attribution_design_sensitivity/independent_comparison_complete.json':'passed'}
    for path,expected in gates.items():
        assert path.exists(),path
        assert read(path)['status']==expected,path
    visual=read(OUT/'figure_QA/final_figures_manifest.json')
    assert visual['figure_count']==25 and visual['native_artifact_count']==100
    for item in visual['all_figures']:
        assert item['visual_review']=='passed' and item['artifact_checks_passed']
        for extension,path in item['native_files'].items():assert sha(path)==item['sha256'][extension]
    identity_evaluation=read(IDENTITY/'evaluation_complete.json')
    assert read(IDENTITY/'complete.json')['n_true_new_models']==14
    assert identity_evaluation['protocol_signature']==read(IDENTITY/'protocol.json')['signature']
    assert sha(IDENTITY/'metrics_all_groups.csv')==identity_evaluation['metrics_sha256']
    assert sha(IDENTITY/'paired_gain_CI.csv')==identity_evaluation['paired_gain_CI_sha256']
    assert sha(IDENTITY/'station_identity_70_to53.csv')==identity_evaluation['mapping_sha256']
    assert read(OUT/'evaluation/independent_evaluation_complete.json')['signature']==read(OUT/'modeling/protocol.json')['signature']
    assert read(OUT/'blocked_interpolation/evaluation/independent_evaluation_complete.json')['signature']==read(OUT/'blocked_interpolation/protocol.json')['signature']
    attribution=read(OUT/'blocked_interpolation/completed_context_reports/independent_attribution_audit_status.json')
    assert attribution['status']=='passed' and attribution['all_weather_contexts_complete'] is True
    policy=read(OUT/'blocked_interpolation/completed_context_reports/independent_measurement_policy_evaluation_status.json')
    assert policy['status']=='passed'
    for key,folder in [('formal_forward',OUT/'evaluation'),('formal_historical',OUT/'blocked_interpolation/evaluation')]:
        assert policy[key] and policy[key]['gate_sha256']==sha(folder/'independent_evaluation_complete.json')
        assert policy[key]['OOF_long_sha256']==sha(folder/'OOF_evaluation_long.parquet')
    assert read(OUT/'historical_full_models/complete.json')['n_contexts_completed']==9
    selection_path=OUT/'blocked_interpolation/full_fit_selection.json'
    adapter=read(BOOT/'selection_adapter_audit.json');boot_protocol=read(BOOT/'protocol.json')
    assert adapter['origin_selection_sha256']==sha(selection_path)==boot_protocol['origin_selection_sha256']
    assert adapter['choice']==read(selection_path)['choice']==boot_protocol['choice']
    assert boot_protocol['parameters']==read(selection_path)['parameters']
    assert adapter['parent_protocol_sha256']==sha(OUT/'blocked_interpolation/protocol.json')
    assert read(BOOT/'bootstrap_audit.json')['actual_refits']==100
    resolution=read(BOOT/'global_resolution_diagnostics/summary.json')
    assert resolution['status']=='completed_from_audited_new100'
    assert resolution['protocol_signature']==boot_protocol['signature']
    for name,digest in resolution['source_files_sha256'].items():assert sha(BOOT/name)==digest
    historical=pd.read_csv(OUT/'blocked_interpolation/evaluation/metrics_all_groups.csv')
    forward=pd.read_csv(OUT/'evaluation/metrics_all_groups.csv')
    forward_gains=pd.read_csv(OUT/'evaluation/paired_gain_CI.csv')
    gains=pd.read_csv(OUT/'blocked_interpolation/evaluation/paired_gain_CI.csv')
    supplementary=pd.read_csv(OUT/'secondary_controls/matched_controls_metrics.csv')
    supplementary_ci=pd.read_csv(OUT/'secondary_controls/paired_gain_CI.csv')
    assert sha(OUT/'secondary_controls/paired_gain_CI.csv')==read(OUT/'secondary_controls/paired_gain_CI_read_only_audit.json')['paired_gain_CI_sha256']
    ranked=pd.read_csv(EX/'全OOF总体与分季贡献.csv')
    classes=pd.read_csv(EX/'各气象类别内贡献_完整与共同队列.csv')
    stability=pd.read_csv(EX/'attribution_sampling_stability/各类别前三项_95区间与首位概率.csv')
    thresholds=pd.read_csv(BOOT/'thresholds.csv')
    base=select(historical,context='CPM__weather__shared39',family='XGBoost',
                cohort='all_eligible_source',scope='all',group='all')
    ozone=select(historical,context='CO3__weather__shared39',family='XGBoost',
                 cohort='all_eligible_source',scope='all',group='all')
    forward_pm=select(forward,origin='new_CUDA',context='CPM__weather__shared39',strategy='uniform',
                      cohort='all_route_valid_OOF',scope='all',group='all')
    summer=select(historical,context='CPM__weather__shared39',family='XGBoost',
                  cohort='all_eligible_source',scope='season',group='夏季')
    title=doc.add_paragraph(style='Title');title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    text(title,'北京气象分型与可解释机器学习优化结果')
    now=datetime.now(timezone.utc)
    update_date=now.astimezone(timezone(timedelta(hours=8))).strftime('%Y年%m月%d日')
    p=doc.add_paragraph('研究时段 2015年3月至2025年2月    分析更新 '+update_date);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent=Pt(0)
    heading('1 引言')
    para(f'本研究围绕气象扩散类别、PM2.5与O3模型贡献及模拟个例筛选展开。北京全部站点数据保留原始空间记录，按季节K-means分型后，对每类分别汇总双目标XGBoost的留出样本SHAP。历史留月块验证中，PM2.5和O3的R²分别为{base.R2:.3f}和{ozone.R2:.3f}；PM2.5跨年向前验证的R²为{forward_pm.R2:.3f}。两种验证任务分别列报，用于评价研究期内重建与长期背景变化下的外推表现。')
    para('引言的写作重点为复合污染的气象背景、南北城市扩散条件差异，以及相同气象类别中主要变量贡献的变化。研究问题依次为：哪些纯物理扩散类别反复出现，各类中哪些变量的模型贡献较大，湿度与臭氧的共同作用是否呈现可重复的非线性，以及哪些真实观测日期适合作为WRF-Chem模拟个例。')
    heading('2 数据与方法')
    heading('2.1 逐站数据及质量控制',2)
    para('北京数据共127225条站点日记录，监测网更新前后各35点，采用70个分时期站点标识并匹配19个ERA5网格，分析前未作站点平均。研究期3653个日历日中公开来源覆盖3635日，18日缺档保留。有效PM2.5为118344条，有效O3 MDA8为117657条，同时有效115891条；不同目标按各自有效记录建模，目标缺测不填补。')
    para('旧、新网表重合21个官方站点编号，其中17对在原始元数据中的经纬度完全相同，4对存在坐标版本差异，另有14个旧网独有及14个新网独有编号。主实验保留70个时期标识；站点连续性对照只合并编号及坐标均一致的17对，形成53个标识，其余分别保留。')
    para('逐小时污染物采用北京市生态环境监测部门发布的观测资料，通过王晓磊公开历史归档获取（https://quotsoft.net/air/），原始文件及逐文件获取校验清单保留。气象采用ERA5逐小时再分析，经公开Earthmover云端副本提取，并按站点最近0.25°网格匹配；地面场与500 hPa风场来自同一ERA5体系。时间统一转换为北京时间UTC+8后生成日尺度变量。')
    para('相对湿度由ERA5逐小时2 m气温和露点按Magnus公式计算，取0至100%后日平均，并保留范围约束前的原值；气温和露点转换为℃。站点共享网格的气象值保留在各自站点记录中。')
    para('日界线为本地D日01时至次日00时。PM2.5日均至少20小时有效，O3 MDA8采用结束于08至24时的17个窗口，每窗至少6小时、每日至少14窗有效。ERA5下行短波辐射为日平均通量W/m²，降水为mm/day。CO为mg/m³，其他污染物为μg/m³。2条已标记的极高O3记录保留在主分析，另列仅评价时排除这2条的敏感性结果。')
    para('依据生态环境部2018年修改单实施说明，保留2018年9月前、2018年9至12月过渡期及2019年1月后三个政策分期，分别检查预测误差。国控和地方站的公布转换安排不同，这些分期表示政策时间段。主分析采用当时报送浓度，逐年均值包含长期环境变化及监测口径因素；ERA5气压不用于回推监测仪器的采样状态。')
    heading('2.2 分季纯物理气象聚类',2)
    para('沿用已核查的K-means类别，输入为日合成风速、圆周编码的气象来向和边界层高度。来向正余弦采用共同尺度，风速与边界层高度标准化；污染物和相对湿度不参与聚类。各季比较K为2至8，50次初始化，并用40次七日日期块子抽样评价类别稳定性。C编号在季节内按边界层高度均值从低到高排列。')
    equation(0)
    para('u和v分别为日平均东西、南北风分量。日合成风速是日平均矢量的模，风向变化会使其抵消。物理增强对照另由真实小时场计算标量风速、日矢量与标量风速比、日内夜间时段边界层高度、全天边界层高度第25百分位和逐小时通风系数日均；47项对照再加日内夜间湿度、日最高气温及日平均露点。夜间时段按端点日内01至06时与21至24时两段共10小时统计。')
    para('K-means以标准化物理特征到类别中心的类内平方距离之和为目标，分别在春、夏、秋、冬求解。')
    equation(2)
    para('式中z为标准化后的物理输入，μ为类别中心，c表示样本所属类别。')
    heading('2.3 模型信息集与两种时间验证',2)
    para('原39项非站点输入包括气象量、仅此前1至7个日历日计算的气象历史量及日历项，另有70个分时期站点指示列。主模型为39项气象路线，44项与47项为预先设定的物理增强对照。PM2.5另外建立同日O3条件模型、CO与NO2和SO2协变量模型及其加O3版本。日期与站点控制模型包含11项日历字段和70项站点列，用于量化气象输入的额外预测信息。所有模型均无污染物历史或聚类标签输入。')
    para('历史重建验证按完整日历月序号模5分为五个外折，同一天全部站点属于同一侧，并移除测试期前后14日的训练记录。内层三折在外层允许的训练日期内划分，另作14日缓冲。各信息集比较相同键上的留出预测；PM和O3分别覆盖全部有效记录一次。另列2018至2024研究年相同观测键的结果，以区分新增早期样本与模型表现的关系。')
    para('跨年向前验证以2015至2017研究年为初始训练，逐年评价2018至2024研究年。候选等权、时间加权、真正分季拟合及物理增强路线均在各测试年之前选择参数；2024年新预测在其余开发年份完成后产生。历史月块任务允许使用研究期内其他月份，跨年任务仅使用此前年份，二者分别报告。')
    para('所有XGBoost均采用原浓度尺度平方误差。历史路线候选深度2、4、6，min_child_weight为30，学习率0.05；在内层共同轮数上比较，最优接近1000轮上限时依规则扩至2000或4000轮。全数据最终拟合参数由15条外折内层验证曲线等权平均选出，每轮保持相同15个贡献者，不使用外层误差选参数。同折Ridge仅在训练数据上标准化。')
    hyper=boot_protocol['parameters']
    para(f'历史路线其余固定参数为subsample={hyper["subsample"]}、colsample_bytree={hyper["colsample_bytree"]}、λ={hyper["lambda"]:g}、max_bin={hyper["max_bin"]}，拟合随机种子为{hyper["seed"]}；各外折及全数据选择的实际轮数随实验表保存。')
    para('XGBoost方法参照Chen和Guestrin（2016）；时间分组验证参照Roberts等（2017）关于相关观测及预测任务匹配的原则，按完整日期分组并设置缓冲区。')
    para('跨年敏感性实验另外固定既有参数、轮数、权重及训练测试记录，比较物理增强模型删去新增8项、三气体加O3模型删去O3，以及2个额外随机种子的同一既定配置；各对照均实际重新训练，不重新选参。')
    para('站点编码路线敏感性另将70个时期标识替换为53个有来源约束的标识，39项非站点输入、原始观测键及七个跨年外折均不变。全部站点日记录逐条保留，编码合并不改变观测行。两目标逐折沿用原等权路线的超参数、轮数和种子，共重新拟合14个模型；相同测试键配对比较，不使用新外层误差重新选参。列数由109变为92也会改变0.9列抽样的路径，因此该对照评价完整编码路线的变化。')
    para('高值评价以对应外折气象主模型训练期的站点季节P75为界；训练中未见过的站名版本使用该季训练P75。相同留出记录的高值标签在所有信息集路线中保持一致。')
    para('以R²、RMSE、MAE及平均偏差评价留出预测，偏差统一为预测减实测；配对RMSE差值为参考模型减新模型，正值表示新模型误差降低。')
    equation(6)
    heading('2.4 类别内SHAP与交互',2)
    para('对全部留出记录计算精确TreeSHAP。预定义同一物理组内的原始贡献先有符号求和，再取平均绝对值；原39项路线含21个气象组和5个日历或站点控制组。使用共同有效115891条记录比较两目标的类别内归因，百分比的分母只含全部气象组；化学与控制组另列。摘要图排名来自完整留出队列，抽样仅用于散点显示。')
    para('TreeSHAP主效应与交互分解参照Lundberg等（2020）。这些量解释模型预测如何分配到输入变量，液相反应或O3参与颗粒物形成的过程检验需结合后续化学模拟。')
    para('湿度与臭氧交互来自PM2.5同日O3条件模型，提取精确交互矩阵的对称两项之和2Φ，单位为μg/m³。RH固定每10个百分点分箱，O3固定每25 μg/m³分箱，采用右闭区间，>300的观测全部纳入末个溢出箱。至少30条记录且10个日期才着色；2000次整日期块重抽样给出固定留出贡献均值的逐格区间，未作多重比较校正。')
    para('进一步复用加入CO、NO2及SO2协变量的既有五折模型，在相同115891条留出记录和同一分箱上重新计算RH与O3精确交互。两信息集使用各自既定的内层选择参数，交互差值按同一站点日逐行配对后作2000次14日日期块重抽样，用于评价交互图对污染背景信息集的敏感性。')
    equation(10)
    heading('2.5 固定超参数重抽样阈值',2)
    selection=read(OUT/'blocked_interpolation/full_fit_selection.json');choice=selection['choice']
    para(f'零交叉阈值主实验采用原39项加同日O3的PM2.5条件模型，固定深度{choice["depth"]}、min_child_weight为{choice["child"]}及{choice["rounds"]}轮，在全部115891条共同有效记录上拟合。按研究年和季节分层，以14日完整日期块有放回抽取100次，每次重新训练并解释同一完整参考队列。日块使同一天所有站点一起进入样本，保留时间及空间相关结构。')
    n_low,n_high=read(BOOT/'bootstrap_audit.json')['sample_rows_range']
    para(f'受日期块长度和缺测分布影响，每次训练含重复记录{n_low:,}至{n_high:,}条，重复记录均等权；每次解释的参考队列固定为原115891条共同有效记录。')
    para('零交叉来自精确对角主效应，主分析使用20个分位箱及箱内主效应中位数，并检查15和25箱。相邻箱主效应穿零时线性插值；重拟合根必须在基线锚定区间内唯一且方向相同，至少80/100次匹配才报告区间。区间取成功匹配根的第2.5和97.5百分位数，匹配次数的分母固定100。原气象类别保持固定，同一全数据模型的主效应再按类别汇总并重算阈值；不将各类拟合成独立模型。')
    equation(11)
    para('同类贡献排序另以2000次日期块抽样评价首位概率及贡献区间，采样的是固定留出解释。该区间与100次真实重新训练的阈值区间分开记录。')
    heading('3 结果与讨论')
    heading('3.1 四季气象类别及污染分布',2)
    para('北京四季均选出两类，C2的日合成风速和边界层高度较高，C1占各季约68%至81%。轮廓系数为0.371至0.475，七日块子抽样ARI中位数为0.964至0.986。按站点和季节P75定义的相对双高比例在春秋冬均为C1高于C2，夏季相反；这一统计由聚类后的观测得到。')
    figure(LEGACY/'Fig01_北京分季气象聚类雷达图.png','图1','北京分季纯物理气象类别。风速、边界层高度中位数和来向集中度R使用固定归一化尺度；C编号仅在本季有效。比例按全部站点日计算。',16)
    figure(LEGACY/'Fig02_北京气象类别占比与分布.png','图2','分季气象类别占比、合成风速、边界层高度及来向分布。箱体为25%至75%分位，中线为中位数、菱形为均值、须为最小和最大值。右侧每类有效风向的八方位频率合计100%，方位表示风从哪里吹来；各季C编号独立。',16.4)
    heading('3.2 原模型偏差与跨年优化',2)
    para('PM2.5研究年均值由2015年的75.79 μg/m³下降至2024年的29.47 μg/m³，期间有反弹。2019年训练均值65.91 μg/m³、测试均值44.49 μg/m³，而原模型预测均值69.50 μg/m³，偏差为+25.01 μg/m³。原夏季误差中，平均偏差平方约占均方误差37.71%，显示长期背景变化与系统高估是实质问题。')
    figure(OUT/'figures/Fig01_北京PM跨年浓度变化与原模型偏差.png','图3','PM2.5逐研究年观测、原跨年预测均值及偏差。研究年为3月至次年2月，统计保留全部有效站点日。',16.2)
    tablecaption('表1 跨年向前验证的PM2.5模型对照')
    frows=[]
    for origin,context,strategy,label in [('old_CPU','CPM__weather','xgb_global','原CPU基准'),('new_CUDA','CPM__weather__shared39','uniform','新等权39项'),('new_CUDA','CPM__weather__shared39','time_weighted','时间加权39项'),('new_CUDA','CPM__weather__four_season_models','selected','真正分季拟合'),('new_CUDA','CPM__weather__physics47','selected','物理增强47项')]:
        v=select(forward,origin=origin,context=context,strategy=strategy,cohort='all_route_valid_OOF',scope='all',group='all')
        frows.append([label,f'{int(v.n):,}',number(v.R2),number(v.RMSE),number(v.MAE),f'{v.bias:+.3f}'])
    table(['路线','记录数','R²','RMSE','MAE','偏差'],frows,[4.3,2.6,1.9,2.7,2.7,2.8])
    para('误差单位为μg/m³，偏差为预测减观测；非正预测保留在评分中。表中采用相同跨年验证任务。新等权路线同时更新了训练后端、内层选参和轮数预算，其与原CPU基准的差异属于完整流程差异。时间加权在2018至2023开发年份RMSE为29.005，高于新等权路线27.145，因此近期样本权重增加没有带来预期改善。')
    pm_gain=select(forward_gains,contrast='new_uniform_pipeline_vs_original_CPU',target='CPM',
                   cohort='all_route_valid_OOF',scope='all',group='all',block_days=14)
    o3_gain=select(forward_gains,contrast='new_uniform_pipeline_vs_original_CPU',target='CO3',
                   cohort='all_route_valid_OOF',scope='all',group='all',block_days=14)
    forward_summer=select(forward,origin='new_CUDA',context='CPM__weather__shared39',strategy='uniform',
                          cohort='all_route_valid_OOF',scope='season',group='夏季')
    para(f'新等权PM2.5模型相对原CPU基准的跨年RMSE降低{pm_gain.RMSE_gain:.3f} μg/m³（{100*pm_gain.RMSE_gain/pm_gain.RMSE_reference:.1f}%），14日日期块95%区间为［{pm_gain.RMSE_gain_lo95:.3f}，{pm_gain.RMSE_gain_hi95:.3f}］。夏季R²为{forward_summer.R2:.3f}、偏差为{forward_summer.bias:+.3f} μg/m³。O3新等权路线的RMSE差值仅{o3_gain.RMSE_gain:.3f}，区间为［{o3_gain.RMSE_gain_lo95:.3f}，{o3_gain.RMSE_gain_hi95:.3f}］ μg/m³。')
    complete_gas=select(forward_gains,contrast='O3_increment_after_chemical_controls',target='CPM',
                        cohort='paired_PM_O3_gases_complete_81738',scope='all',group='all',block_days=14)
    missing_gas=select(forward_gains,contrast='O3_increment_after_chemical_controls',target='CPM',
                       cohort='paired_PM_O3_gases_missing_1253',scope='all',group='all',block_days=14)
    para(f'对各自经过内层选参的三气体有无O3路线，在气体信息完整的81738条跨年留出记录中，RMSE差值为{complete_gas.RMSE_gain:+.3f} μg/m³，区间［{complete_gas.RMSE_gain_lo95:+.3f}，{complete_gas.RMSE_gain_hi95:+.3f}］跨0；在至少1项气体缺测的1253条记录、{int(missing_gas.n_dates)}个日期中，差值为{missing_gas.RMSE_gain:+.3f}，区间［{missing_gas.RMSE_gain_lo95:+.3f}，{missing_gas.RMSE_gain_hi95:+.3f}］。O3在气体信息缺失时提供了补充预测信息，全部记录以原有缺测模式进入模型。')
    terms=[]
    for context,label in [('CPM__weather__physics47','PM2.5气象'),('CO3__weather__physics47','O3气象'),('CPM__conditional_O3__physics47','PM2.5同日O3条件')]:
        v=select(supplementary,family='physics_minus8',context=context,scope='all',group='all')
        ci=select(supplementary_ci,family='physics_minus8',context=context,scope='all',group='all',block_days=14)
        terms.append(f'{label}为{v.RMSE_gain_reference_minus_new:+.3f}［{ci.RMSE_gain_lo95:+.3f}，{ci.RMSE_gain_hi95:+.3f}］')
    para('保持参数、权重及轮数相同后，新增8项物理变量相对删去这8项对照的RMSE差值及14日块95%区间为：'+'，'.join(terms)+' μg/m³。新增物理输入对O3预测的增益较明确，在PM2.5两条路线中没有出现同样改善。')
    v=select(supplementary_ci,family='chemical_minus_O3',scope='all',group='all',block_days=14)
    seeds=supplementary.loc[supplementary.family.eq('seed_selected_vs_uniform')&supplementary.context.eq('CPM__weather__shared39')&supplementary.scope.eq('all')]
    assert len(seeds)==2
    para(f'固定三气体加O3模型已选定的训练配置后，加入O3相对删O3对照的跨年RMSE差值为{v.RMSE_gain:+.3f} μg/m³，95%区间［{v.RMSE_gain_lo95:+.3f}，{v.RMSE_gain_hi95:+.3f}］。这一严格对照衡量相同配置下O3的附加信息，与前述允许两条路线各自选参的比较分别报告。PM2.5原39项路线在2个额外随机种子下，内层选择相对等权路线的差值范围为{seeds.RMSE_gain_reference_minus_new.min():+.3f}至{seeds.RMSE_gain_reference_minus_new.max():+.3f} μg/m³。')
    extra=supplementary_ci.loc[supplementary_ci.family.eq('seed_uniform_vs_original_CPU')&supplementary_ci.scope.eq('all')&supplementary_ci.block_days.eq(14)]
    assert len(extra)==2
    para(f'两个额外种子的等权PM2.5路线相对原CPU基准的RMSE差值分别为'+'、'.join(f'{v.RMSE_gain:.3f}［{v.RMSE_gain_lo95:.3f}，{v.RMSE_gain_hi95:.3f}］' for v in extra.itertuples())+' μg/m³。该改善在三个已测试的拟合种子中保持。')
    identity_gains=pd.read_csv(IDENTITY/'paired_gain_CI.csv')
    terms=[]
    for target,label in [('CPM','PM2.5'),('CO3','O3')]:
        v=select(identity_gains,target=target,scope='all',group='all',block_days=14)
        terms.append(f'{label}在{int(v.n):,}条相同测试记录上的RMSE由{v.RMSE_reference:.3f}升至{v.RMSE_new:.3f} μg/m³，差值{v.RMSE_gain:+.3f}、区间［{v.RMSE_gain_lo95:+.3f}，{v.RMSE_gain_hi95:+.3f}］')
    para('来源确证的53标识编码对照中，'+'；'.join(terms)+'。该固定配置编码路线没有改善总体预测，原70个时期标识的主模型与SHAP结果保留。')
    inherited=pd.read_csv(IDENTITY/'forward_identity_seen_counts.csv')
    seen=select(inherited,target='CPM',outer_year=2020)
    para(f'2020研究年末段，原编码有{int(seen.original_unseen_test_records)}条测试记录的时期标识在训练中未见；合并后{int(seen.source_verified_inheritance_records)}条恢复有来源依据的旧身份，{int(seen.canonical_unseen_test_records)}条仍未见。身份继承子群的两目标误差差值区间均跨0。编码连续性及整条路线的预测表现按不同指标分别评价。')
    heading('3.3 历史重建及气象信息增益',2)
    para(f'完整历史留月块验证中，PM2.5主模型R²为{base.R2:.3f}、RMSE为{base.RMSE:.3f} μg/m³，夏季R²为{summer.R2:.3f}、偏差为{summer.bias:+.3f} μg/m³。O3主模型R²为{ozone.R2:.3f}、RMSE为{ozone.RMSE:.3f} μg/m³。表2列出主模型与物理增强结果，图5补充相同队列的化学协变量对照。')
    tablecaption('表2 历史留月块验证的双目标结果')
    defs=[('CPM__weather__shared39','Ridge','PM2.5 同折Ridge'),('CPM__weather__shared39','XGBoost','PM2.5 原39项'),('CPM__weather__physics44','XGBoost','PM2.5 扩散44项'),('CPM__weather__physics47','XGBoost','PM2.5 物理47项'),('CO3__weather__shared39','Ridge','O3 同折Ridge'),('CO3__weather__shared39','XGBoost','O3 原39项')]
    table(['模型','记录数','R²','RMSE','MAE','偏差'],result_rows(historical,defs),[4.3,2.6,1.9,2.7,2.7,2.8])
    for target,label in [('CPM','PM2.5'),('CO3','O3')]:
        v=select(historical,context=target+'__weather__shared39',family='XGBoost',
                 cohort='all_eligible_source',scope='high_state',group='True')
        para(f'按各外折训练期同站同季P75界定的{label}高值留出记录共{int(v.n):,}条，RMSE为{v.RMSE:.3f} μg/m³、偏差为{v.bias:+.3f} μg/m³。高值界线仅由训练观测确定，未使用测试值选阈值。')
    para(gain_text(gains,'physics44_vs_weather','CPM','all_eligible_source','44项扩散增强相对39项气象')+'；'+gain_text(gains,'physics47_vs_weather','CPM','all_eligible_source','47项物理增强相对39项气象')+'。这些对照使用相同118344条留出观测，新增输入均由已有真实小时ERA5计算。')
    physical7=select(gains,contrast='physics47_vs_weather',target='CPM',cohort='all_eligible_source',scope='all',group='all',block_days=7)
    para(f'47项物理增强的误差改善幅度较小，7日日期块区间为［{physical7.RMSE_gain_lo95:+.3f}，{physical7.RMSE_gain_hi95:+.3f}］μg/m³并跨0。主归因保留预先设定的39项路线，物理增强作为对照完整列报。')
    figure(RET/'Fig02_气象相对日历站点的配对误差增益.png','图4','气象输入相对日期与站点控制的配对RMSE增益。正值表示误差降低，区间来自2000次14日日期块抽样；完整研究期与2018至2024共同观测范围分列。',16.4)
    para(gain_text(gains,'weather_beyond_calendar_and_site','CPM','all_eligible_source','PM2.5气象模型相对日期站点控制')+'；'+gain_text(gains,'weather_beyond_calendar_and_site','CO3','all_eligible_source','O3气象模型相对日期站点控制')+'。差值统一为参考模型减新模型，正值表示误差下降。')
    figure(RET/'Fig01_历史留月块模型验证_R2.png','图5','历史留月块验证。PM2.5与O3主目标分别使用118344和117657条有效记录，化学敏感性面板统一115891条共同记录；每次外层训练均与测试日期至少间隔15日。',16.4)
    para(gain_text(gains,'same_day_O3_conditional_increment','CPM','paired_PM_O3_full_115891','同日O3条件路线相对气象路线')+'；'+gain_text(gains,'O3_increment_after_chemical_controls','CPM','paired_PM_O3_full_115891','已有CO、NO2、SO2后再加O3')+'。前者同时涉及训练可用标签由118344条变为115891条；后者训练与测试队列均相同、参数各自内层选择，两者均为完整模型路线比较。固定配置下的O3增量另见3.2节严格删变量对照。')
    para('气象主模型使用各目标全部有效标签，化学协变量模型使用PM2.5和O3共同有效标签。气象与化学路线的增益在同一组115891个测试键上计算；有无O3的三气体协变量对照同时具有相同训练和测试队列。物理增强的成绩单列，不按外层分数反复增加或删除变量。')
    heading('3.4 同一气象类别中的主要贡献',2)
    for target,zh in [('CPM','PM2.5'),('CO3','O3')]:
        z=classes.loc[classes.context.eq(target+'__weather__shared39')&classes.cohort.eq('paired_targets')&classes.kind.eq('weather')]
        top=z.sort_values('mean_abs_SHAP',ascending=False).groupby('Regime_code',sort=True).head(1).copy()
        order=['SPR-C1','SPR-C2','SUM-C1','SUM-C2','AUT-C1','AUT-C2','WIN-C1','WIN-C2']
        top['display_order']=top.Regime_code.map({v:i for i,v in enumerate(order)})
        top=top.sort_values('display_order')
        names={prefix+'-'+code:season+code for prefix,season in [('SPR','春季'),('SUM','夏季'),('AUT','秋季'),('WIN','冬季')] for code in ['C1','C2']}
        parts=[]
        for group,part in top.groupby('feature_group',sort=False):
            labels='全部8类' if len(part)==8 else '、'.join(names[v] for v in part.Regime_code)
            value=f'{part.contribution_pct_weather.iloc[0]:.1f}%' if len(part)==1 else f'{part.contribution_pct_weather.min():.1f}%至{part.contribution_pct_weather.max():.1f}%'
            parts.append(f'{labels}以{group}为首（{value}）')
        para(zh+'在完整历史共同有效队列中的首位气象贡献表现为：'+'；'.join(parts)+'。')
    figure(RET/'Fig03_历史同气象类别内贡献_原39项.png','图6','同一气象类别内的相对气象贡献。两目标统一使用115891条共同有效留出记录；显示各类前三名的并集，数字为前三名、黑框为第一。分母含全部21个气象组，显示项不必合计100%。',16.4)
    a=select(stability,context='CPM__weather__shared39',Regime_code='SUM-C1',feature_group='相对湿度',block_days=14,cohort='paired_PM_O3_full_115891')
    b=select(stability,context='CPM__weather__shared39',Regime_code='WIN-C1',feature_group='边界层高度',block_days=14,cohort='paired_PM_O3_full_115891')
    para(f'2000次14日日期块抽样中，PM2.5夏C1相对湿度位列首位的比例为{100*a.rank_one_probability:.1f}%，该贡献占比的95%区间为［{a.contribution_pct_lo95:.1f}%，{a.contribution_pct_hi95:.1f}%］；冬C1边界层高度位列首位的比例为{100*b.rank_one_probability:.1f}%。这些比例量化同一组留出解释在观测日期采样下的排序稳定性。')
    para('保持新历史模型不变、仅评价2018至2024年共同82991条记录时，冬季C1的RH与边界层高度平均绝对贡献分别为10.596和10.010 μg/m³；完整历史共同队列中则分别为11.277和12.624 μg/m³，其余15个目标与类别组合首位不变。旧跨年模型与新历史模型在相同82991条记录上比较，PM2.5有3/8类首位变化，21个气象组的秩相关为0.904至0.981；O3八类首位均为气温、前三项均完全重合。冬季C1适合表述为湿度与边界层高度均居前，具体首位随评价样本组成变化。')
    figure(RET/'Fig04_历史双目标SHAP摘要_原39项.png','图7','北京双目标气象变量SHAP摘要，时间与站点贡献另见图9。排名由完整留出数据计算，每研究年每季最多50条显示样本；颜色为完整队列的取值分位，风向圆周组为灰色。正负值表示相对各折训练基准的预测浓度贡献。',16.4)
    para('同日O3条件PM2.5模型中，O3在21个气象组与O3组成的22个非控制组中总体排名第5，平均绝对普通SHAP为5.405 μg/m³。图8直接展示其有符号贡献，其在各气象类别中的排位见表3。')
    o3_classes=pd.read_csv(RET/'plot_data/Fig07_八气象类别中同日O3普通贡献_22非控制组.csv')
    assert len(o3_classes)==8 and o3_classes.n.sum()==115891
    classnames={prefix+'-'+code:season+code for prefix,season in [('SPR','春季'),('SUM','夏季'),('AUT','秋季'),('WIN','冬季')] for code in ['C1','C2']}
    tablecaption('表3 同日O3在PM2.5条件模型各气象类别中的贡献')
    rows=[[classnames[v.Regime_code],f'{int(v.n):,}',f'{v.mean_abs_SHAP:.3f}',f'{v.mean_signed_SHAP:+.3f}',str(int(v.rank_in_noncontrol)),f'{v.pct_noncontrol:.2f}'] for v in o3_classes.itertuples()]
    table(['气象类别','记录数','平均绝对贡献','平均有符号贡献','22组中排位','占非控制组 / %'],rows,[2.4,2.5,3.3,3.6,2.5,2.7])
    para('表中贡献单位为μg/m³；占比的分母包含21个气象组与同日O3，区别于图6仅含气象组的分母。O3在秋季C2排第2、冬季两类均排第6，体现同一条件模型在不同扩散类别中的依赖程度不同；平均绝对贡献描述量级，有符号均值和摘要描述方向分布。')
    aut_gain=select(gains,contrast='same_day_O3_conditional_increment',target='CPM',
                    cohort='paired_PM_O3_full_115891',scope='regime',group='AUT-C2',block_days=14)
    para(f'秋季C2中，该条件路线相对气象路线的RMSE差值为{aut_gain.RMSE_gain:+.3f} μg/m³，95%区间为［{aut_gain.RMSE_gain_lo95:+.3f}，{aut_gain.RMSE_gain_hi95:+.3f}］。这一类别同时呈现较高的O3贡献排位和上述真实误差表现，论文分别报告变量依赖程度与预测改进。')
    figure(RET/'Fig07_历史PM同日臭氧条件模型SHAP摘要.png','图8','PM2.5同日O3条件模型的普通SHAP摘要。同日O3归为化学浓度协变量，排序集合为21个气象组加O3，不含5个日期站点控制组。排名与取值颜色由全部115891条共同有效留出记录计算，显示抽样规则与图7相同。',16.3)
    para('类别内平均绝对SHAP反映该模型在该类记录中对变量的依赖程度，贡献正负另由摘要及依赖曲线读取。聚类按风与边界层高度限定了取值范围，因此类别间排序还受变量在该类中的变幅影响。贡献百分比不等于污染浓度或方差占比。')
    figure(RET/'Fig05_历史气象化学控制的总归因组成.png','图9','同一共同有效队列上气象组、化学组及日期站点控制组的总归因组成。各物理组先计算平均绝对SHAP，再按类型累加；气体浓度协变量单列。',16.2)
    heading('3.5 湿度与臭氧交互及阈值',2)
    pair=pd.read_csv(EX/'interactions/各气象类别交互与主效应_完整共同队列.csv')
    assert pair.n.sum()==115891 and pair.Regime_code.nunique()==8
    pair_abs=(pair.n*pair.mean_abs_pair_2phi).sum()/pair.n.sum()
    rh_abs=(pair.n*pair.mean_abs_RH_main).sum()/pair.n.sum()
    o3_abs=(pair.n*pair.mean_abs_O3_main).sum()/pair.n.sum()
    para(f'全部115891条共同有效留出记录的RH与O3平均绝对交互为{pair_abs:.3f} μg/m³，RH和O3对角主效应的平均绝对值分别为{rh_abs:.3f}和{o3_abs:.3f} μg/m³。交互图与样本支持图采用相同物理分箱，既展示贡献大小，也展示实际观测覆盖。这里的组合为日平均RH与同日O3 MDA8，小时变化及相位在个例观测中另行展示。')
    para('原39项加O3路线中，正交互主要位于RH约50%至70%及中高O3组合，RH达到70%以上后多数格为弱负或近零。蓝色表示相对两项主效应之和的额外负修正，目标浓度还由主效应和其他变量共同决定。')
    sensitivity=pd.read_csv(CONTROL/'paired_difference_summary.csv')
    shape=pd.read_csv(CONTROL/'supported_cell_shape_descriptors.csv')
    all_s=select(sensitivity,scope='all',group='all');pattern=select(shape,season='全部')
    summer_c1=select(sensitivity,scope='regime',group='SUM-C1')
    wet=select(sensitivity,scope='preregistered_high_RH_O3',group='RH>=80_and_O3>=160')
    para(f'加入三气体协变量后，平均绝对交互由{all_s.reference_mean_abs:.3f}降至{all_s.chemical_mean_abs:.3f} μg/m³，{int(pattern.supported_cells)}个支持格均值的相关系数为{pattern.cell_Pearson:.3f}、同号比例为{100*pattern.cell_sign_agreement:.1f}%。逐条交互差值的平均绝对值为{all_s.mean_abs_difference:.3f} μg/m³；总体有符号配对差为{all_s.difference_mean:+.3f}，区间［{all_s.difference_lo95:+.3f}，{all_s.difference_hi95:+.3f}］跨0，正负变化在总体均值中相互抵消。')
    para(f'夏季C1的平均交互由{summer_c1.reference_mean:+.3f}变为{summer_c1.chemical_mean:+.3f} μg/m³，配对差区间为［{summer_c1.difference_lo95:+.3f}，{summer_c1.difference_hi95:+.3f}］；RH≥80%且O3≥160的{int(wet.n)}条、{int(wet.n_dates)}日记录中，两模型均值分别为{wet.reference_mean:+.3f}和{wet.chemical_mean:+.3f} μg/m³。交互形态对输入信息集敏感，结果按两条既定模型路线分别解释。')
    para('Dai等（2025）指出，二次污染物模型中省略前体物丰度信息会影响化学与气象贡献的分配；Petrić等（2026）讨论了气象与非气象变量统计依赖对去气象化解释的影响。本研究通过时间站点控制和三气体信息集对照检验归因敏感性，CO、NO2、SO2为浓度协变量。')
    figure(RET/'Fig08_历史RH_O3交互的化学背景敏感性.png','图10','RH与O3交互的信息集敏感性。(a)原39项加O3；(b)加入CO、NO2、SO2；(c)共同样本支持；(d)后者减前者的2Φ差值。两模型采用各自既定内层参数，前两图共用色标，差值另用对称色标。灰色交互格少于30条或10日，支持图灰色为0记录；黑点为相应固定OOF均值的14日块95%区间不跨0。>300的O3全部进入末箱。',16.4)
    main=thresholds.loc[thresholds.n_bins_requested.eq(20)]
    rows=[]
    for feature,label in [('Day_RH','RH / %'),('CO3','O3 / (μg/m³)')]:
        candidates=main.loc[main.feature.eq(feature)]
        if candidates.empty:
            rows.append([label,'无零交叉','无点阈值','不适用','不适用'])
        for v in candidates.itertuples():
            valid=str(v.reportable).lower()=='true'
            plateau=v.root_kind=='zero_plateau'
            point=f'{v.zero_left:.2f}至{v.zero_right:.2f} 零区间' if plateau else number(v.threshold,2)
            rows.append([label,point,'无唯一点阈值' if plateau else
                        (f'{v.lo95:.2f}至{v.hi95:.2f}' if valid else '未达到匹配规则'),
                        f'{int(v.matched)}/100','负转正' if v.direction=='negative_to_positive' else '正转负'])
    tablecaption('表4 同一全数据条件模型的20箱零交叉阈值')
    table(['变量','基线零点','95%区间','匹配次数','方向'],rows,[3.9,2.8,4.9,2.6,2.8])
    rh_roots=thresholds.loc[thresholds.feature.eq('Day_RH')]
    assert len(main.loc[main.feature.eq('Day_RH')])==1
    rh20=main.loc[main.feature.eq('Day_RH')].iloc[0]
    ozone20=main.loc[main.feature.eq('CO3')].sort_values('threshold')
    para(f'RH的20箱贡献零点为{rh20.threshold:.2f}%，{int(rh20.matched)}/100次匹配，15和25箱的基线零点为{rh_roots.loc[rh_roots.n_bins_requested.eq(15),"threshold"].iloc[0]:.2f}%和{rh_roots.loc[rh_roots.n_bins_requested.eq(25),"threshold"].iloc[0]:.2f}%。O3在20箱出现{len(ozone20)}个零点，各分辨率均保留相同换向区段；较高端零点的区间条件于成功匹配的重拟合结果，未匹配次数仍在表中计数。')
    para('表中区间由100个固定超参数真实重拟合模型得到，未匹配仍计入100次分母。零交叉表示该模型对角主效应相对零贡献的位置，不是环境质量标准。分季气象类别的条件曲线沿用同一全数据模型及同一批重拟合模型，完整匹配和无稳定零点结果随表保存。')
    figure(BOOT/'figures/Fig_历史全局RH与O3主效应及阈值.png','图11','RH与O3全局精确主效应和固定超参数100次真实重拟合区间。曲线采用20箱，阴影为各箱中位主效应的逐点95%区间，零点及横线为满足匹配规则的阈值和区间；全部根及15和25箱敏感性另存。',16.3)
    forests=sorted((BOOT/'regime_thresholds/figures').glob('Fig_固定气象类别_RH主效应零点*.png'))
    assert forests
    for i,path in enumerate(forests):
        figure(path,'图12' if i==0 else '图12 续','原8个季节气象类别内20分位箱的RH主效应零点。同一全数据条件模型及同一批100个重拟合模型按固定类别取条件曲线；实心点和区间达到至少80次唯一同向匹配，空心点或状态栏保留不稳定及无点根结果。冬季C2的15箱敏感性结果见正文。',16.3)
    regime_rh=pd.read_csv(BOOT/'regime_thresholds/RH_forest_plot_data.csv')
    para(f'同一全数据模型按原气象类别取条件曲线后，8类RH基线零点为{regime_rh.threshold.min():.2f}%至{regime_rh.threshold.max():.2f}%，匹配次数为{int(regime_rh.matched.min())}至{int(regime_rh.matched.max())}/100。各类区间高度重叠，图中保留各自的实际点估计、区间和样本量。')
    regime_thresholds=pd.read_csv(BOOT/'regime_thresholds/thresholds.csv')
    winter=[select(regime_thresholds,Regime_code='WIN-C2',feature='Day_RH',n_bins_requested=b) for b in [15,20,25]]
    para(f'冬季C2的RH零点在15、20和25箱下分别匹配{int(winter[0].matched)}、{int(winter[1].matched)}和{int(winter[2].matched)}/100次，15箱低于预设80次规则，显示其对分箱分辨率敏感。')
    oz20=regime_thresholds.loc[regime_thresholds.feature.eq('CO3')&regime_thresholds.n_bins_requested.eq(20)]
    stable_o3=oz20.loc[oz20.reportable.astype(str).str.lower().eq('true')&oz20.root_kind.eq('linear')]
    parts=[]
    for regime,rs in stable_o3.groupby('Regime_code',sort=True):
        parts.append(classnames[regime]+'为'+'、'.join(f'{v.threshold:.2f} μg/m³（{int(v.matched)}/100）' for v in rs.itertuples()))
    para('O3类别内20箱达到匹配规则的零点表现为：'+'；'.join(parts)+'。春夏4类的较高端零点匹配均低于80次，秋季C2与冬季C2没有基线零交叉。全局两个O3零点与类别内结果分别报告，完整O3多根图随图件保存。')
    summer_o3=[select(regime_thresholds,Regime_code='SUM-C1',feature='CO3',n_bins_requested=b) for b in [15,20,25]]
    para(f'夏季C1的O3较高端零点在15、20和25箱下分别匹配{int(summer_o3[0].matched)}、{int(summer_o3[1].matched)}和{int(summer_o3[2].matched)}/100次，15箱恰达到80次、其余两种分辨率低于80次。该类别的报告状态随分箱选择变化。')
    para('图6来自两目标气象主模型的留出解释，图12来自加入同日O3的PM2.5全数据条件模型及其100次重拟合。两图沿用相同气象类别，分别考察变量贡献量级与该条件模型的贡献换向位置。未检出稳定零点表示该类观测范围内未满足固定的换向匹配规则。')
    heading('3.6 原观测锁定个例与第三步承接',2)
    para('个例日期保持原观测筛选结果，不依据新模型拟合好坏重选。固定PM2.5>75且O3 MDA8>160并满足预定气象和城市覆盖条件的单日候选仍为2015年7月12日，32个共同有效站中31站同时超过固定浓度阈值，其中7站同时满足全部气象条件。连续至少2日的合格过程数为0。')
    figure(LEGACY/'北京固定阈值联合高值单日_20150712真实小时演变.png','图13','固定阈值联合高值候选的真实小时观测与ERA5演变。线和阴影为站点中位数与四分位范围，仅用于展示，资格判定与建模保留每个站点。',16.2)
    para('历史月块验证为该日补充了整月留出的预测和SHAP；原跨年向前验证没有该日测试预测，两种归属分别记录。模拟窗口为北京时间2015年7月10日00时至14日00时，共96小时，对应UTC 7月9日16时至13日16时。')
    case_scores=pd.read_csv(OUT/'cases/个例历史预测误差_共同有效站.csv')
    case_pair=pd.read_csv(OUT/'cases/个例湿度臭氧精确贡献_站点分布.csv')
    a=select(case_scores,Date='2015-07-12',context='CPM__weather__shared39')
    b=select(case_scores,Date='2015-07-12',context='CPM__conditional_O3__shared39')
    para(f'在该日相同32个共同有效站上，气象PM2.5模型的MAE为{a.MAE:.3f} μg/m³、偏差为{a.bias:+.3f} μg/m³，同日O3条件模型分别为{b.MAE:.3f}和{b.bias:+.3f} μg/m³。日期由观测规则锁定，保留该日全部站点的实际误差。')
    components=[]
    for component,label in [('RH对角主效应','RH主效应'),('O3对角主效应','O3主效应'),('RH与O3对称交互2Phi','两者交互')]:
        v=select(case_pair,Date='2015-07-12',component=component)
        components.append(f'{label}站点均值{v.mean_contribution:+.3f} μg/m³（{int(v.positive_sites)}/32站为正）')
    para('该日历史留月块条件模型的精确贡献诊断为：'+'；'.join(components)+'。这些逐站诊断把原气象类别、留出模型解释和观测个例连接在同一批记录上。')
    para('2018年7月31日保留为部分站点联合高值的相对双高备选；2023年6月15日和9月4日均没有共同有效站同时超过上述固定阈值，保留为强臭氧背景参照。第三步产出为WRF-Chem模拟个例清单、气象背景和逐站观测验证材料；本次实验没有运行WRF-Chem。')
    heading('4 结论与论文后续写作')
    para(f'北京四季均形成较弱与较强通风两类，原始站点日和类别保持不变。改进后的等权PM2.5跨年模型RMSE降低{100*pm_gain.RMSE_gain/pm_gain.RMSE_reference:.1f}%，但夏季R²仍为{forward_summer.R2:.3f}、偏差为{forward_summer.bias:+.3f} μg/m³。历史留月块验证的PM2.5和O3主模型R²分别为{base.R2:.3f}和{ozone.R2:.3f}，反映研究期内重建能力。')
    para('相同气象类别中，PM2.5在6/8类的首位气象贡献为相对湿度，夏季C2为气温、冬季C1为边界层高度；冬季C1的首位在共同评价时段改为相对湿度，两者均为主要贡献。O3在8类均以气温居首。同日O3在条件PM2.5模型的22个非控制组中总体排第5，秋季C2排第2。')
    para(f'RH与O3的交互格局随是否加入三气体而变化，支持分箱相关系数为{pattern.cell_Pearson:.3f}，夏季C1平均交互由正转负。100次固定超参数重拟合进一步给出同一条件模型主效应零点的匹配频率和区间，达到匹配规则的零点及未达到者均保留。论文将归因方向、预测增益和交互敏感性分别列报。')
    para('观测锁定的2015年7月12日继续作为固定阈值联合高值单日候选。下一步按本文相同的时间验证、逐小时物理定义和SHAP分组重算长沙，形成同口径双城对照；再据两城已锁定的真实过程准备WRF-Chem模拟输入。')
    heading('参考文献',2)
    refs=[
        'Chen T, Guestrin C. 2016. XGBoost A scalable tree boosting system. KDD, 785–794. DOI 10.1145/2939672.2939785.',
        'Lundberg S M, Erion G, Chen H, et al. 2020. From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2: 56–67. DOI 10.1038/s42256-019-0138-9.',
        'Roberts D R, Bahn V, Ciuti S, et al. 2017. Cross-validation strategies for data with temporal spatial hierarchical or phylogenetic structure. Ecography, 40: 913–929. DOI 10.1111/ecog.02881.',
        'Dai Y, Liu B, Tong C, et al. 2025. Rethinking machine learning weather normalisation a refined strategy for short-term air pollution policies. Atmospheric Chemistry and Physics, 25: 13585–13596. DOI 10.5194/acp-25-13585-2025.',
        'Petrić V, Lovrić M, Geiger B C. 2026. Meteorological Normalization or Deweathering for Predicting Air Pollutant Concentration Pitfalls and Limitations. Environmetrics, 37: e70151. DOI 10.1002/env.70151.',
        ]
    refs += ['Copernicus Climate Change Service. ERA5逐小时单层与气压层再分析资料. DOI 10.24381/cds.adbb2d47及10.24381/cds.bd0915c6. 公开云端副本 https://registry.opendata.aws/earthmover-era5/。',
             '生态环境部. 2018. 生态环境部发布环境空气质量标准及配套环境监测标准修改单. 2018年8月15日. https://www.mee.gov.cn/xxgk2018/xxgk/xxgk15/201808/t20180815_630438.html。',
             '北京市生态环境监测中心. 官方站点编号与坐标元数据. https://zx.bjmemc.com.cn/js/public_controller.js. 获取日期2026年11月18日，原始文件校验值及17对映射清单随实验保留。']
    for ref in refs:
        p=para(ref);p.paragraph_format.first_line_indent=Pt(0)
        p.paragraph_format.line_spacing=1.0;p.paragraph_format.space_after=Pt(2)
        for run in p.runs:run.font.size=Pt(10)
    for st in doc.styles:
        for node in list(st.element.iter(qn('w:pBdr'))):node.getparent().remove(node)
    for node in list(doc.element.iter(qn('w:pBdr'))):node.getparent().remove(node)
    for p in doc.paragraphs:
        pp=p._p.get_or_add_pPr()
        for n in list(pp.findall(qn('w:numPr'))):pp.remove(n)
        for run in p.runs:
            run.font.name='Times New Roman'
            run._r.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
    doc.core_properties.title='北京气象分型与可解释机器学习优化结果'
    doc.core_properties.author=''
    doc.core_properties.created=now;doc.core_properties.modified=now
    doc.save(DOC)
    print(DOC)
    print('figures',len(doc.inline_shapes),'tables',len(doc.tables),'native_equations',len(doc.element.xpath('.//m:oMath')))

if __name__=='__main__':report()
