"""Final integrity manifest and compact, reproducible figure delivery bundle."""
from pathlib import Path
import sys,json,hashlib,zipfile
ROOT=Path(__file__).resolve().parents[1]
for folder in ['.analysis_libs','.beijing_data_libs']:sys.path.insert(0,str(ROOT/folder))
import pandas as pd
from PIL import Image
from lxml import etree
from docx import Document
OUT=ROOT/'outputs/beijing_analysis_20261116'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
folders=[OUT/'clustering/figures',OUT/'figures',OUT/'bootstrap/figures',OUT/'cases/figures',OUT/'cases/fixed_threshold_supplement/figures']
images=[p for folder in folders for p in folder.glob('*.png')]
assert len(images)==14,len(images)
figures=[];files=[]
for p in images:
    image=Image.open(p);image.verify();image=Image.open(p)
    assert min(image.size)>1000
    dpi=image.info.get('dpi');assert dpi and min(dpi)>590,(p,dpi)
    row={'name':str(p.relative_to(OUT)),'pixels':image.size,'dpi':dpi,'files':{}}
    for suffix in ['.png','.pdf','.svg','.fig']:
        target=p.with_suffix(suffix);assert target.exists() and target.stat().st_size>1000,target
        if suffix=='.pdf':assert target.read_bytes()[:4]==b'%PDF'
        if suffix=='.svg':etree.parse(str(target))
        row['files'][suffix]={'bytes':target.stat().st_size,'sha256':sha(target)};files.append(target)
    figures.append(row)
bootstrap=json.loads((OUT/'bootstrap/bootstrap_audit.json').read_text(encoding='utf-8'))
assert bootstrap['status']=='passed' and bootstrap['actual_refits']==100
explanation=json.loads((OUT/'explanations/explanations_complete.json').read_text(encoding='utf-8'))
assert explanation['status']=='complete' and explanation['primary_within_regime']=='xgb_global'
interaction=json.loads((OUT/'interactions/complete.json').read_text(encoding='utf-8'))
assert interaction['n_all_OOF']==82991 and interaction['all_rows_explained']
metrics=pd.read_csv(OUT/'evaluation/模型整体分季逐年独立复算指标.csv')
primary=metrics[(metrics.scope=='all')&(metrics.strategy=='xgb_global')]
docpath=OUT/'北京分析结果_按导师论文流程.docx';doc=Document(docpath)
assert len(doc.inline_shapes)==8 and len(doc.tables)==3
assert len(doc.element.findall('.//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath'))==3
for element in [doc.element,doc.styles.element]:
    assert not element.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pBdr')
assert not doc.element.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}lnNumType')
scripts=[ROOT/'analysis'/name for name in ['beijing_cluster_plot.m','beijing_paper_plots.m',
    'beijing_fix_figure_margins.m','beijing_bootstrap_plot.m','beijing_case_plot.m','beijing_case_fixed_threshold_plot.m']]
tables=[OUT/name for name in ['clustering/类别特征与占比.csv','clustering/Kmeans_分季选择与稳定性.csv',
    'evaluation/模型整体分季逐年独立复算指标.csv','evaluation/日期块配对模型增益95区间.csv',
    'explanations/总体与分季SHAP排序.csv','explanations/各气象类别内双目标贡献.csv',
    'comparison/双城21气象组_统一作图宽表.csv',
    'interactions/全OOF交互热力图_物理边界与样本支持.csv',
    'bootstrap/thresholds.csv','bootstrap/threshold_sensitivity_complete.csv',
    'cases/北京WRF-Chem单日候选日期清单_BJT与UTC.csv',
    'cases/4个单日窗口_小时演变中位数四分位数_作图数据.csv',
    'cases/fixed_threshold_supplement/固定阈值WRF-Chem候选模拟清单_BJT与UTC.csv',
    'cases/fixed_threshold_supplement/固定阈值推荐候选_真实小时中位数四分位数_作图CSV.csv']]
for p in scripts+tables:assert p.exists(),p
package=OUT/'北京论文图件_MATLAB与矢量图.zip'
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for p in files:archive.write(p,'图件/'+str(p.relative_to(OUT)))
    for p in scripts:archive.write(p,'MATLAB源代码/'+p.name)
    for p in tables:archive.write(p,'图表数据/'+str(p.relative_to(OUT)))
    archive.write(OUT/'北京分析交付说明.md','北京分析交付说明.md')
with zipfile.ZipFile(package) as archive:assert archive.testzip() is None
manifest={'status':'passed','document':{'path':str(docpath),'sha256':sha(docpath),'figures':8,
    'tables':3,'native_equations':3,'line_numbering':False,'title_border':False,
    'render_method':'Microsoft Word ExportAsFixedFormat then pdftoppm; bundled renderer missing soffice recorded',
    'visual_review':'all12 pages reviewed; final renderer pages compared to reviewed v2'},
    'source_data_sha256':sha(ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'),
    'bootstrap_audit':{'status':bootstrap['status'],'actual_refits':100,'fixed_reference_n':115891},
    'ordinary_SHAP_complete':explanation['status'],'all_OOF_interaction_n':82991,
    'primary_model_metrics':primary.to_dict('records'),'paper_figures':figures,
    'figure_package':{'path':str(package),'bytes':package.stat().st_size,'sha256':sha(package)},
    'MATLAB_sources':{p.name:sha(p) for p in scripts},
    'WRF_Chem_executed':False,'fixed_threshold_WRF_candidate':'2015-07-12',
    'relative_double_high_references':['2023-06-15','2023-09-04']}
(OUT/'最终交付核验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':'passed','matlab_figures':14,'doc_images':8,'doc_tables':3,'doc_equations':3,
    'package_MiB':round(package.stat().st_size/1024**2,2)},ensure_ascii=False))
