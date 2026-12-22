"""Prepare/build a short paper-style supplement from completed audited results.

Default invocation writes only the layout/input contract. --build is explicit
and refuses incomplete scores, exact OOF explanations, or unreviewed figures.
Uses the current bundled document runtime; never calls a scientific producer,
an earlier document builder, Word, LibreOffice, or a renderer.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from zipfile import ZipFile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/beijing_refinement_20261118'
DEST = OUT / 'result_summary'
PREP = DEST / 'document_preparation'
REFERENCE = ROOT / 'outputs/beijing_optimization_20261117/北京模型优化结果_历史验证与跨年对照.docx'
DOCX = DEST / '北京PM25模型继续优化结果.docx'
DOC_RUNTIME = Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1117-835-0_26.1117.835.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe')
DOC_SKILL = Path('C:/Users/Public/.codex/plugins/cache/openai-primary-runtime/documents/26.1117.11355/skills/documents/SKILL.md')
FIG_GATE = DEST / 'figures/figure_QA_complete.json'
COMPOUND_GATE = OUT / 'compound_diagnostics/complete.json'
A_EX = OUT / 'explanations/A_leafwise'
CLUSTER_STATISTICS = ROOT / 'outputs/beijing_analysis_20261116/clustering/类别特征与占比.csv'
ORIGINAL_CLUSTER_FIGURE = ROOT / 'outputs/beijing_optimization_20261117/legacy_figures_verified/Fig01_北京分季气象聚类雷达图.png'
PREPROCESS_QA = ROOT / 'outputs/beijing_preprocessing_20261116/预处理核验结果.json'
STATION_COVERAGE = ROOT / 'outputs/beijing_preprocessing_20261116/逐日站点覆盖.csv'
PAIRED = OUT / 'paired_chemistry_models'
PAIRED_ROUTES = ['weather_common', 'with_O3', 'with_gases', 'with_gases_O3']
PAIRED_COHORTS = {'historical': 'paired_PM_O3_115891', 'forward': 'paired_PM_O3_82991'}
PAIRED_LABELS = dict(zip(PAIRED_ROUTES, ['共同队列气象', '气象加O3', '气象加三气体', '气象加三气体及O3']))
ROUTES = ['original39_XGB', 'leafwise_XGB', 'trend_residual_XGB', 'inner_selected',
    'transport_matched', 'transport_nested', 'positive_trend_XGB']
LABELS = {'original39_XGB': '原气象模型', 'leafwise_XGB': 'A 叶优先生长',
    'trend_residual_XGB': 'B 时间基线加残差', 'inner_selected': '内层选择A或B',
    'transport_matched': '加输送 原配置', 'transport_nested': '加输送 内层调参',
    'positive_trend_XGB': 'D 正值基线加残差'}
REGIMES = ['SPR-C1', 'SPR-C2', 'SUM-C1', 'SUM-C2', 'AUT-C1', 'AUT-C2', 'WIN-C1', 'WIN-C2']
REGIME_LABELS = dict(zip(REGIMES, ['春季C1', '春季C2', '夏季C1', '夏季C2', '秋季C1', '秋季C2', '冬季C1', '冬季C2']))
FIGURES = ['Fig00_原分季气象聚类.png', 'Fig01_进一步优化的完整时间验证.png', 'Fig02_原气象类别内的优化效果.png',
    'Fig03_A_leafwise_原气象类别内贡献.png', 'Fig05_固定A配置的污染物条件信息比较.png']
SUMMARY_FILES = ['总体性能_区分R与R2.csv', '总体RMSE改善与95区间.csv',
    '原Kmeans八类_配对误差改善.csv', '全部独立复算指标.csv', '全部配对日期块区间.csv']
REFERENCES = [
    'Chen T, Guestrin C. 2016. XGBoost A scalable tree boosting system. Proceedings of KDD 2016: 785–794. DOI: 10.1145/2939672.2939785.',
    'Roberts D R, Bahn V, Ciuti S, et al. 2017. Cross-validation strategies for data with temporal spatial hierarchical or phylogenetic structure. Ecography, 40: 913–929. DOI: 10.1111/ecog.02881.',
    'Qiu M, Zigler C, Selin N E. 2022. Statistical and machine learning methods for evaluating trends in air quality under changing meteorological conditions. Atmospheric Chemistry and Physics, 22: 10551–10566. DOI: 10.5194/acp-22-10551-2022.',
    'Lundberg S M, Erion G, Chen H, et al. 2020. From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2: 56–67. DOI: 10.1038/s42256-019-0138-9.',
    '李青春, 王耀庭, 李伟, 等. 2020. 基于垂直加密观测的北京地区霾和沙尘复合污染形成条件分析[J]. 环境科学学报, 40(3): 803–818.',
]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def one(items, **conditions):
    found = [r for r in items if all(str(r[key]) == str(value) for key, value in conditions.items())]
    assert len(found) == 1, (conditions, len(found))
    return found[0]


def f(row, key):
    value = float(row[key]); assert math.isfinite(value), (key, row)
    return value


def score_text(row):
    return f'R²={f(row,"R2"):.3f}，r={f(row,"Pearson_r"):.3f}，RMSE={f(row,"RMSE"):.2f} μg/m³'


def ci_text(row):
    return f'{f(row,"RMSE_gain"):+.2f} [{f(row,"RMSE_gain_lo95"):+.2f}, {f(row,"RMSE_gain_hi95"):+.2f}]'


def interval_result(row):
    low, high = f(row, 'RMSE_gain_lo95'), f(row, 'RMSE_gain_hi95')
    if low > 0:
        return '区间完全大于0'
    if high < 0:
        return '区间完全小于0'
    return '区间包含0'


def registration():
    """No DOCX/scientific imports and no invented result placeholders."""
    assert DOC_SKILL.exists() and REFERENCE.exists()
    with ZipFile(REFERENCE) as package:
        xml = ET.fromstring(package.read('word/document.xml'))
        ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        evidence = {'reference_sha256': sha(REFERENCE),
            'sections': [ET.tostring(s, encoding='unicode') for s in xml.findall('.//w:sectPr', ns)],
            'inline_image_count': len(xml.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}inline')),
            'table_count': len(xml.findall('.//w:tbl', ns))}
    plan = {'version': 'beijing-refinement-document-v4', 'builder_sha256': sha(__file__),
        'authoring_runtime': str(DOC_RUNTIME), 'documents_skill_path': str(DOC_SKILL),
        'reference_path': str(REFERENCE), 'reference_sha256': sha(REFERENCE),
        'reference_use': 'Read-only typography reference. New supplement built independently; no reference template package copied, modified, or executed.',
        'original_cluster_statistics_path': str(CLUSTER_STATISTICS), 'original_cluster_statistics_sha256': sha(CLUSTER_STATISTICS),
        'original_cluster_figure_path': str(ORIGINAL_CLUSTER_FIGURE), 'original_cluster_figure_sha256': sha(ORIGINAL_CLUSTER_FIGURE),
        'output': str(DOCX), 'pages_intended': [8, 9], 'main_pages_intended': 7, 'paired_appendix_pages_intended': 2, 'planned_explicit_pages': 9,
        'layout': {'paper_cm': [21, 29.7], 'margins_cm': [1.9, 1.8, 2, 2],
            'body': '宋体10.5pt; Latin Times New Roman; 1.22 line spacing; first line21pt',
            'headings': '黑体; black; Title17/Heading1 13/Heading2 11.5pt',
            'tables': 'Three-line black tables, repeating headers, no vertical/grid borders or fill, no fixed row heights',
            'equations': 'Native editable centered OMML, no raster math or visible LaTeX',
            'figures': 'Five MATLAB PNGs inline in order original-cluster/overall-error/regime-error/A-SHAP/independent paired-chemistry appendix; captions immediately beneath; aspect ratio preserved; original clustering unchanged',
            'prohibited': ['line numbering', 'floating drawings', 'text boxes', 'boxed callouts', 'decorative title rules', 'missing-glyph squares']},
        'section_plan': ['1 研究问题与模型改进 含R和R²及RMSE公式',
            '分季气象类别独立一页 含原雷达图和八类实际风速BLH来向统计',
            '2 两种时间任务的全七路线真实表现及同键日期块区间',
            '3 原季节Kmeans八类误差改善与A完整OOF类别内贡献',
            '4 固定PM大于75和O3大于160的四态与联合高值误差',
            '5 结果采用口径及参考文献',
            '附录 固定A配置同共同队列的四个污染物信息集 独立两页不混入纯气象七路线主表'],
        'summary_inputs': SUMMARY_FILES, 'figure_files': FIGURES,
        'figure_gate': str(FIG_GATE), 'compound_gate': str(COMPOUND_GATE),
        'explanation_gate': str(A_EX / 'complete.json'),
        'independent_explanation_gate': str(A_EX / 'independent_explanation_audit.json'),
        'paired_chemistry_gates': [str(PAIRED / 'evaluation' / task / 'independent_evaluation_complete.json') for task in ['historical', 'forward']],
        'paired_information_sets': PAIRED_ROUTES,
        'result_claims': 'All values/rankings/counts/interval conclusions read from verified real CSVs; no C/D success claim before their reports complete.',
        'SHAP_policy': 'A uses shared39 plus70site and21weather groups. C adds8 transport and28weather groups as Beijing sensitivity; percentages not compared as same denominator. B/D residual SHAP not full-model pure TreeSHAP. Old RH/O3 threshold intervals not transplanted.',
        'delivery_gate': 'Builder never marks final visual pass. Root must render and inspect every final page at100percent; seven main pages plus two independent appendix pages intended.',
        'rendering': 'No renderer invoked here. If rendering later needs LibreOffice, only loader-resolved bundled absolute binary; no installed user LibreOffice. Root may use existing successful WordCOM to PDF to page-PNG route.'}
    PREP.mkdir(parents=True, exist_ok=True)
    save(PREP / 'reference_typography_evidence.json', evidence)
    save(PREP / 'builder_registration.json', {'status': 'prepared_no_DOCX_created', 'identity': plan})
    return plan


def validate_inputs(figure_gate, compound_gate):
    inputs = {}; summary = read(DEST / 'summary_complete.json')
    assert summary['status'] == 'completed_from_independently_audited_results'
    assert summary['all_routes_preserved'] == ROUTES and summary['all_eligible_rows_retained'] is True
    assert summary['compiler_sha256'] == sha(ROOT / 'analysis/beijing_refinement_report_v4.py')
    def bind(path, expected=None):
        path = Path(path).resolve(); actual = sha(path)
        if expected is not None:
            assert actual == expected, 'Input checksum mismatch: ' + str(path)
        inputs[str(path)] = actual
    bind(DEST / 'summary_complete.json')
    for filename in SUMMARY_FILES:
        bind(DEST / filename, summary['files_sha256'][filename])
    model_reports = {}
    for relative, expected in summary['independent_report_sha256'].items():
        path = ROOT / relative; bind(path, expected); report = read(path)
        block = path.parent.parent.parent; protocol_path = block / 'protocol.json'; protocol = read(protocol_path)
        assert report['status'] == 'passed' and report['signature'] == protocol['signature']
        assert report['protocol_sha256'] == sha(protocol_path)
        assert report['producer_sha256'] == protocol['producer_sha256']
        assert protocol['source_sha256'] == summary['source_sha256']
        for filename in ['metrics_all_groups.csv', 'paired_gain_CI.csv']:
            bind(path.parent / filename, report['outputs_sha256'][filename])
        bind(protocol_path); model_reports[os.path.normcase(str(path.resolve()))] = report
    assert len(model_reports) == 6
    visual = read(figure_gate); bind(figure_gate)
    assert visual['status'] == visual['visual_review'] == 'passed'
    assert visual['all_final_images_visually_inspected'] is True
    images = {}
    for filename in FIGURES:
        found = [v for v in visual['figures'] if Path(v['path']).name == filename]
        assert len(found) == 1 and found[0]['visual_review'] == 'passed'
        path = Path(found[0]['path']); assert path.is_absolute() and path.suffix.lower() == '.png'
        bind(path, found[0]['sha256']); images[filename] = path
    assert sha(images[FIGURES[0]]) == sha(ORIGINAL_CLUSTER_FIGURE), 'Original clustering figure must be a byte-identical copy.'
    bind(ORIGINAL_CLUSTER_FIGURE); bind(CLUSTER_STATISTICS)
    cluster_statistics = rows(CLUSTER_STATISTICS)
    assert len(cluster_statistics) == len(REGIMES) and {v['code'] for v in cluster_statistics} == set(REGIMES)
    assert sum(int(v['n']) for v in cluster_statistics) == read(OUT / 'protocol.json')['source_rows']
    preprocess = read(PREPROCESS_QA); coverage = rows(STATION_COVERAGE)
    bind(PREPROCESS_QA); bind(STATION_COVERAGE)
    assert len(coverage) == preprocess['calendar_days']
    coverage = [v for v in coverage if int(v['stations_in_source']) > 0]
    simultaneous = {int(v['stations_in_source']) for v in coverage}
    assert len(simultaneous) == 1 and len(coverage) == preprocess['observed_dates']
    station_count = next(iter(simultaneous))
    assert station_count * len(coverage) == preprocess['source_station_days'] == sum(int(v['n']) for v in cluster_statistics)

    explain = read(A_EX / 'complete.json'); ep = read(A_EX / 'protocol.json')
    explanation_audit_path = A_EX / 'independent_explanation_audit.json'
    explanation_audit = read(explanation_audit_path)
    assert explanation_audit['status'] == 'passed' and explanation_audit['route'] == 'A_leafwise'
    assert explanation_audit['explanation_protocol_signature'] == ep['signature']
    assert explanation_audit['protocol_sha256'] == sha(A_EX / 'protocol.json')
    assert explanation_audit['producer_sha256'] == sha(ROOT / 'analysis/beijing_refinement_explanations_v4.py')
    assert explanation_audit['explanation_complete_sha256'] == sha(A_EX / 'complete.json')
    assert explanation_audit['source_sha256'] == summary['source_sha256']
    assert explanation_audit['model_protocol_signature'] == ep['model_protocol_signature']
    assert explanation_audit['model_historical_independent_audit_sha256'] == sha(OUT / 'evaluation/historical/independent_evaluation_complete.json')
    bind(explanation_audit_path)
    assert explain['status'] == 'complete' and explain['route'] == ep['route'] == 'A_leafwise'
    assert explain['explanation_protocol_signature'] == ep['signature']
    assert explain['all_statistics_use_every_row'] is True and explain['n_original_regime_codes'] == len(REGIMES)
    assert explain['new_model_RH_O3_thresholds_recomputed'] is False
    assert ep['model_protocol_signature'] == read(OUT / 'protocol.json')['signature']
    assert ep['model_protocol_sha256'] == sha(OUT / 'protocol.json')
    assert explain['identity']['independent_audit_sha256'] == sha(OUT / 'evaluation/historical/independent_evaluation_complete.json')
    assert len(ep['features']) == 109 and len(ep['weather_groups']) == 21
    for filename, expected in explain['files'].items():
        bind(A_EX / filename, expected)
    bind(A_EX / 'complete.json'); bind(A_EX / 'protocol.json')

    compound = read(compound_gate); cp = read(OUT / 'compound_diagnostics/protocol.json')
    assert compound['status'] == 'complete_descriptive_only' and compound['route_count'] == len(ROUTES)
    assert compound['signature'] == cp['signature'] and compound['protocol_sha256'] == sha(OUT / 'compound_diagnostics/protocol.json')
    assert compound['producer_sha256'] == sha(ROOT / 'analysis/beijing_compound_diagnostics_v4.py')
    assert compound['source_sha256'] == cp['source_sha256'] == summary['source_sha256']
    assert compound['models_fit'] == 0 and compound['new_clustering'] is False
    assert cp['thresholds'] == {'CPM': 75., 'CO3_MDA8': 160., 'unit': 'ug/m3', 'comparison': 'strictly greater than; equality is not high'}
    for filename, expected in compound['outputs_sha256'].items():
        bind(OUT / 'compound_diagnostics' / filename, expected)
    # Revalidate the source reports and every OOF model/prediction binding used
    # by the independent descriptive diagnostic, without refitting anything.
    for path, expected in compound['input_and_independent_report_bindings'].items():
        bind(path, expected)
    for report in model_reports.values():
        for path, expected in report['predictor_inputs_and_prediction_bindings'].items():
            if Path(path).name in ['predictions.parquet', 'selection.json', 'model.ubj'] or Path(path).name.endswith('_OOF.parquet'):
                bind(path, expected)
    bind(compound_gate); bind(OUT / 'compound_diagnostics/protocol.json')

    overall = rows(DEST / SUMMARY_FILES[0]); gains = rows(DEST / SUMMARY_FILES[1]); regime = rows(DEST / SUMMARY_FILES[2])
    attribution = rows(A_EX / 'group_contributions_all_season_regime.csv')
    states = rows(OUT / 'compound_diagnostics/compound_state_metrics.csv')
    support = rows(OUT / 'compound_diagnostics/compound_state_support.csv')
    assert len(overall) == 2 * len(ROUTES)
    for task in ['historical', 'forward']:
        subset = [v for v in overall if v['task'] == task]
        assert {v['route'] for v in subset} == set(ROUTES) and len({int(v['n']) for v in subset}) == 1
        for route in ROUTES:
            row = one(overall, task=task, route=route)
            for field in ['R2', 'Pearson_r', 'RMSE', 'MAE', 'bias']:
                f(row, field)
            if route != 'original39_XGB':
                for days in [7, 14, 28]:
                    gain = one(gains, task=task, route=route, block_days=days)
                    assert int(gain['n']) == int(row['n'])
                    assert math.isclose(f(gain, 'RMSE_new'), f(row, 'RMSE'), abs_tol=1e-9)
                    assert f(gain, 'RMSE_gain_lo95') <= f(gain, 'RMSE_gain_hi95')
    paired_protocol = read(PAIRED / 'protocol.json'); bind(PAIRED / 'protocol.json')
    assert paired_protocol['source_sha256'] == summary['source_sha256']
    paired_metrics, paired_intervals = {}, {}
    for task in ['historical', 'forward']:
        directory = PAIRED / 'evaluation' / task; path = directory / 'independent_evaluation_complete.json'; gate = read(path)
        assert gate['status'] == 'passed' and gate['task'] == task and gate['signature'] == paired_protocol['signature']
        assert gate['protocol_sha256'] == sha(PAIRED / 'protocol.json')
        assert gate['producer_sha256'] == paired_protocol['producer_sha256']
        assert gate['source_sha256'] == summary['source_sha256']
        bind(path)
        for filename in ['metrics_all_groups.csv', 'paired_gain_CI.csv']:
            bind(directory / filename, gate['outputs_sha256'][filename])
        for path, expected in gate['predictor_inputs_and_prediction_bindings'].items():
            if Path(path).name in ['model.ubj', 'predictions.parquet', 'selection.json']:
                bind(path, expected)
        mm = [v for v in rows(directory / 'metrics_all_groups.csv') if v['cohort'] == PAIRED_COHORTS[task]]
        ii = [v for v in rows(directory / 'paired_gain_CI.csv') if v['cohort'] == PAIRED_COHORTS[task]]
        whole = [v for v in mm if v['scope'] == 'all' and v['group'] == 'all']
        assert {v['route'] for v in whole} == set(PAIRED_ROUTES) and len(whole) == len(PAIRED_ROUTES)
        assert len({(v['n'], v['n_dates'], v['cohort']) for v in whole}) == 1
        joints = [one(mm, route=route, scope='pollution_state', group='joint_high') for route in PAIRED_ROUTES]
        assert len({(v['n'], v['n_dates'], v['cohort']) for v in joints}) == 1
        paired_metrics[task] = mm; paired_intervals[task] = ii
    return {'bindings': inputs, 'images': images, 'summary': summary, 'overall': overall, 'gains': gains,
        'regime': regime, 'attribution': attribution, 'states': states, 'support': support,
        'cluster_statistics': cluster_statistics,
        'preprocess': preprocess, 'simultaneous_stations': station_count,
        'paired_metrics': paired_metrics, 'paired_intervals': paired_intervals,
        'explain': explain, 'explanation_protocol': ep, 'compound_protocol': cp}


def build(figure_gate, compound_gate):
    assert os.path.normcase(str(Path(sys.executable).resolve())) == os.path.normcase(str(DOC_RUNTIME.resolve())), 'Use the loader-selected current document runtime.'
    plan = registration(); original_sha = plan['reference_sha256']
    values = validate_inputs(figure_gate, compound_gate)
    # Authoring libraries are bundled and loaded only after all true-result gates.
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from PIL import Image
    doc = Document(); section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.9), Cm(1.8)
    section.left_margin, section.right_margin = Cm(2), Cm(2)
    section.header_distance = section.footer_distance = Cm(.7)
    for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Caption']:
        st = doc.styles[name]; st.font.name = 'Times New Roman'; st.font.color.rgb = RGBColor(0, 0, 0)
        rp = st.element.get_or_add_rPr(); fonts = rp.get_or_add_rFonts()
        for field in ['asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme']:
            fonts.attrib.pop(qn('w:' + field), None)
        fonts.set(qn('w:ascii'), 'Times New Roman'); fonts.set(qn('w:hAnsi'), 'Times New Roman')
        fonts.set(qn('w:eastAsia'), '黑体' if name in ['Title', 'Heading 1', 'Heading 2'] else '宋体')
        for border in st.element.xpath('./w:pPr/w:pBdr'):
            border.getparent().remove(border)
    normal = doc.styles['Normal']; normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.22; normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.first_line_indent = Pt(21)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size in [('Title', 17), ('Heading 1', 13), ('Heading 2', 11.5)]:
        st = doc.styles[name]; st.font.size = Pt(size); st.font.bold = True
        st.paragraph_format.space_before = Pt(9); st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.first_line_indent = Pt(0); st.paragraph_format.keep_with_next = True
    cap = doc.styles['Caption']; cap.font.size = Pt(9); cap.font.bold = False
    cap.paragraph_format.first_line_indent = Pt(0); cap.paragraph_format.line_spacing = 1.08
    cap.paragraph_format.space_after = Pt(6)
    for element in section._sectPr.findall(qn('w:lnNumType')):
        section._sectPr.remove(element)
    footer = section.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    page = OxmlElement('w:fldSimple'); page.set(qn('w:instr'), 'PAGE'); footer._p.append(page)
    update = OxmlElement('w:updateFields'); update.set(qn('w:val'), 'true'); doc.settings.element.append(update)
    def text(p, content):
        assert not any(c in str(content) for c in ['□', '\ufffd']), 'Unsupported placeholder glyph in text.'
        for part in re.split(r'(PM2\.5|O3|NO2|SO2)', str(content)):
            if part in ['PM2.5', 'O3', 'NO2', 'SO2']:
                lead, sub = {'PM2.5': ('PM', '2.5'), 'O3': ('O', '3'), 'NO2': ('NO', '2'), 'SO2': ('SO', '2')}[part]
                p.add_run(lead); p.add_run(sub).font.subscript = True
            elif part:
                p.add_run(part)
        return p
    def para(content):
        return text(doc.add_paragraph(), content)
    pending_page_break = False
    def heading(content, level=1):
        nonlocal pending_page_break
        p = doc.add_paragraph(style='Heading ' + str(level))
        if pending_page_break:
            p.paragraph_format.page_break_before = True
            pending_page_break = False
        return text(p, content)
    def newpage():
        nonlocal pending_page_break
        pending_page_break = True
    def caption(content, keep=False):
        p = doc.add_paragraph(style='Caption'); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = keep
        return text(p, content)
    def figure(filename, content, max_height=14.4):
        path = values['images'][filename]
        with Image.open(path) as im:
            width, height = im.size
        physical_width = 17. if max_height is None else min(17., max_height * width / height)
        p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(); run.add_picture(str(path), width=Cm(physical_width))
        drawing = run._r.xpath('.//wp:docPr')[0]
        drawing.set('descr', content)
        caption(content)
    def table(headers, body, widths):
        t = doc.add_table(rows=1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
        pr = t._tbl.tblPr; borders = OxmlElement('w:tblBorders')
        for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
            item = OxmlElement('w:' + edge); item.set(qn('w:val'), 'single' if edge in ['top', 'bottom'] else 'nil')
            item.set(qn('w:sz'), '8'); item.set(qn('w:color'), '000000'); borders.append(item)
        pr.append(borders)
        for cell, header in zip(t.rows[0].cells, headers):
            text(cell.paragraphs[0], header)
            edge = OxmlElement('w:tcBorders'); line = OxmlElement('w:bottom')
            line.set(qn('w:val'), 'single'); line.set(qn('w:sz'), '4'); line.set(qn('w:color'), '000000')
            edge.append(line); cell._tc.get_or_add_tcPr().append(edge)
        repeat = OxmlElement('w:tblHeader'); t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in body:
            for cell, content in zip(t.add_row().cells, row):
                text(cell.paragraphs[0], content)
        for column, width in zip(t.columns, widths):
            column.width = Cm(width)
        for i, row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            for j, cell in enumerate(row.cells):
                cell.width = Cm(widths[j]); cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                margin = OxmlElement('w:tcMar')
                for edge in ['top', 'bottom', 'left', 'right']:
                    item = OxmlElement('w:' + edge); item.set(qn('w:w'), '65'); item.set(qn('w:type'), 'dxa'); margin.append(item)
                cell._tc.get_or_add_tcPr().append(margin)
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent = Pt(0); p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.08
                    p.paragraph_format.keep_with_next = i < len(t.rows) - 1
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        r.font.size = Pt(9); r.font.bold = i == 0
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(1); p.paragraph_format.first_line_indent = Pt(0)
        return t

    # Native editable OMML primitives; all equations are centered, no tables.
    def mr(value):
        r = OxmlElement('m:r'); t = OxmlElement('m:t'); t.text = str(value); r.append(t); return r
    def seq(*elements):
        return [mr(e) if isinstance(e, str) else e for e in elements]
    def grouped(tag, children):
        element = OxmlElement('m:' + tag)
        for child in children:
            element.append(child)
        return element
    def sub(base, index):
        e = OxmlElement('m:sSub'); e.append(grouped('e', seq(base))); e.append(grouped('sub', seq(index))); return e
    def sup(base, power):
        e = OxmlElement('m:sSup'); e.append(grouped('e', seq(base))); e.append(grouped('sup', seq(power))); return e
    def frac(top, bottom):
        e = OxmlElement('m:f'); e.append(grouped('num', top)); e.append(grouped('den', bottom)); return e
    def root(elements):
        e = OxmlElement('m:rad'); prop = OxmlElement('m:radPr'); hidden = OxmlElement('m:degHide'); hidden.set(qn('m:val'), '1')
        prop.append(hidden); e.append(prop); e.append(OxmlElement('m:deg')); e.append(grouped('e', elements)); return e
    def accent(value, char):
        e = OxmlElement('m:acc'); pr = OxmlElement('m:accPr'); chr_ = OxmlElement('m:chr'); chr_.set(qn('m:val'), char)
        pr.append(chr_); e.append(pr); e.append(grouped('e', seq(value))); return e
    def summation(elements, lower='i=1', upper='n'):
        e = OxmlElement('m:nary'); pr = OxmlElement('m:naryPr'); char = OxmlElement('m:chr'); char.set(qn('m:val'), '∑'); pr.append(char)
        loc = OxmlElement('m:limLoc'); loc.set(qn('m:val'), 'undOvr'); pr.append(loc); e.append(pr)
        e.append(grouped('sub', seq(lower))); e.append(grouped('sup', seq(upper))); e.append(grouped('e', elements)); return e
    def yi(): return sub('y', 'i')
    def pi(): return sub(accent('y', '̂'), 'i')
    def ym(): return accent('y', '̄')
    def pm(): return accent(accent('y', '̂'), '̄')
    def square(elements): return sup(grouped('box', [grouped('e', elements)]), '2')
    def eq(elements):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0); p.paragraph_format.space_after = Pt(5)
        mathpara = OxmlElement('m:oMathPara'); props = OxmlElement('m:oMathParaPr'); jc = OxmlElement('m:jc'); jc.set(qn('m:val'), 'center')
        props.append(jc); mathpara.append(props); mathpara.append(grouped('oMath', elements)); p._p.append(mathpara)
    overall, gains = values['overall'], values['gains']
    def metric(task, route): return one(overall, task=task, route=route)
    def gain(task, route, days=14): return one(gains, task=task, route=route, block_days=days)
    ah, af = metric('historical', 'leafwise_XGB'), metric('forward', 'leafwise_XGB')
    bh, bf = metric('historical', 'original39_XGB'), metric('forward', 'original39_XGB')
    nr = len(ROUTES); nh = int(ah['n']); nf = int(af['n']); ng = len(values['explanation_protocol']['weather_groups'])
    transport_groups = read(OUT / 'transport_models/protocol.json')['setting']['groups']
    transport_weather_count = len(set(transport_groups) - set(values['explanation_protocol']['control_groups']))
    source_rows = read(OUT / 'protocol.json')['source_rows']

    title = doc.add_paragraph(style='Title'); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    text(title, '北京PM2.5模型继续优化结果')
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.first_line_indent = Pt(0)
    text(p, '气象分型与可解释机器学习研究补充')
    heading('1 研究问题与模型改进')
    para(f'本轮围绕北京PM2.5预测误差开展补充实验，保留{source_rows:,}条原始站点日记录和原分季气象类别。叶优先生长路线A的历史留月块结果为{score_text(ah)}，逐年向前结果为{score_text(af)}。本补充将{nr}条既定路线及其配对误差区间全部列出，并以共同输入的A路线解释同一气象类别内哪些变量贡献较大。')
    para('沿用分季K-means与XGBoost流程，原模型含39项非站点输入及70项站点编码。A调整树的生长策略；B拟合时间基线与残差树；内层选择按训练期误差选A或B。输送路线新增8项气象信息；D使用正值时间基线。时间控制未直接观测排放量，不解释为排放贡献。方法参照Chen和Guestrin（2016）、Qiu等（2022）与Lundberg等（2020）。')
    para(f'历史重建按整月五外折留出，训练集与验证或测试日期间保留14日缓冲，共评价{nh:,}条有效PM2.5记录；逐年向前任务在2018至2024研究年评价{nf:,}条记录，每折只使用更早日期。参数与共同迭代轮数由内层验证选择，候选轮数按既定1000、2000、4000规则扩展。两任务分别列报。本轮由已经查看的误差触发，结果属于后续探索性比较。')
    para('r表示线性相关性；R²以实测均值为参照评价误差大小，二者不是同一个指标，也不能把r平方当作本表R²。记yi为实测值、ŷi为预测值，指标为')
    eq(seq(sup('R', '2'), '=1−', frac([summation([square(seq('(', yi(), '−', pi(), ')'))])], [summation([square(seq('(', yi(), '−', ym(), ')'))])])))
    eq(seq('r=', frac([summation(seq('(', yi(), '−', ym(), ')(', pi(), '−', pm(), ')'))],
        [root(seq(summation([square(seq('(', yi(), '−', ym(), ')'))]), summation([square(seq('(', pi(), '−', pm(), ')'))])))])))
    eq(seq('RMSE=', root([frac([summation([square(seq('(', pi(), '−', yi(), ')'))])], seq('n'))]),
        '    Bias=', frac([summation(seq(pi(), '−', yi()))], seq('n'))))

    newpage(); heading('分季气象类别及其含义', 2)
    cluster_statistics = values['cluster_statistics']
    wind_reference = max(5, math.ceil(max(f(v, 'WS_median') for v in cluster_statistics)))
    blh_reference = max(1000, 500 * math.ceil(max(f(v, 'BLH_median') for v in cluster_statistics) / 500))
    pp = values['preprocess']
    para(f'聚类使用全部{pp["cluster_valid"]:,}条站点日，来源为同日{values["simultaneous_stations"]}站、{pp["observed_dates"]:,}个实际覆盖日期；{pp["unique_station_versions"]}是跨时期站名版本数，不是同日站数。输入为风速、圆周来向和边界层高度，RH与O3均未参与。风速取日平均水平风矢量的模；南向表示风从南方吹来。雷达仅概括各类统计。')
    figure(FIGURES[0], f'图1 原北京分季气象聚类雷达图。风速与边界层高度中位数分别除以{wind_reference:g} m/s和{blh_reference:g} m归一化。来向集中度R为圆周合成长度，正文记Rdir，范围0至1；原图R=1是该轴满量程，与模型Pearson r及决定系数R²不同。原MATLAB图按字节沿用。', 14.2)
    for season in ['春季', '夏季', '秋季', '冬季']:
        first = one(cluster_statistics, season=season, cluster=1)
        second = one(cluster_statistics, season=season, cluster=2)
        assert f(first, 'BLH_mean') < f(second, 'BLH_mean')
        descriptions = []
        for label, v in [('C1', first), ('C2', second)]:
            descriptions.append(f'{label}占{100*f(v,"fraction"):.1f}%，风速和边界层高度中位数为{f(v,"WS_median"):.2f} m/s与{f(v,"BLH_median"):.0f} m，{v["direction_label"]}，Rdir={f(v,"direction_R"):.2f}')
        para(season + '：' + '；'.join(descriptions) + '。')
    para('各季C1与C2按该季边界层高度均值由低到高编号，风的强弱、边界层高低均为本季相对比较；跨季不直接对应。所有站点日逐条纳入类别统计，未先作站点平均。后续类别误差图与SHAP贡献图均沿用这里的八个标签。')

    newpage(); heading('2 两种时间任务的完整性能')
    para('表1与表2采用相同列序。每个任务内的7条路线使用同一组站点日和实测值，保留沙尘及高污染记录，原始负预测直接计入评分。RMSE和MAE及偏差单位均为μg/m³；偏差为预测减实测。最后一列为参考模型RMSE减新模型RMSE及其14日日期块95%区间，正值表示误差下降。')
    for task, label, table_no in [('historical', '历史留月块重建', 1), ('forward', '逐年向前验证', 2)]:
        caption(f'表{table_no} {label}的同键比较  n={int(metric(task,"original39_XGB")["n"]):,}', True)
        body = []
        for route in ROUTES:
            v = metric(task, route)
            body.append([LABELS[route], f'{f(v,"Pearson_r"):.3f}', f'{f(v,"R2"):.3f}', f'{f(v,"RMSE"):.2f}',
                f'{f(v,"MAE"):.2f}', f'{f(v,"bias"):+.2f}', '参照' if route == 'original39_XGB' else ci_text(gain(task, route))])
        table(['路线', 'r', 'R²', 'RMSE', 'MAE', '偏差', 'RMSE降低 [95%区间]'], body, [3.65, 1.05, 1.05, 1.35, 1.35, 1.35, 3.75])
    gh, gf = gain('historical', 'leafwise_XGB'), gain('forward', 'leafwise_XGB')
    para(f'A相对原气象模型的历史RMSE降低为{ci_text(gh)} μg/m³，{interval_result(gh)}；向前任务为{ci_text(gf)} μg/m³，{interval_result(gf)}。r随预测排序变化，R²还同时受均值偏差及振幅误差影响，因此以原尺度误差及区间共同判断。')
    para('区间由固定留出预测作2000次整日期块重抽样得到，按研究年和季节分层，同一天所有可用站点一起抽取；14日为主，7日与28日为敏感性。这里量化预测误差差值，不重新训练模型，与老师提出的重新训练后估计SHAP零交叉阈值区间属于不同实验。')

    newpage(); heading('整体误差及区间的对应关系', 2)
    figure(FIGURES[1], f'图2 北京PM2.5模型完整时间验证。历史任务n={nh:,}，向前任务n={nf:,}；上排为R²，下排为相对原气象模型的RMSE降低及2000次14日整日期块95%区间。两任务观测队列分别固定，全部既定路线均保留。')
    sensitivity = []
    for task, name in [('historical', '历史'), ('forward', '向前')]:
        signs = [interval_result(gain(task, 'leafwise_XGB', days)) for days in [7, 14, 28]]
        sensitivity.append(f'{name}任务7、14、28日区间依次为' + '、'.join(signs))
    para('；'.join(sensitivity) + '。日期块长度改变的是固定预测误差的抽样不确定性，不能替代新时段独立验证。')
    for route in ['trend_residual_XGB', 'positive_trend_XGB']:
        para(f'{LABELS[route]}在历史与向前任务的RMSE降低分别为{ci_text(gain("historical",route))}和{ci_text(gain("forward",route))} μg/m³。两部分相加的模型需同时报告时间基线和残差贡献；D的基线保持正值，相加后的总预测仍可能为负，评分中未截零。')

    newpage(); heading('3 原气象类别中的误差与贡献')
    para('所有类别标签沿用图1的分季K-means，不因模型改善重新分群。C1和C2为每季内部编号，按该季边界层高度均值排序，跨季不直接对应。图3回答哪些原气象类别的预测误差下降，图4再回答同一类别中哪些气象变量的模型贡献较大。')
    figure(FIGURES[2], '图3 原季节气象类别内的配对RMSE降低。八列为原风速、圆周风向及边界层高度聚类标签。正值表示误差下降，星号为2000次14日整日期块95%区间不跨0；未经多重比较调整。', 12.0)
    for task, name in [('historical', '历史'), ('forward', '向前')]:
        rr = [one(values['regime'], task=task, route='leafwise_XGB', group=code) for code in REGIMES]
        improved = [REGIME_LABELS[v['group']] for v in rr if f(v, 'RMSE_gain_lo95') > 0]
        worsened = [REGIME_LABELS[v['group']] for v in rr if f(v, 'RMSE_gain_hi95') < 0]
        uncertain = len(rr) - len(improved) - len(worsened)
        para(f'A在{name}任务中，区间完全大于0的类别为' + ('、'.join(improved) if improved else '无') +
            '，完全小于0的类别为' + ('、'.join(worsened) if worsened else '无') + f'，另有{uncertain}类区间包含0。总体改善并不意味着每类均改善，八类结果逐项保留。')
    para('新增输送变量包括本地850 hPa水平风及气压垂直速度、上游48小时风动力和干燥程度、7日降水、700 hPa朝向北京的风投影及抬升指数。上游是事先固定的9个离散采样点；风速立方是气象潜势代理，不是观测沙尘排放。垂直输送补充的物理依据可参照李青春等（2020）。')

    newpage(); heading('同一气象类别中的主要变量', 2)
    attr = values['attribution']; full_n = values['explain']['n_all_PM_OOF_rows']
    full_cohorts = {v['cohort'] for v in attr if v['scope'] == 'all' and int(v['n_rows']) == full_n}
    assert len(full_cohorts) == 1; full_cohort = next(iter(full_cohorts))
    weather = [v for v in attr if v['cohort'] == full_cohort and v['scope'] == 'Regime_code' and v['kind'] == 'weather']
    assert {v['scope_label'] for v in weather} == set(REGIMES)
    para(f'A为总体PM2.5模型，按原时间外折训练后，将完整留出OOF SHAP按原季节气象类别汇总，未对八类分别独立重训。每类份额的分母是该类{ng}个天气组的平均绝对有符号组SHAP之和，{len(values["explanation_protocol"]["control_groups"])}个时间或站点控制组另列。')
    figure(FIGURES[3], f'图4 A路线在原气象类别内的相对气象贡献。全部{full_n:,}条真实OOF站点日参与统计，分母含全部{ng}个预定义气象组；图示为各类前三名的并集，数字标前三，黑框标第一。贡献表示模型分配，非污染浓度组成或因果效应。', None)
    for i in range(0, len(REGIMES), 2):
        descriptions = []
        for code in REGIMES[i:i+2]:
            group = [v for v in weather if v['scope_label'] == code]
            assert len(group) == ng
            group.sort(key=lambda v: (-f(v, 'mean_abs_SHAP'), v['feature_group']))
            descriptions.append(REGIME_LABELS[code] + '前三项为' + '、'.join(
                f'{v["feature_group"]}（{f(v,"contribution_pct_weather"):.1f}%）' for v in group[:3]))
        para('；'.join(descriptions) + '。')
    para('同一变量组的原始SHAP先逐行有符号求和，再取平均绝对值排序，避免将正余弦或多个历史时窗拆散解释。下式c为气象类别、g为变量组、W为全部天气组。平均绝对贡献仅表示大小，不能单凭排名推断升高或降低PM2.5。')
    eq(seq(sub('I', 'g,c'), '=', frac(seq('1'), seq(sub('n', 'c'))), summation(seq('|', summation(seq(sub('φ', 'i,j')), 'j∈g', ''), '|'), 'i∈c', ''),
        '    ', sub('P', 'g,c'), '=100', frac(seq(sub('I', 'g,c')), [summation(seq(sub('I', 'h,c')), 'h∈W', '')]), '%'))
    para(f'A沿用39项非站点输入与{ng}个天气组。输送扩展含{transport_weather_count}个天气组，分母不同，不能直接比较贡献百分比。B、D的残差树SHAP只解释残差部分。本轮未重算RH和O3零交叉阈值，旧区间不套入新模型。')

    newpage(); heading('4 联合高值状态下的预测误差')
    cp = values['compound_protocol']; pm_cut = cp['thresholds']['CPM']; o3_cut = cp['thresholds']['CO3_MDA8']
    para(f'采用前期研究固定阈值PM2.5>{pm_cut:g} μg/m³、O3 MDA8>{o3_cut:g} μg/m³，将观测分成均未超阈、仅PM2.5高值、仅O3高值及联合高值；等于阈值归入未超阈。该划分是污染状态描述，未作为新气象聚类或模型输入，也不在此表述为现行标准。')
    support = values['support']; joint_support = {}
    for task, name in [('historical', '历史'), ('forward', '向前')]:
        sup_rows = [v for v in support if v['task'] == task and v['scope'] == 'all' and v['group'] == 'all']
        assert {v['state_code'] for v in sup_rows} == {'neither_high', 'PM_only_high', 'O3_only_high', 'joint_high'}
        joint_support[task] = one(sup_rows, state_code='joint_high')
        para(f'{name}任务的PM2.5与O3共同有效队列为{cp["cohorts"][task]["n"]:,}条；四态记录数依次为' +
            '、'.join(f'{int(one(sup_rows,state_code=state)["n"]):,}' for state in ['neither_high', 'PM_only_high', 'O3_only_high', 'joint_high']) +
            f'。联合高值覆盖{int(joint_support[task]["n_dates"]):,}个日期，所有路线使用相同观测键。')
    caption('表3 联合高值组的PM2.5预测误差  单位为μg/m³', True)
    body = []
    for route in ROUTES:
        row = [LABELS[route]]
        for task in ['historical', 'forward']:
            v = one(values['states'], task=task, route=route, scope='all', group='all', state_code='joint_high')
            assert int(v['n']) == int(joint_support[task]['n'])
            row.extend([f'{f(v,"RMSE"):.2f}', f'{f(v,"bias"):+.2f}'])
        body.append(row)
    table(['路线', '历史RMSE', '历史偏差', '向前RMSE', '向前偏差'], body, [5.4, 2.25, 2.25, 2.25, 2.25])
    para('该表描述既有留出预测在联合高值记录中的误差，不重新训练或作新的置信区间推断。不同污染状态的浓度范围不同，组内R²需结合RMSE、偏差及日期数解读。')
    joint_A = one(values['states'], task='historical', route='leafwise_XGB', scope='all', group='all', state_code='joint_high')
    direction = '低估' if f(joint_A, 'bias') < 0 else '高估'
    para(f'A在历史联合高值组的{int(joint_A["n"]):,}条记录、{int(joint_A["n_dates"]):,}个日期中，RMSE为{f(joint_A,"RMSE"):.2f} μg/m³，偏差为{f(joint_A,"bias"):+.2f} μg/m³，仍平均{direction}该状态下的PM2.5。总体误差改善不能替代联合高值误差诊断，新增污染物条件对照单列于附录。')
    heading('5 结果采用与后续工作')
    para(f'气象驱动解释主线采用A路线，保留其共同39项输入和原季节聚类，历史与向前R²分别为{f(ah,"R2"):.3f}和{f(af,"R2"):.3f}。输送扩展的两条路线在历史任务RMSE降低分别为{ci_text(gain("historical","transport_matched"))}、{ci_text(gain("historical","transport_nested"))} μg/m³；向前任务分别为{ci_text(gain("forward","transport_matched"))}、{ci_text(gain("forward","transport_nested"))} μg/m³，作为北京区域输送信息的补充敏感性结果保留。')
    para('B、D及内层选择路线按表中实际误差完整列报，模型贡献使用各自组成部分说明，不替代共同输入的纯树SHAP主图。接下来围绕原气象类别中的联合高值、湿度与边界层条件筛选真实观测个例，再开展WRF-Chem过程检验；本轮提供观测建模结果，不包含WRF-Chem模拟输出。')
    heading('参考文献')
    for i, reference in enumerate(REFERENCES, 1):
        p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.left_indent = Pt(14); p.paragraph_format.first_line_indent = Pt(-14)
        p.paragraph_format.space_after = Pt(2); p.paragraph_format.line_spacing = 1.0
        text(p, f'[{i}] ' + reference)
        for run in p.runs:
            run.font.size = Pt(8)
    # Keep the conditional information-set experiment separate from the seven
    # primary weather routes and the shared-input weather SHAP interpretation.
    newpage(); heading('附录 固定配置的污染物条件信息对照')
    para('本组实验固定A在各时间外折已经确定的候选配置、迭代轮数和随机种子，四条路线分别采用共同队列气象、气象加同日O3、气象加CO与NO2和SO2，以及气象加三气体及O3。每条路线实际重新训练，均不另行调参。所有路线仅在PM2.5与O3共同观测有效的站点日上使用同一训练及测试键。')
    para('该设计衡量观测污染物提供的额外预测信息，用来判断纯气象输入对联合高值的表征不足。气象共同队列基线也重新训练，其样本范围与主文全部PM2.5有效记录不同，两类评分分别列报。加污染物后的分数不是气象解释率，条件贡献也不作臭氧导致PM2.5变化的因果结论。')
    for task, label, number in [('historical', '历史留月块', 4), ('forward', '逐年向前', 5)]:
        mm = values['paired_metrics'][task]
        weather_row = one(mm, route='weather_common', scope='all', group='all')
        caption(f'表{number} {label}共同队列的固定配置比较  n={int(weather_row["n"]):,}', True)
        body = []
        for route in PAIRED_ROUTES:
            v = one(mm, route=route, scope='all', group='all')
            body.append([PAIRED_LABELS[route], f'{f(v,"R2"):.3f}', f'{f(v,"RMSE"):.2f}', f'{f(v,"bias"):+.2f}'])
        table(['信息集', 'R²', 'RMSE', '偏差'], body, [6.0, 2.4, 3.0, 3.0])
    caption('表6 相同联合高值组的PM2.5误差  单位为μg/m³', True)
    body = []
    for route in PAIRED_ROUTES:
        record = [PAIRED_LABELS[route]]
        for task in ['historical', 'forward']:
            v = one(values['paired_metrics'][task], route=route, scope='pollution_state', group='joint_high')
            record.extend([f'{f(v,"RMSE"):.2f}', f'{f(v,"bias"):+.2f}'])
        body.append(record)
    table(['信息集', '历史RMSE', '历史偏差', '向前RMSE', '向前偏差'], body, [5.4, 2.25, 2.25, 2.25, 2.25])
    para('联合高值仍沿用PM2.5>75 μg/m³与O3 MDA8>160 μg/m³的既定描述分组，未据新增模型修改阈值或删除事件。O3只在明确加O3的信息集中作为协变量，四条路线均不使用PM2.5历史作为输入。')

    newpage(); heading('污染物条件信息的误差差值', 2)
    figure(FIGURES[4], '图5 固定A配置的污染物条件信息对照。上排为两任务共同队列R²，下排分别列联合高值组RMSE与偏差；各轴有独立且明确的量纲，未使用双纵轴。四路线在各任务使用相同站点日、实测值和既定配置，仅输入信息集不同。', 14.5)
    contrasts = [('with_O3', 'weather_common', 'O3 相对气象'),
        ('with_gases', 'weather_common', '三气体 相对气象'),
        ('with_gases_O3', 'with_gases', 'O3 相对三气体背景')]
    newpage(); heading('条件信息增量的区间与结论', 2)
    caption('表7 共同队列整体RMSE降低及14日日期块95%区间', True)
    body = []
    for task, name in [('historical', '历史'), ('forward', '向前')]:
        for route, reference, label in contrasts:
            v = one(values['paired_intervals'][task], route=route, reference=reference,
                scope='all', group='all', block_days=14)
            body.append([name, label, ci_text(v)])
    table(['任务', '固定配置的信息增量', 'RMSE降低 [95%区间]'], body, [1.5, 6.3, 6.6])
    for task, name in [('historical', '历史'), ('forward', '向前')]:
        descriptions = []
        for route, reference, label in contrasts:
            v = one(values['paired_intervals'][task], route=route, reference=reference,
                scope='all', group='all', block_days=14)
            descriptions.append(label + '的区间' + interval_result(v).replace('区间', ''))
        para(name + '任务中，' + '，'.join(descriptions) + '。结论依据共同键的原尺度误差及整日期块区间，不将输入信息增加包装为算法调参收益。')
    para('条件模型的结果用于补充老师提出的O3条件信息研究问题。后续若作SHAP与RH—O3交互，需使用相应条件模型重新计算并独立核查，不能移用主文纯气象A的贡献或旧零交叉阈值区间。')
    doc.core_properties.title = '北京PM2.5模型继续优化结果'
    doc.core_properties.subject = '原分季气象聚类与共同输入SHAP主线的补充实验'
    doc.core_properties.author = ''; doc.core_properties.comments = ''
    doc.save(DOCX)
    # Structural QA is necessary but does not substitute the root visual gate.
    with ZipFile(DOCX) as package:
        xml = package.read('word/document.xml'); tree = ET.fromstring(xml)
        ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main', 'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
            'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'}
        assert not tree.findall('.//w:lnNumType', ns) and not tree.findall('.//wp:anchor', ns)
        assert len(tree.findall('.//wp:inline', ns)) == len(FIGURES)
        assert len(tree.findall('.//m:oMathPara', ns)) == 4
        assert len(tree.findall('.//w:tbl', ns)) == 7
        body_text = ''.join(tree.itertext())
        assert not any(v in body_text for v in ['□', '\ufffd', '\\frac', '\\sum'])
    assert sha(REFERENCE) == original_sha
    save(PREP / 'build_metadata.json', {'status': 'built_requires_all_page_render_and_visual_review',
        'docx_path': str(DOCX), 'docx_sha256': sha(DOCX), 'builder_sha256': sha(__file__),
        'runtime': sys.executable, 'reference_sha256_unchanged': original_sha,
        'input_bindings': values['bindings'], 'figure_count': len(FIGURES), 'native_centered_equations': 4,
        'three_line_tables': 7, 'explicit_layout_pages': 9, 'intended_render_pages': [8, 9],
        'actual_render_not_started_by_builder': True, 'visual_pass_not_claimed': True,
        'generated_utc': datetime.now(timezone.utc).isoformat()})
    print('BEIJING_REFINEMENT_DOCX_BUILT_REQUIRES_RENDER_REVIEW', DOCX, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--figure-gate', type=Path, default=FIG_GATE)
    parser.add_argument('--compound-gate', type=Path, default=COMPOUND_GATE)
    args = parser.parse_args()
    if args.build:
        build(args.figure_gate, args.compound_gate)
    else:
        p = registration()
        print('REFINEMENT_DOCUMENT_BUILDER_PREPARED_NO_DOCX_NO_RENDER', p['output'], flush=True)
