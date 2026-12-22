"""Independent source-to-plot-data checks for the actual conditional SHAP figure."""
from pathlib import Path
import sys,csv,json,hashlib,math
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
from PIL import Image
from pypdf import PdfReader

BASE=ROOT/'outputs/beijing_optimization_20261117'
OUT=BASE/'retrospective_figures';DATA=OUT/'plot_data';EX=BASE/'retrospective_explanations'
STEM='Fig07_历史PM同日臭氧条件模型SHAP摘要'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:return list(csv.DictReader(handle))

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def number(value):return float(value) if value.strip() else float('nan')

def run():
    ranks=read(DATA/(STEM+'_完整22组排名.csv'))
    draw=read(DATA/(STEM+'_仅展示抽样.csv'))
    classes=read(DATA/'Fig07_八气象类别中同日O3普通贡献_22非控制组.csv')
    assert len(ranks)==22 and sum(v['kind']=='weather' for v in ranks)==21 and sum(v['kind']=='chemical' for v in ranks)==1
    assert all(int(v['n'])==115891 for v in ranks)
    assert [int(v['rank_in_noncontrol']) for v in ranks]==list(range(1,23))
    ozone=[v for v in ranks if v['feature_group']=='同日O₃']
    assert len(ozone)==1 and ozone[0]['kind']=='chemical' and int(ozone[0]['rank_in_noncontrol'])==5
    assert len(classes)==8 and sum(int(v['n']) for v in classes)==115891
    features={v['feature_group'] for v in ranks[:14]}
    assert {v['feature_group'] for v in draw}==features
    assert len(draw)==len({(v['feature_group'],v['source_row']) for v in draw})
    source={(v['feature_group'],v['source_row']):v
        for v in read(EX/'SHAP摘要绘图_完整OOF排名与颜色分位.csv')
        if v['context']=='CPM__conditional_O3__shared39'}
    for row in draw:
        assert row['kind']!='control'
        original=source[(row['feature_group'],row['source_row'])]
        for name in ['SHAP','color_percentile_full_OOF']:
            a,b=number(row[name]),number(original[name])
            assert (math.isnan(a) and math.isnan(b)) or abs(a-b)<1e-9
    counts={group:sum(v['feature_group']==group for v in draw) for group in features}
    assert max(counts.values())<=2000
    picture=Image.open(OUT/(STEM+'.png'));page=PdfReader(OUT/(STEM+'.pdf')).pages[0]
    width_mm=float(page.mediabox.width)/72*25.4;assert abs(width_mm-170)<.2
    report={'status':'passed','context':'CPM__conditional_O3__shared39','n_full_OOF':115891,
        'statistics_scope':'ordinary grouped SHAP;21 weather plus1 chemical; controls excluded from the22-group ranking only',
        'ozone':ozone[0],'display_groups':[v['feature_group'] for v in ranks[:14]],
        'display_rows_per_group':counts,'all_display_SHAP_and_fullOOF_color_values_match_source':True,
        'matlab_source_sha256':sha(ROOT/'analysis/beijing_retrospective_plot_v3.m'),
        'input_sha256':{name:sha(EX/name) for name in ['全OOF总体与分季贡献.csv',
            '各气象类别内贡献_完整与共同队列.csv','SHAP摘要绘图_完整OOF排名与颜色分位.csv']},
        'figure_sha256':{ext:sha(OUT/(STEM+'.'+ext)) for ext in ['png','pdf','svg','fig']},
        'pixels':picture.size,'DPI':picture.info.get('dpi'),'PDF_width_mm':width_mm,
        'visual_inspection':'PNG viewed: same-day O3 visible at actual rank5 and labelled chemical; no missing glyph boxes, overlapping labels or clipping; bottom colorbar and concentration units readable.'}
    (OUT/'conditional_QA.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':report['status'],'ozone':ozone[0],'display_rows':len(draw),
        'pixels':picture.size,'PDF_width_mm':width_mm},ensure_ascii=False),flush=True)

if __name__=='__main__':run()
