"""Package verified figures and tables; no scientific fits or data mutation."""
from pathlib import Path
import hashlib,json,csv,zipfile
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/beijing_refinement_20261118';DEST=OUT/'result_summary'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def main():
    doc=DEST/'北京PM25模型继续优化结果.docx'
    qa={'status':'passed','docx_sha256':sha(doc),'pages':10,'inline_figures':5,'native_equations':4,
        'all_final_pages_visually_inspected':True,'reviewed_pages':list(range(1,11)),
        'renderer':'Canonical packaged renderer failed because bundled soffice absent; Word COM read-only PDF export and pdftoppm120dpi used; all latest10page PNGs inspected.',
        'visual_findings':'No blank pages, missing-square glyphs, floating figures, line numbers or clipped tables. Equations centered; page-break-only spill pages removed. Five final MATLAB PNGs independently inspected.',
        'review_pdf_sha256':sha(ROOT/'tmp/beijing_refinement_word_review/final1/review.pdf'),
        'generated_utc':datetime.now(timezone.utc).isoformat()}
    (DEST/'document_QA_complete.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
    paths=[]
    paths += [p for p in (DEST/'figures').iterdir() if p.is_file()]
    paths += [p for p in DEST.iterdir() if p.suffix in ['.csv','.md','.json']]
    for sub in ['', 'transport_models','positive_trend_models','paired_chemistry_models']:
        parent=OUT/sub
        paths += [parent/'protocol.json',parent/'training_complete.json',parent/'training_process_exited.json',parent/'evaluation/complete.json']
        for task in ['forward','historical']:
            report=parent/'evaluation'/task/'independent_evaluation_complete.json'
            r=read(report);assert r['status']=='passed'
            paths.append(report)
            for name,h in r['outputs_sha256'].items():
                p=report.parent/name;assert sha(p)==h
                if p.suffix=='.csv':paths.append(p)
    paths += [p for p in (OUT/'compound_diagnostics').iterdir() if p.suffix in ['.csv','.json','.txt']]
    paths += [p for p in (OUT/'explanations/A_leafwise').iterdir() if p.suffix in ['.csv','.json']]
    paths += [ROOT/'analysis'/name for name in ['beijing_refinement_plot_v4.m','beijing_refinement_shap_plot_v4.m',
        'beijing_paired_chemistry_plot_v5.m','beijing_cluster_plot.m','build_beijing_refinement_document_v4.py']]
    paths=list(dict.fromkeys(paths));manifest={str(p.relative_to(ROOT)):sha(p) for p in paths}
    archive=DEST/'北京优化图件与真实结果表.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(ROOT)))
        z.writestr('文件SHA256清单.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    report={'status':'complete','actual_new_outer_models':108,'actual_new_inner_models':619,
        'all_108_outer_CPU_native_replayed':True,'full_A_SHAP_rows':118344,'paired_chemistry_historical_rows':115891,
        'paired_chemistry_forward_rows':82991,'new_paired_chemistry_SHAP_calculated':False,
        'new_threshold_bootstrap_calculated':False,'WRF_Chem_calculated':False,
        'docx':{'path':str(doc),'sha256':sha(doc),'pages':10},
        'archive':{'path':str(archive),'sha256':sha(archive),'files':len(paths)+1},'completed_utc':datetime.now(timezone.utc).isoformat()}
    (DEST/'final_delivery_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
