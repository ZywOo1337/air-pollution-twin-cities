"""Seal the actually inspected final figure set; no model or statistical edits."""
from pathlib import Path
import csv, hashlib, json, math
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/beijing_optimization_20261117'
QA = BASE / 'figure_QA'
DATA = BASE / 'retrospective_figures/plot_data'
EX = BASE / 'retrospective_explanations'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tol=2e-7):
    x = float(a) if a.strip() else float('nan')
    y = float(b) if b.strip() else float('nan')
    return (math.isnan(x) and math.isnan(y)) or abs(x-y) <= tol


def run():
    manifest_path = QA / 'final_figures_manifest.json'
    report = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert report['figure_count'] == 25 and report['native_artifact_count'] == 100
    # Each sheet was opened separately. Global Bootstrap, the RH forest and the
    # chemical 2x2 were also opened individually at their native output size.
    notes = [
        'Four seasonal radar panels; top wind titles clear of the radial 1 tick; C1/C2 colours and directional descriptors readable.',
        'Four seasons, aligned proportions, wind/BLH distributions and direction frequencies; units, counts and common class legend intact.',
        'Real observed hourly case; four axes panels and both right-side units readable; date shading and observational n preserved.',
        'Observed and original forward OOF annual means separated; forward bias bars and research-year window readable.',
        'Forward weather RMSE/R2 and common-key chemical sensitivity panels clear; route labels and n distinguish their cohorts.',
        'Forward seasonal R2 values include the negative values; shared diverging colourbar and season labels intact.',
        'Forward six paired gains use actual row-specific reference routes; 14-day CI and full n shown; zero line readable.',
        'Historical held-month task labelled; full PM/O3 target sets and same-key chemical panel show distinct sample sizes.',
        'Four historical weather-beyond-calendar gains; full and 2018-2024 scopes and all confidence bars readable.',
        'Class contribution heatmaps preserve the eight original seasonal classes; top-three numbers and rank-one outlines readable.',
        'Both full-target weather SHAP summaries; signs, concentration units, full-OOF colour-percentile legend and grey circular features intact.',
        'Weather/chemical/control total grouped-attribution shares remain separate; same 115891-key cohort and denominator visible in caption.',
        'Exact interaction and sample support panels; symmetric effect scale and separate log-count scale; overflow labelled strictly >300.',
        'Ordinary conditional-PM SHAP; same-day O3 appears at its real rank 5 and is explicitly chemical; signs and percentile colours intact.',
        'Chemical-background 2x2: shared reference/chemical effect scale, independent difference scale, common counts and >300 overflow legible.',
        'Four seasonal exact-interaction panels share one scale; insufficient-support grey cells and fixed-OOF CI dots are distinct.',
        '44-input diffusion class contribution heatmap; original eight classes, 22-group denominator in caption and rank-one outlines retained.',
        '47-input physical class contribution heatmap; original eight classes, 23-group denominator and dewpoint feature label retained.',
        '44-input PM ordinary SHAP summary; complete-target ranking and display-only sampling; units/legend intact.',
        '47-input PM ordinary SHAP summary; dewpoint included at observed rank; units/legend intact.',
        'Five raw diffusion quantities shown in concentration units, with 44/47 routes separate; accurate disjoint in-day night definition in caption.',
        'Global exact main effects, 100 actual-refit pointwise bands and all three reportable roots; added curve/forest spacing verified individually.',
        'RH forest explicitly uses 20 bins; all eight points/CIs and matches retained; winter C2 star and actual 15/25-bin 54/97 footnote readable.',
        'O3 forest retains unstable open points, multiple autumn-C1 roots and no-root status rows; no invented x=0 points or CIs.',
        'Eight fixed-class RH exact main-effect curves; common axes, 100-refit bands and each class n readable.'
    ]
    assert len(notes) == len(report['all_figures'])
    now = datetime.now(timezone.utc).isoformat()
    for index, (record, note) in enumerate(zip(report['all_figures'], notes), 1):
        # Ensure visual sign-off names the same bytes that passed artifact QA.
        for ext, path in record['native_files'].items():
            assert sha(Path(path)) == record['sha256'][ext], path
        record.update(visual_review='passed', visual_notes=note,
                      review_sheet=f'overview_{(index-1)//4+1:02d}.png')

    # Check the main four gains came from the registered historical task and
    # the 14-day full/common cohorts, rather than selecting a different CI.
    gains = read(DATA/'Fig02_14日块主增益.csv')
    assert len(gains) == 4
    assert {int(v['n']) for v in gains} == {118344, 117657, 84367, 83893}
    formal = read(BASE/'blocked_interpolation/evaluation/paired_gain_CI.csv')
    for row in gains:
        assert row['block_days'] == '14' and row['repeats'] == '2000'
        assert row['task'] == 'buffered_month_interpolation'
        assert row['contrast'] == 'weather_beyond_calendar_and_site'
        assert row['scope'] == row['group'] == 'all'
        keyfields = ['contrast','reference_route','new_route','target','cohort','scope','group','block_days']
        matches = [v for v in formal if all(v[k] == row[k] for k in keyfields)]
        assert len(matches) == 1
        for name in ['RMSE_gain','RMSE_gain_lo95','RMSE_gain_hi95']:
            assert close(row[name], matches[0][name])

    grouped = read(DATA/'Fig03_历史同气象类别内贡献_原39项_完整气象组.csv')
    assert len(grouped) == 2*8*21
    for context in {v['context'] for v in grouped}:
        context_rows = [v for v in grouped if v['context'] == context]
        assert {v['kind'] for v in context_rows} == {'weather'}
        assert {v['cohort'] for v in context_rows} == {'paired_targets'}
        groups = {}
        for row in context_rows:
            groups.setdefault(row['Regime_code'], []).append(row)
        assert len(groups) == 8 and sum(int(v[0]['n']) for v in groups.values()) == 115891
        for rows in groups.values():
            assert len(rows) == 21
            assert abs(sum(float(v['contribution_pct_weather']) for v in rows)-100) < 1e-7

    # Both interaction displays consume every registered physical cell. The
    # unified chemical comparison has its own independent scientific audit.
    plotted = read(DATA/'Fig08_完整共同分箱与三路区间.csv')
    original = read(BASE/'chemical_interaction_sensitivity/unified_physical_bins.csv')
    assert len(plotted) == len(original) == 650
    for a,b in zip(plotted, original):
        for name in ['season','rh_bin','o3_bin','n','n_dates','n_date_blocks']:
            assert a[name] == b[name], (name,a[name],b[name])
        for name in ['reference_mean','chemical_mean','difference_mean',
                     'reference_lo95','reference_hi95','chemical_lo95','chemical_hi95',
                     'difference_lo95','difference_hi95']:
            assert close(a[name],b[name]), name
    audit = json.loads((BASE/'chemical_interaction_sensitivity/independent_audit.json').read_text(encoding='utf-8'))
    assert audit['status'] == 'passed'
    conditional = json.loads((BASE/'retrospective_figures/conditional_QA.json').read_text(encoding='utf-8'))
    assert conditional['status'] == 'passed'

    source_files = [ROOT/'analysis'/name for name in [
        'beijing_render_all_paper_v3.m','beijing_legacy_figure_display_v3.m',
        'beijing_optimization_plot_v2.m','beijing_retrospective_plot_v3.m',
        'beijing_retrospective_bootstrap_plot_v3.m','beijing_regime_thresholds_paper_plot_v3.m']]
    report.update(status='passed', reviewed_utc=now,
        review_method='All seven contact sheets opened separately; critical global-bootstrap, RH-forest and chemical 2x2 PNGs additionally inspected individually.',
        scientific_plot_data_checks='passed', display_only_changes=True,
        no_training_or_statistical_outputs_modified=True,
        matlab_display_sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in source_files})
    manifest_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    # Preserve early partial-batch QA evidence and explicitly link its successor.
    for name in ['mainshap_QA.json','interaction_QA.json']:
        p=BASE/'retrospective_figures'/name
        early=json.loads(p.read_text(encoding='utf-8'))
        early['final_render_review_superseding_early_hashes']={
            'path':str(manifest_path),'sha256':sha(manifest_path),'status':'passed',
            'all_final_native_artifacts_rechecked':True,
            'overflow_label_final':'strictly >300; right-closed source bins'}
        p.write_text(json.dumps(early,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 最终论文图核查记录','',
           '25张图、100个原生文件已生成并逐图查看；每图含600 dpi PNG、固定170 mm纸张PDF、SVG及可编辑MATLAB FIG。',
           '全部7张接触表分别打开，关键主效应、类别阈值与化学交互图另以单图核查。无字体方框、遮挡或裁切。',
           '本轮修正仅涉及显示、统计表选择和版面；未修改已封存训练、预测、重抽样或阈值统计。','',
           '|序号|图名|视觉核查|','|---|---|---|']
    for i,r in enumerate(report['all_figures'],1):
        lines.append(f'|{i}|{r["stem"]}|通过|')
    lines += ['', '每个文件的绝对路径、SHA256、PNG像素/DPI、PDF宽度与视觉备注见 `final_figures_manifest.json`。',
              '历史留月块与向前跨年任务分别展示；主要气象类贡献分母为完整21气象组；固定OOF逐格交互区间与100次实际重拟合阈值区间分别注明。',
              '冬季C2的RH阈值图明确主20箱及15/25箱匹配54/97次敏感性；O3不稳定或缺根状态完整保留。']
    (QA/'最终论文图核查记录.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':'passed','figures':25,'native_files':100,'manifest_sha256':sha(manifest_path)},ensure_ascii=True))


if __name__=='__main__':
    run()
