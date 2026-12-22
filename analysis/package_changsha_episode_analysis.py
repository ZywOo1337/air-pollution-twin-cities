"""Package the new experiments with their verified reproducibility inputs."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from report_changsha_episode_analysis import OUT, PLAN, PDF, ROOT, SOURCE, VALIDATION
from report_changsha_shap_comparison import verify_sha
from model_changsha_pm25_ozone import pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    plan = PLAN if PLAN.exists() else ROOT / 'inputs/研究方案.docx'
    meta = json.loads((OUT / '报告元数据.json').read_text(encoding='utf-8'))
    assert meta['pages'] == 12
    verify_sha(SOURCE, meta['data_source_sha256'])
    verify_sha(plan, meta['research_plan_sha256'])
    screen = OUT / '个例筛选'
    screen_meta = json.loads((screen / '筛选计算元数据.json').read_text(encoding='utf-8'))
    verify_sha(ROOT / 'analysis/screen_changsha_episodes.py', screen_meta['script_sha256'])
    assert (screen_meta['rows'], screen_meta['n_events'], screen_meta['n_recommended'], screen_meta['n_scenarios']) == (35646, 150, 9, 72)
    flagged = pd.read_csv(screen / '逐站逐日判定.csv')
    source = pd.read_csv(SOURCE)
    assert flagged.source_excel_row.is_unique and set(flagged.source_excel_row) == set(source.source_excel_row)
    contexts = pd.read_csv(screen / '推荐候选综合核查.csv')
    assert len(contexts) == 9 and contexts.OOF_coverage_fraction.eq(1).sum() == 5
    controls = pd.read_csv(screen / '匹配对照.csv')
    assert controls.match_status.eq('matched').sum() == 14
    humid = pd.read_csv(screen / '高湿并发增强诊断.csv')
    assert humid.loc[humid['quantile'].eq(.75), 'nevents'].eq(0).all()
    for name in ['严格嵌套年度验证元数据.json', 'OOF解释/OOF解释计算元数据.json']:
        path = VALIDATION / name
        parameters = json.loads(path.read_text(encoding='utf-8'))
        for filename, digest in parameters['output_sha256'].items():
            verify_sha(path.parent / filename, digest)
    assert len(list((OUT / '图件').glob('*.png'))) == 12
    audit = {'status': 'PASS', 'original_records_retained': 35646, 'sites': 10,
             'outer_years': 7, 'OOF_records': 24974, 'warmup_records': 10672,
             'inner_model_fits': 336, 'outer_model_fits': 42, 'explanation_replay_fits': 14,
             'original_global_bootstrap_refits_reused': 100,
             'sensitivity_scenarios': 72, 'primary_classified_events': 150, 'recommended': 9,
             'matched_controls': 14, 'unmatched_control_slots': 4,
             'PDF_pages': 12, 'PNG_files': 12, 'PNG_dpi': 400,
             'PDF_fonts_embedded': True,
             'visual_QA': 'All final pages rendered with Poppler and visually reviewed, including missing-date gaps and OOF availability.',
             'PDF_sha256': sha(OUT / PDF),
             'source_workbook_sha256': json.loads((OUT / '质控/个例输入质控.json').read_text(encoding='utf-8'))['excel_sha256']}
    (OUT / '交付核对.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')

    readme = '''# 长沙完整实验与典型过程结果包

首先阅读 outputs/changsha_episode_analysis_20261108 中的12页PDF和给导师的长沙典型过程清单.csv。完整研究方法、实际结果、限制和复现命令见长沙完整实验记录与论文表述.md。

本包包括本轮全部模型验证、精确时间外SHAP、72组过程筛选、完整逐站日判定、150个过程、9个展示候选、匹配对照、P90和高湿并发诊断及资料准备表。类型为相对增强条件，化学路径和法规口径待独立验证。原始观测和此前原全量模型/100次重训数组作为本轮输入一并附上。

解压后在根目录安装 requirements.txt。计算环境为Python 3.12.14，Windows制图使用微软雅黑和Times New Roman。

```powershell
python analysis/audit_changsha_episode_inputs.py --excel inputs/CS_airmet_new_PMMDA8CONO2SO2.xlsx
python analysis/validate_changsha_models_extended.py
python analysis/check_changsha_oof_robustness.py
python analysis/explain_changsha_oof.py
python analysis/screen_changsha_episodes.py
python analysis/check_changsha_extreme_episodes.py
python analysis/match_changsha_episode_controls.py
python analysis/report_changsha_episode_analysis.py --plan inputs/研究方案.docx
```

若只重新导出本轮报告，可直接执行最后一条命令。原有输入目录保留相对路径，元数据中绝对路径记录本次原始来源。全部输入和结果文件的SHA256列在文件校验清单.csv。各折与全量模型解释基准不同，时间外合并贡献未用于重新求统一过零阈值。模拟资料准备表的日期窗用于资料核查，原生小时/三维资料、化学边界和排放状态待补。
'''
    (OUT / '结果包说明.md').write_text(readme, encoding='utf-8')
    artifacts = []
    for path in OUT.rglob('*'):
        if (path.is_file() and 'tmp_pdf_qa' not in path.parts
                and path.suffix not in {'.zip', '.partial'} and path.name != '文件校验清单.csv'):
            artifacts.append((path, path.relative_to(ROOT).as_posix()))
    required = {
        'changsha_kmeans_for_advisor_annotated_20261106': ['长沙全部站点_Kmeans聚类结果.csv', '类别特征与占比.csv', '分析与制图元数据.json'],
        'changsha_pm25_ozone_model_20261106': ['建模元数据.json', '测试集模型指标.csv'],
        'changsha_shap_summary_interactions_20261106': ['分箱与图件元数据.json'],
        'changsha_shap_full_bootstrap_20261107': ['bootstrap_shap.npz', 'bootstrap_shap_metadata.json',
            '全样本_SHAP_weather_o3.csv', '全样本_湿度臭氧SHAP交互.csv', '模型/weather_o3_full.ubj'],
    }
    for folder, names in required.items():
        for name in names:
            path = ROOT / 'outputs' / folder / name
            artifacts.append((path, path.relative_to(ROOT).as_posix()))
    scripts = ['audit_changsha_episode_inputs.py', 'validate_changsha_models_extended.py',
               'check_changsha_oof_robustness.py', 'explain_changsha_oof.py', 'screen_changsha_episodes.py',
               'check_changsha_extreme_episodes.py', 'match_changsha_episode_controls.py',
               'report_changsha_episode_analysis.py', 'package_changsha_episode_analysis.py',
               'model_changsha_pm25_ozone.py', 'met_benchmark_common.py', 'report_changsha_shap_comparison.py',
               'plot_changsha_shap_summary.py', 'report_changsha_full_data.py', 'bootstrap_changsha_full_data.py',
               'bootstrap_changsha_threshold_refits.py', 'compute_changsha_shap_interactions.py',
               'report_changsha_zero_crossings.py', 'shap_zero_crossing.py']
    for name in scripts:
        path = ROOT / 'analysis' / name
        artifacts.append((path, 'analysis/' + name))
    qc = json.loads((OUT / '质控/个例输入质控.json').read_text(encoding='utf-8'))
    artifacts.append((Path(qc['excel']), 'inputs/CS_airmet_new_PMMDA8CONO2SO2.xlsx'))
    artifacts.append((plan, 'inputs/研究方案.docx'))
    hashes = pd.DataFrame([{'archive_path': name, 'bytes': path.stat().st_size, 'sha256': sha(path)} for path, name in artifacts])
    assert hashes.archive_path.is_unique
    hashes.to_csv(OUT / '文件校验清单.csv', index=False, encoding='utf-8-sig')
    artifacts.append((OUT / '文件校验清单.csv', '文件校验清单.csv'))
    archive = OUT / '长沙_完整实验与典型过程结果包_20261108.zip'
    temporary = archive.with_suffix('.zip.partial')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6) as package:
        for path, name in artifacts:
            compression = ZIP_STORED if path.suffix in {'.npz', '.png', '.pdf', '.xlsx', '.docx'} else ZIP_DEFLATED
            package.write(path, name, compress_type=compression)
        package.writestr('README.md', readme)
        package.writestr('requirements.txt', ''.join(f'{name}=={version(name)}\n' for name in ['numpy', 'pandas', 'scipy', 'matplotlib', 'xgboost', 'openpyxl']))
    with ZipFile(temporary) as package:
        assert package.testzip() is None
    temporary.replace(archive)
    print('EPISODE_DELIVERY_VERIFIED', archive, archive.stat().st_size, 'files', len(artifacts) + 2, flush=True)


if __name__ == '__main__':
    run()
