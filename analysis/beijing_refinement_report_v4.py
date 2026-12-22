"""Compile only completed, independently audited PM refinement results.

No training, parameter selection, observation deletion or earlier output edits.
Scientific figures are generated separately in MATLAB from the exported tables.
"""
from pathlib import Path
import csv, json, hashlib, sys, math

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/beijing_refinement_20261118'
DEST = OUT / 'result_summary'
ROUTES = {
    'original39_XGB': ('原气象XGBoost', 'original'),
    'leafwise_XGB': ('叶优先生长XGBoost', 'A'),
    'trend_residual_XGB': ('时间基线＋残差XGBoost', 'B'),
    'inner_selected': ('内层选择A或B', 'AB'),
    'transport_matched': ('加入输送·原配置', 'TR_fixed'),
    'transport_nested': ('加入输送·内层调参', 'TR_tuned'),
    'positive_trend_XGB': ('正值时间基线＋残差XGBoost', 'D'),
}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def write(path, items):
    fields = list(dict.fromkeys(key for item in items for key in item))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)

def compile_tables():
    DEST.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
    source_sha = sha(source)
    assert source_sha == '598bb3d9d97cac4771ebe57829f64eb20289417adac550f0a26c8897da8389a5'
    reports, metrics, intervals, duplicate_checks = {}, [], [], []
    for block in ['', 'transport_models', 'positive_trend_models']:
        parent = OUT / block
        protocol_path = parent / 'protocol.json'
        protocol = read(protocol_path)
        producer = ROOT / 'analysis' / {'':'beijing_refinement_v4.py',
            'transport_models':'beijing_transport_models_v4.py',
            'positive_trend_models':'beijing_positive_trend_v4.py'}[block]
        assert protocol['source_sha256'] == source_sha
        assert sha(producer) == protocol['producer_sha256']
        for task in ['forward', 'historical']:
            directory = parent / 'evaluation' / task
            report_path = directory / 'independent_evaluation_complete.json'
            report = read(report_path)
            assert report['status'] == 'passed', str(report_path)
            assert report['signature'] == protocol['signature']
            assert report['protocol_sha256'] == sha(protocol_path)
            assert report['producer_sha256'] == protocol['producer_sha256']
            reports[str(report_path.relative_to(ROOT))] = sha(report_path)
            for filename, collection in [('metrics_all_groups.csv', metrics), ('paired_gain_CI.csv', intervals)]:
                path = directory / filename
                assert path.exists()
                assert sha(path) == report['outputs_sha256'][filename]
                for item in rows(path):
                    route = item['route']
                    if block:
                        route = {'matched': 'transport_matched', 'nested': 'transport_nested',
                                 'original39_uniform': 'original39_XGB',
                                 'original39_XGB': 'original39_XGB'}.get(route, route)
                        if route == 'original39_XGB':
                            if filename == 'metrics_all_groups.csv' and item['scope'] == 'all':
                                match = [v for v in metrics if v['route'] == route and
                                    all(v[k] == item[k] for k in ['task','cohort','scope','group'])]
                                assert len(match) == 1
                                assert int(match[0]['n']) == int(item['n'])
                                for field in ['R2','Pearson_r','RMSE','MAE','bias']:
                                    assert math.isclose(float(match[0][field]),float(item[field]),rel_tol=0,abs_tol=1e-9),field
                                duplicate_checks.append({k:item[k] for k in ['task','cohort','n','RMSE','R2','Pearson_r','bias']})
                            continue  # same original route, independently cross-checked above
                    assert route in ROUTES, route
                    item.update(route=route, route_name=ROUTES[route][0], route_code=ROUTES[route][1])
                    collection.append(item)
    assert len(duplicate_checks) >= 4
    write(DEST / '原基准跨审计一致性.csv', duplicate_checks)
    write(DEST / '全部独立复算指标.csv', metrics)
    write(DEST / '全部配对日期块区间.csv', intervals)
    overall = [v for v in metrics if v['scope'] == 'all' and v['group'] == 'all'
        and v['cohort'] == ('forward2018_2024' if v['task'] == 'forward' else 'all_valid_source')]
    assert len(overall) == 2 * len(ROUTES)
    for task in ['forward', 'historical']:
        subset = [v for v in overall if v['task'] == task]
        assert {v['route'] for v in subset} == set(ROUTES)
        assert {int(v['n']) for v in subset} == {84367 if task == 'forward' else 118344}
    gains = [v for v in intervals if v['scope'] == 'all' and v['group'] == 'all'
        and v['cohort'] == ('forward2018_2024' if v['task'] == 'forward' else 'all_valid_source')]
    assert len(gains) == 2 * (len(ROUTES)-1) * 3 and {int(v['block_days']) for v in gains} == {7, 14, 28}
    write(DEST / '总体性能_区分R与R2.csv', overall)
    write(DEST / '总体RMSE改善与95区间.csv', gains)
    regime = [v for v in intervals if v['scope'] == 'regime' and int(v['block_days']) == 14
        and v['cohort'] == ('forward2018_2024' if v['task'] == 'forward' else 'all_valid_source')]
    assert len(regime) == 2 * (len(ROUTES)-1) * 8
    write(DEST / '原Kmeans八类_配对误差改善.csv', regime)
    years = [v for v in metrics if v['scope'] == 'research_year'
        and v['cohort'] == ('forward2018_2024' if v['task'] == 'forward' else 'all_valid_source')]
    write(DEST / '逐研究年模型表现.csv', years)
    references = {
        '基线与气象非线性分解': 'https://acp.copernicus.org/articles/22/10551/2022/',
        '北京2017年霾沙尘事件垂直输送': 'https://html.rhhz.net/hjkxxb/html/20190314005.htm',
        'ERA5数据说明': 'https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5%2Bdata%2Bdocumentation',
        'XGBoost参数': 'https://xgboost.readthedocs.io/en/stable/parameter.html',
    }
    lines = ['# 北京PM₂.₅进一步优化：实际训练与独立复算结果', '',
        '本轮在原始全部站点记录和原有时间验证划分下，对比叶优先生长、训练折内时间基线加残差树、以及新增高空和上游输送气象信息。D路线在看到线性基线外推失效后，进一步检验正值log-link时间基线加残差树。所有路线保留重污染和沙尘事件；原始观测、旧模型及原分季K-means标签均保留。', '',
        'R为皮尔逊相关系数，R²为1−SSE/SST；下表分别列出，二者不可互换。历史留月块重建与逐年向前验证是不同任务。', '',
        '| 任务 | 路线 | n | R | R² | RMSE / (μg·m⁻³) | MAE / (μg·m⁻³) | 偏差 / (μg·m⁻³) |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for task in ['forward', 'historical']:
        for route in ROUTES:
            m = next(v for v in overall if v['task'] == task and v['route'] == route)
            task_name = '逐年向前' if task == 'forward' else '历史留月块'
            lines.append('| ' + ' | '.join([task_name, ROUTES[route][0], m['n'],
                *[f'{float(m[k]):.4f}' for k in ['Pearson_r','R2','RMSE','MAE','bias']]]) + ' |')
    lines += ['', '## 如何判断改善', '',
        '参数和迭代轮数只由每个外层训练期内部的验证结果决定。原路线含39项非站点特征（含气象、时间和空间控制）及70项站点编码；输送路线新增8项气象输入。表中“内层选择A或B”是预先登记的内层选择路线；其余候选全部并列保留。配对改善使用相同日期和站点的真实留出预测，RMSE改善定义为原气象模型误差减新路线误差，正值表示降低误差。95%区间由2000次整日期块重抽样得到，14日为主，7日和28日为敏感性；这些区间不重训模型，不是SHAP零交叉阈值的Bootstrap区间。', '',
        '本轮由已检查的原测试误差触发，属于后续探索性改进，未将原2024研究年重新宣称为全新未查看测试集。D路线还参考了本轮A/B的外推负预测诊断后才登记；其结果同样属于探索性后续比较。', '',
        '## 与前期聚类和解释的衔接', '',
        '分季K-means类别一律沿用原风速、圆周风向和边界层高度的标签。附表逐一列出八种季节气象类别的配对误差改善；C1、C2仅为本季类别编号，跨季不直接对应。新增8项输送特征没有参与重分群。时间基线加残差路线由两部分相加，不能把残差树的SHAP当作整个模型的贡献。D使用Poisson均值准似然拟合非负连续浓度的log-link基线，不将浓度解释为计数；正值基线不代表相加后的总模型必然非负，最终原始预测仍不截零计分。', '',
        '新增气象包括本地850 hPa水平风与气压垂直速度ω（Pa/s，正值为下沉）、上游48小时地面风速立方和温露差、上游7日降水、700 hPa朝北京的风投影及上升运动指数。上游为事先固定的9个离散采样点，不是整片沙尘源区的面积平均；风速立方是潜在起沙气象代理，不等于真实沙尘排放。每日时段、地上气压筛选和滚动窗口均已独立从原始小时缓存复算。', '',
        '本次是观测数据建模改进，未产生WRF-Chem模拟结果。', '', '## 方法参考', '']
    lines += [f'- [{title}]({url})' for title, url in references.items()]
    (DEST / '北京PM模型继续优化_结果说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    manifest = {'status': 'completed_from_independently_audited_results',
        'independent_report_sha256': reports, 'compiler_sha256': sha(__file__),
        'all_routes_preserved': list(ROUTES), 'all_eligible_rows_retained': True,
        'source_sha256': source_sha,
        'files_sha256': {p.name: sha(p) for p in DEST.iterdir() if p.is_file() and p.name != 'summary_complete.json'}}
    (DEST / 'summary_complete.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(overall, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    compile_tables()
