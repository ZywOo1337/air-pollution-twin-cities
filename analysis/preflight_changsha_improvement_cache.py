"""Validate a completed improvement cache without changing training evidence.

The original protocol, start-of-run code hash and recorded starting dependency
versions remain immutable.  A separate post-run seal adds full model-file
fingerprints and records other runtime versions explicitly as observed after
the run.  This script never fits a model or rewrites an existing cache artifact.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'outputs/changsha_model_improvement_20261108/改进验证'
TRAINING_SCRIPT = ROOT / 'analysis/improve_changsha_models.py'
MANIFEST = '缓存复用校验清单.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def origin_checks(out):
    protocol = read_json(out / '运行协议.json')
    expected_code = protocol['script_sha256_at_start']
    if digest(TRAINING_SCRIPT) != expected_code:
        raise RuntimeError('训练脚本与运行起始哈希不一致：拒绝复用旧cache，请使用新的输出目录；旧哈希不作重写。')
    if (ROOT / '.analysis_libs').is_dir():
        sys.path.insert(0, str(ROOT / '.analysis_libs'))
    sys.path.insert(0, str(ROOT / 'analysis'))
    import improve_changsha_models as training
    for label, current in [('xgboost', training.xgb.__version__), ('sklearn', training.sklearn.__version__)]:
        if current != protocol[label]:
            raise RuntimeError(f'{label}版本与运行起始记录不一致：拒绝复用旧cache，请使用新输出目录。')
    source = Path(protocol['source'])
    if digest(source) != protocol['source_sha256']:
        raise RuntimeError('原始输入SHA不一致，拒绝复用旧cache。')
    config = training.protocol(source, int(protocol['xgb_fixed']['nthread']))
    signature = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    if signature != protocol['protocol_signature']:
        raise RuntimeError('运行配置不一致，拒绝复用旧cache。')
    metadata = read_json(out / '改进验证计算元数据.json')
    if metadata['script_sha256'] != expected_code or metadata['protocol_signature'] != signature:
        raise RuntimeError('起始协议与最终计算元数据不一致，拒绝复用。')
    if metadata['outer_years'] != list(range(2018, 2025)):
        raise RuntimeError('此加固清单只适用于已经完成的7外年cache。')
    if digest(training.OLD) != metadata['reference_OOF_sha256']:
        raise RuntimeError('旧OOF参考样本文件变化，拒绝复用。')
    runtime = {'python': sys.version.split()[0], 'numpy': training.np.__version__,
               'pandas': training.pd.__version__, 'xgboost': training.xgb.__version__,
               'sklearn': training.sklearn.__version__}
    return protocol, metadata, runtime


def files_for_seal(out, protocol):
    names = ['运行协议.json', '改进验证计算元数据.json',
             '年度时间外OOF_全部站点日预测.csv', '全部内层候选汇总.csv',
             '全部内层拟合审计.csv', '实际拟合调用与耗时.csv',
             '全部外层family管线.json', 'OOF_年度季节气象类别与站点指标.csv',
             '非正原生预测记录.csv']
    files = {out / name for name in names}
    for year in range(2018, 2025):
        folder = out / '逐外年' / str(year)
        checkpoint_path = folder / '完成校验.json'
        checkpoint = read_json(checkpoint_path)
        if checkpoint['protocol_signature'] != protocol['protocol_signature']:
            raise RuntimeError('逐年checkpoint配置不一致。')
        files.add(checkpoint_path)
        for name, expected in checkpoint['artifact_sha256'].items():
            path = (folder / name).resolve()
            if not path.is_relative_to(out):
                raise RuntimeError('checkpoint引用越过预期输出目录。')
            if digest(path) != expected:
                raise RuntimeError(f'逐年artifact已有变化：{path.name}')
            files.add(path)
        model_files = {path for path in (folder / '模型').rglob('*') if path.is_file()}
        if not model_files:
            raise RuntimeError('缺少已拟合模型文件。')
        files.update(model_files)
    return sorted(files, key=str)


def check(out):
    out = Path(out).resolve()
    protocol, metadata, runtime = origin_checks(out)
    manifest_path = out / MANIFEST
    if not manifest_path.exists():
        raise RuntimeError('尚未生成独立的运行后seal；完成模型QA后使用 --seal，不能回写起始证据。')
    manifest = read_json(manifest_path)
    if manifest['guard_script_sha256'] != digest(__file__):
        raise RuntimeError('preflight自身代码变化，拒绝静默复用旧seal。')
    if manifest['runtime_observed_after_training'] != runtime:
        raise RuntimeError('当前运行环境与运行后封存版本不同，拒绝复用旧cache。')
    if manifest['original_training_script_sha256_at_start'] != protocol['script_sha256_at_start']:
        raise RuntimeError('seal与起始训练代码证据不一致。')
    actual_files = files_for_seal(out, protocol)
    actual_names = {str(path.relative_to(out)) for path in actual_files}
    if actual_names != set(manifest['training_artifact_sha256']):
        raise RuntimeError('训练artifact/模型文件清单变化，拒绝复用。')
    for name, expected in manifest['training_artifact_sha256'].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out) or digest(path) != expected:
            raise RuntimeError(f'训练artifact或模型指纹不符：{name}')
    print('CACHE_PREFLIGHT_PASS', len(actual_files), 'immutable artifacts;',
          metadata['records'], 'OOF rows;', runtime, flush=True)
    return manifest


def seal(out):
    out = Path(out).resolve()
    if (out / MANIFEST).exists():
        return check(out)
    protocol, metadata, runtime = origin_checks(out)
    files = files_for_seal(out, protocol)
    value = {
        'sealed_at_UTC': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Fail-closed cache preflight; no model fitting or rewriting of training evidence.',
        'guard_script_sha256': digest(__file__),
        'original_training_script_sha256_at_start': protocol['script_sha256_at_start'],
        'starting_dependency_versions_from_original_protocol': {
            name: protocol[name] for name in ['xgboost', 'sklearn']},
        'runtime_observed_after_training': runtime,
        'runtime_scope_note': 'Python/NumPy/pandas are recorded now after the completed run, not falsely attributed to run start.',
        'protocol_signature': protocol['protocol_signature'],
        'training_artifact_sha256': {str(path.relative_to(out)): digest(path) for path in files},
        'historical_protocol_and_metadata_rewritten': False,
        'models_refitted': False,
    }
    with (out / MANIFEST).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    return check(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    seal(args.out) if args.seal else check(args.out)
