"""Create a transparent, all-row Exact-SHAP execution revision; never run it."""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'analysis/evaluate_changsha_optimization_v3.py'
NEW = ROOT / 'analysis/evaluate_changsha_optimization_v3_bulk.py'
EXPECTED = 'e5be261b614a503d6814d3696686c7aa133bcd751f1e969decc3fc9d374d0672'
assert hashlib.sha256(OLD.read_bytes()).hexdigest() == EXPECTED
source = OLD.read_text(encoding='utf-8')

def replace_once(before, after):
    global source
    assert source.count(before) == 1, before[:120]
    source = source.replace(before, after)

replace_once('TOL = .003\n', '''TOL = .003
LEGACY_EVALUATOR = Path(__file__).with_name('evaluate_changsha_optimization_v3.py')
LEGACY_EVALUATOR_SHA = 'e5be261b614a503d6814d3696686c7aa133bcd751f1e969decc3fc9d374d0672'
BENCHMARK = ROOT / 'tmp/audit_batch_benchmark/benchmark_result.json'
LEGACY_CACHE_REUSED = {}


def execution_revision():
    if sha(LEGACY_EVALUATOR) != LEGACY_EVALUATOR_SHA:
        raise AssertionError('Frozen legacy evaluator changed.')
    benchmark = read_json(BENCHMARK)
    if (benchmark['status'] != 'complete' or benchmark['fits_performed'] != 0
            or benchmark['comparisons']['whole_vs_two256_max_abs'] != 0
            or benchmark['comparisons']['whole_vs_original_saved_max_abs'] != 0):
        raise AssertionError('Exact bulk equivalence evidence is missing.')
    for name, expected in benchmark['artifacts_sha256'].items():
        if sha(BENCHMARK.parent/name) != expected:
            raise AssertionError('Batch equivalence artifact changed.')
    return {'scope': 'execution batching only; complete all-row native Exact SHAP retained',
            'legacy_evaluator_path': str(LEGACY_EVALUATOR),
            'legacy_evaluator_sha256': LEGACY_EVALUATOR_SHA,
            'active_evaluator_path': str(Path(__file__).resolve()),
            'active_evaluator_sha256': sha(__file__),
            'CatBoost_batch': 'one complete selected-route Pool per model; original256 segmentation removed',
            'CatBoost_thread_count': 1, 'shap_calc_type': 'Exact',
            'row_sampling': False, 'tolerances_changed': False,
            'training_or_selection_changed': False,
            'benchmark_path': str(BENCHMARK), 'benchmark_sha256': sha(BENCHMARK),
            'legacy_cache_units_inherited': len(LEGACY_CACHE_REUSED),
            'legacy_cache_provenance': LEGACY_CACHE_REUSED.copy()}
''')
replace_once('''            native=[]
            selected=design.loc[use]
            for start in range(0,len(selected),256):native.append(model.get_feature_importance(Pool(selected.iloc[start:start+256]),type='ShapValues',shap_calc_type='Exact',thread_count=1,verbose=False))
            native=np.vstack(native);serror=max(serror,close(saved[use],native,TOL));close(native.sum(axis=1),pred,TOL)''',
'''            selected=design.loc[use]
            native=model.get_feature_importance(Pool(selected),type='ShapValues',shap_calc_type='Exact',thread_count=1,verbose=False)
            serror=max(serror,close(saved[use],native,TOL));close(native.sum(axis=1),pred,TOL)''')
replace_once("    save_json(meta,OUT/'独立评价计算元数据_v3.json')", "    meta['execution_revision'] = execution_revision()\n    save_json(meta,OUT/'独立评价计算元数据_v3.json')")
replace_once('    started=perf_counter();protocols,bindings=freeze_bindings();main,cb,bg=protocols',
             '    execution_revision()\n    started=perf_counter();protocols,bindings=freeze_bindings();main,cb,bg=protocols')
replace_once("    audits=[];parts={};cache_dir=OUT/'已完成单元审核缓存_v3';cache_dir.mkdir(exist_ok=True)",
             "    audits=[];parts={};cache_dir=OUT/'已完成单元审核缓存_v3_bulk';cache_dir.mkdir(exist_ok=True)\n    legacy_cache_dir=OUT/'已完成单元审核缓存_v3'")
replace_once('''        if cache.exists() and read_json(cache).get('fingerprints')==current:
            evidence=read_json(cache)['evidence']''',
'''        legacy_cache=legacy_cache_dir/(cache_key+'.json')
        legacy_fingerprints={**current,'evaluator_sha256':LEGACY_EVALUATOR_SHA}
        matched_cache=None
        if cache.exists() and read_json(cache).get('fingerprints')==current:
            matched_cache=cache
        elif legacy_cache.exists() and read_json(legacy_cache).get('fingerprints')==legacy_fingerprints:
            matched_cache=legacy_cache
            LEGACY_CACHE_REUSED[cache_key]={'path':str(legacy_cache),'sha256':sha(legacy_cache),
                'evaluator_sha256':LEGACY_EVALUATOR_SHA,
                'checkpoint_sha256':current['checkpoint_sha256'],
                'producer_bindings_sha256':current['producer_bindings_sha256']}
        if matched_cache is not None:
            evidence=read_json(matched_cache)['evidence']''')
replace_once("    save_json(status,OUT/'进行中已完成模型独立审核_v3.json')",
             "    status['execution_revision'] = execution_revision()\n    save_json(status,OUT/'进行中已完成模型独立审核_v3.json')")

old_tree, new_tree = ast.parse(OLD.read_text(encoding='utf-8')), ast.parse(source)
old_functions = {node.name: node for node in old_tree.body if isinstance(node, ast.FunctionDef)}
new_functions = {node.name: node for node in new_tree.body if isinstance(node, ast.FunctionDef)}
changed = {name for name in old_functions if ast.dump(old_functions[name]) != ast.dump(new_functions[name])}
assert changed == {'audit_catboost', 'run', 'final_scores'}, changed
assert set(new_functions) - set(old_functions) == {'execution_revision'}
if NEW.exists():
    assert NEW.read_text(encoding='utf-8') == source, 'Do not overwrite a different revision.'
else:
    NEW.write_text(source, encoding='utf-8')
print('CREATED_BULK_AUDIT_REVISION', NEW)
print('CHANGED_FUNCTIONS', sorted(changed))
print('NEW_SHA256', hashlib.sha256(NEW.read_bytes()).hexdigest())
