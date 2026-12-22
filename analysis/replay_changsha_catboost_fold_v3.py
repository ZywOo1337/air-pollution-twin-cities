"""Replay one sealed CatBoost fold for the running independent evaluator."""
import argparse
import json
import os
import time

import evaluate_changsha_optimization_v3_bulk as audit

REVIEWED_AUDITOR_SHA256 = '37abec8195d8a41cbbe4692fddeae1dd839eb8490ec1bae982ef7eca2e4812fa'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=audit.TARGETS)
    parser.add_argument('year', type=int, choices=audit.YEARS)
    args = parser.parse_args()
    assert audit.sha(audit.__file__) == REVIEWED_AUDITOR_SHA256
    audit.execution_revision()
    started = time.perf_counter()
    fold = audit.CB / '完成折' / args.target / str(args.year)
    checkpoint = fold / 'checkpoint.json'
    protocols, _ = audit.freeze_bindings()
    fingerprints = {
        'evaluator_sha256': audit.sha(audit.__file__),
        'checkpoint_sha256': audit.sha(checkpoint),
        'producer_bindings_sha256': audit.sha(audit.OUT / '生产结果接口绑定.json'),
    }
    path = audit.OUT / '已完成单元审核缓存_v3_bulk' / f'catboost__完成折__{args.target}__{args.year}.json'
    if path.exists():
        result = audit.read_json(path)
        if result['fingerprints'] != fingerprints or result['evidence']['status'] != 'PASS':
            raise ValueError(f'Existing audit cache conflicts: {path}')
        print('CATBOOST_FULL_EXACT_ALREADY_AUDITED', args.target, args.year, flush=True)
        return

    data, features, _, _, _ = audit.rebuild_features(*protocols)
    _, evidence = audit.audit_catboost(fold, protocols[1], data, features)
    assert evidence['status'] == 'PASS'
    assert audit.sha(audit.__file__) == REVIEWED_AUDITOR_SHA256
    assert audit.sha(checkpoint) == fingerprints['checkpoint_sha256']
    assert audit.sha(audit.OUT / '生产结果接口绑定.json') == fingerprints['producer_bindings_sha256']
    result = {
        'fingerprints': fingerprints,
        'evidence': evidence,
        'parallel_execution': {
            'worker_script_sha256': audit.sha(__file__),
            'worker_PID': os.getpid(),
            'training_fits': 0,
            'elapsed_seconds': time.perf_counter() - started,
        },
    }
    temporary = path.with_suffix(f'.worker{os.getpid()}.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        # A same-volume hard link publishes the complete file only if it is absent.
        os.link(temporary, path)
    except FileExistsError:
        existing = audit.read_json(path)
        if existing['fingerprints'] != fingerprints or existing['evidence'] != evidence:
            raise ValueError(f'Existing fold replay differs: {path}')
    finally:
        temporary.unlink(missing_ok=True)
    print('CATBOOST_FULL_EXACT_AUDIT_PASS', args.target, args.year, result['parallel_execution'], flush=True)


if __name__ == '__main__':
    main()
