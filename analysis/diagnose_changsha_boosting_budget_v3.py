"""Read sealed main-fold learning curves and retain prespecified budget flags.

Descriptive curve diagnostics only: no fitting, extra rounds or outer scoring.
"""
import argparse
import os

for option in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(option, '1')

import numpy as np
import pandas as pd

import evaluate_changsha_optimization_v3 as core
from evaluate_changsha_dual_targets_v2 import sha, read_json, save_json, save_csv


def run(partial=False):
    protocol = core.freeze_bindings()[0][0]
    completed = [(kind, folder, name) for kind, folder, name in core.descriptors()
                 if kind == 'main' and (folder/name).exists()]
    if len(completed) != 14 and not partial:
        raise RuntimeError('Final main budget appendix waits for all14 sealed folds.')
    records, fingerprints = [], []
    for _, folder, checkpoint in completed:
        core.validate_seal(folder, folder/checkpoint, protocol['signature'])
        info = read_json(folder/'模型与训练参数.json')
        curves = core.csv(folder/'全部候选完整学习曲线.csv.gz')
        budget = int(curves.budget.max())
        curves = curves[curves.budget.eq(budget)]
        options = []
        for candidate in protocol['candidate_catalog']:
            candidate_curve = curves[curves.candidate_id.eq(candidate['candidate_id'])]
            expected = [0] if candidate['family'] == 'ridge' else list(range(1, budget+1))
            if candidate_curve['round'].tolist() != expected:
                raise AssertionError('Candidate curve round universe differs.')
            for selector in ['pooled', *core.SEASONS]:
                mean = (candidate_curve[f'inner1_{selector}_RMSE'].to_numpy() +
                        candidate_curve[f'inner2_{selector}_RMSE'].to_numpy())/2
                core.close(mean, candidate_curve[f'mean_{selector}_RMSE'], 2e-8)
                index = int(mean.argmin())
                options.append({**candidate, 'selector': selector,
                                'rounds': int(candidate_curve.iloc[index]['round']),
                                'score': float(mean[index])})
        routes = [('global', 'pooled', None, None)]
        routes += [('season_gate', season, None, None) for season in core.SEASONS]
        routes += [('direct', 'pooled', 'direct', None), ('hybrid', 'pooled', 'hybrid', None),
                   ('xgb_expanding', 'pooled', 'direct', 'expanding'),
                   ('trend_ridge', 'pooled', 'ridge', None)]
        for route, selector, family, policy in routes:
            choices = [r for r in options if r['selector'] == selector and
                       (family is None or r['family'] == family) and
                       (policy is None or r['policy'] == policy)]
            winner = min(choices, key=lambda r: (r['score'], r['candidate_order']))
            saved = info['selection'][route][selector] if route == 'season_gate' else info['selection'][route]
            unresolved = winner['family'] != 'ridge' and winner['rounds'] > budget-50
            if (winner['candidate_id'] != saved['candidate_id'] or winner['rounds'] != saved['rounds'] or
                    unresolved != bool(saved['round_budget_unresolved'])):
                raise AssertionError('Independent route/last50 budget flag differs.')
            core.close([winner['score']], [saved['mean_inner_RMSE']], 2e-7)
            row = {'target': info['target'], 'outer_year': info['outer_year'], 'route': route,
                   'selector': selector, 'candidate_id': winner['candidate_id'], 'family': winner['family'],
                   'policy': winner['policy'], 'final_budget': budget, 'selected_round': winner['rounds'],
                   'mean_inner_RMSE_at_selected': winner['score'],
                   'budget_unresolved': unresolved, 'last50_definition': 'selected_round > final_budget-50'}
            if winner['family'] != 'ridge':
                curve = curves[curves.candidate_id.eq(winner['candidate_id'])].set_index('round')
                entry = budget-100
                last = curve.loc[entry+1:budget]
                if len(last) != 100:
                    raise AssertionError('Last100 round window differs.')
                row['last100_entry_round'] = entry
                for label in ['inner1', 'inner2', 'mean']:
                    field = f'{label}_{selector}_RMSE'
                    entry_value = float(curve.loc[entry, field])
                    end_value = float(curve.loc[budget, field])
                    old_best = float(curve.loc[:entry, field].min())
                    last_best = float(last[field].min())
                    row[label+'_RMSE_at_entry'] = entry_value
                    row[label+'_RMSE_at_final_budget'] = end_value
                    row[label+'_last100_endpoint_reduction'] = entry_value-end_value
                    row[label+'_best_before_last100'] = old_best
                    row[label+'_best_in_last100'] = last_best
                    row[label+'_last100_best_improvement'] = old_best-last_best
                    row[label+'_last100_best_improvement_percent'] = 100*(old_best-last_best)/old_best
                    row[label+'_last100_descriptive_slope_per100'] = float(
                        np.polyfit(last.index.to_numpy(dtype=float)-entry, last[field].to_numpy(dtype=float), 1)[0]*100)
            records.append(row)
        fingerprints.append({'target': info['target'], 'outer_year': info['outer_year'],
                             'checkpoint_sha256': sha(folder/checkpoint),
                             'curve_sha256': sha(folder/'全部候选完整学习曲线.csv.gz')})
    result = pd.DataFrame(records)
    output = core.OUT/'主模型预算与最后100轮曲线诊断_v3.csv'
    save_csv(result, output)
    save_json({'status': 'complete' if len(completed) == 14 else 'sealed_fold_partial_diagnostic',
               'sealed_main_folds': len(completed), 'diagnostic_rows': len(result),
               'script_sha256': sha(__file__), 'main_protocol_sha256': sha(core.MAIN/'运行协议.json'),
               'core_evaluator_unchanged_sha256': sha(core.__file__), 'folds': fingerprints,
               'budget_unresolved_scopes': result[result.budget_unresolved].to_dict('records'),
               'rule': 'Prespecified last50 flag retained. Last100 slopes and improvements describe correlated learning-curve points; no independent-observation significance test.',
               'no_training_no_extra_rounds_no_outer_scores': True, 'output_sha256': sha(output)},
              core.OUT/'主模型预算诊断元数据_v3.json')
    print('SEALED_MAIN_BUDGET_DIAGNOSTIC', len(completed), len(result), int(result.budget_unresolved.sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    run(args.partial)
