function beijing_render_all_paper_v3
% One native MATLAB rendering batch, only after all actual result gates pass.
% All numerical/statistical producers and previous finished figures are kept.
root='E:/2026论文3/outputs/beijing_optimization_20261117';
forward=loadJson(fullfile(root,'evaluation','independent_evaluation_complete.json'));
blocked=loadJson(fullfile(root,'blocked_interpolation','complete.json'));
evaluation=loadJson(fullfile(root,'blocked_interpolation','evaluation','independent_evaluation_complete.json'));
shap=loadJson(fullfile(root,'retrospective_explanations','complete.json'));
bootstrap=loadJson(fullfile(root,'retrospective_bootstrap','bootstrap_audit.json'));
adapter=loadJson(fullfile(root,'retrospective_bootstrap','selection_adapter_audit.json'));
regime=loadJson(fullfile(root,'retrospective_bootstrap','regime_thresholds','independent_audit.json'));
chemical=loadJson(fullfile(root,'chemical_interaction_sensitivity','independent_audit.json'));
assert(strcmp(forward.status,'passed') && strcmp(blocked.status,'complete'));
assert(strcmp(evaluation.status,'passed') && evaluation.contexts==9 && evaluation.XGBoost_models==45 && evaluation.Ridge_models==15);
assert(strcmp(shap.status,'complete') && shap.n_contexts==7 && shap.full_OOF_statistics);
assert(strcmp(bootstrap.status,'passed') && bootstrap.actual_refits==100 && strcmp(adapter.status,'passed'));
assert(strcmp(regime.status,'passed') && regime.regimes==8 && regime.reference_rows==115891);
assert(strcmp(chemical.status,'passed') && chemical.reference_n==115891 && chemical.new_model_fits==0);
beijing_legacy_figure_display_v3;
beijing_optimization_plot_v2('diagnostic');
beijing_optimization_plot_v2('performance');
beijing_retrospective_plot_v3('all');
beijing_retrospective_bootstrap_plot_v3;
beijing_regime_thresholds_paper_plot_v3('all');
fprintf('ALL_NATIVE_PAPER_FIGURES_RENDERED; independent visual/artifact QA follows.\n');
end

function value=loadJson(path)
assert(isfile(path),'Actual completed/audited input required: %s',path);
value=jsondecode(fileread(path));
end
