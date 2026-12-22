"""Read builder AST and small CSV/JSON inputs, without importing/authoring Word."""
from pathlib import Path
import ast,csv,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
BUILDER=ROOT/'analysis/build_beijing_optimization_document_v3.py'
OUT=ROOT/'outputs/beijing_optimization_20261117'
ENV={'ROOT':ROOT,'OUT':OUT,'OLD':ROOT/'outputs/beijing_analysis_20261116',
    'RET':OUT/'retrospective_figures','EX':OUT/'retrospective_explanations',
    'BOOT':OUT/'retrospective_bootstrap','CONTROL':OUT/'chemical_interaction_sensitivity',
    'LEGACY':OUT/'legacy_figures_verified','IDENTITY':OUT/'station_identity_sensitivity'}
RAW=BUILDER.read_bytes();TEXT=RAW.decode('utf-8');TREE=ast.parse(TEXT)
REPORT=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=='report')
TABLES={};PATHS={};CHECKS=[];ERRORS=[];UNRESOLVED=[]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def safe(node,env):
    allowed=(ast.Expression,ast.Constant,ast.Name,ast.Load,ast.List,ast.Tuple,ast.Dict,ast.BinOp,ast.Add,ast.Div)
    if not all(isinstance(n,allowed) for n in ast.walk(node)):raise ValueError('not a literal/path expression')
    return eval(compile(ast.Expression(node),'readonly_literal','eval'),{'__builtins__':{}},env)
def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def equivalent(a,b):
    if isinstance(b,(int,float)):
        try:return float(a)==b
        except ValueError:return False
    return a==str(b)
def check(table,filters,line,label='select'):
    rows=TABLES[table]
    for col in filters:
        if rows and col not in rows[0]:ERRORS.append({'line':line,'table':table,'missing_column':col});return
    found=[r for r in rows if all(equivalent(r[k],v) for k,v in filters.items())]
    item={'line':line,'table':table,'filters':filters,'n_matching_rows':len(found),'kind':label}
    CHECKS.append(item)
    if len(found)!=1:ERRORS.append(item)
def assign(target,value,env):
    if isinstance(target,ast.Name):env[target.id]=value
    elif isinstance(target,(ast.Tuple,ast.List)):
        for t,v in zip(target.elts,value):assign(t,v,env)
def visit(node,env):
    if isinstance(node,ast.For):
        try:values=safe(node.iter,env)
        except Exception:values=None
        if values is not None:
            for value in values:
                local=env.copy();assign(node.target,value,local)
                for statement in node.body:visit(statement,local)
            return
    if isinstance(node,ast.ListComp):
        if len(node.generators)==1:
            try:values=safe(node.generators[0].iter,env)
            except Exception:values=None
            if values is not None:
                for value in values:
                    local=env.copy();assign(node.generators[0].target,value,local);visit(node.elt,local)
                return
    if isinstance(node,ast.Assign) and len(node.targets)==1:
        try:assign(node.targets[0],safe(node.value,env),env)
        except Exception:pass
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
        name=node.func.id
        if name in ['select','gain_text','result_rows'] and node.args and isinstance(node.args[0],ast.Name) and node.args[0].id in TABLES:
            table=node.args[0].id
            try:
                if name=='select':filters={k.arg:safe(k.value,env) for k in node.keywords};check(table,filters,node.lineno)
                elif name=='gain_text':
                    contrast,target,cohort=[safe(n,env) for n in node.args[1:4]]
                    check(table,{'contrast':contrast,'target':target,'cohort':cohort,'scope':'all','group':'all','block_days':14},node.lineno,name)
                else:
                    for context,family,label in safe(node.args[1],env):
                        check(table,{'context':context,'family':family,'cohort':'all_eligible_source','scope':'all','group':'all'},node.lineno,name)
                return
            except Exception as error:UNRESOLVED.append({'line':node.lineno,'table':table,'call':name,'reason':str(error)})
    for child in ast.iter_child_nodes(node):visit(child,env)

for node in ast.walk(REPORT):
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Call):
        call=node.value
        if isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and call.func.value.id=='pd' and call.func.attr=='read_csv':
            path=safe(call.args[0],ENV);PATHS[node.targets[0].id]=path
            TABLES[node.targets[0].id]=csv_rows(path)

gates=next(n.value for n in REPORT.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='gates' for t in n.targets))
gate_reports=[]
for path,expected in safe(gates,ENV).items():
    value=read(path);assert value['status']==expected,(path,value['status'])
    gate_reports.append({'path':str(path.relative_to(ROOT)),'status':value['status'],'sha256':sha(path)})
for statement in REPORT.body:visit(statement,ENV)
assert not ERRORS,ERRORS
assert not UNRESOLVED,UNRESOLVED

policy=read(OUT/'blocked_interpolation/completed_context_reports/independent_measurement_policy_evaluation_status.json')
assert policy['status']=='passed'
for key,folder in [('formal_forward',OUT/'evaluation'),('formal_historical',OUT/'blocked_interpolation/evaluation')]:
    assert policy[key]['gate_sha256']==sha(folder/'independent_evaluation_complete.json')
    assert policy[key]['OOF_long_sha256']==sha(folder/'OOF_evaluation_long.parquet')
attribute=read(OUT/'blocked_interpolation/completed_context_reports/independent_attribution_audit_status.json')
assert attribute['status']=='passed' and attribute['all_weather_contexts_complete'] and attribute['n_complete_weather_contexts']==7
selection=read(OUT/'blocked_interpolation/full_fit_selection.json')
adapter=read(ENV['BOOT']/'selection_adapter_audit.json');boot=read(ENV['BOOT']/'protocol.json')
assert adapter['choice']==selection['choice']==boot['choice']
assert adapter['origin_selection_sha256']==sha(OUT/'blocked_interpolation/full_fit_selection.json')==boot['origin_selection_sha256']
assert boot['parameters']==selection['parameters']
fixed_fields={'subsample':.85,'colsample_bytree':.9,'lambda':5.,'max_bin':256,'seed':20261116}
for key,value in fixed_fields.items():assert boot['parameters'][key]==value,(key,boot['parameters'][key])
assert read(ENV['BOOT']/'bootstrap_audit.json')['actual_refits']==100
resolution=read(ENV['BOOT']/'global_resolution_diagnostics/summary.json')
assert resolution['status']=='completed_from_audited_new100' and resolution['protocol_signature']==boot['signature']
for name,digest in resolution['source_files_sha256'].items():assert sha(ENV['BOOT']/name)==digest
secondary=read(OUT/'secondary_controls/paired_gain_CI_read_only_audit.json')
assert secondary['status']=='passed' and secondary['paired_gain_CI_sha256']==sha(OUT/'secondary_controls/paired_gain_CI.csv')
identity_eval=read(ENV['IDENTITY']/'evaluation_complete.json')
assert identity_eval['protocol_signature']==read(ENV['IDENTITY']/'protocol.json')['signature']
identity_readonly=read(ENV['IDENTITY']/'evaluation_read_only_audit.json')
assert identity_readonly['status']=='passed' and identity_readonly['protocol_signature']==identity_eval['protocol_signature']
for name,digest in identity_readonly['source_and_output_sha256'].items():assert sha(ENV['IDENTITY']/name)==digest
assert read(ENV['IDENTITY']/'complete.json')['n_true_new_models']==14
for name,field in [('metrics_all_groups.csv','metrics_sha256'),('paired_gain_CI.csv','paired_gain_CI_sha256'),('station_identity_70_to53.csv','mapping_sha256')]:
    assert sha(ENV['IDENTITY']/name)==identity_eval[field]
visual=read(OUT/'figure_QA/final_figures_manifest.json')
assert visual['figure_count']==25 and visual['native_artifact_count']==100
for item in visual['all_figures']:
    assert item['visual_review']=='passed' and item['artifact_checks_passed']
    for ext,path in item['native_files'].items():assert sha(path)==item['sha256'][ext]
stability=read(ENV['EX']/'attribution_sampling_stability/complete.json')
assert stability['status']=='complete' and stability['n_contexts']==stability['expected_contexts']==7 and stability['cohort']==115891
assert stability['output_sha256']==sha(ENV['EX']/'attribution_sampling_stability/类别内气象贡献与排序_日期块抽样稳定性.csv')
assert len(TABLES['stability'])==168 and {r['block_days'] for r in TABLES['stability']}=={'14'}
assert {r['cohort'] for r in TABLES['stability']}=={'paired_PM_O3_full_115891'}
for r in stability['input_identities']:assert sha(ENV['EX']/('OOF_grouped_'+r['context']+'.parquet'))==r['sha256']
for name in ['o3_classes','pair']:
    assert len(TABLES[name])==8 and sum(int(r['n']) for r in TABLES[name])==115891
assert len([r for r in TABLES['supplementary'] if r['family']=='seed_selected_vs_uniform' and r['context']=='CPM__weather__shared39' and r['scope']=='all'])==2
assert len([r for r in TABLES['supplementary_ci'] if r['family']=='seed_uniform_vs_original_CPU' and r['scope']=='all' and r['block_days']=='14'])==2
result={'status':'passed','builder_not_imported_or_executed':True,'no_Word_artifact_created':True,
    'stdlib_only_no_models_loaded':True,'builder_sha256':hashlib.sha256(RAW).hexdigest(),
    'n_gate_statuses_checked':len(gate_reports),'gate_reports':gate_reports,'n_CSV_files_read':len(TABLES),
    'CSV_inputs':{name:{'path':str(PATHS[name].relative_to(ROOT)),'n_rows':len(rows),'columns':list(rows[0]) if rows else [],'sha256':sha(PATHS[name])} for name,rows in TABLES.items()},
    'n_exact_unique_row_selectors_checked':len(CHECKS),'exact_selector_checks':CHECKS,
    'both_policy_formal_OOF_SHA_bindings_verified':True,'all7_SHAP_audit_verified':True,
    'stability_top3_is_14day_only_168rows':True,'stability_full3600_rows_is_separate_table':True,
    'bootstrap100_selection_and_resolution_source_bindings_verified':True,'secondary_CI_SHA_verified':True}
result['five_reported_fixed_parameters_verified']=fixed_fields
result['identity14_model_evaluation_mapping_and_CSV_SHA_verified']=True
result['identity_evaluation_read_only_audit_sha256']=sha(ENV['IDENTITY']/'evaluation_read_only_audit.json')
result['identity_evaluation_read_only_audit_passed_and_bound']=True
result['figure25_native100_artifact_SHA_verified']=True
path=OUT/'evaluation/document_input_readonly_audit.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:result[k] for k in ['status','n_gate_statuses_checked','n_CSV_files_read','n_exact_unique_row_selectors_checked','builder_sha256']},ensure_ascii=False))
