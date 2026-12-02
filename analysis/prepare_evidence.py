"""Build manuscript tables and figures from saved results, without fitting models.

Run from any directory. All experiment inputs are read-only; outputs stay here.
"""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "runs/revision"
CLASSES = ["Incorporate", "Extend", "Based on", "Negate", "Criticize", "Contrast", "Compare", "Discuss"]
MODELS = ["scibert", "concat_ccro", "gated_ccro", "gated_lexical"]
NAMES = dict(zip(MODELS, ["SciBERT", "CCRO concatenation", "Gated CCRO", "Gated lexical"]))
INPUTS = {}

def read_json(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding="utf-8"))

def read_csv(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)

def esc(value):
    return str(value).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")

def table(filename, header, rows, spec=None):
    spec = spec or ("l" + "r" * (len(header)-1))
    text = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    text += [" & ".join(map(str, row)) + r" \\" for row in rows]
    text += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tables" / filename).write_text("\n".join(text)+"\n", encoding="utf-8")

for directory in ["tables", "figures", "evidence"]:
    (HERE / directory).mkdir(exist_ok=True)
primary = read_json(RUNS / "final_report/report.json")
assert primary["confirmatory_complete"] and set(primary["fold_counts"].values()) == {10}
folds = read_csv(RUNS / "final_report/fold_metrics.csv")
assert len(folds) == 40 and folds.suite_signature.nunique() == 1
assert folds.suite_signature.iloc[0] == primary["suite_signature"]
frame = read_csv(ROOT / "data/processed/experiment_dataset.csv")
raw = read_csv(ROOT / "data/raw/citation_consensus.csv")
manifest = read_json(ROOT / "data/processed/experiment_dataset.manifest.json")
profiles = read_json(RUNS / "exploratory_citation_profiles/report.json")
attr = read_json(RUNS / "exploratory_verified_attributions/report.json")
ensemble = read_json(RUNS / "exploratory_seed_ensemble_ccro/report.json")
probe = read_json(RUNS / "development/frozen_encoder_probe/report.json")
classwise = read_json(RUNS / "exploratory_classwise/report.json")
annotation = read_json(ROOT / "docs/annotation_provenance_author_statement.json")
preflight = read_json(RUNS / "preflight.json")
per_class = read_csv(RUNS / "final_report/per_class_metrics.csv").set_index("condition")
counts = frame.CCRO_Class.value_counts()
definitions = read_csv(ROOT / "resources/ccro/ontology_mapping.csv").set_index("CCRO_Class")
cross=pd.crosstab(raw.Sentiment,raw.CCRO_Class).reindex(index=["p","n","o"],columns=CLASSES,fill_value=0)
alignment_groups={"p":["Incorporate","Extend","Based on"],"n":["Negate","Criticize"],"o":["Discuss","Compare","Contrast"]}
aligned=sum(int(cross.loc[s,classes].sum()) for s,classes in alignment_groups.items())
alignment={"source_records":len(raw),"aligned_records":aligned,"aligned_fraction":aligned/len(raw),"source_sentiment_counts":raw.Sentiment.value_counts().to_dict(),"contingency":{s:{c:int(cross.loc[s,c]) for c in CLASSES} for s in ["p","n","o"]},"interpretation":"Exact empirical class-to-sentiment alignment. This does not establish how labels were produced or verify annotation independence. Authors report independent expert annotation and joint resolution, but no original independent labels or final-file assembly records are available."}
(HERE / "evidence/source_label_alignment.json").write_text(json.dumps(alignment,indent=2)+"\n",encoding="utf-8")
table("source_alignment.tex",["Source sentiment"]+[esc(c) for c in CLASSES]+["Total"],[[name]+[int(cross.loc[s,c]) for c in CLASSES]+[int(cross.loc[s].sum())] for s,name in [("p","Positive"),("n","Negative"),("o","Objective")]],"l"+"r"*9)

table("dataset.tex", ["Class", "Instances", "Share (\\%)", "Rules"], [
    [esc(c), counts[c], f"{100*counts[c]/len(frame):.2f}", preflight["dictionary"]["class_rule_counts"][c]] for c in CLASSES])
table("primary.tex", ["Condition", "Macro-F1", "Weighted-F1", "Accuracy"], [
    [NAMES[m]] + [f"{100*folds.loc[folds.condition==m,k].mean():.2f} $\\pm$ {100*folds.loc[folds.condition==m,k].std(ddof=1):.2f}" for k in ["macro_f1","weighted_f1","accuracy"]] for m in MODELS])
comparisons = primary["primary_comparisons"]
rows=[]
for x in comparisons:
    control=x["comparison"].split(" vs ")[1]
    lo,hi=x["confidence_interval_95"]
    rows.append([NAMES[control],f"{100*x['mean_difference']:+.2f}",f"[{100*lo:+.2f}, {100*hi:+.2f}]",f"{x['p_value_two_sided']:.3f}",f"{x['holm_adjusted_p']:.3f}",f"{x['cohen_dz']:.2f}"])
table("comparisons.tex", ["Comparator", r"$\Delta$ (pp)", "95\\% CI (pp)", "$p$", "$p_{\\rm Holm}$", "$d_z$"], rows)
table("per_class.tex", ["Class", "SciBERT", "Concat.", "Gated CCRO", "Lexical"], [
    [esc(c)] + [f"{100*per_class.loc[m,c.lower().replace(' ','_')+'_f1_mean']:.2f}" for m in MODELS] for c in CLASSES])
for model in MODELS:
    rows=[]
    for c in CLASSES:
        key=c.lower().replace(" ","_")
        rows.append([esc(c),counts[c]]+[f"{100*per_class.loc[model,key+'_'+metric+'_mean']:.2f} $\\pm$ {100*per_class.loc[model,key+'_'+metric+'_std']:.2f}" for metric in ["precision","recall","f1"]])
    table("detail_"+model+".tex",["Class","Support","Precision","Recall","F1"],rows)

def estimator(m,soft=False):
    return profiles["summaries"][m]["estimators"]["uncalibrated_probability_sums" if soft else "hard_prediction_counts"]
rows=[]
for m in MODELS:
    e=estimator(m)
    rows.append([NAMES[m]]+[f"{100*e['paper_profiles_by_support_threshold'][str(t)]['mean_paper_total_variation']:.2f}" for t in [5,10,20]]+[f"{100*estimator(m,True)['paper_profiles_by_support_threshold']['10']['mean_paper_total_variation']:.2f}"])
table("profiles.tex",["Condition",r"$n_p\geq5$",r"$n_p\geq10$",r"$n_p\geq20$","Soft, $n_p\\geq10$"],rows)
rows=[]
for c in CLASSES:
    v=estimator("gated_ccro")["corpus_class_bias"][c]
    lo,hi=v["conditional_sampling_interval_95_pp"]
    rows.append([esc(c),v["reference_count"],f"{v['mean_predicted_count']:.1f}",f"{v['relative_count_bias_percent']:+.1f}",f"{v['mean_share_bias_percentage_points']:+.2f}",f"[{lo:+.2f}, {hi:+.2f}]"])
table("count_bias.tex",["Class","Ref.","Pred.","Bias (\\%)","Share (pp)","95\\% CI (pp)"],rows)
table("ranking.tex",["Class","SciBERT","Concat.","Gated CCRO","Lexical"],[
    [esc(c)]+[f"{np.mean([v['spearman_rho'] for v in estimator(m)['intent_count_ranking_diagnostics_main_cohort'][c]['repeats']]):.3f}" for m in MODELS] for c in CLASSES])
for control in MODELS[:2]+["gated_lexical"]:
    rows=[]
    for v in classwise["results"]:
        if v["comparison"] != "gated_ccro vs "+control:
            continue
        lo,hi=v["confidence_interval_95"]
        rows.append([esc(v["class"]),f"{100*v['mean_difference']:+.2f}",f"[{100*lo:+.2f}, {100*hi:+.2f}]",f"{v['p_value_two_sided']:.3f}",f"{v['holm_adjusted_p_all_24']:.3f}",f"{v['cohen_dz']:.2f}"])
    assert len(rows)==8
    table("classwise_vs_"+control+".tex",["Class",r"$\Delta$ (pp)","95\\% CI (pp)","$p$","$p_{\\rm Holm}$","$d_z$"],rows)
table("ensemble.tex",["Condition","Mean repeat pooled F1","Ensemble pooled F1"],[
    [NAMES[m],f"{100*ensemble['results'][m]['mean_single_repeat_pooled_macro_f1']:.2f}",f"{100*ensemble['results'][m]['ensemble_pooled_metrics']['macro_f1']:.2f}"] for m in MODELS])
table("repeat_disagreement.tex",["Condition","Between-repetition disagreement (\\%)"],[[NAMES[m],f"{100*ensemble['results'][m]['between_repeat_prediction_disagreement']:.2f}"] for m in MODELS])
packet=read_json(RUNS / "exploratory_citation_profiles/qualitative_cases.json")
case_rows=[]
for correct,covered in [(True,True),(False,True),(True,False),(False,False)]:
    candidates=[c for c in packet["cases"] if c["correct"]==correct and bool(c["trigger_hits"])==covered]
    c=sorted(candidates,key=lambda c:c["example_id"])[0]
    snippet=" ".join(c["citation_text"].split())[:100]
    hits=c["trigger_hits"][:2]
    hit_text="; ".join(h["trigger_id"]+": "+h["matched_text"] for h in hits) if hits else "No direct trigger"
    if len(c["trigger_hits"])>2: hit_text+="; further hits in packet"
    case_rows.append([esc(snippet)+r"\ldots",esc(c["reference_class"])+r" $\to$ "+esc(c["gated_ccro_prediction"]),esc(hit_text)])
table("diagnostic_cases.tex",["Citation excerpt","Reference $\\to$ prediction","Observed trigger evidence"],case_rows,r"p{.40\linewidth}p{.23\linewidth}p{.28\linewidth}")
table("probe.tex",["Condition","Macro-F1","Weighted-F1","Accuracy"],[
    [name]+[f"{100*probe['summary'][key][metric]:.2f}" for metric in ["macro_f1","weighted_f1","accuracy"]] for key,name in [("frozen_text","Frozen text"),("frozen_text_ccro","Frozen text + CCRO"),("frozen_text_lexical","Frozen text + lexical")]])
split_rows=read_csv(ROOT / "data/splits/outer_inner_splits.csv")
partition_counts=split_rows.groupby(["seed","outer_fold","partition"]).size()
table("partitions.tex",["Seed","Fold","Inner train","Inner validation","Outer test"],[
    [s,f]+[int(partition_counts.loc[s,f,p]) for p in ["train","validation","test"]] for s in [42,123] for f in range(1,6)])

completion=[]
for row in folds.itertuples():
    c=read_json(RUNS / f"confirmatory/{row.condition}/seed-{row.seed}/fold-{row.fold}/complete.json")
    assert not c["test_used_for_selection"] and not c["validation_resampled"]
    assert c["suite_signature"]==primary["suite_signature"]
    completion.append(c)
fold_detail=[]
losses=[]
for seed in [42,123]:
    for fold in range(1,6):
        pilot=read_json(RUNS / f"development/nested_loss_pilot/seed-{seed}/fold-{fold}/result.json")
        assert not pilot["outer_test_evaluated"]
        loss=pilot["selected_loss"]
        matching=[x for x in completion if x["seed"]==seed and x["fold"]==fold]
        assert all(c["loss"]==loss for c in matching)
        losses.append({"seed":seed,"fold":fold,"loss":loss})
        sizes=folds.loc[(folds.seed==seed)&(folds.fold==fold)].iloc[0]
        fold_detail.append([seed,fold,esc(loss),int(sizes.outer_train_size),int(sizes.outer_test_size)]+[next(c["selected_epoch"] for c in matching if c["condition"]==m) for m in MODELS])
table("fold_selection.tex",["Seed","Fold","Loss","Train","Test","A","B","C","D"],fold_detail,"rrlrrrrrr")
table("fold_metrics.tex",["Seed","Fold","A","B","C","D"],[
    [s,f]+[f"{100*folds.loc[(folds.seed==s)&(folds.fold==f)&(folds.condition==m),'macro_f1'].iloc[0]:.2f}" for m in MODELS] for s in [42,123] for f in range(1,6)])
table("seed_metrics.tex",["Condition","Seed 42","Seed 123"],[
    [NAMES[m]]+[f"{100*folds.loc[(folds.condition==m)&(folds.seed==s),'macro_f1'].mean():.2f}" for s in [42,123]] for m in MODELS])
interventions=[]
for m in MODELS[1:]:
    vals=[read_json(RUNS / f"confirmatory/{m}/seed-{s}/fold-{f}/explicit_interventions.json") for s in [42,123] for f in range(1,6)]
    interventions.append({"condition":m,**{k:float(np.mean([v[k] for v in vals])) for k in ["macro_f1_delta_zero","macro_f1_delta_permutation","prediction_flip_rate_zero","prediction_flip_rate_permutation"]}})
table("interventions.tex",["Condition",r"$\Delta_0$ (pp)",r"$\Delta_\pi$ (pp)","Flip$_0$ (\\%)","Flip$_\\pi$ (\\%)"],[
    [NAMES[v["condition"]]]+[f"{100*v[k]:+.3f}" if k.startswith("macro") else f"{100*v[k]:.3f}" for k in ["macro_f1_delta_zero","macro_f1_delta_permutation","prediction_flip_rate_zero","prediction_flip_rate_permutation"]] for v in interventions])
table("runtime.tex",["Condition","Mean fold (min)","Range (min)","Total (h)"],[
    [NAMES[m],f"{folds.loc[folds.condition==m,'runtime_seconds'].mean()/60:.1f}",f"{folds.loc[folds.condition==m,'runtime_seconds'].min()/60:.1f}--{folds.loc[folds.condition==m,'runtime_seconds'].max()/60:.1f}",f"{folds.loc[folds.condition==m,'runtime_seconds'].sum()/3600:.2f}"] for m in MODELS])

shutil.copyfile(RUNS / "final_report/fold_metrics.csv",HERE / "evidence/fold_metrics.csv")
shutil.copyfile(RUNS / "exploratory_citation_profiles/qualitative_cases.json",HERE / "evidence/qualitative_cases.json")
shutil.copyfile(RUNS / "exploratory_citation_profiles/qualitative_cases.txt",HERE / "evidence/qualitative_cases.txt")
for source,name in [(RUNS / "final_report/report.json","primary_report.json"),(RUNS / "exploratory_classwise/report.json","classwise_report.json"),(RUNS / "exploratory_citation_profiles/report.json","citation_profile_report.json"),(RUNS / "exploratory_verified_attributions/report.json","verified_attributions_report.json"),(RUNS / "development/frozen_encoder_probe/report.json","frozen_probe_report.json"),(RUNS / "exploratory_seed_ensemble_ccro/report.json","ensemble_report.json"),(ROOT / "docs/annotation_provenance_author_statement.json","annotation_statement.json")]:
    shutil.copyfile(source,HERE / "evidence" / name)
summary={"suite_signature":primary["suite_signature"],"instances":len(frame),"dataset":manifest,"cohorts":profiles["cohorts"],"model_results":{m:{k:{"mean":float(folds.loc[folds.condition==m,k].mean()),"sd":float(folds.loc[folds.condition==m,k].std())} for k in ["macro_f1","weighted_f1","accuracy"]} for m in MODELS},"loss_selections":losses,"interventions":interventions,"confirmed_folds":40,"attribution_completeness_failures":attr["failed_completeness_instances"],"annotation_agreement_available":False,"original_experiment_files_changed":False}
(HERE / "evidence/manuscript_numbers.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
(HERE / "evidence/input_hashes.json").write_text(json.dumps(INPUTS,indent=2,sort_keys=True)+"\n",encoding="utf-8")
from create_publication_figures import main as create_figures
create_figures()
print(json.dumps(summary,indent=2))
