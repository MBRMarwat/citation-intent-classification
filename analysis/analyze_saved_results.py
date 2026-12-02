"""Retrospective descriptive audit: saved outputs only; no model forward or training."""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"evidence/retrospective"
MODELS=["scibert","concat_ccro","gated_ccro","gated_lexical"]
CLASSES=["Incorporate","Extend","Based on","Negate","Criticize","Contrast","Compare","Discuss"]
SEEDS=[42,123]
HASHES={}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p); HASHES[str(p.relative_to(ROOT)).replace("\\","/")]=sha(p); return p
def read_json(p): return json.loads(track(p).read_text(encoding="utf-8"))
def csv(p,**kwargs): return pd.read_csv(track(p),**kwargs)
def write_csv(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False,float_format="%.17g",lineterminator="\n")
def metric(y,p):
    return {"macro_f1_percent":100*float(f1_score(y,p,labels=range(8),average="macro",zero_division=0)),
            "accuracy_percent":100*float(accuracy_score(y,p))}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan={"date":"2026-11-28","type":"post_hoc_descriptive_audit_of_existing_outputs",
          "new_training":False,"new_model_forward_passes":False,"new_annotations":False,
          "new_ablation_or_quantification_fits":False,"new_significance_tests":False,
          "repetitions":"Each source instance appears once in each of two held-out repetitions; repetitions are not independent corpora.",
          "confusion":"Mean of the two repetition-specific count matrices, normalized by reference rows or predicted columns.",
          "coverage":"Direct rule hits, not polarity-propagated activations; identical CCRO-defined strata for all models.",
          "profiles":"Per-paper TV averaged across repetitions before distribution summaries; mean repetition-level pooled TV for matched-cohort aggregation comparison.",
          "cases":"101-paper cohort; select smallest, middle-ranked and largest gated-CCRO mean TV, ties by target identifier; show all models.",
          "zeroing":"Recover integer true-positive counts from saved recall/support and flip counts from saved rates. Individual zeroed decisions are unavailable.",
          "complexity":"Read tensor shapes on the meta device from four saved checkpoints; no model instantiation or prediction.",
          "script_sha256":sha(__file__)}
    (OUT/"analysis_plan.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf-8")
    primary=read_json(ROOT/"runs/revision/final_report/report.json")
    assert sha(ROOT/"runs/revision/final_report/report.json")=="83d1b03cc1cf8b77172c45474cf6058221468e1fba2f50f3857926c17b541e45"
    frame=csv(ROOT/"data/processed/experiment_dataset.csv",dtype={"example_id":str})
    splits=csv(ROOT/"data/splits/outer_inner_splits.csv",dtype={"example_id":str})
    folds=csv(ROOT/"runs/revision/final_report/fold_metrics.csv")
    y=frame.CCRO_Class.map(dict(zip(CLASSES,range(8)))).to_numpy(dtype=int)
    n=len(y); assert n==8734 and frame.example_id.is_unique
    ids=frame.example_id.to_numpy(); direct=np.full((2,n,8),-1,dtype=np.int8)
    preds={m:np.full((2,n),-1,dtype=int) for m in MODELS}
    confusion={}; zero_rows=[]; zero_fold_rows=[]; complexity=[]
    for m in MODELS:
        full_tp=np.zeros(8,dtype=int); zero_tp=np.zeros(8,dtype=int); flip_total=0
        for r,seed in enumerate(SEEDS):
            seen=np.zeros(n,dtype=int)
            for fold in range(1,6):
                d=ROOT/f"runs/revision/confirmatory/{m}/seed-{seed}/fold-{fold}"
                c=read_json(d/"complete.json")
                assert c["suite_signature"]==primary["suite_signature"] and not c["test_used_for_selection"]
                def artifact(name):
                    p=track(d/name); assert sha(p)==c["artifact_sha256"][name],p; return p
                with np.load(artifact("logits.npz"),allow_pickle=False) as a:
                    ix=a["example_indices"].copy(); logits=a["logits"].copy()
                    assert np.array_equal(a["labels"],y[ix]) and np.isfinite(logits).all()
                    if m=="gated_ccro": features=a["explicit_features"].copy()
                test_ids=set(splits.loc[(splits.seed==seed)&(splits.outer_fold==fold)&(splits.partition=="test"),"example_id"])
                assert set(ids[ix])==test_ids and len(ix)==len(test_ids)
                p=logits.argmax(1); preds[m][r,ix]=p; seen[ix]+=1
                saved=pd.read_csv(artifact("predictions.csv"),dtype={"example_id":str})
                assert np.array_equal(saved.example_id.to_numpy(),ids[ix])
                assert np.array_equal(saved.predicted_class.map(dict(zip(CLASSES,range(8)))).to_numpy(),p)
                assert abs(metric(y[ix],p)["macro_f1_percent"]/100-c["metrics"]["macro_f1"])<1e-12
                if m=="gated_ccro":
                    audit=pd.read_csv(artifact("trigger_audit.csv"),dtype={"example_id":str}).set_index("example_id")
                    b=np.zeros((len(ix),8),dtype=np.int8)
                    for j,idx in enumerate(ix):
                        for hit in json.loads(audit.loc[ids[idx],"trigger_hits"]): b[j,CLASSES.index(hit["class"])]=1
                    assert np.array_equal(features>=1,b.astype(bool))
                    direct[r,ix]=b
                if m!="scibert":
                    z=json.loads(artifact("explicit_interventions.json").read_text())
                    flipped=z["prediction_flip_rate_zero"]*len(ix)
                    assert abs(flipped-round(flipped))<1e-8
                    flip_total+=round(flipped)
                    tf=np.array([round(c["metrics"]["per_class"][cl]["recall"]*c["metrics"]["per_class"][cl]["support"]) for cl in CLASSES])
                    tz=np.array([round(z["zero_explicit"]["per_class"][cl]["recall"]*z["zero_explicit"]["per_class"][cl]["support"]) for cl in CLASSES])
                    np.testing.assert_array_equal(tf,np.diag(confusion_matrix(y[ix],p,labels=range(8))))
                    assert abs(tz.sum()-z["zero_explicit"]["accuracy"]*len(ix))<1e-8
                    full_tp+=tf; zero_tp+=tz
                    zero_fold_rows.append({"condition":m,"seed":seed,"fold":fold,"evaluations":len(ix),"changed_predictions":round(flipped),"full_correct":int(tf.sum()),"zero_correct":int(tz.sum()),"full_minus_zero_correct":int((tf-tz).sum())})
            assert (seen==1).all() and (preds[m][r]>=0).all()
        cm=np.mean([confusion_matrix(y,p,labels=range(8)) for p in preds[m]],axis=0)
        assert cm.sum()==n and np.array_equal(cm.sum(1),np.bincount(y,minlength=8))
        confusion[m]=cm
        if m!="scibert":
            for j,cl in enumerate(CLASSES):
                zero_rows.append({"condition":m,"class":cl,"full_true_positive_evaluations":int(full_tp[j]),"zero_true_positive_evaluations":int(zero_tp[j]),"full_minus_zero_correct_evaluations":int(full_tp[j]-zero_tp[j])})
            zero_rows.append({"condition":m,"class":"ALL","full_true_positive_evaluations":int(full_tp.sum()),"zero_true_positive_evaluations":int(zero_tp.sum()),"full_minus_zero_correct_evaluations":int((full_tp-zero_tp).sum()),"changed_predictions":flip_total,"evaluations":2*n,"pooled_flip_percent":100*flip_total/(2*n)})
        # Only tensor shapes are read: no encoder is instantiated or evaluated.
        import torch
        d=ROOT/f"runs/revision/confirmatory/{m}/seed-42/fold-1"
        c=read_json(d/"complete.json"); checkpoint=track(d/"model.pt")
        assert sha(checkpoint)==c["artifact_sha256"]["model.pt"]
        state=torch.load(str(checkpoint),map_location="meta",weights_only=True,mmap=True)
        fp={k:t.numel() for k,t in state.items() if t.is_floating_point()}
        total=sum(fp.values()); enc=sum(v for k,v in fp.items() if k.startswith("encoder."))
        complexity.append({"condition":m,"total_parameters":total,"encoder_parameters":enc,"nonencoder_parameters":total-enc,"mean_fold_runtime_minutes":float(folds.loc[folds.condition==m,"runtime_seconds"].mean()/60),"mean_fold_macro_f1_percent":float(folds.loc[folds.condition==m,"macro_f1"].mean()*100)})
        del state
    assert np.array_equal(direct[0],direct[1]) and (direct>=0).all()
    b=direct[0]; covered=b.any(1); support=np.bincount(y,minlength=8)
    assert covered.sum()==2460
    coverage=[]; strata=[]; strata_support=[]
    for j,cl in enumerate(CLASSES):
        mask=y==j; cov=int((covered&mask).sum()); match=int((b[:,j].astype(bool)&mask).sum())
        coverage.append({"class":cl,"instances":int(mask.sum()),"any_direct_trigger":cov,"any_coverage_percent":100*cov/mask.sum(),"matching_reference_trigger":match,"matching_coverage_percent":100*match/mask.sum()})
    for name,mask in [("covered",covered),("uncovered",~covered)]:
        for j,cl in enumerate(CLASSES): strata_support.append({"stratum":name,"class":cl,"support":int(((y==j)&mask).sum())})
        for m in MODELS:
            mm=[metric(y[mask],p[mask]) for p in preds[m]]
            strata.append({"condition":m,"stratum":name,"instances":int(mask.sum()),**{k:float(np.mean([v[k] for v in mm])) for k in mm[0]}})
    write_csv("dictionary_coverage",coverage); write_csv("coverage_strata_performance",strata); write_csv("coverage_strata_support",strata_support)
    cmrows=[]; decomposition=[]; critical=[]; sources=[]
    for m,cm in confusion.items():
        pred_counts=cm.sum(0); tp=np.diag(cm); fp=pred_counts-tp; fn=support-tp
        for j,cl in enumerate(CLASSES):
            assert abs(pred_counts[j]-support[j]-(fp[j]-fn[j]))<1e-12
            decomposition.append({"condition":m,"class":cl,"reference_count":int(support[j]),"mean_predicted_count":pred_counts[j],"mean_TP":tp[j],"mean_FP":fp[j],"mean_FN":fn[j],"net_count_bias":fp[j]-fn[j],"relative_count_bias_percent":100*(pred_counts[j]/support[j]-1)})
            for k,target in enumerate(CLASSES):
                cmrows.append({"condition":m,"reference_class":cl,"predicted_class":target,"mean_count":cm[j,k],"row_percent":100*cm[j,k]/support[j],"column_percent":100*cm[j,k]/pred_counts[k] if pred_counts[k] else np.nan})
        for k in [3,4]:
            for j in range(8):
                if j!=k: sources.append({"condition":m,"predicted_class":CLASSES[k],"reference_class":CLASSES[j],"mean_false_positives":cm[j,k],"share_of_class_false_positives_percent":100*cm[j,k]/fp[k]})
        ix=[3,4]; ref=support[ix].sum(); pred=pred_counts[ix].sum()
        critical.append({"condition":m,"reference_negate_criticize":int(ref),"mean_predicted_negate_criticize":pred,"relative_count_bias_percent":100*(pred/ref-1)})
    write_csv("confusion_matrices",cmrows); write_csv("count_decomposition",decomposition); write_csv("false_positive_sources",sources); write_csv("combined_critical_counts",critical)
    write_csv("zeroing_net_correctness",zero_rows); write_csv("zeroing_by_fold",zero_fold_rows); write_csv("model_complexity",complexity)
    # Reconstruct each paper's counts and compare with the previously saved audit.
    paper=read_json(ROOT/"runs/revision/exploratory_citation_profiles/paper_profiles.json")
    existing=read_json(ROOT/"runs/revision/exploratory_citation_profiles/report.json")
    assert paper["class_order"]==CLASSES
    targets=np.asarray(paper["target_ids"]); target_index={t:i for i,t in enumerate(targets)}
    codes=frame.Target_Papers.map(target_index).to_numpy(dtype=int)
    gold=np.zeros((len(targets),8),dtype=int); np.add.at(gold,(codes,y),1)
    np.testing.assert_array_equal(gold,paper["reference_class_counts"])
    count=gold.sum(1); eligible=count>=10; assert eligible.sum()==101 and count[eligible].sum()==8372
    perpaper=[]; distributions=[]; aggregation=[]; ranking=[]; ranking_repeats=[]; count_arrays={}; tvs={}
    for m in MODELS:
        matrices=[]
        for seed,p in zip(SEEDS,preds[m]):
            a=np.zeros_like(gold); np.add.at(a,(codes,p),1); matrices.append(a)
            np.testing.assert_array_equal(a,paper["predicted_class_counts_by_model_estimator_repeat"][m]["hard_prediction_counts"][str(seed)])
        a=np.asarray(matrices); count_arrays[m]=a
        tv=0.5*np.abs(a/count[None,:,None]-gold[None,:,:]/count[None,:,None]).sum(2)
        tvs[m]=tv; v=100*tv.mean(0)[eligible]
        old=existing["summaries"][m]["estimators"]["hard_prediction_counts"]
        assert abs(v.mean()/100-old["paper_profiles_by_support_threshold"]["10"]["mean_paper_total_variation"])<1e-12
        q1,median,q3,p90=np.quantile(v,[.25,.5,.75,.9])
        distributions.append({"condition":m,"papers":int(eligible.sum()),"mean_tv_percent":float(v.mean()),"median_tv_percent":float(median),"sd_across_papers_percent":float(v.std(ddof=1)),"q1_tv_percent":float(q1),"q3_tv_percent":float(q3),"iqr_tv_pp":float(q3-q1),"p90_tv_percent":float(p90),"max_tv_percent":float(v.max())})
        for i,t in enumerate(targets): perpaper.append({"condition":m,"target_id":t,"citations":int(count[i]),"main_cohort":bool(eligible[i]),"mean_repetition_tv_percent":float(100*tv[:,i].mean()),"tv_seed42_percent":float(100*tv[0,i]),"tv_seed123_percent":float(100*tv[1,i])})
        corpus=100*.5*np.abs(a.mean(0).sum(0)/n-gold.sum(0)/n).sum()
        same=100*np.mean([.5*np.abs(ar[eligible].sum(0)/count[eligible].sum()-gold[eligible].sum(0)/count[eligible].sum()).sum() for ar in a])
        weighted=100*np.mean([np.average(row[eligible],weights=count[eligible]) for row in tv])
        assert abs(corpus/100-old["corpus_total_variation_of_mean_estimated_shares"])<1e-12
        assert same<=weighted+1e-10
        aggregation.append({"condition":m,"all_8734_corpus_tv_of_mean_counts_percent":float(corpus),"same_101_paper_cohort_mean_repetition_pooled_tv_percent":float(same),"same_cohort_citation_weighted_mean_paper_tv_percent":float(weighted),"same_cohort_equal_paper_mean_tv_percent":float(v.mean())})
        for j,cl in enumerate(CLASSES):
            true=gold[eligible,j]; names=targets[eligible]
            def top_set(x):
                cut=np.sort(x)[-10]
                return None if cut<=0 else set(names[x>=cut])
            true_top=top_set(true); rr=[]; jj=[]
            for seed,ar in zip(SEEDS,a):
                pred=ar[eligible,j]; rho=float(spearmanr(true,pred).statistic)
                pred_top=top_set(pred)
                jac=None if true_top is None or pred_top is None else len(true_top&pred_top)/len(true_top|pred_top)
                oldr=next(z for z in old["intent_count_ranking_diagnostics_main_cohort"][cl]["repeats"] if z["seed"]==seed)
                assert abs(rho-oldr["spearman_rho"])<1e-12
                assert jac==oldr["tie_inclusive_top10_jaccard"]
                ranking_repeats.append({"condition":m,"class":cl,"seed":seed,"spearman_rho":rho,"top10_jaccard":jac,"reference_top_set_size":None if true_top is None else len(true_top),"predicted_top_set_size":None if pred_top is None else len(pred_top),"reference_positive_papers":int((true>0).sum())})
                rr.append(rho); jj.append(jac)
            ranking.append({"condition":m,"class":cl,"mean_spearman_rho":float(np.mean(rr)),"mean_top10_jaccard":None if any(x is None for x in jj) else float(np.mean(jj)),"reference_positive_papers":int((true>0).sum())})
    write_csv("paper_profile_errors",perpaper); write_csv("paper_error_distribution",distributions); write_csv("aggregation_levels",aggregation); write_csv("ranking_summary",ranking); write_csv("ranking_by_repetition",ranking_repeats)
    # Predetermined illustrative order statistics, never chosen for a model win.
    eligible_indices=np.flatnonzero(eligible)
    ordered=sorted(eligible_indices,key=lambda i:(tvs["gated_ccro"][:,i].mean(),str(targets[i])))
    case_indices=[ordered[0],ordered[len(ordered)//2],ordered[-1]]
    cases=[]; case_profiles=[]
    for kind,i in zip(["minimum","median_order","maximum"],case_indices):
        cases.append({"selection":kind,"target_id":targets[i],"citations":int(count[i]),**{m+"_mean_tv_percent":float(100*tvs[m][:,i].mean()) for m in MODELS}})
        for j,cl in enumerate(CLASSES):
            case_profiles.append({"selection":kind,"target_id":targets[i],"class":cl,"reference_count":int(gold[i,j]),"reference_share_percent":100*gold[i,j]/count[i],**{m+"_mean_count":float(count_arrays[m][:,i,j].mean()) for m in MODELS},**{m+"_mean_share_percent":float(100*count_arrays[m][:,i,j].mean()/count[i]) for m in MODELS}})
    write_csv("paper_cases",cases); write_csv("paper_case_profiles",case_profiles)
    # Conflicts are described, never relabelled or removed.
    conflicts=[]
    for text,g in frame.groupby("canonical_text",sort=True):
        if g.CCRO_Class.nunique()<2: continue
        pairs=[(a,b) for a,b in itertools.combinations(g.itertuples(index=False),2) if a.CCRO_Class!=b.CCRO_Class]
        conflicts.append({"canonical_group_sha256":hashlib.sha256(text.encode()).hexdigest(),"instances":len(g),"classes":g.CCRO_Class.nunique(),"targets":g.Target_Papers.nunique(),"sources":g.Source_Papers.nunique(),"conflicting_same_target_pairs":sum(a.Target_Papers==b.Target_Papers for a,b in pairs),"conflicting_different_target_pairs":sum(a.Target_Papers!=b.Target_Papers for a,b in pairs),"conflicting_same_source_pairs":sum(a.Source_Papers==b.Source_Papers for a,b in pairs)})
    repeated=int((frame.groupby("canonical_text").size()>1).sum())
    def ceiling(column):
        return int(frame.groupby([column,"CCRO_Class"]).size().groupby(level=0).max().sum())
    ceiling_correct=ceiling("canonical_text"); exact_correct=ceiling("Citation_Text")
    consistency={"instances":n,"unique_canonical_texts":int(frame.canonical_text.nunique()),"repeated_text_groups":repeated,"conflicting_groups":len(conflicts),"conflicting_group_fraction_of_repeated_percent":100*len(conflicts)/repeated,"instances_in_conflicting_groups":sum(g["instances"] for g in conflicts),"groups_with_same_target_conflicting_pairs":sum(g["conflicting_same_target_pairs"]>0 for g in conflicts),"groups_with_different_target_conflicting_pairs":sum(g["conflicting_different_target_pairs"]>0 for g in conflicts),"groups_with_same_source_conflicting_pairs":sum(g["conflicting_same_source_pairs"]>0 for g in conflicts),"canonical_majority_oracle_correct":ceiling_correct,"canonical_majority_oracle_accuracy_percent":100*ceiling_correct/n,"exact_text_majority_oracle_correct":exact_correct,"exact_text_majority_oracle_accuracy_percent":100*exact_correct/n,"interpretation":"Descriptive label-consistency oracle, not achievable held-out accuracy or an annotation-reliability estimate; canonicalization can merge different exact inputs. Same/different-target group counts can overlap."}
    assert len(conflicts)==138 and repeated==593
    write_csv("conflicting_groups",conflicts)
    agreement=[]
    for a,bm in itertools.combinations(MODELS,2):
        pa=preds[a]; pb=preds[bm]; yy=np.broadcast_to(y,pa.shape)
        both=(pa==yy)&(pb==yy); same_wrong=(pa==pb)&~both
        one=(pa==yy)^(pb==yy); diff_wrong=(pa!=pb)&(pa!=yy)&(pb!=yy)
        assert np.all(both.astype(int)+same_wrong+one+diff_wrong==1)
        agreement.append({"model_a":a,"model_b":bm,"agreement_percent":100*float((pa==pb).mean()),"both_correct_percent":100*float(both.mean()),"same_wrong_class_percent":100*float(same_wrong.mean()),"disagree_one_correct_percent":100*float(one.mean()),"disagree_both_wrong_percent":100*float(diff_wrong.mean())})
    write_csv("model_agreement",agreement)
    stack=np.stack([preds[m] for m in MODELS]); yy=np.broadcast_to(y,(2,n)); same=np.all(stack==stack[0],axis=0); correct=stack==yy[None,:,:]
    all_agreement={"all_four_agree_percent":100*float(same.mean()),"all_four_correct_percent":100*float(np.all(correct,axis=0).mean()),"all_four_same_wrong_percent":100*float((same&~correct[0]).mean()),"no_model_correct_percent":100*float((~correct.any(0)).mean())}
    for path,expected in HASHES.items(): assert sha(ROOT/path)==expected,path
    report={"plan":plan,"suite_signature":primary["suite_signature"],"source_files_verified":len(HASHES),"original_primary_report_unchanged":True,"new_model_forward_passes":0,"new_training":0,"new_significance_tests":0,"consistency":consistency,"dictionary_coverage":coverage,"coverage_performance":strata,"combined_critical_counts":critical,"aggregation_levels":aggregation,"paper_error_distributions":distributions,"all_model_agreement":all_agreement,"paper_cases":cases,"complexity":complexity,"zeroing_totals":[x for x in zero_rows if x["class"]=="ALL"],"unavailable":"Individual zeroed predictions/logits were not retained. The 70 changed gated-CCRO decision identities and separate wrong-to-correct/correct-to-wrong counts cannot be reconstructed uniquely from aggregate metrics; no additional ablation inference was performed.","checklist":{"normalized_confusion_matrices":"complete","cross_model_relative_bias":"complete","class_dictionary_coverage":"complete","zeroing_changes":"net correctness by class recovered; individual transitions unavailable","paper_tv_distributions":"complete","full_rankings_and_top10":"complete","label_consistency":"complete","manuscript_reframing":"analysis ready for integration"}}
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (OUT/"input_hashes.json").write_text(json.dumps(HASHES,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__": main()
