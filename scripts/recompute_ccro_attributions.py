"""Verify and recompute explicit-branch IG on fixed gated-CCRO checkpoints.

Adaptive Gauss-Legendre quadrature resolves the sharp gradient near a zero
baseline introduced by input LayerNorm. No training or original-file changes.
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT / "src"))
os.environ["HF_HOME"] = str(PROJECT / "artifacts/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from citation_intent.config import load_config
from citation_intent.data import load_experiment_dataset
from citation_intent.io import atomic_save_npz, atomic_write_json, sha256_file
from citation_intent.protocol import payload_hash, suite_payload
from citation_intent.training import _build_model


def integrate(forward, features, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    alpha = torch.as_tensor((nodes+1)/2, device=features.device, dtype=features.dtype)
    weight = torch.as_tensor(weights/2, device=features.device, dtype=features.dtype)
    batch, dims = features.shape
    interpolated = (alpha[:,None,None]*features[None,:,:]).reshape(order*batch,dims).detach().requires_grad_(True)
    selected_logits = forward(interpolated)
    gradients = torch.autograd.grad(selected_logits.sum(),interpolated)[0].reshape(order,batch,dims)
    return features*(gradients*weight[:,None,None]).sum(0)


def self_checks():
    x=torch.tensor([[1.0,0.0,0.25,0.0,0.0,0.0,0.0,0.0]])
    w=torch.arange(1,9,dtype=torch.float32)
    np.testing.assert_allclose(integrate(lambda z:z@w,x,64).numpy(),(x*w).numpy(),atol=1e-6)
    forward=lambda z:torch.tanh(0.3*torch.nn.functional.layer_norm(z,(8,))[:,0])
    delta=forward(x)-forward(torch.zeros_like(x))
    attribution=integrate(forward,x,512)
    assert abs(float(attribution.sum()-delta))<1e-4


def audit_summary(attribution_sum, delta):
    residual=attribution_sum-delta
    relevant=np.abs(delta)>0.01
    return {
        "instances":len(delta),"nontrivial_logit_delta_instances":int(relevant.sum()),
        "mean_absolute_logit_delta":float(np.abs(delta).mean()),
        "mean_absolute_completeness_error":float(np.abs(residual).mean()),
        "median_relative_error_for_abs_delta_gt_001":float(np.median(np.abs(residual[relevant]/delta[relevant]))),
        "fraction_nontrivial_relative_error_gt_10_percent":float(np.mean(np.abs(residual[relevant]/delta[relevant])>0.1)),
    }


def main():
    started=time.perf_counter(); deadline=started+5400
    self_checks()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this bounded checkpoint audit.")
    config=load_config("configs/confirmatory/core.toml")
    root=config.experiment.output_root/"gated_ccro"
    out=Path("runs/revision/exploratory_verified_attributions")
    out.mkdir(parents=True,exist_ok=True)
    primary_path=Path("runs/revision/final_report/report.json")
    original_hash=sha256_file(primary_path)
    plan={
        "type":"numerical_reliability_correction; no model training",
        "model":"original fixed gated_ccro; all 10 completed folds",
        "target":"original full-model predicted-class logit with text representation fixed",
        "baseline":"zero explicit-feature vector; original baseline unchanged",
        "method":"Gauss-Legendre quadrature; adaptive orders 64,128,256,512",
        "acceptance":"absolute completeness error <= max(0.0001, 0.01*absolute target logit delta)",
        "no_trigger_rows":"exact zero attribution because input equals baseline; no encoder pass needed",
        "prediction_check":"active-row predictions must match stored logits and class decisions",
        "time_limit_seconds":5400,"script_sha256":sha256_file(Path(__file__)),
        "original_suite_signature":payload_hash(suite_payload(config)),
        "original_primary_report_sha256":original_hash,
        "reference":"https://captum.ai/api/integrated_gradients.html",
    }
    signature=payload_hash(plan)
    plan_path=out/"analysis_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8"))!=plan:
        raise ValueError("Existing corrected attribution audit has a different plan.")
    atomic_write_json(plan_path,plan)
    frame=load_experiment_dataset(config.data.dataset_path)
    tokenizer=AutoTokenizer.from_pretrained(config.model.checkpoint,local_files_only=True)
    encoded=tokenizer(frame.Citation_Text.tolist(),padding="max_length",truncation=True,max_length=192,return_tensors="pt")
    results=[]; old_sums=[]; old_deltas=[]; new_sums=[]; new_deltas=[]
    for seed in config.experiment.seeds:
        for fold in range(1,6):
            if time.perf_counter()>deadline:
                raise TimeoutError("Attribution audit stopped at its fixed budget; completed folds preserved.")
            directory=root/f"seed-{seed}"/f"fold-{fold}"
            destination=out/f"seed-{seed}"/f"fold-{fold}"
            destination.mkdir(parents=True,exist_ok=True)
            completion=json.loads((directory/"complete.json").read_text(encoding="utf-8"))
            assert completion["suite_signature"]==plan["original_suite_signature"]
            old_path=directory/"explicit_attributions.csv"
            assert sha256_file(old_path)==completion["artifact_sha256"]["explicit_attributions.csv"]
            old=pd.read_csv(old_path)
            old_sums.extend(old.attribution_sum.tolist()); old_deltas.extend(old.target_logit_delta.tolist())
            output_path=destination/"attributions.npz"
            output_report=destination/"complete.json"
            if output_report.exists():
                report=json.loads(output_report.read_text())
                assert report["signature"]==signature and sha256_file(output_path)==report["artifact_sha256"]
                with np.load(output_path,allow_pickle=False) as saved:
                    new_sums.extend(saved["attributions"].sum(1).tolist());new_deltas.extend(saved["target_logit_delta"].tolist())
                results.append(report);continue
            checkpoint=directory/"model.pt"
            assert sha256_file(checkpoint)==completion["artifact_sha256"]["model.pt"]
            model=_build_model(config,"gated_ccro")
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)
            model.load_state_dict(state,strict=True);del state
            model=model.to("cuda").eval();model.requires_grad_(False)
            with np.load(directory/"logits.npz",allow_pickle=False) as saved:
                indices=saved["example_indices"].copy();explicit=saved["explicit_features"].copy();stored_logits=saved["logits"].copy()
            targets=stored_logits.argmax(axis=1)
            attributions=np.zeros_like(explicit,dtype=np.float32)
            deltas=np.zeros(len(indices),dtype=np.float32)
            orders=np.zeros(len(indices),dtype=np.int32)
            accepted=np.ones(len(indices),dtype=bool)
            active=np.flatnonzero(np.any(explicit!=0,axis=1))
            max_logit_difference=0.0
            for position in range(0,len(active),8):
                if time.perf_counter()>deadline:
                    raise TimeoutError("Attribution audit budget reached.")
                selected=active[position:position+8];row_indices=indices[selected]
                inputs={name:values[row_indices].to("cuda") for name,values in encoded.items()}
                features=torch.as_tensor(explicit[selected],device="cuda")
                with torch.no_grad():
                    text=model.encoder(**inputs).last_hidden_state[:,0,:].detach()
                    full=model.classify_representations(text,features).logits
                    zero=model.classify_representations(text,torch.zeros_like(features)).logits
                    expected=torch.as_tensor(stored_logits[selected],device="cuda")
                    discrepancy=float((full-expected).abs().max().cpu())
                    max_logit_difference=max(max_logit_difference,discrepancy)
                    assert torch.allclose(full,expected,atol=1e-4,rtol=1e-5)
                    batch_targets=torch.as_tensor(targets[selected],device="cuda")
                    assert torch.equal(full.argmax(1),batch_targets)
                    delta=(full-zero).gather(1,batch_targets[:,None]).squeeze(1)
                batch_size=len(selected)
                def forward(interpolated):
                    q=len(interpolated)//batch_size
                    repeated_text=text[None,:,:].expand(q,-1,-1).reshape(q*batch_size,-1)
                    scores=model.classify_representations(repeated_text,interpolated).logits
                    return scores.gather(1,batch_targets.repeat(q)[:,None]).squeeze(1)
                for order in (64,128,256,512):
                    attribution=integrate(forward,features,order)
                    error=(attribution.sum(1)-delta).abs()
                    tolerance=torch.maximum(torch.full_like(delta,1e-4),0.01*delta.abs())
                    passed=error<=tolerance
                    if bool(passed.all()):break
                attributions[selected]=attribution.detach().cpu().numpy()
                deltas[selected]=delta.cpu().numpy();orders[selected]=order
                accepted[selected]=passed.cpu().numpy()
            np.testing.assert_array_equal(old.row_index.to_numpy(),indices)
            np.testing.assert_allclose(deltas,old.target_logit_delta.to_numpy(),atol=1e-4,rtol=1e-4)
            atomic_save_npz(output_path,example_indices=indices,example_id=frame.iloc[indices].example_id.to_numpy(dtype=str),
                            target_class_index=targets,attributions=attributions,target_logit_delta=deltas,
                            quadrature_order=orders,passed_completeness=accepted)
            report={"signature":signature,"seed":seed,"fold":fold,"instances":len(indices),
                    "active_instances":len(active),"passed_completeness":int(accepted.sum()),
                    "failed_completeness":int((~accepted).sum()),"max_logit_reproduction_difference":max_logit_difference,
                    "original_checkpoint_sha256":completion["artifact_sha256"]["model.pt"],
                    "orders":{str(order):int((orders==order).sum()) for order in np.unique(orders)},
                    "artifact_sha256":sha256_file(output_path)}
            atomic_write_json(output_report,report);results.append(report)
            new_sums.extend(attributions.sum(1).tolist());new_deltas.extend(deltas.tolist())
            print(f"Verified IG seed={seed} fold={fold}: {len(active)} active, {int((~accepted).sum())} failed; "
                  f"elapsed {(time.perf_counter()-started)/60:.1f} min",flush=True)
            del model,full,zero,text,features,attribution,expected,inputs,delta
            torch.cuda.empty_cache()
    assert sha256_file(primary_path)==original_hash
    report={"plan":plan,"original_midpoint_16_audit":audit_summary(np.array(old_sums),np.array(old_deltas)),
            "corrected_gauss_legendre_audit":audit_summary(np.array(new_sums),np.array(new_deltas)),
            "failed_completeness_instances":sum(r['failed_completeness'] for r in results),
            "folds":results,"elapsed_seconds":time.perf_counter()-started,"original_primary_results_unchanged":True,
            "interpretation":"Numerical completeness supports the attribution calculation, not a claim of causal ontology reasoning or human explanation usefulness."}
    atomic_write_json(out/"report.json",report)
    (out/"report.txt").write_text("NUMERICAL ATTRIBUTION AUDIT\n\n"+json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({key:report[key] for key in ("original_midpoint_16_audit","corrected_gauss_legendre_audit","failed_completeness_instances","elapsed_seconds")},indent=2),flush=True)


if __name__=="__main__":main()
