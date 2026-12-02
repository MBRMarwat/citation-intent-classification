"""Prepare reproducible diagnostic examples, using verified corrected attributions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
frame=pd.read_csv(ROOT/'data/processed/experiment_dataset.csv',dtype=str,keep_default_na=False)
classes=('Incorporate','Extend','Based on','Negate','Criticize','Contrast','Compare','Discuss')
prediction_root=ROOT/'runs/revision/confirmatory'
corrected_root=ROOT/'runs/revision/exploratory_verified_attributions'
out=ROOT/'runs/revision/exploratory_citation_profiles'
rows=[]
for fold in range(1,6):
    directory=prediction_root/'gated_ccro'/'seed-42'/f'fold-{fold}'
    predictions=pd.read_csv(directory/'predictions.csv',dtype={'example_id':str}).set_index('example_id')
    triggers=pd.read_csv(directory/'trigger_audit.csv',dtype={'example_id':str}).set_index('example_id')
    controls={condition:pd.read_csv(prediction_root/condition/'seed-42'/f'fold-{fold}'/'predictions.csv',dtype={'example_id':str}).set_index('example_id')
              for condition in ('scibert','concat_ccro','gated_lexical')}
    with np.load(corrected_root/'seed-42'/f'fold-{fold}'/'attributions.npz',allow_pickle=False) as attributions:
        for i,example_id in enumerate(attributions['example_id']):
            index=int(attributions['example_indices'][i])
            assert frame.iloc[index].example_id==example_id
            prediction=predictions.loc[example_id]
            assert prediction.true_class==frame.iloc[index].CCRO_Class
            assert bool(attributions['passed_completeness'][i])
            assert classes[int(attributions['target_class_index'][i])]==prediction.predicted_class
            hits=json.loads(triggers.loc[example_id,'trigger_hits'])
            values=attributions['attributions'][i]
            delta=float(attributions['target_logit_delta'][i])
            rows.append({
                'example_id':str(example_id),'canonical_text':frame.iloc[index].canonical_text,
                'citation_text':frame.iloc[index].Citation_Text,'source_paper':frame.iloc[index].Source_Papers,
                'target_paper':frame.iloc[index].Target_Papers,'seed':42,'fold':fold,
                'reference_class':prediction.true_class,'gated_ccro_prediction':prediction.predicted_class,
                'correct':bool(prediction.true_class==prediction.predicted_class),'confidence':float(prediction.confidence),
                'control_predictions':{condition:str(table.loc[example_id,'predicted_class']) for condition,table in controls.items()},
                'trigger_hits':hits,'distinct_trigger_classes':len({hit['class'] for hit in hits}),
                'corrected_predicted_logit_attributions':dict(zip(classes,values.astype(float).tolist())),
                'actual_target_logit_delta_vs_zero_explicit_input':delta,
                'completeness_residual':float(values.sum()-delta),
            })
rng=np.random.default_rng(20261127)
selected=[];used_text=set()
for label in classes:
    for correct in (True,False):
        candidates=[row for row in rows if row['reference_class']==label and row['correct']==correct]
        candidates=[candidates[i] for i in rng.permutation(len(candidates))]
        chosen=0
        for row in candidates:
            if row['canonical_text'] in used_text:continue
            used_text.add(row['canonical_text'])
            row=dict(row);row.pop('canonical_text')
            selected.append(row);chosen+=1
            if chosen==2:break
        assert chosen==2,f'Insufficient cases for {label}, correct={correct}'
assert len(selected)==32
report={
    'purpose':'Illustrative error-diagnosis and evidence-inspection cases, not a human evaluation or representative performance sample.',
    'sampling':'Seed 42 only; two correct and two incorrect predictions per reference class, randomly selected with seed 20261127; unique canonical texts.',
    'bias_warning':'Correct/incorrect balance and class balance are imposed by design. Do not compute accuracy or population proportions from these 32 cases.',
    'attributions':'Corrected Gauss-Legendre explicit-feature attributions to the full model predicted-class logit; text held fixed; zero explicit baseline.',
    'interpretation_limits':'Logit influence is not a probability change or evidence of human-rated explanation usefulness. No per-instance zero-ablation class-flip claim is made.',
    'distribution':{'cases':32,'correct':sum(row['correct'] for row in selected),
                    'with_trigger':sum(bool(row['trigger_hits']) for row in selected),
                    'multiple_trigger_classes':sum(row['distinct_trigger_classes']>1 for row in selected)},
    'cases':selected,
}
(out/'qualitative_cases.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
lines=['ILLUSTRATIVE HELD-OUT CASES','',report['sampling'],report['bias_warning'],report['interpretation_limits'],'']
for number,row in enumerate(selected,1):
    lines.extend([f"CASE {number}: reference={row['reference_class']}; prediction={row['gated_ccro_prediction']}; correct={row['correct']}",
                  row['citation_text'],f"Trigger evidence: {json.dumps(row['trigger_hits'],ensure_ascii=False)}",
                  f"Explicit-input contribution to predicted-class logit: {row['actual_target_logit_delta_vs_zero_explicit_input']:+.6f}; completeness residual: {row['completeness_residual']:.8f}",
                  f"Control predictions: {json.dumps(row['control_predictions'])}",''])
(out/'qualitative_cases.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(report['distribution']))
