"""Render existing measurement-audit results without changing the analysis."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/revision/exploratory_citation_profiles"
report = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
conditions = report["plan"]["models"]
classes = ["Incorporate", "Extend", "Based on", "Negate", "Criticize", "Contrast", "Compare", "Discuss"]
names = ["SciBERT", "CCRO concatenation", "Gated CCRO", "Gated lexical"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
for kind in ("bias", "ranking"):
    if kind == "bias":
        values = np.array([[report["summaries"][condition]["estimators"]["hard_prediction_counts"]["corpus_class_bias"][name]["mean_share_bias_percentage_points"]
                            for name in classes] for condition in conditions])
        limit = float(np.abs(values).max())
        cmap, lower, upper = "RdBu_r", -limit, limit
        title = "Bias in estimated citation-intent shares"
        label = "Share bias (percentage points)"
        filename = "corpus_bias_heatmap"
    else:
        values = np.array([[np.mean([repeat["spearman_rho"] for repeat in
                            report["summaries"][condition]["estimators"]["hard_prediction_counts"]["intent_count_ranking_diagnostics_main_cohort"][name]["repeats"]])
                            for name in classes] for condition in conditions])
        cmap, lower, upper = "viridis", 0.0, 1.0
        title = "Stability of within-corpus intent-count rankings"
        label = "Mean Spearman correlation"
        filename = "intent_count_ranking_heatmap"
    fig, ax = plt.subplots(figsize=(12, 4.8))
    fig.subplots_adjust(left=.21, right=.90, bottom=.23, top=.80)
    picture = ax.imshow(values, cmap=cmap, vmin=lower, vmax=upper, aspect="auto")
    ax.set_xticks(range(8), classes, rotation=25, ha="right")
    ax.set_yticks(range(4), names)
    for i in range(4):
        for j in range(8):
            text = f"{values[i,j]:+.2f}" if kind == "bias" else f"{values[i,j]:.2f}"
            white = abs(values[i,j]) > .6*limit if kind == "bias" else values[i,j] < .4
            ax.text(j, i, text, ha="center", va="center", color="white" if white else "black")
    subtitle = "Hard held-out predictions; average of two repeats"
    if kind == "ranking":
        subtitle = "101 cited papers with at least 10 annotated citations; average of two repeats"
    ax.set_title(title + "\n" + subtitle, fontsize=12, pad=12)
    fig.colorbar(picture, ax=ax, label=label, shrink=.85, pad=.025)
    fig.canvas.draw()
    fig.savefig(OUT / (filename + ".png"), dpi=220)
    fig.savefig(OUT / (filename + ".svg"))
    plt.close(fig)
print("Rendered the two citation-measurement figures.")
