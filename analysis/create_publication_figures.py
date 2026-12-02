"""Create final-size manuscript figures from saved evidence; never fit models.

Run with the project Python environment (NumPy, pandas, Matplotlib, PyMuPDF).
All source data are read-only. Every plotted number is exported as a CSV.
"""
from pathlib import Path
import hashlib
import json
import math
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd
import fitz


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = HERE / "figures"
PLOT_DATA = FIGURES / "plot_data"
CHECKS = HERE / "working/publication_figure_checks"
MODELS = ["scibert", "concat_ccro", "gated_ccro", "gated_lexical"]
CLASSES = ["Incorporate", "Extend", "Based on", "Negate", "Criticize", "Contrast", "Compare", "Discuss"]
NAMES = dict(zip(MODELS, ["SciBERT", "CCRO concatenation", "Gated CCRO", "Gated lexical"]))
COLORS = dict(zip(MODELS, ["#0072B2", "#D55E00", "#009E73", "#7A5AA6"]))
MARKERS = dict(zip(MODELS, ["o", "s", "D", "^"]))
# The supplied single-column Springer template has a text width of 31 TeX picas.
WIDTH_MM = 31 * 12 * 25.4 / 72.27
MM = 1 / 25.4
STYLE = {
    "font": "DejaVu Sans", "figure_width_mm": WIDTH_MM,
    "width_basis": "31 TeX picas: the current sn-jnl single-column text width",
    "tick_font_pt": 8, "axis_font_pt": 9, "legend_font_pt": 8,
    "panel_font_pt": 10, "axis_line_pt": 0.8, "data_line_pt": 1.2,
    "marker_size_pt": 4.6, "raster_dpi": 600,
    "model_colors": COLORS, "model_markers": MARKERS,
    "grid": "major numerical-axis grid only, light grey",
    "background": "white", "vector_formats": ["pdf", "svg"],
}
CAPTIONS = {
    "primary_intervals": r"Planned gated-CCRO macro-F1 differences relative to three comparators. Points are mean paired differences over ten matched seed/fold evaluations; bars are pointwise 95\% intervals using the resampled dependence correction. Every interval crosses zero. Holm-adjusted $p=1.000$ for all three contrasts; the intervals are not simultaneous confidence intervals.",
    "per_class_f1": r"Mean per-fold F1 for all eight classes and all four conditions. Each point averages ten seed/fold evaluations; $n$ is corpus support, counted once across repetitions. F1 is not calculated from pooled repeated predictions. No uncertainty bars are shown; supplementary tables report fold dispersion, precision, and recall. None of the 24 exploratory class-wise contrasts is significant after Holm adjustment.",
    "citation_profile_error": r"Exploratory citation-profile TV error (lower is better). (a) Hard-count estimates for the three minimum-support cohorts. (b) Hard counts and uncalibrated probability sums in the 101-paper main cohort. Values average papers equally and then average the two repetitions. Horizontal offsets separate conditions; no confidence intervals are implied. The nested cohorts differ in paper composition as well as minimum support.",
    "corpus_share_bias": r"Exploratory predicted minus reference corpus class shares, in percentage points, averaged over two repetitions. Positive values represent overcounting and negative values undercounting. The colour scale is symmetric about zero and cell labels give the signed values. These absolute share differences can coexist with large relative count errors for rare classes.",
}
PURPOSES = {
    "primary_intervals": "Assess all three planned paired comparisons without implying superiority or equivalence.",
    "per_class_f1": "Compare all models and classes without connecting nominal class categories into a trend.",
    "citation_profile_error": "Separate classification performance from downstream citation-profile measurement, including all support cohorts and the probability-sum alternative.",
    "corpus_share_bias": "Expose signed class-count distortion across every model and class, including adverse rare-class results.",
}
CAPTION_COMMANDS = {
    "primary_intervals": "PrimaryIntervalsCaption",
    "per_class_f1": "PerClassFoneCaption",
    "citation_profile_error": "CitationProfileCaption",
    "corpus_share_bias": "CorpusShareBiasCaption",
}
SOURCE_HASHES = {}
OUTPUTS = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source(relative, csv=False):
    path = ROOT / relative
    SOURCE_HASHES[relative] = digest(path)
    return pd.read_csv(path) if csv else json.loads(path.read_text(encoding="utf-8"))


def axes_mm(fig, left, bottom, width, height):
    w, h = fig.get_size_inches() * 25.4
    return fig.add_axes([left/w, bottom/h, width/w, height/h])


def figure(height):
    return plt.figure(figsize=(WIDTH_MM * MM, height * MM), facecolor="white")


def clean_axes(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#E2E5E8", linewidth=0.5)


def model_handles():
    return [Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle="None",
                   markersize=4.6, label=NAMES[m]) for m in MODELS]


def legend(fig, bottom=1):
    return fig.legend(handles=model_handles(), loc="lower center", ncol=2,
                      bbox_to_anchor=(0.52, bottom), frameon=False,
                      handletextpad=0.5, columnspacing=1.5, borderaxespad=0)


def export_data(name, rows):
    data = pd.DataFrame(rows)
    assert not data.empty and not data.isna().any().any(), name
    path = PLOT_DATA / f"{name}.csv"
    data.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    return path


def save(fig, name, rows, description, transformations, uncertainty):
    # Fixed page dimensions, with no tight cropping/resizing after font selection.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for item in fig.findobj(match=Text):
        if item.get_visible() and item.get_text().strip():
            box = item.get_window_extent(renderer)
            if (box.x0 < -1 or box.y0 < -1 or
                    box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1):
                outside.append(item.get_text())
    assert not outside, (name, "text outside export boundary", outside)
    path = export_data(name, rows)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"Title": name.replace("_", " "), "CreationDate": None, "ModDate": None})
    fig.savefig(FIGURES / f"{name}.svg", metadata={"Date": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=600, facecolor="white")
    (FIGURES / f"{name}_caption.tex").write_text(CAPTIONS[name] + "\n", encoding="utf-8")
    # A separate preview has exactly the same physical page, rendered at 150 dpi.
    with fitz.open(FIGURES / f"{name}.pdf") as doc:
        p = doc[0]
        expected = fig.get_size_inches() * 72
        assert np.allclose([p.rect.width, p.rect.height], expected, atol=0.02)
        assert len(p.get_text().strip()) > 20
        assert all("DejaVuSans" in font[3] and font[1] == "ttf" for font in p.get_fonts())
        p.get_pixmap(matrix=fitz.Matrix(150/72, 150/72), alpha=False).save(CHECKS / f"{name}.png")
        p.get_pixmap(matrix=fitz.Matrix(150/72, 150/72), colorspace=fitz.csGRAY, alpha=False).save(CHECKS / f"{name}_grayscale.png")
    OUTPUTS[name] = {
        "purpose": PURPOSES[name], "dimensions_mm": (fig.get_size_inches()*25.4).tolist(),
        "plot_data": str(path.relative_to(HERE)).replace("\\", "/"),
        "plot_data_sha256": digest(path),
        "plotted_rows": len(rows), "data_and_columns": description,
        "transformations": transformations, "uncertainty": uncertainty,
        "excluded_data": "None within the stated comparison. Additional metrics, probes, pilots, and illustration cases are outside this figure's estimand and remain reported in the manuscript/supplement.",
        "caption_latex": CAPTIONS[name], "text_within_export_boundary": True,
        "embedded_pdf_fonts": "DejaVu Sans TrueType", "png_dpi": 600,
        "files": {ext: digest(FIGURES / f"{name}.{ext}") for ext in ["pdf", "svg", "png"]},
    }
    plt.close(fig)


def main():
    for directory in [FIGURES, PLOT_DATA, CHECKS]:
        directory.mkdir(parents=True, exist_ok=True)
    primary = source("runs/revision/final_report/report.json")
    folds = source("runs/revision/final_report/fold_metrics.csv", csv=True)
    per_class = source("runs/revision/final_report/per_class_metrics.csv", csv=True)
    profiles = source("runs/revision/exploratory_citation_profiles/report.json")
    frame = source("data/processed/experiment_dataset.csv", csv=True)
    known_hashes = json.loads((HERE / "evidence/input_hashes.json").read_text(encoding="utf-8"))
    for name, sha in SOURCE_HASHES.items():
        assert known_hashes[name] == sha, (name, "source differs from manuscript evidence")
    assert primary["confirmatory_complete"] and set(primary["fold_counts"].values()) == {10}
    assert len(folds) == 40 and set(folds.condition) == set(MODELS)
    assert not folds.duplicated(["condition", "seed", "fold"]).any()
    assert folds.suite_signature.nunique() == 1 and folds.suite_signature.iloc[0] == primary["suite_signature"]
    metric_columns = ["macro_f1", "weighted_f1", "accuracy"] + [c.lower().replace(" ", "_")+"_f1" for c in CLASSES]
    metrics = folds[metric_columns].to_numpy(dtype=float)
    assert np.isfinite(metrics).all() and ((metrics >= 0) & (metrics <= 1)).all()
    expected_grid = {(s, f) for s in [42, 123] for f in range(1, 6)}
    for m in MODELS:
        assert set(folds.loc[folds.condition == m, ["seed", "fold"]].itertuples(index=False, name=None)) == expected_grid
    assert not per_class.duplicated("condition").any() and set(per_class.condition) == set(MODELS)
    per_class = per_class.set_index("condition")
    counts = frame.CCRO_Class.value_counts()
    assert len(frame) == profiles["instances"] == 8734
    assert not frame.CCRO_Class.isna().any() and set(counts.index) == set(CLASSES)
    assert sum(counts) == len(frame)
    for m in MODELS:
        for c in CLASSES:
            key = c.lower().replace(" ", "_") + "_f1"
            actual = folds.loc[folds.condition == m, key].mean()
            assert abs(actual - per_class.loc[m, key+"_mean"]) < 1e-12

    def estimator(m, soft=False):
        return profiles["summaries"][m]["estimators"]["uncalibrated_probability_sums" if soft else "hard_prediction_counts"]

    def tv(m, threshold, soft=False):
        entry = estimator(m, soft)["paper_profiles_by_support_threshold"][str(threshold)]
        value = float(entry["mean_paper_total_variation"])
        assert np.isfinite(value) and 0 <= value <= 1
        assert abs(np.mean(list(entry["repeat_specific_mean_paper_total_variation"].values()))-value) < 1e-12
        return 100 * value

    assert {t: profiles["cohorts"][str(t)]["cited_papers"] for t in [5, 10, 20]} == {5: 136, 10: 101, 20: 64}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.2, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "ccro-publication-figures",
        "axes.edgecolor": "#30343B", "text.color": "#20242A",
        "axes.labelcolor": "#20242A", "xtick.color": "#30343B", "ytick.color": "#30343B",
        "savefig.facecolor": "white", "axes.facecolor": "white",
    })

    # Figure 1: all planned paired effects; use the saved corrected intervals.
    rows = []
    fig = figure(59)
    ax = axes_mm(fig, 40, 17, WIDTH_MM-45, 38)
    assert {v["comparison"] for v in primary["primary_comparisons"]} == {
        "gated_ccro vs scibert", "gated_ccro vs concat_ccro", "gated_ccro vs gated_lexical"}
    assert len(primary["primary_comparisons"]) == 3
    for i, entry in enumerate(primary["primary_comparisons"]):
        m = entry["comparison"].split(" vs ")[1]
        assert m in ["scibert", "concat_ccro", "gated_lexical"]
        pair = folds.pivot(index=["seed", "fold"], columns="condition", values="macro_f1")
        assert abs((pair.gated_ccro-pair[m]).mean()-entry["mean_difference"]) < 1e-12
        value = 100 * entry["mean_difference"]
        lo, hi = np.array(entry["confidence_interval_95"], dtype=float) * 100
        assert np.isfinite([value, lo, hi]).all() and lo <= value <= hi
        ax.errorbar(value, 2-i, xerr=[[value-lo], [hi-value]], fmt="D", color=COLORS["gated_ccro"],
                    markersize=4.6, capsize=3, capthick=1, elinewidth=1.2, zorder=3)
        rows.append({"comparator": m, "mean_difference_pp": value, "pointwise_95_ci_low_pp": lo,
                     "pointwise_95_ci_high_pp": hi, "holm_adjusted_p": entry["holm_adjusted_p"], "matched_folds": entry["n"]})
    ax.axvline(0, color="#555C64", linestyle=(0, (3, 3)), linewidth=0.9)
    ax.set_yticks([2, 1, 0], [NAMES[m] for m in ["scibert", "concat_ccro", "gated_lexical"]])
    ax.set_xlabel("Gated CCRO minus comparator\nMacro-F1 difference (percentage points)", labelpad=5)
    ax.set_xlim(-3, 5)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_ylim(-0.6, 2.6)
    clean_axes(ax)
    save(fig, "primary_intervals", rows,
         "final_report/report.json: primary_comparisons, mean_difference, confidence_interval_95, holm_adjusted_p, n; paired means checked against fold_metrics.csv macro_f1.",
         "Multiply F1 fractions and interval endpoints by 100 to obtain percentage-point differences. No recomputed significance tests or omitted contrasts.",
         "Stored pointwise 95% intervals using the resampled dependence correction; not SD, not simultaneous intervals. Holm adjustment applies to the three p values.")

    # Figure 2: nominal classes use unconnected, vertically dodged mean points.
    rows = []
    fig = figure(104)
    ax = axes_mm(fig, 40, 15, WIDTH_MM-45, 74)
    offsets = np.linspace(-0.24, 0.24, 4)
    for m, offset in zip(MODELS, offsets):
        values = [100*per_class.loc[m, c.lower().replace(" ", "_")+"_f1_mean"] for c in CLASSES]
        ax.plot(values, np.arange(8)+offset, linestyle="None", marker=MARKERS[m],
                color=COLORS[m], markersize=4.2, markeredgewidth=0.6)
        rows.extend({"condition": m, "class": c, "mean_fold_f1_percent": value,
                     "corpus_support": int(counts[c]), "matched_folds": 10} for c, value in zip(CLASSES, values))
    ax.set_yticks(np.arange(8), [f"{c} (n = {counts[c]:,})" for c in CLASSES])
    ax.set_ylim(7.55, -0.55)
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Mean fold class F1 (%)", labelpad=5)
    ax.tick_params(axis="y", length=0, pad=6)
    clean_axes(ax)
    legend(fig, 0.883)
    save(fig, "per_class_f1", rows,
         "per_class_metrics.csv: each condition and eight *_f1_mean fields; experiment_dataset.csv: CCRO_Class support. All 32 class/model means checked against the 40 fold rows.",
         "Multiply F1 fractions by 100. Retain the manuscript class order. Separate model points vertically for visibility without changing F1 coordinates. No lines between nominal classes.",
         "No error bars: plotted values are descriptive mean fold F1. Sample fold SD and precision/recall remain in supplementary tables; dependent folds are not treated as independent replicates.")

    # Figure 3: two complementary profile estimators; equal paper weighting.
    rows = []
    fig = figure(89)
    ax_a = axes_mm(fig, 16, 25, 46, 46)
    ax_b = axes_mm(fig, 79, 25, 46, 46)
    dodge = np.linspace(-0.18, 0.18, 4)
    for m, offset in zip(MODELS, dodge):
        va = [tv(m, t) for t in [5, 10, 20]]
        vb = [tv(m, 10, soft) for soft in [False, True]]
        for ax, values in [(ax_a, va), (ax_b, vb)]:
            ax.plot(np.arange(len(values))+offset, values, linestyle="None", marker=MARKERS[m],
                    color=COLORS[m], markersize=4.5, markeredgewidth=0.6)
        for t, value in zip([5, 10, 20], va):
            rows.append({"panel": "a", "condition": m, "estimator": "hard_prediction_counts",
                         "minimum_citations": t, "cited_papers": profiles["cohorts"][str(t)]["cited_papers"], "mean_paper_tv_percent": value})
        for soft, value in zip([False, True], vb):
            rows.append({"panel": "b", "condition": m, "estimator": "uncalibrated_probability_sums" if soft else "hard_prediction_counts",
                         "minimum_citations": 10, "cited_papers": 101, "mean_paper_tv_percent": value})
    ax_a.set_xticks([0, 1, 2], ["5\n(n = 136)", "10\n(n = 101)", "20\n(n = 64)"])
    ax_a.set_xlabel("Minimum citations per paper", labelpad=7)
    ax_a.set_ylabel("Mean paper profile TV error (%)", labelpad=6)
    ax_b.set_xticks([0, 1], ["Hard\ncounts", "Probability\nsums"])
    ax_b.set_xlabel("Estimator (n = 101 papers)", labelpad=7)
    for ax, xlim, panel in [(ax_a, (-0.5, 2.5), "(a)"), (ax_b, (-0.45, 1.45), "(b)")]:
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 25)
        ax.set_yticks(np.arange(0, 26, 5))
        ax.text(-0.02, 1.07, panel, transform=ax.transAxes, fontsize=10, fontweight="bold")
        clean_axes(ax, "y")
    legend(fig, 0.86)
    save(fig, "citation_profile_error", rows,
         "exploratory_citation_profiles/report.json: cohorts; summaries[condition].estimators[*].paper_profiles_by_support_threshold[*].mean_paper_total_variation. Thresholds 5, 10, 20; both estimators at threshold 10.",
         "Multiply TV fractions by 100. Preserve equal-paper weighting and the mean over the two repetitions. Do not substitute citation-weighted averages. Horizontal offsets distinguish models and do not change the cohort definition.",
         "No error bars or significance markers. These are descriptive exploratory means. Nested support cohorts change paper composition; their points are not independent experimental replicates.")

    # Figure 4: signed absolute share bias; all models and all eight classes.
    rows = []
    values = []
    for m in MODELS:
        model_values = []
        for c in CLASSES:
            entry = estimator(m)["corpus_class_bias"][c]
            assert entry["reference_count"] == counts[c]
            value = float(entry["mean_share_bias_percentage_points"])
            predicted = float(entry["mean_predicted_count"])
            assert math.isfinite(value) and predicted >= 0
            assert abs(100*(predicted-counts[c])/len(frame)-value) < 1e-10
            model_values.append(value)
            rows.append({"condition": m, "class": c, "reference_count": int(counts[c]),
                         "mean_predicted_count": predicted, "mean_share_bias_pp": value,
                         "relative_count_bias_percent": entry["relative_count_bias_percent"]})
        assert abs(sum(model_values)) < 1e-10
        values.append(model_values)
    values = np.array(values)
    limit = math.ceil(np.abs(values).max())
    cmap = LinearSegmentedColormap.from_list("share_bias", ["#2166AC", "#F7F7F7", "#B35806"])
    norm = Normalize(-limit, limit)
    fig = figure(84)
    ax = axes_mm(fig, 38, 35, WIDTH_MM-41, 43)
    im = ax.pcolormesh(np.arange(-0.5, 8.5), np.arange(-0.5, 4.5), values,
                       cmap=cmap, norm=norm, edgecolors="white", linewidth=0.8,
                       rasterized=False)
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(3.5, -0.5)
    ax.set_xticks(np.arange(8), CLASSES, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(4), [NAMES[m] for m in MODELS])
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(4):
        for j in range(8):
            rgb = np.array(cmap(norm(values[i, j]))[:3])
            text_color = "white" if rgb @ [0.2126, 0.7152, 0.0722] < 0.48 else "#17212B"
            ax.text(j, i, f"{values[i,j]:+.2f}", ha="center", va="center", fontsize=8, color=text_color)
    cax = axes_mm(fig, 48, 12, WIDTH_MM-63, 3)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-limit, -limit/2, 0, limit/2, limit])
    cb.set_label("Predicted minus reference share (percentage points)", fontsize=9, labelpad=4)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.6, labelsize=8)
    save(fig, "corpus_share_bias", rows,
         "exploratory_citation_profiles/report.json: hard_prediction_counts.corpus_class_bias for every condition and class; reference_count, mean_predicted_count, mean_share_bias_percentage_points, relative_count_bias_percent.",
         "Use saved mean predicted counts over two repetitions, checked as 100*(mean predicted count-reference count)/8734. Show absolute share bias in percentage points, not relative count bias. Symmetric zero-centred scale uses an integer ceiling of the observed maximum magnitude.",
         "No uncertainty shown in the heatmap. Conditional component bootstrap intervals for gated CCRO remain reported in the main count-bias table and exclude training/annotation uncertainty.")

    for name, sha in SOURCE_HASHES.items():
        assert digest(ROOT/name) == sha, (name, "input changed during plotting")
    report = {
        "source_hashes": SOURCE_HASHES, "suite_signature": primary["suite_signature"],
        "plotting_code_sha256": digest(HERE/"create_publication_figures.py"),
        "source_data_changed": False, "new_model_training": False,
        "audit": {"complete_model_seed_fold_grid": True, "fold_metric_rows": 40,
                  "duplicate_model_seed_fold_rows": 0, "missing_required_plot_values": 0,
                  "invalid_metric_fractions": 0, "all_class_means_match_fold_metrics": True,
                  "all_planned_contrasts_included": True, "all_models_and_classes_included": True,
                  "corpus_support_total": len(frame), "share_bias_rows_sum_to_zero": True,
                  "cleaning": "None. No data values, units, source rows, or records were repaired or deleted."},
        "style": STYLE, "figures": OUTPUTS,
        "visual_review": "PDF and manuscript raster previews are provided under working/ for final inspection.",
    }
    (FIGURES/"master_style.json").write_text(json.dumps(STYLE, indent=2)+"\n", encoding="utf-8")
    (FIGURES/"figure_captions.tex").write_text("\n".join(
        "\\newcommand{\\"+CAPTION_COMMANDS[name]+"}{"+caption+"}"
        for name, caption in CAPTIONS.items())+"\n", encoding="utf-8")
    (HERE/"evidence/publication_figure_audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    guide = ["PUBLICATION FIGURES\n", "Editable plotting code: analysis/create_publication_figures.py",
             "Recreate with the project Python environment. No models are trained.",
             f"Master style: DejaVu Sans; {WIDTH_MM:.2f} mm width to match the current 31-pica Springer text block; 8 pt ticks/legend, 9 pt axis labels; PDF/SVG vectors and 600 dpi PNG.",
             "Original experiment outputs are read-only. Full numerical and hash checks: evidence/publication_figure_audit.json.",
             "Each CSV in plot_data/ is the actual long-format data passed to the corresponding figure. All relevant comparisons/classes/models are retained.",
             "Font substitution may change editable SVG appearance on a machine without DejaVu Sans; the PDF embeds the TrueType font.\n"]
    for name, info in OUTPUTS.items():
        guide.extend([name, f"Purpose: {info['purpose']}", f"Data: {info['data_and_columns']}",
                      f"Transformations: {info['transformations']}", f"Uncertainty: {info['uncertainty']}",
                      f"Exclusions: {info['excluded_data']}",
                      "Dimensions: "+" x ".join(f"{v:.2f}" for v in info["dimensions_mm"])+" mm.",
                      "Caption (LaTeX): "+info["caption_latex"], ""])
    (FIGURES/"README.txt").write_text("\n".join(guide)+"\n", encoding="utf-8")
    bundle = HERE / "publication_figures.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in [HERE/"create_publication_figures.py", HERE/"evidence/publication_figure_audit.json", *sorted(FIGURES.rglob("*"))]:
            if path.is_file():
                archive.write(path, str(path.relative_to(HERE)).replace("\\", "/"))
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
    print(json.dumps({"figures": list(OUTPUTS), "source_inputs_verified": len(SOURCE_HASHES),
                      "all_models": MODELS, "all_classes": CLASSES, "raster_dpi": 600,
                      "width_mm": WIDTH_MM, "bundle": str(bundle)}, indent=2))


if __name__ == "__main__":
    main()
