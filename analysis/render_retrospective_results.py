"""Tables and figures for the descriptive saved-output audit, with no model fitting."""
from pathlib import Path
import hashlib
import json
import subprocess
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.text import Text
import numpy as np
import pandas as pd
import fitz

HERE=Path(__file__).resolve().parent
DATA=HERE/"evidence/retrospective"
FIG=HERE/"figures/retrospective"
PREVIEW=HERE/"working/retrospective_figures"
MODELS=["scibert","concat_ccro","gated_ccro","gated_lexical"]
NAMES=dict(zip(MODELS,["SciBERT","CCRO concat.","Gated CCRO","Gated lexical"]))
CLASSES=["Incorporate","Extend","Based on","Negate","Criticize","Contrast","Compare","Discuss"]
SHORT=["Inc.","Ext.","Base","Neg.","Crit.","Cont.","Comp.","Disc."]
STYLE=json.loads((HERE/"figures/master_style.json").read_text())
COLORS=STYLE["model_colors"]; MARKERS=STYLE["model_markers"]
MM=1/25.4
FILES={}

def read(name): return pd.read_csv(DATA/(name+".csv"))
def table(name,header,rows,spec=None):
    spec=spec or "l"+"r"*(len(header)-1)
    lines=[r"\begin{tabular}{"+spec+"}",r"\toprule"," & ".join(header)+r" \\",r"\midrule"]
    lines += [" & ".join(map(str,row))+r" \\" for row in rows]
    lines += [r"\bottomrule",r"\end{tabular}"]
    (HERE/"tables"/(name+".tex")).write_text("\n".join(lines)+"\n",encoding="utf-8")
def save(fig,name,data_name):
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    for t in fig.findobj(match=Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        b=t.get_window_extent(renderer)
        assert b.x0>=-1 and b.y0>=-1 and b.x1<=fig.bbox.width+1 and b.y1<=fig.bbox.height+1,(name,t.get_text(),tuple(b.bounds))
    for ext in ["pdf","svg","png"]:
        kw={"dpi":600} if ext=="png" else {"metadata":{"CreationDate":None,"ModDate":None}} if ext=="pdf" else {"metadata":{"Date":None}}
        fig.savefig(FIG/(name+"."+ext),**kw)
    with fitz.open(FIG/(name+".pdf")) as doc:
        assert not doc[0].get_images()
        assert all("DejaVuSans" in f[3] and f[1]=="ttf" for f in doc[0].get_fonts())
    poppler=shutil.which("pdftoppm.exe") or shutil.which("pdftoppm")
    if poppler is None:
        raise RuntimeError("Install Poppler and add pdftoppm to PATH for PDF preview checks.")
    subprocess.run([poppler,"-r","150","-singlefile","-png",str(FIG/(name+".pdf")),str(PREVIEW/name)],check=True,capture_output=True)
    FILES[name]={"dimensions_mm":(fig.get_size_inches()*25.4).tolist(),"source_csv":data_name,"png_dpi":600,"fonts_embedded":True,"text_within_boundary":True,"hashes":{ext:hashlib.sha256((FIG/(name+"."+ext)).read_bytes()).hexdigest() for ext in ["pdf","svg","png"]}}
    plt.close(fig)
def axes(fig,x,y,w,h):
    width,height=fig.get_size_inches()*25.4
    return fig.add_axes([x/width,y/height,w/width,h/height])
def vector_bar(cb):
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")

def main():
    FIG.mkdir(parents=True,exist_ok=True); PREVIEW.mkdir(parents=True,exist_ok=True)
    (HERE/"tables").mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"axes.linewidth":.8,"pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"retrospective-ccro","savefig.facecolor":"white"})
    decomp=read("count_decomposition").set_index(["condition","class"])
    table("relative_count_bias_all",["Class"]+[NAMES[m] for m in MODELS],[[c]+[f"{decomp.loc[m,c]['relative_count_bias_percent']:+.1f}" for m in MODELS] for c in CLASSES])
    table("error_decomposition",["Class","TP","FP","FN",r"$FP-FN$"],[[c]+[f"{decomp.loc['gated_ccro',c][k]:.1f}" for k in ["mean_TP","mean_FP","mean_FN","net_count_bias"]] for c in CLASSES])
    cov=read("dictionary_coverage").set_index("class")
    table("dictionary_coverage",["Class",r"$n$","Any hit",r"Any (\%)","Own hit",r"Own (\%)"],[[c,int(cov.loc[c,"instances"]),int(cov.loc[c,"any_direct_trigger"]),f"{cov.loc[c,'any_coverage_percent']:.2f}",int(cov.loc[c,"matching_reference_trigger"]),f"{cov.loc[c,'matching_coverage_percent']:.2f}"] for c in CLASSES])
    perf=read("coverage_strata_performance").set_index(["condition","stratum"])
    table("covered_performance",["Condition",r"\shortstack{Covered\\macro-F1}",r"\shortstack{Uncovered\\macro-F1}",r"\shortstack{Covered\\accuracy}",r"\shortstack{Uncovered\\accuracy}"],[[NAMES[m]]+[f"{perf.loc[m,s][k]:.2f}" for k in ["macro_f1_percent","accuracy_percent"] for s in ["covered","uncovered"]] for m in MODELS])
    levels=read("aggregation_levels").set_index("condition")
    table("aggregation_levels",["Condition",r"\shortstack{All-corpus\\TV}",r"\shortstack{Cohort pooled\\TV}",r"\shortstack{Citation-weighted\\paper TV}",r"\shortstack{Equal-paper\\TV}"],[[NAMES[m]]+[f"{levels.loc[m,k]:.2f}" for k in levels.columns] for m in MODELS])
    dist=read("paper_error_distribution").set_index("condition")
    table("paper_error_distribution",["Condition","Mean","Median","SD",r"$Q_1$",r"$Q_3$","IQR",r"$P_{90}$","Max"],[[NAMES[m]]+[f"{dist.loc[m,k]:.2f}" for k in ["mean_tv_percent","median_tv_percent","sd_across_papers_percent","q1_tv_percent","q3_tv_percent","iqr_tv_pp","p90_tv_percent","max_tv_percent"]] for m in MODELS])
    rank=read("ranking_summary").set_index(["condition","class"])
    table("ranking_complete",["Class"]+[NAMES[m] for m in MODELS],[[c]+[f"{rank.loc[m,c]['mean_spearman_rho']:.2f} / {rank.loc[m,c]['mean_top10_jaccard']:.2f}" for m in MODELS] for c in CLASSES])
    z=read("zeroing_net_correctness").set_index(["condition","class"])
    table("zeroing_correctness",["Class","Full TP","Zero TP",r"$\Delta$ correct"],[[c]+[int(z.loc["gated_ccro",c][k]) for k in ["full_true_positive_evaluations","zero_true_positive_evaluations","full_minus_zero_correct_evaluations"]] for c in CLASSES+["ALL"]])
    comp=read("model_complexity").set_index("condition")
    table("complexity",["Condition",r"\shortstack{Stored params\\(millions)}",r"\shortstack{Nonencoder\\params}",r"\shortstack{Mean fold\\minutes}","Macro-F1"],[[NAMES[m],f"{comp.loc[m,'total_parameters']/1e6:.3f}",f"{int(comp.loc[m,'nonencoder_parameters']):,}",f"{comp.loc[m,'mean_fold_runtime_minutes']:.1f}",f"{comp.loc[m,'mean_fold_macro_f1_percent']:.2f}"] for m in MODELS])
    agree=read("model_agreement")
    table("model_agreement",["Pair",r"\shortstack{Same\\prediction}",r"\shortstack{Both\\correct}",r"\shortstack{Same wrong\\class}",r"\shortstack{Different,\\one correct}",r"\shortstack{Different,\\both wrong}"],[[NAMES[r.model_a]+" / "+NAMES[r.model_b]]+[f"{getattr(r,k):.2f}" for k in ["agreement_percent","both_correct_percent","same_wrong_class_percent","disagree_one_correct_percent","disagree_both_wrong_percent"]] for r in agree.itertuples()])
    cases=read("paper_cases")
    table("paper_cases",["Case","Target",r"$n$"]+[NAMES[m] for m in MODELS],[[kind,r.target_id,r.citations]+[f"{getattr(r,m+'_mean_tv_percent'):.2f}" for m in MODELS] for kind,r in zip(["Minimum","Median","Maximum"],cases.itertuples())])
    report=json.loads((DATA/"report.json").read_text())
    co=report["consistency"]
    table("consistency_summary",["Quantity","Value"],[["Conflicting canonical-text groups",co["conflicting_groups"]],["Instances in conflicting groups",co["instances_in_conflicting_groups"]],["Groups with conflicting same-target pairs",co["groups_with_same_target_conflicting_pairs"]],["Groups with conflicting different-target pairs",co["groups_with_different_target_conflicting_pairs"]],["Groups with conflicting same-source pairs",co["groups_with_same_source_conflicting_pairs"]],["Canonical-text majority oracle correct",co["canonical_majority_oracle_correct"]],["Exact-text majority oracle correct",co["exact_text_majority_oracle_correct"]]])
    cm=read("confusion_matrices")
    def matrix(model,column):
        return cm[cm.condition==model].pivot(index="reference_class",columns="predicted_class",values=column).reindex(index=CLASSES,columns=CLASSES).to_numpy()
    fig=plt.figure(figsize=(STYLE["figure_width_mm"]*MM,117*MM))
    ax=axes(fig,31,29,83,82); a=matrix("gated_ccro","row_percent")
    mesh=ax.pcolormesh(np.arange(9),np.arange(9),a,cmap="Blues",vmin=0,vmax=100,edgecolors="white",linewidth=.5)
    ax.set_ylim(8,0); ax.set_xticks(np.arange(8)+.5,CLASSES,rotation=45,ha="right"); ax.set_yticks(np.arange(8)+.5,CLASSES)
    ax.tick_params(length=0,pad=3); ax.set_xlabel("Predicted class",labelpad=5); ax.set_ylabel("Reference class",labelpad=5)
    for i in range(8):
        for j in range(8): ax.text(j+.5,i+.5,f"{a[i,j]:.1f}",ha="center",va="center",fontsize=8,color="white" if a[i,j]>55 else "#17212B")
    cb=fig.colorbar(mesh,cax=axes(fig,116,29,3,82)); cb.set_label("Reference-row percentage (%)",fontsize=8); cb.ax.tick_params(labelsize=7.5,length=2); cb.outline.set_visible(False)
    vector_bar(cb); save(fig,"gated_confusion","confusion_matrices.csv")
    for column,name in [("row_percent","all_row_confusions"),("column_percent","all_column_confusions")]:
        fig=plt.figure(figsize=(160*MM,151*MM))
        for k,m in enumerate(MODELS):
            x=15+80*(k%2); bottom=88 if k<2 else 20
            ax=axes(fig,x,bottom,58,53); a=matrix(m,column)
            mesh=ax.pcolormesh(np.arange(9),np.arange(9),a,cmap="Blues",vmin=0,vmax=100,edgecolors="white",linewidth=.4)
            ax.set_ylim(8,0); ax.set_xticks(np.arange(8)+.5,SHORT,rotation=45,ha="right",fontsize=7.5); ax.set_yticks(np.arange(8)+.5,SHORT,fontsize=7.5); ax.tick_params(length=0,pad=2)
            ax.text(0,1.04,f"({chr(97+k)}) {NAMES[m]}",transform=ax.transAxes,fontsize=8)
            for i in range(8):
                for j in range(8): ax.text(j+.5,i+.5,f"{a[i,j]:.0f}",ha="center",va="center",fontsize=7,color="white" if a[i,j]>55 else "#17212B")
        cb=fig.colorbar(mesh,cax=axes(fig,48,9,73,2.5),orientation="horizontal",ticks=[0,25,50,75,100]); cb.outline.set_visible(False); cb.set_label("Percentage (%)",fontsize=8,labelpad=2); cb.ax.tick_params(labelsize=7,length=2)
        vector_bar(cb); save(fig,name,"confusion_matrices.csv")
    errors=read("paper_profile_errors")
    fig=plt.figure(figsize=(STYLE["figure_width_mm"]*MM,82*MM)); ax=axes(fig,16,19,109,58)
    rng=np.random.default_rng(20261128)
    data=[errors[(errors.condition==m)&errors.main_cohort].mean_repetition_tv_percent.to_numpy() for m in MODELS]
    bp=ax.boxplot(data,positions=np.arange(4),widths=.5,showfliers=False,patch_artist=True,medianprops={"color":"#17212B","linewidth":1.2},whiskerprops={"linewidth":.8},capprops={"linewidth":.8})
    for k,m in enumerate(MODELS):
        bp["boxes"][k].set(facecolor="white",edgecolor=COLORS[m],linewidth=1.1)
        ax.scatter(k+rng.uniform(-.16,.16,len(data[k])),data[k],s=10,color=COLORS[m],marker=MARKERS[m],alpha=.55,zorder=3,linewidths=0)
    ax.set_xticks(range(4),["SciBERT","CCRO\nconcat.","Gated\nCCRO","Gated\nlexical"]); ax.set_ylim(0,100); ax.set_ylabel("Mean repetition paper TV error (%)")
    ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",color="#E2E5E8",linewidth=.5); ax.set_axisbelow(True)
    save(fig,"paper_error_distribution","paper_profile_errors.csv")
    fig=plt.figure(figsize=(160*MM,130*MM))
    for k,m in enumerate(MODELS):
        ax=axes(fig,14+80*(k%2),78 if k<2 else 17,60,43); e=errors[errors.condition==m]
        for main in [False,True]:
            s=e[e.main_cohort==main]; ax.scatter(s.citations,s.mean_repetition_tv_percent,s=13,facecolors=COLORS[m] if main else "none",edgecolors=COLORS[m],linewidths=.6,marker="o",alpha=.65)
        ax.set_xscale("log"); ax.set_xlim(.85,850); ax.set_ylim(-2,102); ax.axvline(10,color="#555C64",linestyle="--",linewidth=.8); ax.set_xticks([1,10,100],labels=["1","10","100"])
        ax.text(0,1.07,f"({chr(97+k)}) {NAMES[m]}",transform=ax.transAxes,fontsize=8)
        ax.spines[["top","right"]].set_visible(False); ax.tick_params(labelsize=7.5)
        if k%2==0: ax.set_ylabel("Paper TV error (%)",fontsize=8)
        if k>=2: ax.set_xlabel("Observed citations (log scale)",fontsize=8)
    save(fig,"paper_error_frequency","paper_profile_errors.csv")
    profiles=read("paper_case_profiles")
    fig=plt.figure(figsize=(160*MM,183*MM))
    for k,case in enumerate(cases.itertuples()):
        values=profiles[profiles.selection==case.selection].set_index("class").reindex(CLASSES)
        a=np.vstack([values.reference_share_percent.to_numpy()]+[values[m+"_mean_share_percent"].to_numpy() for m in MODELS])
        ax=axes(fig,33,139-53*k,122,36)
        mesh=ax.pcolormesh(np.arange(9),np.arange(6),a,cmap="Blues",vmin=0,vmax=100,edgecolors="white",linewidth=.5)
        ax.set_ylim(5,0); ax.set_yticks(np.arange(5)+.5,["Reference"]+[NAMES[m] for m in MODELS]); ax.tick_params(length=0,labelsize=7.5)
        ax.set_xticks(np.arange(8)+.5,CLASSES if k==2 else [""]*8,rotation=40,ha="right")
        ax.text(0,1.12,f"({chr(97+k)}) {case.target_id} (n = {case.citations})",transform=ax.transAxes,fontsize=9)
        for i in range(5):
            for j in range(8): ax.text(j+.5,i+.5,f"{a[i,j]:.0f}",ha="center",va="center",fontsize=8,color="white" if a[i,j]>55 else "#17212B")
    cb=fig.colorbar(mesh,cax=axes(fig,51,9,82,2.5),orientation="horizontal",ticks=[0,25,50,75,100]); cb.outline.set_visible(False); cb.set_label("Share of observed citations (%)",fontsize=8,labelpad=2); cb.ax.tick_params(labelsize=7,length=2)
    vector_bar(cb); save(fig,"paper_profile_cases","paper_case_profiles.csv")
    audit={"renderer_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"figures":FILES,"data_hashes":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob("*.csv"))},"style_source":"figures/master_style.json","data_source":"evidence/retrospective/input_hashes.json","error_bars":"None. Box plots show empirical cross-paper distributions, not model confidence intervals.","new_significance_tests":False}
    (DATA/"figure_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":list(FILES),"tables_generated":12},indent=2))

if __name__=="__main__":main()
