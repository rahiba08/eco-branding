"""
All tables and figures for the eco-branding paper, from the REAL survey data.
Run:   python eco_results.py
Out:   paper_results/Eco_Paper_Results.xlsx and paper_results/fig*.png
Copy numbers into the paper only from these outputs.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from eco_core import (load_data, reliability, evaluate_classifiers, evaluate_regressors, summarise,
                      drivers, PathModel, lever_effects, optimise_levers, choose_k, segment,
                      CONSTRUCTS, LEVERS, TRAITS, DEMOG, NAMES, SEG_FEATURES, HIGH_INTENT)

OUT = "paper_results"
K = 3              # chosen by silhouette (see sheet "Choose K")
STEP = 0.5         # lever improvement used in the prescriptive simulation (scale points)
BUDGET = 2.0       # total improvement points for the optimiser


def main():
    os.makedirs(OUT, exist_ok=True)
    items, sc, log = load_data()
    rel = reliability(items, sc)
    codes = list(CONSTRUCTS)
    corr = sc[codes].corr()
    demo = pd.concat({c: sc[c].value_counts().sort_index() for c in DEMOG}, axis=1)

    cls_runs = evaluate_classifiers(sc)
    cls = summarise(cls_runs, ["Accuracy", "F1", "Precision", "Recall", "ROC_AUC"])
    cls_noatt = summarise(evaluate_classifiers(sc, features=LEVERS + TRAITS + DEMOG),
                          ["Accuracy", "F1", "ROC_AUC"])
    reg_runs = evaluate_regressors(sc)
    reg = summarise(reg_runs, ["R2", "MAE", "RMSE"])
    drv = drivers(sc)

    path = PathModel(sc)
    eff = path.coefficients()
    kt = choose_k(sc)
    seg, prof = segment(sc, K)
    lev_all = lever_effects(path, sc, step=STEP, segments=seg)
    opt = optimise_levers(path, sc, budget=BUDGET, step=STEP)
    single_best = lev_all[lev_all.Group == "All consumers"].sort_values("HighIntent_change_pp", ascending=False)
    base_share = path.high_intent_share(sc)
    scen = pd.DataFrame([
        {"Scenario": "Best single lever (+%.1f on %s)" % (BUDGET, single_best.iloc[0].Lever_name),
         **path.scenario_summary(sc, {single_best.iloc[0].Lever: BUDGET})},
        {"Scenario": "Equal spread (+%.2f on each lever)" % (BUDGET / len(LEVERS)),
         **path.scenario_summary(sc, {lv: BUDGET / len(LEVERS) for lv in LEVERS})},
        {"Scenario": "Optimised mix (" + ", ".join(f"{lv}+{opt.loc[0, lv]:.1f}" for lv in LEVERS if opt.loc[0, lv] > 0) + ")",
         **path.scenario_summary(sc, {lv: opt.loc[0, lv] for lv in LEVERS if opt.loc[0, lv] > 0})},
    ])
    seg_best = (lev_all[lev_all.Group != "All consumers"].sort_values("HighIntent_change_pp", ascending=False)
                .groupby("Group").head(2).sort_values(["Group", "HighIntent_change_pp"], ascending=[True, False]))

    # ---------------- figures
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(codes))); ax.set_xticklabels(codes, rotation=45)
    ax.set_yticks(range(len(codes))); ax.set_yticklabels(codes)
    for i in range(len(codes)):
        for j in range(len(codes)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, fraction=0.04); ax.set_title("Construct correlations (n = 600)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_correlations.png", dpi=300); plt.close(fig)

    d = drv.sort_values("Perm_importance")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(d.Name, d.Perm_importance, xerr=d.Perm_importance_sd, color="tab:green")
    ax.set_xlabel("Permutation importance (Random Forest, drop in R²)")
    ax.set_title("Drivers of green purchase intention")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_drivers.png", dpi=300); plt.close(fig)

    e = eff[eff.Feature.isin(LEVERS + TRAITS)].sort_values("Total_effect_on_PI")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(e.Name, e.Direct_effect_on_PI.fillna(0), color="tab:blue", label="Direct")
    ax.barh(e.Name, e.Indirect_effect_via_ATT, left=e.Direct_effect_on_PI.fillna(0).clip(lower=0),
            color="tab:orange", label="Indirect via attitude")
    ax.scatter(e.Total_effect_on_PI, e.Name, marker="D", color="black", s=22, zorder=3, label="Total (net)")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Effect on purchase intention per scale point")
    ax.legend(frameon=False, fontsize=8); ax.set_title("Total effects: levers and traits → attitude → intention")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_path_effects.png", dpi=300); plt.close(fig)

    Xs = StandardScaler().fit_transform(sc[SEG_FEATURES])
    pca = PCA(2).fit(Xs); pcs = pca.transform(Xs)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for s in sorted(seg.unique()):
        m = (seg == s).values
        ax.scatter(pcs[m, 0], pcs[m, 1], s=10, alpha=0.7, label=s)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.legend(fontsize=7, frameon=False); ax.set_title(f"Consumer segments (K-Means, K={K})")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_segments.png", dpi=300); plt.close(fig)

    piv = lev_all.pivot(index="Lever_name", columns="Group", values="HighIntent_change_pp")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    piv.plot(kind="barh", ax=ax, width=0.8)
    ax.set_xlabel(f"Change in high-intent share (percentage points) for +{STEP} on the lever")
    ax.set_ylabel(""); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Prescriptive simulation: lever impact by segment")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_lever_by_segment.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(kt.K, kt.Silhouette, "o-", color="tab:green"); ax.set_xlabel("K"); ax.set_ylabel("Silhouette")
    ax.set_title("Choosing the number of segments")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_choose_k.png", dpi=300); plt.close(fig)

    # ---------------- Excel
    with pd.ExcelWriter(f"{OUT}/Eco_Paper_Results.xlsx", engine="openpyxl") as xw:
        pd.DataFrame({"Item": ["Data", "Sample", "Scale", "High intent", "Cleaning", "Validation",
                               "Prescriptive model", "Caution"],
                      "Value": ["Bhale (2026), Empirical Dataset on Green Marketing Effectiveness and Sustainable Consumption, Mendeley Data V1, doi:10.17632/tz26kwv64c.1",
                                f"n = {len(sc)} respondents",
                                "5-point Likert; construct score = mean of 3 items",
                                f"PI >= {HIGH_INTENT} ({sc.High_Intent.mean():.1%} of respondents)",
                                f"{len(log)} invalid cell(s) set to missing (see sheet Cleaning log)",
                                "Repeated (5x) 5-fold cross-validation; mean and SD reported",
                                "Two-stage linear path model: levers+traits -> attitude -> intention; high-intent share = mean P(PI>=3.5) using the model residual SD (expected share)",
                                "Cross-sectional survey: simulated lever effects are associations, not proven causal effects"]}) \
            .to_excel(xw, sheet_name="README", index=False)
        log.to_excel(xw, sheet_name="Cleaning log", index=False)
        demo.to_excel(xw, sheet_name="Demographics")
        rel.round(3).to_excel(xw, sheet_name="Reliability", index=False)
        corr.round(3).to_excel(xw, sheet_name="Correlations")
        cls.round(3).to_excel(xw, sheet_name="Classification", index=False)
        cls_noatt.round(3).to_excel(xw, sheet_name="Classification no ATT", index=False)
        reg.round(3).to_excel(xw, sheet_name="Regression PI", index=False)
        drv.round(3).to_excel(xw, sheet_name="Drivers", index=False)
        eff.round(3).to_excel(xw, sheet_name="Path effects", index=False)
        kt.round(3).to_excel(xw, sheet_name="Choose K", index=False)
        prof.round(2).to_excel(xw, sheet_name="Segments", index=False)
        lev_all.round(3).to_excel(xw, sheet_name="Lever effects", index=False)
        seg_best.round(3).to_excel(xw, sheet_name="Best levers by segment", index=False)
        opt.head(15).round(3).to_excel(xw, sheet_name="Optimiser top 15", index=False)
        scen.round(3).to_excel(xw, sheet_name="Scenarios", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(11, min(60, len(str(col[0].value)) + 3))

    pd.set_option("display.width", 220)
    print(cls.round(3).to_string(index=False)); print(reg.round(3).to_string(index=False))
    print(prof.round(2).to_string(index=False)); print(seg_best.round(2).to_string(index=False))
    print(opt.head(5).round(2).to_string(index=False)); print(scen.round(2).to_string(index=False))
    print(f"\nDone. All numbers in {OUT}/Eco_Paper_Results.xlsx")


if __name__ == "__main__":
    main()
