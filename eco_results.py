"""
Reproducible results for the eco-branding paper.
Runs exactly the same analysis as app.py (same data generator, splits, models and formulas)
without the Streamlit interface, and exports EVERY number and figure the paper needs.

Run:   python eco_results.py
Needs: pip install numpy pandas scikit-learn matplotlib openpyxl
Output: paper_results/Eco_Paper_Results.xlsx and paper_results/*.png

Rule for the paper: copy numbers only from these outputs.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import f1_score, precision_score, recall_score, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

OUT = "paper_results"
N, MAIN_SEED = 500, 42
ROBUST_SEEDS = list(range(1, 11))          # 10 extra datasets for mean ± std
FEATURES = ["Env_Concern", "Eco_Knowledge", "Social_Influence", "Price_Sensitivity",
            "Brand_Trust", "Digital_Engagement", "Age", "Income"]
SEG_FEATURES = ["Env_Concern", "Eco_Knowledge", "Brand_Trust", "Price_Sensitivity",
                "Digital_Engagement", "Social_Influence", "WTP_Premium_Pct"]
TRUE_WTP = {"Env_Concern": 0.8, "Eco_Knowledge": 0.5, "Brand_Trust": 0.6,
            "Price_Sensitivity": -0.4, "Social_Influence": 0.3,
            "Digital_Engagement": 0.0, "Age": 0.0, "Income": 0.0}


# ---------------------------------------------------------------- identical to app.py
def generate_dataset(n=500, seed=42):
    np.random.seed(seed)
    ages = np.random.normal(35, 10, n).clip(18, 70).astype(int)
    incomes = np.random.lognormal(10.5, 0.5, n).clip(20000, 200000)
    env_concern = np.random.beta(3, 2, n) * 10
    eco_knowledge = np.random.beta(2, 2, n) * 10
    social_inf = np.random.beta(2, 3, n) * 10
    price_sens = np.random.beta(3, 2, n) * 10
    brand_trust = np.random.beta(2.5, 2, n) * 10
    digital_eng = np.random.beta(2, 2, n) * 10
    signal = (0.30 * env_concern + 0.20 * eco_knowledge + 0.15 * brand_trust + 0.10 * social_inf
              - 0.15 * price_sens + 0.05 * (incomes / 20000))
    purchase_score = signal + np.random.normal(0, 0.8, n)
    purchase_intent = (purchase_score > purchase_score.mean()).astype(int)
    wtp_signal = (5 + 0.8 * env_concern + 0.5 * eco_knowledge + 0.6 * brand_trust
                  - 0.4 * price_sens + 0.3 * social_inf)
    wtp = (wtp_signal + np.random.normal(0, 3, n)).clip(0, 50)
    regions = np.random.choice(["North", "South", "East", "West", "Central"], n, p=[0.2] * 5)
    gen_labels = pd.cut(ages, bins=[17, 27, 42, 57, 70], labels=["Gen-Z", "Millennial", "Gen-X", "Boomer"])
    channels = np.random.choice(["Social Media", "Email", "In-store", "TV", "Word-of-Mouth"], n,
                                p=[0.35, 0.2, 0.2, 0.1, 0.15])
    df = pd.DataFrame({
        "Age": ages, "Income": incomes.round(0),
        "Env_Concern": env_concern.round(2), "Eco_Knowledge": eco_knowledge.round(2),
        "Social_Influence": social_inf.round(2), "Price_Sensitivity": price_sens.round(2),
        "Brand_Trust": brand_trust.round(2), "Digital_Engagement": digital_eng.round(2),
        "WTP_Premium_Pct": wtp.round(2), "Purchase_Intent": purchase_intent,
        "Region": regions, "Generation": gen_labels.astype(str), "Preferred_Channel": channels})
    # noise-free parts, kept only to compute the best achievable scores (not used as features)
    df.attrs["oracle_intent"] = (signal > purchase_score.mean()).astype(int)
    df.attrs["wtp_signal"] = wtp_signal.clip(0, 50)
    return df


# ---------------------------------------------------------------- identical to app.py
def name_segments(profile, data):
    """Give every segment a unique, data-based name.
    Rules are checked in order; a segment that matches a name already used gets
    the next rule, and the last resort names it after its most distinctive feature."""
    feats = ["Env_Concern","Eco_Knowledge","Brand_Trust","Price_Sensitivity",
             "Digital_Engagement","Social_Influence"]
    z = (profile[feats] - data[feats].mean()) / data[feats].std()
    nice = {"Env_Concern":"Env. Concern","Eco_Knowledge":"Eco-Knowledge","Brand_Trust":"Brand Trust",
            "Price_Sensitivity":"Price Sensitivity","Digital_Engagement":"Digital Engagement",
            "Social_Influence":"Social Influence"}
    rules = [
        ("🌍 Committed Green Champions",     lambda r: r["Env_Concern"] > 0.4 and r["Brand_Trust"] > 0.4),
        ("😐 Indifferent Conventionals",     lambda r: r["Env_Concern"] < -0.4 and r["Brand_Trust"] < -0.4),
        ("💸 Budget-Conscious Eco Aspirants", lambda r: r["Price_Sensitivity"] > 0.4),
        ("📱 Digital-Native Eco Explorers",  lambda r: r["Digital_Engagement"] > 0.4),
        ("🤝 Trust-Led Pragmatists",         lambda r: r["Brand_Trust"] > 0.4 and r["Env_Concern"] < 0),
        ("🌿 Concerned but Sceptical",       lambda r: r["Env_Concern"] > 0.2 and r["Brand_Trust"] < -0.4),
    ]
    names, used = {}, set()
    order = z.abs().max(axis=1).sort_values(ascending=False).index   # most distinctive first
    for seg in order:
        r = z.loc[seg]
        lbl = next((n for n, rule in rules if n not in used and rule(r)), None)
        if lbl is None:
            top = r.abs().idxmax()
            lbl = f"🌱 {'High' if r[top] > 0 else 'Low'} {nice[top]} Group"
            k = 2
            while lbl in used:
                lbl = f"🌱 {'High' if r[top] > 0 else 'Low'} {nice[top]} Group {k}"; k += 1
        names[seg] = lbl; used.add(lbl)
    return names


# ---------------------------------------------------------------- analyses
def classify(df):
    X, y = df[FEATURES], df["Purchase_Intent"]
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.25, random_state=42, stratify=y)
    sc = StandardScaler().fit(X.iloc[idx_tr])
    Xtr, Xte, ytr, yte = sc.transform(X.iloc[idx_tr]), sc.transform(X.iloc[idx_te]), y.iloc[idx_tr], y.iloc[idx_te]
    rows, models = [], {}
    for name, m in [("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
                    ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, random_state=42)),
                    ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42))]:
        p = m.fit(Xtr, ytr).predict(Xte)
        rows.append({"Model": name, "Accuracy": (p == yte).mean(), "F1": f1_score(yte, p),
                     "Precision": precision_score(yte, p), "Recall": recall_score(yte, p), "n_test": len(yte)})
        models[name] = m
    oracle = df.attrs["oracle_intent"][idx_te]
    rows.append({"Model": "Oracle (true noise-free score)", "Accuracy": (oracle == yte.values).mean(),
                 "F1": f1_score(yte, oracle), "Precision": precision_score(yte, oracle),
                 "Recall": recall_score(yte, oracle), "n_test": len(yte)})
    return pd.DataFrame(rows), models, sc


def regress(df):
    X, y = df[FEATURES], df["WTP_Premium_Pct"]
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.25, random_state=42)
    rows, models = [], {}
    for name, m in [("Gradient Boosting Regressor", GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)),
                    ("Random Forest Regressor", RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)),
                    ("Linear Regression", LinearRegression())]:
        p = m.fit(X.iloc[idx_tr], y.iloc[idx_tr]).predict(X.iloc[idx_te])
        rows.append({"Model": name, "R2": r2_score(y.iloc[idx_te], p),
                     "MAE_pct_points": np.abs(y.iloc[idx_te] - p).mean(),
                     "RMSE_pct_points": np.sqrt(((y.iloc[idx_te] - p) ** 2).mean()), "n_test": len(idx_te)})
        models[name] = m
    sig = df.attrs["wtp_signal"][idx_te]
    rows.append({"Model": "Oracle (true noise-free equation)", "R2": r2_score(y.iloc[idx_te], sig),
                 "MAE_pct_points": np.abs(y.iloc[idx_te] - sig).mean(),
                 "RMSE_pct_points": np.sqrt(((y.iloc[idx_te] - sig) ** 2).mean()), "n_test": len(idx_te)})
    return pd.DataFrame(rows), models


def segment(df):
    Xs = StandardScaler().fit_transform(df[SEG_FEATURES])
    inertia = [KMeans(k, random_state=42, n_init=10).fit(Xs).inertia_ for k in range(2, 9)]
    seg = KMeans(4, random_state=42, n_init=10).fit_predict(Xs)
    d = df.assign(Segment=seg)
    prof = d.groupby("Segment").agg(Size=("Age", "size"), Env_Concern=("Env_Concern", "mean"),
                                    Brand_Trust=("Brand_Trust", "mean"), Price_Sensitivity=("Price_Sensitivity", "mean"),
                                    Digital_Engagement=("Digital_Engagement", "mean"),
                                    WTP_Pct=("WTP_Premium_Pct", "mean"), Intent_Pct=("Purchase_Intent", "mean"))
    prof["Intent_Pct"] *= 100
    prof["Share_Pct"] = prof["Size"] / len(d) * 100
    full = d.groupby("Segment")[["Env_Concern", "Eco_Knowledge", "Brand_Trust", "Price_Sensitivity",
                                 "Digital_Engagement", "Social_Influence"]].mean()
    names = name_segments(full, d)                         # same naming as app.py
    prof.insert(0, "Label", [names[k][2:] if names[k][1] == " " else names[k] for k in prof.index])
    pca = PCA(2).fit(Xs)
    return prof.round(2), inertia, pca.transform(Xs), seg, pca.explained_variance_ratio_


def strategy_score(df, cert, edu, transp, digital, infl, premium):
    s = (df["Env_Concern"] * (cert / 10) * 2.0 + df["Eco_Knowledge"] * (edu / 10) * 1.5 +
         df["Brand_Trust"] * (transp / 10) * 1.5 + df["Digital_Engagement"] * (digital / 100) * 1.5 +
         df["Social_Influence"] * (infl / 10) * 1.0 +
         (10 - df["Price_Sensitivity"]) * max(0, (1 - premium / 50)) * 1.5)
    MAX_SCORE = 10*2.0 + 10*1.5 + 10*1.5 + 10*1.5 + 10*1.0 + 10*1.5   # same fixed scale as app.py
    return (s / MAX_SCORE * 100).round(1)             # rounded exactly like app.py


def scenario(df, d_trust=1.5, d_know=2.0, d_price=0.0, d_env=0.0, cls=None, reg=None, sc=None):
    d = df.copy()
    d["Brand_Trust"] = (d["Brand_Trust"] + d_trust).clip(0, 10)
    d["Eco_Knowledge"] = (d["Eco_Knowledge"] + d_know).clip(0, 10)
    d["Price_Sensitivity"] = (d["Price_Sensitivity"] - d_price).clip(0, 10)
    d["Env_Concern"] = (d["Env_Concern"] + d_env).clip(0, 10)
    wtp_new = (5 + 0.8 * d.Env_Concern + 0.5 * d.Eco_Knowledge + 0.6 * d.Brand_Trust
               - 0.4 * d.Price_Sensitivity + 0.3 * d.Social_Influence).clip(0, 50)
    f = lambda x: (0.30 * x.Env_Concern + 0.20 * x.Eco_Knowledge + 0.15 * x.Brand_Trust
                   + 0.10 * x.Social_Influence - 0.15 * x.Price_Sensitivity)
    thr = f(df).mean()
    wtp_base = (5 + 0.8 * df.Env_Concern + 0.5 * df.Eco_Knowledge + 0.6 * df.Brand_Trust
                - 0.4 * df.Price_Sensitivity + 0.3 * df.Social_Influence).clip(0, 50)
    out = {"Intent_base_pct (formula)": (f(df) > thr).mean() * 100,      # same method as scenario
           "Intent_new_pct (formula)": (f(d) > thr).mean() * 100,
           "WTP_base_pct (formula)": wtp_base.mean(), "WTP_new_pct (formula)": wtp_new.mean()}
    # same scenario estimated with TRAINED models, exactly as in app.py (trained on all consumers)
    msc = StandardScaler().fit(df[FEATURES])
    mclf = GradientBoostingClassifier(n_estimators=100, random_state=42).fit(msc.transform(df[FEATURES]), df.Purchase_Intent)
    mreg = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42).fit(df[FEATURES], df.WTP_Premium_Pct)
    out["Intent_base_pct (trained GB model)"] = mclf.predict(msc.transform(df[FEATURES])).mean() * 100
    out["Intent_new_pct (trained GB model)"] = mclf.predict(msc.transform(d[FEATURES])).mean() * 100
    out["WTP_base_pct (trained GBR model)"] = mreg.predict(df[FEATURES]).mean()
    out["WTP_new_pct (trained GBR model)"] = mreg.predict(d[FEATURES]).mean()
    return out


def roi(df, budget=100000, social=40, email=20):
    store = 100 - social - email
    r = pd.DataFrame({"Channel": ["Social Media", "Email", "In-Store/Other"],
                      "Budget_$": [budget * social / 100, budget * email / 100, budget * store / 100],
                      "Avg_Conversion_%": [df[df.Preferred_Channel == c].Purchase_Intent.mean() * 100
                                           for c in ["Social Media", "Email", "In-store"]]})
    r["Expected_Conversions"] = (r["Budget_$"] / 15 * r["Avg_Conversion_%"] / 100).round(0)
    r["Est_Revenue_$"] = (r["Expected_Conversions"] * df.WTP_Premium_Pct.mean() * 5).round(0)
    r["ROI_%"] = ((r["Est_Revenue_$"] - r["Budget_$"]) / r["Budget_$"] * 100).round(1)
    return r


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    df = generate_dataset(N, MAIN_SEED)
    num = ["Env_Concern", "Eco_Knowledge", "Social_Influence", "Price_Sensitivity", "Brand_Trust",
           "Digital_Engagement", "WTP_Premium_Pct", "Purchase_Intent", "Age", "Income"]
    desc = df[num].describe().T.round(2)
    corr = df[num].corr().round(2)
    gen = df.groupby("Generation").agg(n=("Age", "size"), Intent_pct=("Purchase_Intent", "mean"))
    gen["Intent_pct"] *= 100
    reg_ = df.groupby("Region").agg(n=("Age", "size"), WTP_pct=("WTP_Premium_Pct", "mean"))

    cls_tab, cls_models, sc = classify(df)
    reg_tab, reg_models = regress(df)
    rf = cls_models["Random Forest"]
    imp = pd.DataFrame({"Feature": FEATURES, "RF_importance": rf.feature_importances_}).sort_values("RF_importance", ascending=False)

    # parameter recovery: can a linear model recover the true WTP weights?
    lin = reg_models["Linear Regression"]
    rec = pd.DataFrame({"Feature": FEATURES, "True_weight": [TRUE_WTP[f] for f in FEATURES],
                        "Estimated_weight": lin.coef_})

    prof, inertia, pcs, seg, evr = segment(df)

    configs = {"Baseline": dict(cert=6, edu=6, transp=7, digital=50, infl=5, premium=15),
               "Green Aggressive": dict(cert=9, edu=6, transp=9, digital=70, infl=5, premium=20),
               "Price Competitive": dict(cert=6, edu=6, transp=7, digital=50, infl=5, premium=8)}
    strat = []
    for name, c in configs.items():
        s = strategy_score(df, **c)
        strat.append({"Scenario": name, **c, "Avg_score_0_100": s.mean(),
                      "Pct_consumers_score_ge_40": (s >= 40).mean() * 100})
    strat = pd.DataFrame(strat)

    scen = scenario(df)
    scen_tab = pd.DataFrame([scen]).T.reset_index()
    scen_tab.columns = ["Metric", "Value"]
    revenue = 100000 * (scen["Intent_new_pct (formula)"] - scen["Intent_base_pct (formula)"]) / 100 * 45
    scen_tab.loc[len(scen_tab)] = ["Extra buyers x $45 for 100,000 consumers (formula)", revenue]
    roi_tab = roi(df)

    # robustness over 10 more datasets
    rob = []
    for s_ in ROBUST_SEEDS:
        d = generate_dataset(N, s_)
        c, _, _ = classify(d); r, _ = regress(d)
        for _, row in c.iterrows():
            rob.append({"Seed": s_, "Task": "Classification", "Model": row.Model, "Score": row.Accuracy})
        for _, row in r.iterrows():
            rob.append({"Seed": s_, "Task": "WTP regression (R2)", "Model": row.Model, "Score": row.R2})
    rob = pd.DataFrame(rob)
    rob_sum = rob.groupby(["Task", "Model"]).Score.agg(["mean", "std"]).round(3).reset_index()

    # ---- figures
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(num))); ax.set_yticklabels(num, fontsize=7)
    for i in range(len(num)):
        for j in range(len(num)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, fraction=0.04); ax.set_title("Feature correlation matrix")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_correlation.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(imp.Feature[::-1], imp.RF_importance[::-1], color="tab:green")
    ax.set_xlabel("Random Forest importance"); ax.set_title("Purchase-intent feature importance")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_feature_importance.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k in sorted(np.unique(seg)):
        m = seg == k
        ax.scatter(pcs[m, 0], pcs[m, 1], s=12, alpha=0.7, label=f"{k}: {prof.loc[k, 'Label']}")
    ax.set_xlabel(f"PC1 ({evr[0]:.0%} variance)"); ax.set_ylabel(f"PC2 ({evr[1]:.0%} variance)")
    ax.legend(fontsize=7, frameon=False); ax.set_title("Consumer segments (K-Means, K=4) in PCA space")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_segments_pca.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(range(2, 9), inertia, "o-", color="tab:green"); ax.set_xlabel("K"); ax.set_ylabel("WCSS")
    ax.set_title("Elbow method"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_elbow.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    lab = ["Purchase intent (%)", "WTP premium (%)"]
    base = [scen["Intent_base_pct (formula)"], scen["WTP_base_pct (formula)"]]
    new = [scen["Intent_new_pct (formula)"], scen["WTP_new_pct (formula)"]]
    x = np.arange(2)
    ax.bar(x - 0.2, base, 0.4, label="Baseline", color="grey")
    ax.bar(x + 0.2, new, 0.4, label="Eco-education +2, transparency +1.5", color="tab:green")
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Prescriptive scenario simulation")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_scenario.png", dpi=300); plt.close(fig)

    with pd.ExcelWriter(f"{OUT}/Eco_Paper_Results.xlsx", engine="openpyxl") as xw:
        pd.DataFrame({"Item": ["Source", "Dataset", "Splits", "Robustness", "Note"],
                      "Value": ["Same code as app.py (generator, models, formulas)",
                                f"n={N}, seed={MAIN_SEED} (app default)",
                                "Classification: 75/25 stratified, random_state=42; WTP: 75/25, random_state=42",
                                f"10 additional datasets, seeds {ROBUST_SEEDS[0]}-{ROBUST_SEEDS[-1]}",
                                "Oracle rows = best possible score given the noise in the generator"]}) \
            .to_excel(xw, sheet_name="README", index=False)
        desc.to_excel(xw, sheet_name="Descriptive stats")
        corr.to_excel(xw, sheet_name="Correlations")
        gen.round(2).to_excel(xw, sheet_name="Generations")
        reg_.round(2).to_excel(xw, sheet_name="Regions")
        cls_tab.round(3).to_excel(xw, sheet_name="Classification", index=False)
        imp.round(3).to_excel(xw, sheet_name="Feature importance", index=False)
        reg_tab.round(3).to_excel(xw, sheet_name="WTP regression", index=False)
        rec.round(3).to_excel(xw, sheet_name="Weight recovery", index=False)
        prof.to_excel(xw, sheet_name="Segments")
        strat.round(2).to_excel(xw, sheet_name="Strategy scenarios", index=False)
        scen_tab.round(2).to_excel(xw, sheet_name="Prescriptive scenario", index=False)
        roi_tab.to_excel(xw, sheet_name="Channel ROI", index=False)
        rob_sum.to_excel(xw, sheet_name="Robustness 10 seeds", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(12, min(55, len(str(col[0].value)) + 4))

    print(cls_tab.round(3).to_string(index=False)); print(reg_tab.round(3).to_string(index=False))
    print(prof.to_string()); print(strat.round(1).to_string(index=False))
    print(scen_tab.round(2).to_string(index=False)); print(rob_sum.to_string(index=False))
    print(f"\nDone. All numbers in {OUT}/Eco_Paper_Results.xlsx")


if __name__ == "__main__":
    main()
