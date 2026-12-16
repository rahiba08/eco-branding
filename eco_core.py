"""
Core analysis for the eco-branding framework on REAL survey data.

Data: Bhale, S. (2026). Empirical Dataset on Green Marketing Effectiveness and Sustainable
Consumption. Mendeley Data, V1. doi:10.17632/tz26kwv64c.1   (n = 600, 5-point Likert, CC BY 4.0
- check the licence on the dataset page)

Used by both app.py (Streamlit) and eco_results.py (paper tables/figures), so the app and
the paper always show the same numbers.
"""
import itertools
from scipy.stats import norm
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              RandomForestRegressor, GradientBoostingRegressor)
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, precision_score,
                             recall_score, r2_score, mean_absolute_error)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.inspection import permutation_importance

# ---------------------------------------------------------------- constructs
# Column prefix in Dataset.csv -> construct code. AR_TAM / AR_TC are mapped to the dataset
# description's "Ad Message Credibility (AMC)" and "Celebrity Credibility (CC)".
CONSTRUCTS = {
    "GC": ("AC_GC", "Green Colour"),
    "EP": ("AC_EP", "Eco-label Presence"),
    "PF": ("AC_PF", "Positive Ad Framing"),
    "AL": ("AC_AL", "Advertisement Length"),
    "AMC": ("AR_TAM", "Ad Message Credibility"),
    "CC": ("AR_TC", "Celebrity Credibility"),
    "HC": ("HC", "Health Consciousness"),
    "ENV": ("ENV", "Environmental Concern"),
    "SI": ("SI", "Social Influence"),
    "ATT": ("ATT", "Attitude Toward Green Products"),
    "PI": ("PI", "Green Purchase Intention"),
}
LEVERS = ["GC", "EP", "PF", "AL", "AMC", "CC"]          # what a brand can change in its advertising
TRAITS = ["HC", "ENV", "SI"]                            # consumer characteristics
DEMOG = ["Gender", "Age_Group", "Education", "Monthly_Income"]
PREDICTORS = LEVERS + TRAITS + ["ATT"] + DEMOG
SEG_FEATURES = ["HC", "ENV", "SI", "ATT"]
HIGH_INTENT = 3.5                                        # PI >= 3.5 = agrees on average
NAMES = {k: v[1] for k, v in CONSTRUCTS.items()}


def item_cols(code):
    return [f"{CONSTRUCTS[code][0]}_{i}" for i in (1, 2, 3)]


def load_data(path="data/Dataset.csv"):
    """Load, clean and score the survey. Returns (raw items, construct scores, cleaning log)."""
    raw = pd.read_csv(path, dtype=str)
    log = []
    num = raw.apply(pd.to_numeric, errors="coerce")
    for c in raw.columns:
        bad = num[c].isna() & raw[c].notna()
        for r in raw.index[bad]:
            log.append({"Respondent_ID": raw.loc[r, "Respondent_ID"], "Column": c,
                        "Value": raw.loc[r, c], "Action": "set missing; construct score = mean of the other items"})
    items = num
    scores = pd.DataFrame({"Respondent_ID": items["Respondent_ID"]})
    for code in CONSTRUCTS:
        scores[code] = items[item_cols(code)].mean(axis=1, skipna=True)   # mean of available items
    for c in DEMOG:
        scores[c] = items[c]
    scores["High_Intent"] = (scores["PI"] >= HIGH_INTENT).astype(int)
    return items, scores, pd.DataFrame(log)


def cronbach_alpha(x):
    x = x.dropna()
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def reliability(items, scores):
    rows = []
    for code in CONSTRUCTS:
        cols = item_cols(code)
        rows.append({"Code": code, "Construct": NAMES[code], "Items": len(cols),
                     "Cronbach_alpha": cronbach_alpha(items[cols]),
                     "Mean": scores[code].mean(), "SD": scores[code].std()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- prediction
def classifiers():
    return {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=42)}


def regressors():
    return {"Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=42)}


def evaluate_classifiers(scores, features=PREDICTORS, repeats=5):
    """Repeated stratified 5-fold cross-validation for High_Intent."""
    X, y = scores[features], scores["High_Intent"]
    rows = []
    for name, model in classifiers().items():
        for rep in range(repeats):
            cv = StratifiedKFold(5, shuffle=True, random_state=rep)
            prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            pred = (prob >= 0.5).astype(int)
            rows.append({"Model": name, "Repeat": rep, "Accuracy": accuracy_score(y, pred),
                         "F1": f1_score(y, pred), "Precision": precision_score(y, pred),
                         "Recall": recall_score(y, pred), "ROC_AUC": roc_auc_score(y, prob)})
    base = max(y.mean(), 1 - y.mean())
    rows.append({"Model": "Majority-class baseline", "Repeat": 0, "Accuracy": base, "F1": 0.0,
                 "Precision": 0.0, "Recall": 0.0, "ROC_AUC": 0.5})
    return pd.DataFrame(rows)


def evaluate_regressors(scores, features=PREDICTORS, target="PI", repeats=5):
    X, y = scores[features], scores[target]
    rows = []
    for name, model in regressors().items():
        for rep in range(repeats):
            pred = cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=rep))
            rows.append({"Model": name, "Repeat": rep, "R2": r2_score(y, pred),
                         "MAE": mean_absolute_error(y, pred),
                         "RMSE": float(np.sqrt(((y - pred) ** 2).mean()))})
    rows.append({"Model": "Mean baseline", "Repeat": 0, "R2": 0.0,
                 "MAE": float((y - y.mean()).abs().mean()), "RMSE": float(y.std(ddof=0))})
    return pd.DataFrame(rows)


def summarise(df, metrics):
    g = df.groupby("Model")[metrics].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for m in metrics:
        out[m] = g[(m, "mean")]
        out[m + "_sd"] = g[(m, "std")].fillna(0)
    return out.reset_index()


def drivers(scores, features=PREDICTORS):
    """Standardised linear coefficients + permutation importance (Random Forest) for PI."""
    X, y = scores[features], scores["PI"]
    Xs = (X - X.mean()) / X.std()
    lin = LinearRegression().fit(Xs, y)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1).fit(X, y)
    pi = permutation_importance(rf, X, y, n_repeats=20, random_state=42, n_jobs=-1)
    # bootstrap 95% CI for standardised coefficients
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(500):
        idx = rng.integers(0, len(X), len(X))
        boots.append(LinearRegression().fit(Xs.iloc[idx], y.iloc[idx]).coef_)
    boots = np.array(boots)
    out = pd.DataFrame({"Feature": features,
                        "Name": [NAMES.get(f, f) for f in features],
                        "Std_coef": lin.coef_,
                        "CI_low": np.percentile(boots, 2.5, axis=0),
                        "CI_high": np.percentile(boots, 97.5, axis=0),
                        "Perm_importance": pi.importances_mean,
                        "Perm_importance_sd": pi.importances_std})
    out["Significant_95"] = (out.CI_low > 0) | (out.CI_high < 0)
    return out.sort_values("Perm_importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- two-stage path model
class PathModel:
    """Levers + traits -> Attitude -> Purchase intention (two linear stages, like a simple SEM path model).
    Used for prescriptive simulation: changing a lever moves attitude, and both move intention."""

    def __init__(self, scores):
        self.att_feats = LEVERS + TRAITS + DEMOG
        self.pi_feats = LEVERS + TRAITS + ["ATT"] + DEMOG
        self.m_att = LinearRegression().fit(scores[self.att_feats], scores["ATT"])
        self.m_pi = LinearRegression().fit(scores[self.pi_feats], scores["PI"])
        self.resid_sd = float(np.std(scores["PI"] - self.m_pi.predict(scores[self.pi_feats])))

    def coefficients(self):
        a = pd.DataFrame({"Feature": self.att_feats, "Effect_on_ATT": self.m_att.coef_})
        b = pd.DataFrame({"Feature": self.pi_feats, "Direct_effect_on_PI": self.m_pi.coef_})
        out = a.merge(b, on="Feature", how="outer")
        b_att = dict(zip(self.pi_feats, self.m_pi.coef_))["ATT"]
        out["Indirect_effect_via_ATT"] = out["Effect_on_ATT"].fillna(0) * b_att
        out["Total_effect_on_PI"] = out["Direct_effect_on_PI"].fillna(0) + out["Indirect_effect_via_ATT"]
        out.insert(1, "Name", out.Feature.map(lambda f: NAMES.get(f, f)))
        return out

    def simulate(self, scores, deltas):
        """deltas: {lever: +points on the 1-5 scale}. Each consumer's lever score is raised (capped at 5);
        attitude moves by the model-predicted change; intention is re-predicted.
        Returns new PI scores (observed PI + predicted change, kept in 1-5)."""
        new = scores.copy()
        for k, v in deltas.items():
            new[k] = (new[k] + v).clip(1, 5)
        d_att = self.m_att.predict(new[self.att_feats]) - self.m_att.predict(scores[self.att_feats])
        new["ATT"] = (scores["ATT"] + d_att).clip(1, 5)
        d_pi = self.m_pi.predict(new[self.pi_feats]) - self.m_pi.predict(scores[self.pi_feats])
        return (scores["PI"] + d_pi).clip(1, 5), new["ATT"]

    def high_intent_share(self, scores, deltas=None):
        """Expected share (%) of consumers with intention >= HIGH_INTENT: for each consumer
        P(PI >= 3.5) = Phi((predicted PI - 3.5) / residual SD), averaged. Using probabilities
        avoids the step effect of 3-item scores (which move in 1/3 steps)."""
        base_pred = self.m_pi.predict(scores[self.pi_feats])
        if deltas:
            pi_new, _ = self.simulate(scores, deltas)
            pred = base_pred + (pi_new - scores["PI"]).values
        else:
            pred = base_pred
        return float(norm.cdf((pred - HIGH_INTENT) / self.resid_sd).mean() * 100)

    def scenario_summary(self, scores, deltas):
        pi_new, att_new = self.simulate(scores, deltas)
        return {"ATT_base": scores["ATT"].mean(), "ATT_new": att_new.mean(),
                "PI_base": scores["PI"].mean(), "PI_new": pi_new.mean(),
                "HighIntent_base_pct": self.high_intent_share(scores),
                "HighIntent_new_pct": self.high_intent_share(scores, deltas)}


def lever_effects(path, scores, step=0.5, segments=None):
    """Effect of raising each lever by `step` points, overall and per segment."""
    rows = []
    groups = {"All consumers": scores.index}
    if segments is not None:
        for s in sorted(segments.unique()):
            groups[s] = scores.index[segments == s]
    for g, idx in groups.items():
        sub = scores.loc[idx]
        base = path.high_intent_share(sub)
        for lv in LEVERS:
            pi_new, _ = path.simulate(sub, {lv: step})
            new = path.high_intent_share(sub, {lv: step})
            rows.append({"Group": g, "Lever": lv, "Lever_name": NAMES[lv], "Step": step,
                         "PI_change": pi_new.mean() - sub["PI"].mean(),
                         "HighIntent_base_pct": base, "HighIntent_new_pct": new,
                         "HighIntent_change_pp": new - base})
    return pd.DataFrame(rows)


def optimise_levers(path, scores, budget=2.0, step=0.5, max_per_lever=1.5):
    """Search every way to spend `budget` improvement points across the levers (in `step` units)
    and return all allocations ranked by predicted high-intent share."""
    units = int(round(budget / step))
    cap = int(round(max_per_lever / step))
    rows = []
    for combo in itertools.product(range(cap + 1), repeat=len(LEVERS)):
        if sum(combo) != units:
            continue
        deltas = {lv: c * step for lv, c in zip(LEVERS, combo) if c}
        pi_new, _ = path.simulate(scores, deltas)
        rows.append({**{lv: c * step for lv, c in zip(LEVERS, combo)},
                     "PI_mean": pi_new.mean(), "HighIntent_pct": path.high_intent_share(scores, deltas)})
    return pd.DataFrame(rows).sort_values("HighIntent_pct", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- segmentation
def choose_k(scores, ks=range(2, 7)):
    X = StandardScaler().fit_transform(scores[SEG_FEATURES])
    rows = []
    for k in ks:
        km = KMeans(k, random_state=42, n_init=20).fit(X)
        rows.append({"K": k, "Inertia": km.inertia_, "Silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def segment(scores, k=3):
    X = StandardScaler().fit_transform(scores[SEG_FEATURES])
    lab = KMeans(k, random_state=42, n_init=20).fit_predict(X)
    prof = scores.assign(Seg=lab).groupby("Seg").agg(
        Size=("PI", "size"), HC=("HC", "mean"), ENV=("ENV", "mean"), SI=("SI", "mean"),
        ATT=("ATT", "mean"), PI=("PI", "mean"), HighIntent_pct=("High_Intent", "mean"))
    prof["HighIntent_pct"] *= 100
    prof["Share_pct"] = prof["Size"] / len(scores) * 100
    names = name_segments(prof, scores)
    prof.insert(0, "Segment", [names[i] for i in prof.index])
    return pd.Series([names[i] for i in lab], index=scores.index, name="Segment"), prof.reset_index(drop=True)


def name_segments(prof, scores):
    """Unique, data-based names from each segment's z-profile on the segmentation traits."""
    z = (prof[SEG_FEATURES] - scores[SEG_FEATURES].mean()) / scores[SEG_FEATURES].std()
    short = {"HC": "Health Focus", "ENV": "Eco Concern", "SI": "Social Influence", "ATT": "Green Attitude"}
    names, used = {}, set()
    for i in z.mean(axis=1).sort_values(ascending=False).index:
        r = z.loc[i]
        if (r > 0.3).sum() >= 3:
            n = "Committed Green Enthusiasts"
        elif (r < -0.3).sum() >= 3:
            n = "Disengaged Conventionals"
        else:
            hi = [short[f] for f in SEG_FEATURES if r[f] > 0.3]
            lo = [short[f] for f in SEG_FEATURES if r[f] < -0.3]
            n = ("High " + " & ".join(hi) if hi else "Low " + " & ".join(lo) if lo else "Moderate Mainstream")
        base, k = n, 2
        while n in used:
            n = f"{base} {k}"; k += 1
        names[i] = n; used.add(n)
    return names
