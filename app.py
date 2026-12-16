import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from eco_core import (load_data, reliability, evaluate_classifiers, evaluate_regressors, summarise,
                      drivers, PathModel, lever_effects, optimise_levers, choose_k, segment, classifiers,
                      CONSTRUCTS, LEVERS, TRAITS, DEMOG, PREDICTORS, NAMES, SEG_FEATURES, HIGH_INTENT)

st.set_page_config(page_title="Eco-Branding Strategic Decision Framework", page_icon="🌿",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0a1a0f 0%, #0d2416 50%, #0a1a0f 100%); color: #e8f5e9; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #081510 0%, #0d2416 100%); }
.metric-card { background: rgba(27,94,32,0.35); border: 1px solid #2e7d32; border-radius: 12px;
               padding: 16px; text-align: center; }
.metric-card h2 { color: #69f0ae; font-size: 1.9rem; margin: 0; }
.metric-card p { color: #a5d6a7; margin: 0; font-size: 0.8rem; text-transform: uppercase; }
.insight-box { background: rgba(105,240,174,0.08); border: 1px solid rgba(105,240,174,0.3);
               border-radius: 10px; padding: 12px 16px; margin: 8px 0; color: #c8e6c9; font-size: 0.9rem; }
.warning-box { background: rgba(255,193,7,0.08); border: 1px solid rgba(255,193,7,0.3);
               border-radius: 10px; padding: 12px 16px; margin: 8px 0; color: #fff9c4; font-size: 0.9rem; }
</style>""", unsafe_allow_html=True)

TPL = "plotly_dark"
BG = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "Dataset.csv")


def card(col, value, label):
    col.markdown(f"<div class='metric-card'><h2>{value}</h2><p>{label}</p></div>", unsafe_allow_html=True)


@st.cache_data
def get_data():
    items, sc, log = load_data(DATA)
    return items, sc, log


@st.cache_data
def get_model_results(_sc):
    cls = summarise(evaluate_classifiers(_sc, repeats=3), ["Accuracy", "F1", "ROC_AUC"])
    cls_noatt = summarise(evaluate_classifiers(_sc, features=LEVERS + TRAITS + DEMOG, repeats=3),
                          ["Accuracy", "ROC_AUC"])
    reg = summarise(evaluate_regressors(_sc, repeats=3), ["R2", "MAE"])
    return cls, cls_noatt, reg


@st.cache_data
def get_drivers(_sc):
    return drivers(_sc)


@st.cache_resource
def get_path(_sc):
    return PathModel(_sc)


items, sc, log = get_data()
path = get_path(sc)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div style='text-align:center;font-size:2.5rem'>🌿</div>", unsafe_allow_html=True)
    st.markdown("### Eco-Branding Decision Framework")
    st.markdown("**Data:** Bhale (2026), *Empirical Dataset on Green Marketing Effectiveness and "
                "Sustainable Consumption*, Mendeley Data, doi:10.17632/tz26kwv64c.1")
    st.markdown(f"**n = {len(sc)}** consumers · 5-point Likert scales")
    st.markdown(f"**High intent** = purchase-intention score ≥ {HIGH_INTENT}")
    st.markdown("---")
    st.caption("Cross-sectional survey: simulated lever effects are model-based associations, "
               "not proven causal effects.")

st.markdown("<h1 style='text-align:center;color:#69f0ae'>🌿 Strategic Decision-Optimization in Eco-Branding</h1>"
            "<p style='text-align:center;color:#a5d6a7'>A data-driven prescriptive framework on real green-consumer survey data</p>",
            unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)
card(k1, f"{len(sc)}", "Consumers")
card(k2, f"{sc.High_Intent.mean()*100:.1f}%", "High purchase intent")
card(k3, f"{sc.PI.mean():.2f}/5", "Mean intention")
card(k4, f"{sc.ATT.mean():.2f}/5", "Mean attitude")
card(k5, f"{sc.ENV.mean():.2f}/5", "Mean env. concern")

tabs = st.tabs(["📊 Data & Reliability", "🤖 Intent Prediction", "🔍 Drivers", "👥 Segmentation",
                "🎯 Strategy Optimizer", "📈 Scenario Simulator"])

# ---------------------------------------------------------------- 1 data
with tabs[0]:
    st.subheader("Constructs and reliability")
    rel = reliability(items, sc)
    st.dataframe(rel.round(2), use_container_width=True, hide_index=True)
    st.markdown("<div class='insight-box'>All constructs have Cronbach's α ≥ 0.70, so the 3-item "
                "averages are reliable scores.</div>", unsafe_allow_html=True)
    if len(log):
        st.markdown(f"<div class='warning-box'>Data cleaning: {len(log)} invalid cell(s) set to missing "
                    "(construct score uses the remaining items).</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        corr = sc[list(CONSTRUCTS)].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Construct correlations", template=TPL, aspect="auto")
        fig.update_layout(**BG, height=480)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(sc, x="PI", nbins=13, title="Purchase-intention scores", template=TPL,
                           color_discrete_sequence=["#69f0ae"])
        fig.add_vline(x=HIGH_INTENT, line_dash="dash", line_color="#ffea00",
                      annotation_text="High-intent threshold")
        fig.update_layout(**BG)
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- 2 prediction
with tabs[1]:
    st.subheader("Predicting high purchase intention (repeated 5-fold cross-validation)")
    if st.button("🚀 Run model evaluation"):
        cls, cls_noatt, reg = get_model_results(sc)
        st.markdown("**Classification: high vs. not-high intention**")
        st.dataframe(cls.round(3), use_container_width=True, hide_index=True)
        st.markdown("**Same models without attitude** (ad levers, traits and demographics only)")
        st.dataframe(cls_noatt.round(3), use_container_width=True, hide_index=True)
        st.markdown("**Regression: purchase-intention score (1–5)**")
        st.dataframe(reg.round(3), use_container_width=True, hide_index=True)
        st.markdown("<div class='insight-box'>Models are compared with a simple baseline. Attitude carries "
                    "most of the predictive signal; simple linear models perform as well as ensembles.</div>",
                    unsafe_allow_html=True)

    st.subheader("🔮 Live consumer prediction")
    cols = st.columns(5)
    profile = {}
    for i, c in enumerate(LEVERS + TRAITS + ["ATT"]):
        profile[c] = cols[i % 5].slider(NAMES[c], 1.0, 5.0, float(round(sc[c].mean(), 1)), 0.1)
    for c in DEMOG:
        profile[c] = int(sc[c].median())
    if st.button("🔮 Predict"):
        model = classifiers()["Logistic Regression"].fit(sc[PREDICTORS], sc["High_Intent"])
        prob = model.predict_proba(pd.DataFrame([profile])[PREDICTORS])[0, 1]
        colr = "#69f0ae" if prob >= 0.5 else "#f44336"
        st.markdown(f"<div style='border:2px solid {colr};border-radius:12px;padding:18px;text-align:center'>"
                    f"<h2 style='color:{colr}'>{'LIKELY HIGH INTENT' if prob >= 0.5 else 'UNLIKELY HIGH INTENT'}</h2>"
                    f"<p>Probability of high purchase intention: <b>{prob*100:.1f}%</b></p></div>",
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- 3 drivers
with tabs[2]:
    st.subheader("What drives green purchase intention?")
    drv = get_drivers(sc)
    d = drv.sort_values("Perm_importance")
    fig = px.bar(d, x="Perm_importance", y="Name", orientation="h", error_x="Perm_importance_sd",
                 title="Permutation importance (Random Forest)", template=TPL,
                 color_discrete_sequence=["#69f0ae"])
    fig.update_layout(**BG)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Path model: levers & traits → attitude → intention**")
    eff = path.coefficients()
    e = eff[eff.Feature.isin(LEVERS + TRAITS)].sort_values("Total_effect_on_PI")
    fig = go.Figure()
    fig.add_bar(x=e.Direct_effect_on_PI.fillna(0), y=e.Name, orientation="h", name="Direct", marker_color="#42a5f5")
    fig.add_bar(x=e.Indirect_effect_via_ATT, y=e.Name, orientation="h", name="Indirect via attitude",
                marker_color="#ffa726")
    fig.add_scatter(x=e.Total_effect_on_PI, y=e.Name, mode="markers", name="Total (net)",
                    marker=dict(symbol="diamond", size=10, color="white"))
    fig.update_layout(barmode="relative", template=TPL, **BG,
                      xaxis_title="Effect on intention per scale point")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(eff.round(3), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- 4 segmentation
with tabs[3]:
    st.subheader("Consumer segments (K-Means on health focus, eco concern, social influence, attitude)")
    kt = choose_k(sc)
    c1, c2 = st.columns([1, 2])
    with c1:
        k = st.slider("Number of segments (K)", 2, 6, 3)
        st.dataframe(kt.round(3), hide_index=True)
        st.caption("K = 3 has the highest silhouette score.")
    seg, prof = segment(sc, k)
    Xs = StandardScaler().fit_transform(sc[SEG_FEATURES])
    pcs = PCA(2).fit_transform(Xs)
    with c2:
        fig = px.scatter(x=pcs[:, 0], y=pcs[:, 1], color=seg.values, template=TPL, opacity=0.75,
                         labels={"x": "PC1", "y": "PC2", "color": "Segment"},
                         title=f"Segments in PCA space (K={k})")
        fig.update_layout(**BG)
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(prof.round(2), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- 5 optimizer
with tabs[4]:
    st.subheader("Optimal allocation of advertising improvements")
    st.markdown("Choose a total improvement budget (in scale points). The optimiser tests every way to "
                "spread it across the six advertising levers and ranks them by the predicted share of "
                "high-intent consumers.")
    c1, c2 = st.columns(2)
    budget = c1.select_slider("Total improvement budget (points)", options=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], value=2.0)
    cap = c2.select_slider("Maximum improvement per lever", options=[0.5, 1.0, 1.5, 2.0], value=1.5)
    if st.button("⚡ Optimise"):
        opt = optimise_levers(path, sc, budget=budget, step=0.5, max_per_lever=cap)
        base = path.high_intent_share(sc)
        best = opt.iloc[0]
        m1, m2, m3 = st.columns(3)
        card(m1, f"{base:.1f}%", "Current high intent (model)")
        card(m2, f"{best.HighIntent_pct:.1f}%", "With optimal mix")
        card(m3, f"{best.HighIntent_pct - base:+.1f} pp", "Improvement")
        mix = {NAMES[lv]: best[lv] for lv in LEVERS if best[lv] > 0}
        st.markdown("<div class='insight-box'><b>Optimal mix:</b> " +
                    ", ".join(f"{k} +{v:.1f}" for k, v in mix.items()) + "</div>", unsafe_allow_html=True)
        show = opt.head(10).rename(columns=NAMES)
        st.dataframe(show.round(2), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- 6 scenario
with tabs[5]:
    st.subheader("Scenario simulator")
    st.markdown("Raise one or more advertising levers. Attitude and purchase intention are re-predicted "
                "with the two-stage path model.")
    cols = st.columns(3)
    deltas = {}
    for i, lv in enumerate(LEVERS):
        deltas[lv] = cols[i % 3].slider(f"{NAMES[lv]} (+points)", 0.0, 2.0, 0.0, 0.1)
    deltas = {k: v for k, v in deltas.items() if v > 0}
    seg3, _ = segment(sc, 3)
    if st.button("🧪 Run scenario"):
        s = path.scenario_summary(sc, deltas)
        a, b, c, d = st.columns(4)
        card(a, f"{s['ATT_base']:.2f} → {s['ATT_new']:.2f}", "Mean attitude")
        card(b, f"{s['PI_base']:.2f} → {s['PI_new']:.2f}", "Mean intention")
        card(c, f"{s['HighIntent_base_pct']:.1f}%", "High intent now")
        card(d, f"{s['HighIntent_new_pct']:.1f}%", "High intent after")
        rows = []
        for g in sorted(seg3.unique()):
            sub = sc[seg3 == g]
            rows.append({"Segment": g, "Size": len(sub),
                         "High intent now (%)": path.high_intent_share(sub),
                         "High intent after (%)": path.high_intent_share(sub, deltas)})
        t = pd.DataFrame(rows)
        t["Change (pp)"] = t["High intent after (%)"] - t["High intent now (%)"]
        st.dataframe(t.round(2), use_container_width=True, hide_index=True)
        st.markdown("<div class='warning-box'>Survey data are cross-sectional, so these are model-based "
                    "associations. Confirm with an A/B test before large budget decisions.</div>",
                    unsafe_allow_html=True)
