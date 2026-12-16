import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, r2_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Eco-Branding Strategic Decision Framework",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

    .stApp { background: linear-gradient(135deg, #0a1a0f 0%, #0d2416 50%, #0a1a0f 100%); color: #e8f5e9; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #081510 0%, #0d2416 100%);
        border-right: 1px solid #1b5e20;
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(27,94,32,0.4), rgba(13,36,22,0.8));
        border: 1px solid #2e7d32;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .metric-card h2 { color: #69f0ae; font-size: 2.2rem; margin: 0; }
    .metric-card p  { color: #a5d6a7; margin: 0; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase; }

    .section-header {
        background: linear-gradient(90deg, rgba(46,125,50,0.3), transparent);
        border-left: 4px solid #69f0ae;
        padding: 10px 16px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 20px;
    }
    .section-header h3 { color: #69f0ae; margin: 0; font-family: 'Syne', sans-serif; }

    .stSelectbox label, .stSlider label, .stNumberInput label,
    .stMultiSelect label { color: #a5d6a7 !important; }

    .stTabs [data-baseweb="tab"] { color: #a5d6a7; font-family: 'Syne', sans-serif; }
    .stTabs [aria-selected="true"] { color: #69f0ae; border-bottom-color: #69f0ae; }

    .insight-box {
        background: rgba(105,240,174,0.08);
        border: 1px solid rgba(105,240,174,0.3);
        border-radius: 10px;
        padding: 14px 18px;
        margin: 10px 0;
        color: #c8e6c9;
        font-size: 0.9rem;
    }
    .warning-box {
        background: rgba(255,193,7,0.08);
        border: 1px solid rgba(255,193,7,0.3);
        border-radius: 10px;
        padding: 14px 18px;
        margin: 10px 0;
        color: #fff9c4;
        font-size: 0.9rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #2e7d32, #1b5e20);
        color: #69f0ae;
        border: 1px solid #69f0ae;
        border-radius: 8px;
        font-family: 'Syne', sans-serif;
        font-weight: 600;
        padding: 10px 24px;
        transition: all 0.3s;
    }
    .stButton > button:hover { background: linear-gradient(135deg,#388e3c,#2e7d32); transform: translateY(-2px); box-shadow: 0 4px 20px rgba(105,240,174,0.3); }

    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# DATA GENERATOR
# ════════════════════════════════════════════════════════════════════
@st.cache_data
def generate_dataset(n=500, seed=42):
    np.random.seed(seed)
    ages          = np.random.normal(35, 10, n).clip(18, 70).astype(int)
    incomes       = np.random.lognormal(10.5, 0.5, n).clip(20000, 200000)
    env_concern   = np.random.beta(3, 2, n) * 10          # 0-10
    eco_knowledge = np.random.beta(2, 2, n) * 10
    social_inf    = np.random.beta(2, 3, n) * 10
    price_sens    = np.random.beta(3, 2, n) * 10
    brand_trust   = np.random.beta(2.5, 2, n) * 10
    digital_eng   = np.random.beta(2, 2, n) * 10

    # Purchase intention (target) – logistic-inspired
    purchase_score = (
        0.30 * env_concern +
        0.20 * eco_knowledge +
        0.15 * brand_trust +
        0.10 * social_inf -
        0.15 * price_sens +
        0.05 * (incomes / 20000) +
        np.random.normal(0, 0.8, n)
    )
    purchase_intent = (purchase_score > purchase_score.mean()).astype(int)

    # Willingness to Pay Premium (0-50 %)
    wtp = (
        5 + 0.8*env_concern + 0.5*eco_knowledge +
        0.6*brand_trust - 0.4*price_sens +
        0.3*social_inf + np.random.normal(0, 3, n)
    ).clip(0, 50)

    regions    = np.random.choice(["North","South","East","West","Central"], n, p=[0.2,0.2,0.2,0.2,0.2])
    gen_labels = pd.cut(ages, bins=[17,27,42,57,70], labels=["Gen-Z","Millennial","Gen-X","Boomer"])
    channels   = np.random.choice(["Social Media","Email","In-store","TV","Word-of-Mouth"], n, p=[0.35,0.2,0.2,0.1,0.15])

    df = pd.DataFrame({
        "Age": ages, "Income": incomes.round(0),
        "Env_Concern": env_concern.round(2),
        "Eco_Knowledge": eco_knowledge.round(2),
        "Social_Influence": social_inf.round(2),
        "Price_Sensitivity": price_sens.round(2),
        "Brand_Trust": brand_trust.round(2),
        "Digital_Engagement": digital_eng.round(2),
        "WTP_Premium_Pct": wtp.round(2),
        "Purchase_Intent": purchase_intent,
        "Region": regions,
        "Generation": gen_labels.astype(str),
        "Preferred_Channel": channels,
    })
    return df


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


# ════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:20px 0'>
        <div style='font-size:3rem'>🌿</div>
        <h2 style='color:#69f0ae; font-family:Syne,sans-serif; margin:0; font-size:1.1rem'>ECO-BRANDING</h2>
        <p style='color:#4caf50; font-size:0.75rem; letter-spacing:0.1em'>STRATEGIC DECISION FRAMEWORK</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Dataset Controls")
    n_samples = st.slider("Number of Consumers", 200, 2000, 500, 50)
    random_seed = st.number_input("Random Seed", 1, 999, 42)

    st.markdown("### 🎯 Filter Consumers")
    regions_filter = st.multiselect("Regions", ["North","South","East","West","Central"],
                                    default=["North","South","East","West","Central"])
    gen_filter = st.multiselect("Generations", ["Gen-Z","Millennial","Gen-X","Boomer"],
                                default=["Gen-Z","Millennial","Gen-X","Boomer"])

    st.markdown("---")
    st.markdown("<p style='color:#4caf50; font-size:0.75rem; text-align:center'>Marketing Analytics Project<br>© 2025</p>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# LOAD & FILTER DATA
# ════════════════════════════════════════════════════════════════════
df_raw = generate_dataset(n_samples, random_seed)
df = df_raw[df_raw["Region"].isin(regions_filter) & df_raw["Generation"].isin(gen_filter)].copy()

if df.empty:
    st.warning("No data matches your filters. Please adjust the sidebar.")
    st.stop()


# ════════════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='text-align:center; padding:30px 0 10px'>
    <h1 style='color:#69f0ae; font-family:Syne,sans-serif; font-size:2.2rem; margin:0'>
        🌿 Strategic Decision-Optimization in Eco-Branding
    </h1>
    <p style='color:#a5d6a7; font-size:1rem; margin-top:6px'>
        A Data-Driven Prescriptive Framework for Green Consumer Dynamics
    </p>
</div>
""", unsafe_allow_html=True)

# ── KPI row ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
cards = [
    (k1, f"{len(df):,}", "Consumers Analysed"),
    (k2, f"{df['Purchase_Intent'].mean()*100:.1f}%", "Purchase Intent Rate"),
    (k3, f"{df['WTP_Premium_Pct'].mean():.1f}%", "Avg. WTP Premium"),
    (k4, f"{df['Brand_Trust'].mean():.2f}/10", "Avg. Brand Trust"),
    (k5, f"{df['Env_Concern'].mean():.2f}/10", "Avg. Env. Concern"),
]
for col, val, label in cards:
    col.markdown(f"""
    <div class='metric-card'>
        <h2>{val}</h2>
        <p>{label}</p>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📊 Dashboard",
    "🤖 Purchase Intent Predictor",
    "👥 Consumer Segmentation",
    "💰 WTP Regression",
    "🎯 Strategy Optimizer",
    "📈 Prescriptive Analytics",
])

PLOTLY_TEMPLATE = "plotly_dark"
GREEN_SEQ  = px.colors.sequential.Greens
GREEN_DIV  = px.colors.diverging.RdYlGn
GREEN_QUAL = ["#69f0ae","#00e676","#76ff03","#ffea00","#ff6d00","#f44336","#ce93d8","#80deea"]


# ════════════════════════════════════════════════════════════════════
# TAB 1 – DASHBOARD
# ════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("<div class='section-header'><h3>📊 Exploratory Data Dashboard</h3></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        # Purchase intent by generation
        gen_intent = df.groupby("Generation")["Purchase_Intent"].mean().reset_index()
        gen_intent.columns = ["Generation","Intent Rate"]
        fig = px.bar(gen_intent, x="Generation", y="Intent Rate",
                     color="Intent Rate", color_continuous_scale=GREEN_SEQ,
                     title="Purchase Intent Rate by Generation",
                     template=PLOTLY_TEMPLATE)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#c8e6c9", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # WTP by region
        region_wtp = df.groupby("Region")["WTP_Premium_Pct"].mean().reset_index()
        fig = px.bar(region_wtp, x="Region", y="WTP_Premium_Pct",
                     color="WTP_Premium_Pct", color_continuous_scale=GREEN_SEQ,
                     title="Average WTP Premium % by Region",
                     template=PLOTLY_TEMPLATE)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#c8e6c9", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        # Scatter: Env Concern vs WTP
        fig = px.scatter(df, x="Env_Concern", y="WTP_Premium_Pct",
                         color="Purchase_Intent", color_continuous_scale=GREEN_DIV,
                         opacity=0.6, trendline="ols",
                         title="Environmental Concern vs WTP Premium",
                         labels={"Env_Concern":"Env. Concern (0-10)",
                                 "WTP_Premium_Pct":"WTP Premium %",
                                 "Purchase_Intent":"Intent"},
                         template=PLOTLY_TEMPLATE)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        # Channel distribution pie
        chan = df["Preferred_Channel"].value_counts().reset_index()
        chan.columns = ["Channel","Count"]
        fig = px.pie(chan, values="Count", names="Channel",
                     title="Preferred Marketing Channel Distribution",
                     color_discrete_sequence=GREEN_QUAL,
                     template=PLOTLY_TEMPLATE, hole=0.4)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
        st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.markdown("<div class='section-header'><h3>🔥 Correlation Heatmap</h3></div>", unsafe_allow_html=True)
    numeric_cols = ["Env_Concern","Eco_Knowledge","Social_Influence","Price_Sensitivity",
                    "Brand_Trust","Digital_Engagement","WTP_Premium_Pct","Purchase_Intent","Age","Income"]
    corr = df[numeric_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn",
                    title="Feature Correlation Matrix", template=PLOTLY_TEMPLATE, aspect="auto")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9", height=480)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'><h3>🗃️ Raw Dataset Preview</h3></div>", unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True, height=300)


# ════════════════════════════════════════════════════════════════════
# TAB 2 – PURCHASE INTENT PREDICTOR
# ════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("<div class='section-header'><h3>🤖 Green Purchase Intent Classifier</h3></div>", unsafe_allow_html=True)

    features = ["Env_Concern","Eco_Knowledge","Social_Influence",
                "Price_Sensitivity","Brand_Trust","Digital_Engagement","Age","Income"]
    X = df[features]
    y = df["Purchase_Intent"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    col_m, col_p = st.columns([1,2])
    with col_m:
        model_choice = st.selectbox("Select Classifier", ["Random Forest","Gradient Boosting","Logistic Regression"])
        n_estimators = st.slider("Estimators (trees)", 50, 300, 100, 25) if model_choice != "Logistic Regression" else 100

    with col_p:
        st.markdown("""
        <div class='insight-box'>
        🧠 <b>Model Objective:</b> Predict whether a consumer will purchase an eco-friendly product
        based on psychographic and demographic features using supervised ML.<br><br>
        Three algorithms are compared: <b>Random Forest</b> (ensemble bagging), 
        <b>Gradient Boosting</b> (sequential ensemble), and <b>Logistic Regression</b> (probabilistic baseline).
        </div>""", unsafe_allow_html=True)

    if st.button("🚀 Train Classifier"):
        scaler = StandardScaler()
        Xs_train = scaler.fit_transform(X_train)
        Xs_test  = scaler.transform(X_test)

        if model_choice == "Random Forest":
            clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
        elif model_choice == "Gradient Boosting":
            clf = GradientBoostingClassifier(n_estimators=n_estimators, random_state=42)
        else:
            clf = LogisticRegression(max_iter=1000, random_state=42)

        clf.fit(Xs_train, y_train)
        y_pred = clf.predict(Xs_test)
        y_prob = clf.predict_proba(Xs_test)[:,1]
        acc = (y_pred == y_test).mean()

        r1, r2, r3 = st.columns(3)
        r1.markdown(f"<div class='metric-card'><h2>{acc*100:.1f}%</h2><p>Accuracy</p></div>", unsafe_allow_html=True)
        report = classification_report(y_test, y_pred, output_dict=True)
        r2.markdown(f"<div class='metric-card'><h2>{report['1']['f1-score']*100:.1f}%</h2><p>F1 Score (Intent=1)</p></div>", unsafe_allow_html=True)
        r3.markdown(f"<div class='metric-card'><h2>{report['1']['precision']*100:.1f}%</h2><p>Precision</p></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        ca, cb = st.columns(2)

        with ca:
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Greens",
                            labels=dict(x="Predicted", y="Actual"),
                            x=["No Intent","Intent"], y=["No Intent","Intent"],
                            title="Confusion Matrix", template=PLOTLY_TEMPLATE)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
            st.plotly_chart(fig, use_container_width=True)

        with cb:
            # Feature Importance
            if hasattr(clf, "feature_importances_"):
                imp = pd.DataFrame({"Feature": features, "Importance": clf.feature_importances_}).sort_values("Importance")
            else:
                imp = pd.DataFrame({"Feature": features, "Importance": np.abs(clf.coef_[0])}).sort_values("Importance")
            fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale=GREEN_SEQ,
                         title="Feature Importance", template=PLOTLY_TEMPLATE)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        # ROC-like probability distribution
        prob_df = pd.DataFrame({"Probability": y_prob, "Actual": y_test.values})
        fig = px.histogram(prob_df, x="Probability", color="Actual",
                           barmode="overlay", nbins=40,
                           color_discrete_map={0:"#f44336",1:"#69f0ae"},
                           title="Predicted Probability Distribution by Class",
                           template=PLOTLY_TEMPLATE)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
        st.plotly_chart(fig, use_container_width=True)

    # ── Live Prediction ──────────────────────────────────────────────
    st.markdown("<div class='section-header'><h3>🔮 Live Consumer Prediction</h3></div>", unsafe_allow_html=True)
    st.markdown("Enter a consumer profile to predict purchase intent in real time.")

    p1,p2,p3,p4 = st.columns(4)
    ec  = p1.slider("Env. Concern",     0.0, 10.0, 7.0, 0.1)
    ek  = p2.slider("Eco Knowledge",    0.0, 10.0, 6.0, 0.1)
    si  = p3.slider("Social Influence", 0.0, 10.0, 5.0, 0.1)
    ps  = p4.slider("Price Sensitivity",0.0, 10.0, 4.0, 0.1)
    p5,p6,p7,p8 = st.columns(4)
    bt  = p5.slider("Brand Trust",       0.0, 10.0, 7.0, 0.1)
    de  = p6.slider("Digital Engagement",0.0,10.0, 6.0, 0.1)
    ag  = p7.slider("Age",              18,  70,   30)
    inc = p8.number_input("Income ($)", 20000, 200000, 60000, 5000)

    if st.button("🔮 Predict Intent"):
        # quick RF for live prediction
        sc2  = StandardScaler()
        Xf   = sc2.fit_transform(X)
        clf2 = RandomForestClassifier(100, random_state=42).fit(Xf, y)
        inp  = sc2.transform([[ec,ek,si,ps,bt,de,ag,inc]])
        prob = clf2.predict_proba(inp)[0][1]
        pred = clf2.predict(inp)[0]
        color = "#69f0ae" if pred else "#f44336"
        label = "✅ LIKELY TO PURCHASE" if pred else "❌ UNLIKELY TO PURCHASE"
        st.markdown(f"""
        <div style='background:rgba(0,0,0,0.4); border:2px solid {color}; border-radius:14px;
                    padding:24px; text-align:center; margin-top:16px'>
            <h2 style='color:{color}; font-family:Syne,sans-serif'>{label}</h2>
            <p style='color:#c8e6c9; font-size:1.1rem'>Purchase Probability: <b style='color:{color}'>{prob*100:.1f}%</b></p>
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# TAB 3 – CONSUMER SEGMENTATION
# ════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("<div class='section-header'><h3>👥 K-Means Green Consumer Segmentation</h3></div>", unsafe_allow_html=True)

    seg_features = ["Env_Concern","Eco_Knowledge","Brand_Trust","Price_Sensitivity",
                    "Digital_Engagement","Social_Influence","WTP_Premium_Pct"]

    col_s1, col_s2 = st.columns([1,3])
    with col_s1:
        k = st.slider("Number of Segments (K)", 2, 7, 4)

    # Elbow chart
    inertias = []
    K_range = range(2, 9)
    Xs = StandardScaler().fit_transform(df[seg_features])
    for ki in K_range:
        km = KMeans(ki, random_state=42, n_init=10)
        km.fit(Xs)
        inertias.append(km.inertia_)

    fig_elbow = px.line(x=list(K_range), y=inertias, markers=True,
                        title="Elbow Method – Optimal K", template=PLOTLY_TEMPLATE,
                        labels={"x":"K (Clusters)","y":"Inertia"})
    fig_elbow.update_traces(line_color="#69f0ae", marker_color="#69f0ae")
    fig_elbow.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
    with col_s2:
        st.plotly_chart(fig_elbow, use_container_width=True)

    # Final segmentation
    scaler_s = StandardScaler()
    Xs_final = scaler_s.fit_transform(df[seg_features])
    km_final = KMeans(k, random_state=42, n_init=10)
    df["Segment"] = km_final.fit_predict(Xs_final).astype(str)

    # PCA for 2D viz
    pca = PCA(n_components=2)
    coords = pca.fit_transform(Xs_final)
    df["PCA1"] = coords[:,0]
    df["PCA2"] = coords[:,1]

    fig_pca = px.scatter(df, x="PCA1", y="PCA2", color="Segment",
                         hover_data=["Age","Env_Concern","Brand_Trust","WTP_Premium_Pct"],
                         color_discrete_sequence=GREEN_QUAL,
                         title=f"Consumer Segments in PCA Space (K={k})",
                         template=PLOTLY_TEMPLATE, opacity=0.75)
    fig_pca.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
    st.plotly_chart(fig_pca, use_container_width=True)

    # Segment profiles
    seg_profile = df.groupby("Segment")[seg_features + ["Purchase_Intent"]].mean().round(2)
    seg_profile["Segment_Size"] = df.groupby("Segment").size()
    seg_profile["Purchase_Rate_%"] = (df.groupby("Segment")["Purchase_Intent"].mean() * 100).round(1)

    st.markdown("<div class='section-header'><h3>📋 Segment Profiles</h3></div>", unsafe_allow_html=True)
    st.dataframe(seg_profile.style.background_gradient(cmap="Greens"), use_container_width=True)

    # Radar chart per segment
    radar_cols = ["Env_Concern","Eco_Knowledge","Brand_Trust","Social_Influence","Digital_Engagement"]
    fig_radar = go.Figure()
    for seg in sorted(df["Segment"].unique()):
        vals = seg_profile.loc[seg, radar_cols].tolist()
        vals += [vals[0]]  # close polygon
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=radar_cols + [radar_cols[0]],
            fill="toself", name=f"Segment {seg}",
            line_color=GREEN_QUAL[int(seg) % len(GREEN_QUAL)],
            fillcolor=GREEN_QUAL[int(seg) % len(GREEN_QUAL)].replace(")", ",0.15)").replace("rgb","rgba") if "rgb" in GREEN_QUAL[int(seg) % len(GREEN_QUAL)] else GREEN_QUAL[int(seg) % len(GREEN_QUAL)],
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0,10], color="#4caf50"),
                   bgcolor="rgba(0,0,0,0)"),
        title="Segment Psychographic Radar",
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#c8e6c9",
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Segment naming heuristic
    st.markdown("<div class='section-header'><h3>🏷️ AI-Generated Segment Labels</h3></div>", unsafe_allow_html=True)
    labels_map = {
        "High Env + High Trust":   "🌍 Committed Green Champions",
        "High Price Sens":          "💸 Budget-Conscious Eco Aspirants",
        "Low Env + Low Trust":      "😐 Indifferent Conventionals",
        "High Digital + Millennial":"📱 Digital-Native Eco Explorers",
    }
    seg_names = name_segments(seg_profile, df)
    for i, seg in enumerate(sorted(df["Segment"].unique())):
        row = seg_profile.loc[seg]
        lbl = seg_names[seg]
        size = int(seg_profile.loc[seg, "Segment_Size"])
        st.markdown(f"""
        <div class='insight-box'>
            <b>Segment {seg} → {lbl}</b><br>
            Size: {size} consumers ({size/len(df)*100:.1f}%) | 
            Env Concern: {row['Env_Concern']:.1f} | 
            Brand Trust: {row['Brand_Trust']:.1f} | 
            WTP Premium: {row['WTP_Premium_Pct']:.1f}%
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# TAB 4 – WTP REGRESSION
# ════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("<div class='section-header'><h3>💰 Willingness-to-Pay Premium Regression</h3></div>", unsafe_allow_html=True)

    reg_features = ["Env_Concern","Eco_Knowledge","Social_Influence",
                    "Price_Sensitivity","Brand_Trust","Digital_Engagement","Age","Income"]
    Xr = df[reg_features]
    yr = df["WTP_Premium_Pct"]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.25, random_state=42)

    col_r1, col_r2 = st.columns([1,2])
    with col_r1:
        reg_model  = st.selectbox("Regression Model", ["Gradient Boosting Regressor","Random Forest Regressor"])
        reg_trees  = st.slider("Estimators", 50, 300, 100, 25)
        reg_depth  = st.slider("Max Depth", 2, 10, 5)

    with col_r2:
        st.markdown("""
        <div class='insight-box'>
        💡 <b>Objective:</b> Predict the % premium a consumer is willing to pay for eco-friendly products.
        This directly informs <b>green pricing strategy</b> — a critical prescriptive lever for eco-brands.<br><br>
        Higher WTP = charge more. Lower WTP = compete on education & brand trust.
        </div>""", unsafe_allow_html=True)

    if st.button("📈 Run Regression"):
        if reg_model == "Gradient Boosting Regressor":
            reg = GradientBoostingRegressor(n_estimators=reg_trees, max_depth=reg_depth, random_state=42)
        else:
            from sklearn.ensemble import RandomForestRegressor
            reg = RandomForestRegressor(n_estimators=reg_trees, max_depth=reg_depth, random_state=42, n_jobs=-1)

        reg.fit(Xr_train, yr_train)
        yr_pred = reg.predict(Xr_test)
        r2  = r2_score(yr_test, yr_pred)
        mae = np.mean(np.abs(yr_test.values - yr_pred))
        rmse= np.sqrt(np.mean((yr_test.values - yr_pred)**2))

        rr1, rr2, rr3 = st.columns(3)
        rr1.markdown(f"<div class='metric-card'><h2>{r2:.3f}</h2><p>R² Score</p></div>", unsafe_allow_html=True)
        rr2.markdown(f"<div class='metric-card'><h2>{mae:.2f}%</h2><p>MAE</p></div>", unsafe_allow_html=True)
        rr3.markdown(f"<div class='metric-card'><h2>{rmse:.2f}%</h2><p>RMSE</p></div>", unsafe_allow_html=True)

        rca, rcb = st.columns(2)
        with rca:
            fig = px.scatter(x=yr_test.values, y=yr_pred,
                             labels={"x":"Actual WTP %","y":"Predicted WTP %"},
                             title="Actual vs Predicted WTP Premium",
                             template=PLOTLY_TEMPLATE, opacity=0.6,
                             color_discrete_sequence=["#69f0ae"])
            fig.add_shape(type="line", x0=yr_test.min(), y0=yr_test.min(),
                          x1=yr_test.max(), y1=yr_test.max(),
                          line=dict(color="#f44336", dash="dash"))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
            st.plotly_chart(fig, use_container_width=True)

        with rcb:
            imp_r = pd.DataFrame({"Feature": reg_features, "Importance": reg.feature_importances_}).sort_values("Importance")
            fig = px.bar(imp_r, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale=GREEN_SEQ,
                         title="WTP Feature Importance", template=PLOTLY_TEMPLATE)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        # Residuals
        residuals = yr_test.values - yr_pred
        fig_res = px.histogram(residuals, nbins=40, title="Residual Distribution",
                               color_discrete_sequence=["#69f0ae"],
                               labels={"value":"Residual (Actual - Predicted)"},
                               template=PLOTLY_TEMPLATE)
        fig_res.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
        st.plotly_chart(fig_res, use_container_width=True)


# ════════════════════════════════════════════════════════════════════
# TAB 5 – STRATEGY OPTIMIZER
# ════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("<div class='section-header'><h3>🎯 Eco-Brand Strategy Optimizer</h3></div>", unsafe_allow_html=True)
    st.markdown("Adjust brand levers below. Each consumer is scored on a fixed 0-100 scale (100 = best possible alignment), so different strategies can be compared directly. This is a rule-based scoring model (Eq. 5 in the paper), not a trained ML model.")

    so1, so2, so3 = st.columns(3)
    with so1:
        st.markdown("**🌿 Green Positioning**")
        cert_level     = st.slider("Eco-Certification Level",       0, 10, 6)
        transparency   = st.slider("Supply Chain Transparency",     0, 10, 7)

    with so2:
        st.markdown("**📣 Marketing Mix**")
        digital_budget = st.slider("Digital Marketing Budget (%)",  0, 100, 50)
        influencer_use = st.slider("Eco-Influencer Engagement",     0, 10, 5)
        edu_content    = st.slider("Educational Content Score",     0, 10, 6)

    with so3:
        st.markdown("**💵 Pricing Strategy**")
        price_premium  = st.slider("Planned Price Premium (%)",     0, 50, 15)
        align_threshold = st.slider("High-alignment threshold (score)", 10, 90, 40, 5)

    if st.button("⚡ Optimize & Score Strategy"):
        # Score consumer alignment
        df["Strategy_Score"] = (
            df["Env_Concern"]        * (cert_level / 10) * 2.0 +
            df["Eco_Knowledge"]      * (edu_content / 10) * 1.5 +
            df["Brand_Trust"]        * (transparency / 10) * 1.5 +
            df["Digital_Engagement"] * (digital_budget / 100) * 1.5 +
            df["Social_Influence"]   * (influencer_use / 10) * 1.0 +
            (10 - df["Price_Sensitivity"]) * max(0, (1 - price_premium/50)) * 1.5
        )
        # Fixed scale: 100 = maximum possible score (all levers at maximum, consumer at 10 on every
        # attribute, price sensitivity 0). The same scale is used for every strategy, so scores of
        # different strategies can be compared directly.
        MAX_SCORE = 10*2.0 + 10*1.5 + 10*1.5 + 10*1.5 + 10*1.0 + 10*1.5
        df["Strategy_Score"] = (df["Strategy_Score"] / MAX_SCORE * 100).round(1)

        overall = df["Strategy_Score"].mean()
        high_align = (df["Strategy_Score"] >= align_threshold).mean() * 100

        m1, m2, m3 = st.columns(3)
        m1.markdown(f"<div class='metric-card'><h2>{overall:.1f}/100</h2><p>Overall Strategy Score</p></div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='metric-card'><h2>{high_align:.1f}%</h2><p>Consumers ≥ threshold</p></div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='metric-card'><h2>{price_premium}%</h2><p>Planned Premium</p></div>", unsafe_allow_html=True)

        # Score distribution
        fig = px.histogram(df, x="Strategy_Score", nbins=40, color_discrete_sequence=["#69f0ae"],
                           title="Consumer Strategy-Alignment Score Distribution",
                           template=PLOTLY_TEMPLATE)
        fig.add_vline(x=overall, line_color="#ffea00", line_dash="dash",
                      annotation_text=f"Mean={overall:.1f}", annotation_font_color="#ffea00")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9")
        st.plotly_chart(fig, use_container_width=True)

        # Radar of strategy levers
        levers = ["Cert Level","Transparency","Digital Budget","Edu Content","Influencer","Low Premium"]
        vals   = [cert_level, transparency, digital_budget/10, edu_content, influencer_use, max(0, 10 - price_premium/5)]
        vals  += [vals[0]]
        fig_r = go.Figure(go.Scatterpolar(
            r=vals, theta=levers+[levers[0]],
            fill="toself", line_color="#69f0ae",
            fillcolor="rgba(105,240,174,0.15)",
            name="Your Strategy"
        ))
        fig_r.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,10], color="#4caf50"), bgcolor="rgba(0,0,0,0)"),
            title="Brand Strategy Radar", template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9"
        )
        st.plotly_chart(fig_r, use_container_width=True)

        # Recommendations
        st.markdown("<div class='section-header'><h3>📌 AI-Driven Recommendations</h3></div>", unsafe_allow_html=True)
        recs = []
        if cert_level < 6:     recs.append(("⚠️", "Boost eco-certification to ≥7 — consumers with high Env Concern respond strongly to credible green claims."))
        if transparency < 6:   recs.append(("⚠️", "Increase supply chain transparency. Brand Trust is the #2 driver of purchase intent."))
        if digital_budget < 40:recs.append(("⚠️", "Increase digital budget. Social Media is the top channel — under-indexing here loses reach."))
        if price_premium > 30: recs.append(("🚨", f"Price premium of {price_premium}% may alienate price-sensitive segments. Consider tiered pricing."))
        if edu_content < 5:    recs.append(("💡", "Invest in eco-education content — it raises Eco Knowledge which lifts WTP by ~0.5% per point."))
        if influencer_use > 7: recs.append(("✅", "Strong influencer strategy — Social Influence is a key driver for Gen-Z and Millennials."))
        if overall > 40:       recs.append(("🏆", f"Strong strategy score of {overall:.1f}/100! {high_align:.1f}% of consumers score at or above {align_threshold}."))

        if not recs:
            recs.append(("✅","Your strategy is well-balanced across all levers."))

        for icon, msg in recs:
            box_class = "warning-box" if icon in ["⚠️","🚨"] else "insight-box"
            st.markdown(f"<div class='{box_class}'>{icon} {msg}</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# TAB 6 – PRESCRIPTIVE ANALYTICS
# ════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown("<div class='section-header'><h3>📈 Prescriptive Analytics – What Should We Do?</h3></div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='insight-box'>
    📐 <b>Prescriptive Analytics</b> goes beyond descriptive (what happened) and predictive (what will happen)
    — it recommends <b>optimal actions</b>. This section simulates policy scenarios and computes their impact
    on purchase intent and WTP, both with the data-generating formulas (ground truth) and with trained models.
    </div>""", unsafe_allow_html=True)

    # Scenario simulation
    st.markdown("### 🔬 Scenario Simulator")
    sc1, sc2 = st.columns(2)
    with sc1:
        baseline_trust  = st.slider("Baseline Brand Trust Uplift",   0.0, 3.0, 0.0, 0.1)
        baseline_know   = st.slider("Eco-Education Campaign Effect",  0.0, 3.0, 0.0, 0.1)
        channel_boost   = st.selectbox("Primary Channel Amplified", ["None","Social Media","Email","In-store","TV"])
    with sc2:
        price_reduction = st.slider("Price Sensitivity Reduction",   0.0, 2.0, 0.0, 0.1)
        concern_campaign= st.slider("Env Concern Awareness Campaign", 0.0, 2.0, 0.0, 0.1)

    if st.button("🧪 Run Scenario Analysis"):
        df_scenario = df.copy()
        df_scenario["Brand_Trust"]        = (df_scenario["Brand_Trust"] + baseline_trust).clip(0,10)
        df_scenario["Eco_Knowledge"]      = (df_scenario["Eco_Knowledge"] + baseline_know).clip(0,10)
        df_scenario["Price_Sensitivity"]  = (df_scenario["Price_Sensitivity"] - price_reduction).clip(0,10)
        df_scenario["Env_Concern"]        = (df_scenario["Env_Concern"] + concern_campaign).clip(0,10)

        # Recompute WTP
        df_scenario["WTP_new"] = (
            5 + 0.8*df_scenario["Env_Concern"] + 0.5*df_scenario["Eco_Knowledge"] +
            0.6*df_scenario["Brand_Trust"] - 0.4*df_scenario["Price_Sensitivity"] +
            0.3*df_scenario["Social_Influence"]
        ).clip(0,50)

        # Recompute intent probability
        score_new = (
            0.30*df_scenario["Env_Concern"] + 0.20*df_scenario["Eco_Knowledge"] +
            0.15*df_scenario["Brand_Trust"] + 0.10*df_scenario["Social_Influence"] -
            0.15*df_scenario["Price_Sensitivity"]
        )
        threshold = (
            0.30*df["Env_Concern"] + 0.20*df["Eco_Knowledge"] +
            0.15*df["Brand_Trust"] + 0.10*df["Social_Influence"] -
            0.15*df["Price_Sensitivity"]
        ).mean()
        df_scenario["Intent_new"] = (score_new > threshold).astype(int)

        # Baseline computed the SAME way (noise-free formula), so the delta reflects only the intervention
        score_old = (
            0.30*df["Env_Concern"] + 0.20*df["Eco_Knowledge"] +
            0.15*df["Brand_Trust"] + 0.10*df["Social_Influence"] -
            0.15*df["Price_Sensitivity"]
        )
        base_intent = (score_old > threshold).mean() * 100
        base_wtp = (
            5 + 0.8*df["Env_Concern"] + 0.5*df["Eco_Knowledge"] +
            0.6*df["Brand_Trust"] - 0.4*df["Price_Sensitivity"] +
            0.3*df["Social_Influence"]
        ).clip(0,50).mean()

        delta_intent = df_scenario["Intent_new"].mean()*100 - base_intent
        delta_wtp    = df_scenario["WTP_new"].mean() - base_wtp

        # Same scenario estimated with TRAINED models (as a data-driven system would do in practice)
        m_feats = ["Env_Concern","Eco_Knowledge","Social_Influence",
                   "Price_Sensitivity","Brand_Trust","Digital_Engagement","Age","Income"]
        m_scaler = StandardScaler().fit(df[m_feats])
        m_clf = GradientBoostingClassifier(n_estimators=100, random_state=42).fit(
            m_scaler.transform(df[m_feats]), df["Purchase_Intent"])
        m_reg = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42).fit(
            df[m_feats], df["WTP_Premium_Pct"])
        model_intent_base = m_clf.predict(m_scaler.transform(df[m_feats])).mean()*100
        model_intent_new  = m_clf.predict(m_scaler.transform(df_scenario[m_feats])).mean()*100
        model_wtp_base = m_reg.predict(df[m_feats]).mean()
        model_wtp_new  = m_reg.predict(df_scenario[m_feats]).mean()

        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.markdown(f"<div class='metric-card'><h2>{base_intent:.1f}%</h2><p>Baseline Intent</p></div>", unsafe_allow_html=True)
        sm2.markdown(f"<div class='metric-card'><h2>{df_scenario['Intent_new'].mean()*100:.1f}%</h2><p>Scenario Intent</p></div>", unsafe_allow_html=True)
        sm3.markdown(f"<div class='metric-card'><h2>{delta_intent:+.1f}pp</h2><p>Intent Δ</p></div>", unsafe_allow_html=True)
        sm4.markdown(f"<div class='metric-card'><h2>{delta_wtp:+.2f}%</h2><p>WTP Premium Δ</p></div>", unsafe_allow_html=True)

        st.markdown(f"""
        <div class='insight-box'>
        <b>Formula-based (ground truth):</b> intent {base_intent:.1f}% → {df_scenario['Intent_new'].mean()*100:.1f}%
        ({delta_intent:+.1f} pp), WTP {base_wtp:.2f}% → {df_scenario['WTP_new'].mean():.2f}% ({delta_wtp:+.2f} pp)<br>
        <b>Trained-model estimate (Gradient Boosting):</b> intent {model_intent_base:.1f}% → {model_intent_new:.1f}%
        ({model_intent_new-model_intent_base:+.1f} pp), WTP {model_wtp_base:.2f}% → {model_wtp_new:.2f}%
        ({model_wtp_new-model_wtp_base:+.2f} pp)
        </div>""", unsafe_allow_html=True)

        # Before / After comparison
        compare_df = pd.DataFrame({
            "Metric": ["Env Concern","Eco Knowledge","Brand Trust","Price Sensitivity","WTP %","Intent Rate %"],
            "Baseline": [
                df["Env_Concern"].mean(), df["Eco_Knowledge"].mean(),
                df["Brand_Trust"].mean(), df["Price_Sensitivity"].mean(),
                base_wtp, base_intent
            ],
            "Scenario": [
                df_scenario["Env_Concern"].mean(), df_scenario["Eco_Knowledge"].mean(),
                df_scenario["Brand_Trust"].mean(), df_scenario["Price_Sensitivity"].mean(),
                df_scenario["WTP_new"].mean(), df_scenario["Intent_new"].mean()*100
            ]
        }).round(2)

        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="Baseline", x=compare_df["Metric"], y=compare_df["Baseline"],
                                   marker_color="#4caf50"))
        fig_comp.add_trace(go.Bar(name="Scenario", x=compare_df["Metric"], y=compare_df["Scenario"],
                                   marker_color="#69f0ae"))
        fig_comp.update_layout(barmode="group", title="Baseline vs Scenario Comparison",
                                template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#c8e6c9")
        st.plotly_chart(fig_comp, use_container_width=True)

        # Prescriptive decision table
        st.markdown("<div class='section-header'><h3>📋 Prescriptive Decision Matrix (illustrative)</h3></div>", unsafe_allow_html=True)
        st.markdown("<div class='warning-box'>Impact, cost and expected outcomes in this table are illustrative "
                    "planning assumptions, not model outputs. Only the rows linked to the sliders above use "
                    "simulated values.</div>", unsafe_allow_html=True)
        actions = [
            ("Eco-Certification Drive",     "High",   "Low",    f"+{1.2*cert_level/10:.1f}% WTP"),
            ("Influencer Campaign",          "Medium", "Medium", "+8% Social Influence reach"),
            ("Educational Content Series",   "High",   "Low",    f"+{baseline_know:.1f} Eco Knowledge pts"),
            ("Loyalty Reward Programme",     "Medium", "Medium", "+12% Repeat Purchase"),
            ("Price Anchoring Strategy",     "High",   "Low",    "Reduces Price Sensitivity"),
            ("Community Green Events",       "Low",    "High",   "+Brand Trust & Word-of-Mouth"),
            ("Sustainable Packaging Push",   "Medium", "Medium", "+Env Concern Alignment"),
            ("Transparency Report Launch",   "High",   "Low",    f"+{baseline_trust:.1f} Brand Trust pts"),
        ]
        action_df = pd.DataFrame(actions, columns=["Action","Impact (assumed)","Cost (assumed)","Expected Outcome (illustrative)"])
        st.dataframe(action_df.style.apply(
            lambda col: ["background-color: rgba(105,240,174,0.15)" if v=="High" else
                         "background-color: rgba(255,193,7,0.1)"   if v=="Medium" else
                         "background-color: rgba(244,67,54,0.1)"   for v in col]
            if col.name in ["Impact (assumed)","Cost (assumed)"] else [""]*len(col), axis=0
        ), use_container_width=True)

    # ROI Simulation
    st.markdown("---")
    st.markdown("### 💰 Marketing ROI Simulation")
    roi1, roi2 = st.columns(2)
    with roi1:
        budget = st.number_input("Total Marketing Budget ($)", 10000, 10000000, 100000, 10000)
        social_pct = st.slider("% to Social Media", 0, 100, 40)
        email_pct  = st.slider("% to Email Marketing", 0, 100-social_pct, 20)
        store_pct  = 100 - social_pct - email_pct

    with roi2:
        # Simulate ROI
        roi_data = {
            "Channel": ["Social Media","Email","In-Store/Other"],
            "Budget_$": [budget*social_pct/100, budget*email_pct/100, budget*store_pct/100],
            "Avg_Conversion_%": [
                df[df["Preferred_Channel"]=="Social Media"]["Purchase_Intent"].mean()*100,
                df[df["Preferred_Channel"]=="Email"]["Purchase_Intent"].mean()*100,
                df[df["Preferred_Channel"]=="In-store"]["Purchase_Intent"].mean()*100,
            ]
        }
        roi_df = pd.DataFrame(roi_data)
        roi_df["Expected_Conversions"] = (roi_df["Budget_$"] / 15 * roi_df["Avg_Conversion_%"] / 100).round(0)
        roi_df["Est_Revenue_$"] = (roi_df["Expected_Conversions"] * df["WTP_Premium_Pct"].mean() * 5).round(0)
        roi_df["ROI_%"] = ((roi_df["Est_Revenue_$"] - roi_df["Budget_$"]) / roi_df["Budget_$"] * 100).round(1)

        fig_roi = px.bar(roi_df, x="Channel", y="ROI_%",
                         color="ROI_%", color_continuous_scale=GREEN_DIV,
                         title="Estimated ROI % by Channel", template=PLOTLY_TEMPLATE)
        fig_roi.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8e6c9", coloraxis_showscale=False)
        st.plotly_chart(fig_roi, use_container_width=True)

    st.dataframe(roi_df.round(1), use_container_width=True)

    total_rev = roi_df["Est_Revenue_$"].sum()
    total_roi = (total_rev - budget) / budget * 100
    st.markdown(f"""
    <div class='insight-box' style='text-align:center; font-size:1.1rem'>
        📊 <b>Total Estimated Revenue:</b> ${total_rev:,.0f} &nbsp;|&nbsp;
        <b>Overall ROI:</b> {total_roi:+.1f}% &nbsp;|&nbsp;
        <b>Net Profit:</b> ${total_rev - budget:,.0f}
    </div>""", unsafe_allow_html=True)
