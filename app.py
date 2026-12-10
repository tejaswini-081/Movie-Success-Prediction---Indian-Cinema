import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# 1. PAGE CONFIG & CINEMA DARK GLASSMORPHISM CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="CineQuant AI | Box Office & Marketing Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Deep radial background glow */
.stApp {
    background: radial-gradient(circle at 15% 10%, #1E1B4B 0%, #0B0F19 45%, #070A12 100%);
}

/* Hero Header Card */
.hero-banner {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.16) 0%, rgba(99, 102, 241, 0.14) 50%, rgba(19, 26, 43, 0.85) 100%);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 18px;
    padding: 24px 30px;
    margin-bottom: 22px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}
.hero-badge {
    display: inline-block;
    background: rgba(245, 158, 11, 0.2);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.45);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.hero-title {
    font-size: 30px;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.2;
}
.hero-sub {
    color: #CBD5E1;
    font-size: 15px;
    margin-top: 6px;
    margin-bottom: 0;
}

/* Glass KPI Cards */
.kpi-card {
    background: rgba(19, 26, 43, 0.72);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 18px 20px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-3px);
    border-color: rgba(245, 158, 11, 0.55);
}
.kpi-label {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    font-weight: 600;
}
.kpi-value {
    font-size: 28px;
    font-weight: 800;
    color: #F8FAFC;
    margin: 4px 0;
}
.kpi-delta {
    font-size: 13px;
    color: #34D399;
    font-weight: 600;
}

/* Pill Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: rgba(19, 26, 43, 0.65);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.15);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 10px 18px;
    font-weight: 600;
    color: #CBD5E1;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #F59E0B, #D97706) !important;
    color: #0B0F19 !important;
    font-weight: 700 !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. LOAD DATA & TRAIN MODEL
# ---------------------------------------------------------
@st.cache_resource
def load_and_train():
    df = pd.read_csv("data/movies.csv").dropna(
        subset=["budget_cr", "box_office_cr", "lead_pop", "support_pop", "director_pop"]
    ).copy()
    df = df[(df.budget_cr > 0) & (df.box_office_cr > 0)]
    df["log_budget"] = np.log1p(df["budget_cr"])
    df["log_bo"] = np.log1p(df["box_office_cr"])
    m = df["release_month"].fillna(6)
    df["month_sin"] = np.sin(2 * np.pi * m / 12)
    df["month_cos"] = np.cos(2 * np.pi * m / 12)

    base_feats = ["log_budget", "month_sin", "month_cos", "lead_pop", "support_pop", "director_pop"]
    genre_dummies = pd.get_dummies(df["genre"].fillna("Unknown"), prefix="g", drop_first=True).astype(float)
    X = pd.concat([df[base_feats], genre_dummies], axis=1)
    y = df["log_bo"]
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
    return df, X.columns.tolist(), model

df, feature_cols, model = load_and_train()

# ---------------------------------------------------------
# 3. HERO BANNER
# ---------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">AI/ML Theatrical Intelligence Suite</div>
    <h1 class="hero-title">CineQuant: Box Office Forecasting & Marketing Optimizer</h1>
    <p class="hero-sub">Pre-release revenue prediction (MLR + PCA), Karnataka 7-territory distribution planner, and steepest-descent ad spend optimizer.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 4. SIDEBAR CONTROLS (LIVE FILM SIMULATOR)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎞️ Film Release Simulator")
    st.caption("Adjust pre-release inputs to update forecasts and Karnataka territory rankings live.")

    preset = st.selectbox(
        "Quick Scenario Preset",
        ["Custom Film", "Kannada Mass Action (₹60 Cr)", "Pan-India Tentpole (₹250 Cr)", "Urban Multiplex Thriller (₹35 Cr)"]
    )
    if preset == "Kannada Mass Action (₹60 Cr)":
        def_b, def_g, def_l, def_m, def_lp, def_sp, def_dp = 60.0, "Action", "Kannada", 10, 16.0, 7.5, 9.5
    elif preset == "Pan-India Tentpole (₹250 Cr)":
        def_b, def_g, def_l, def_m, def_lp, def_sp, def_dp = 250.0, "Action", "Pan-India (Hindi/South)", 8, 28.0, 14.0, 16.0
    elif preset == "Urban Multiplex Thriller (₹35 Cr)":
        def_b, def_g, def_l, def_m, def_lp, def_sp, def_dp = 35.0, "Thriller", "Kannada", 11, 11.0, 6.0, 8.0
    else:
        def_b, def_g, def_l, def_m, def_lp, def_sp, def_dp = 75.0, "Action", "Kannada", 10, 15.0, 7.0, 9.0

    genres = ["Action", "Comedy", "Crime", "Drama", "History", "Horror", "Mystery", "Romance", "Thriller"]
    langs = ["Kannada", "Hindi", "Pan-India (Hindi/South)", "English"]

    budget = st.number_input("Production Budget (₹ Cr)", 1.0, 1000.0, def_b, step=5.0)
    genre = st.selectbox("Primary Genre", genres, index=genres.index(def_g))
    language = st.selectbox("Release Language", langs, index=langs.index(def_l))
    month = st.slider("Release Month", 1, 12, def_m)

    st.markdown("---")
    st.markdown("### ⭐ Star & Director Power")
    lead_pop = st.slider("Lead Actor Popularity (TMDB)", 1.0, 50.0, def_lp)
    support_pop = st.slider("Supporting Cast Popularity", 1.0, 50.0, def_sp)
    director_pop = st.slider("Director Popularity", 1.0, 50.0, def_dp)

    st.markdown("---")
    total_mkt = st.number_input("Marketing Budget (₹ Cr)", 5.0, 200.0, 50.0, step=5.0)

# ---------------------------------------------------------
# 5. PREDICTIONS & TERRITORY CALCULATIONS
# ---------------------------------------------------------
row = {c: 0.0 for c in feature_cols}
row["log_budget"] = np.log1p(budget)
row["month_sin"] = np.sin(2 * np.pi * month / 12)
row["month_cos"] = np.cos(2 * np.pi * month / 12)
row["lead_pop"] = lead_pop
row["support_pop"] = support_pop
row["director_pop"] = director_pop
if f"g_{genre}" in row:
    row[f"g_{genre}"] = 1.0

pred_total = float(np.expm1(model.predict(pd.DataFrame([row]))[0]))
ka_share = 0.70 if language == "Kannada" else 0.22
pred_ka = pred_total * ka_share
roi_mult = pred_total / budget

territories = pd.DataFrame([
    {"Code": "BKT", "Region": "Bengaluru – Kolar – Tumakuru", "Hub": "Bengaluru", "lat": 12.9716, "lon": 77.5946,
     "Base": 0.46, "Urban": 1.35, "Mass": 1.00, "Rooted": 1.05, "HindiBoost": 1.40},
    {"Code": "MMCH", "Region": "Mysuru – Mandya – Kodagu – Hassan", "Hub": "Mysuru", "lat": 12.2958, "lon": 76.6394,
     "Base": 0.17, "Urban": 1.00, "Mass": 1.10, "Rooted": 1.15, "HindiBoost": 0.80},
    {"Code": "Mumbai-KA", "Region": "Hubballi-Dharwad – Belagavi – Vijayapura", "Hub": "Hubballi", "lat": 15.3647, "lon": 75.1240,
     "Base": 0.14, "Urban": 0.95, "Mass": 1.20, "Rooted": 0.95, "HindiBoost": 1.05},
    {"Code": "Hyderabad-KA", "Region": "Kalaburagi – Ballari – Raichur – Bidar", "Hub": "Kalaburagi", "lat": 17.3297, "lon": 76.8343,
     "Base": 0.08, "Urban": 0.80, "Mass": 1.30, "Rooted": 0.85, "HindiBoost": 1.00},
    {"Code": "Durga", "Region": "Davanagere – Chitradurga", "Hub": "Davanagere", "lat": 14.4644, "lon": 75.9218,
     "Base": 0.06, "Urban": 0.85, "Mass": 1.25, "Rooted": 0.95, "HindiBoost": 0.75},
    {"Code": "SCB", "Region": "Shivamogga – Chikkamagaluru", "Hub": "Shivamogga", "lat": 13.9299, "lon": 75.5681,
     "Base": 0.05, "Urban": 0.90, "Mass": 1.05, "Rooted": 1.20, "HindiBoost": 0.75},
    {"Code": "South Kanara", "Region": "Mangaluru – Udupi – Kundapura", "Hub": "Mangaluru", "lat": 12.9141, "lon": 74.8560,
     "Base": 0.04, "Urban": 1.20, "Mass": 0.90, "Rooted": 1.65, "HindiBoost": 1.15},
])

w = territories["Base"].copy()
if genre in ["Thriller", "Mystery", "Horror", "Comedy", "Romance"]:
    w *= territories["Urban"]
elif genre in ["Action", "Crime"]:
    w *= territories["Mass"]
else:
    w *= territories["Rooted"]
if language != "Kannada":
    w *= territories["HindiBoost"]

territories["Share (%)"] = (w / w.sum() * 100).round(1)
territories["Est. Gross (₹ Cr)"] = (pred_ka * (w / w.sum())).round(2)
territories = territories.sort_values("Est. Gross (₹ Cr)", ascending=False).reset_index(drop=True)
top_hub = territories.iloc[0]

# Top Glass KPI Row
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Predicted Worldwide Gross</div>
        <div class="kpi-value">₹ {pred_total:,.1f} Cr</div>
        <div class="kpi-delta">{roi_mult:.2f}x Budget Multiple</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Karnataka State Gross</div>
        <div class="kpi-value">₹ {pred_ka:,.1f} Cr</div>
        <div class="kpi-delta">{int(ka_share*100)}% Regional Allocation ({language})</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">#1 Karnataka Release Hub</div>
        <div class="kpi-value">{top_hub['Hub']} ({top_hub['Code']})</div>
        <div class="kpi-delta">₹ {top_hub['Est. Gross (₹ Cr)']:.1f} Cr ({top_hub['Share (%)']}%)</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Model Benchmark (183 Films)</div>
        <div class="kpi-value">99.0 Cr MAE</div>
        <div class="kpi-delta">29.4% Error Drop vs Baseline</div>
    </div>""", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------
# 6. INTERACTIVE TABS
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📍 Karnataka Release Locations",
    "📈 Marketing Budget Optimizer",
    "🔬 Dataset & Model Explorer"
])

with tab1:
    col_map, col_bar = st.columns([1.15, 1])

    with col_map:
        st.markdown("#### Interactive Karnataka Territory Map")
        fig_map = px.scatter_map(
            territories,
            lat="lat",
            lon="lon",
            size="Est. Gross (₹ Cr)",
            color="Share (%)",
            hover_name="Region",
            hover_data={"Code": True, "Est. Gross (₹ Cr)": ":.2f", "Share (%)": ":.1f", "lat": False, "lon": False},
            color_continuous_scale="YlOrRd",
            size_max=36,
            zoom=5.7,
            center={"lat": 14.8, "lon": 76.2},
            map_style="carto-darkmatter",
        )
        fig_map.update_layout(
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            height=410,
            coloraxis_colorbar=dict(title="Share %")
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_bar:
        st.markdown("#### Projected Collection by Distribution Circuit")
        fig_terr = px.bar(
            territories.sort_values("Est. Gross (₹ Cr)", ascending=True),
            x="Est. Gross (₹ Cr)",
            y="Code",
            orientation="h",
            text="Est. Gross (₹ Cr)",
            color="Share (%)",
            color_continuous_scale="oranges",
            hover_data=["Region", "Share (%)"]
        )
        fig_terr.update_traces(texttemplate="₹%{text:.1f} Cr", textposition="outside")
        fig_terr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            xaxis=dict(title="Estimated Collection (₹ Cr)", gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(title=""),
            height=410,
            margin=dict(l=10, r=40, t=10, b=10),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_terr, use_container_width=True)

    st.markdown("#### Circuit-by-Circuit Release Strategy Table")
    st.dataframe(
        territories[["Code", "Region", "Hub", "Share (%)", "Est. Gross (₹ Cr)"]],
        use_container_width=True,
        hide_index=True
    )

with tab2:
    channels = ["TV", "Digital / Social", "Outdoor", "Print", "Influencer"]
    a = np.array([28.0, 42.0, 22.0, 14.0, 36.0])
    s = np.array([6.0, 5.0, 5.0, 4.0, 4.5])

    x = np.full(5, total_mkt / 5.0)
    equal_resp = float(np.sum(a * np.log1p(x / s)))
    history = [equal_resp]

    for _ in range(4000):
        grad = a / (s + x)
        grad_proj = grad - np.mean(grad)
        if np.linalg.norm(grad_proj) < 1e-7:
            break
        step = 1.0
        cur_val = np.sum(a * np.log1p(x / s))
        while step > 1e-8:
            x_new = np.maximum(0.0, x + step * grad_proj)
            if x_new.sum() > 0:
                x_new = x_new * (total_mkt / x_new.sum())
            new_val = np.sum(a * np.log1p(x_new / s))
            if new_val >= cur_val + 1e-4 * step * np.dot(grad, x_new - x):
                x = x_new
                history.append(float(new_val))
                break
            step *= 0.5

    opt_resp = float(np.sum(a * np.log1p(x / s)))
    gain_pct = ((opt_resp - equal_resp) / equal_resp) * 100

    c_opt1, c_opt2, c_opt3 = st.columns(3)
    c_opt1.metric("Equal-Split Response", f"{equal_resp:.2f}")
    c_opt2.metric("Steepest Descent Response", f"{opt_resp:.2f}", f"+{gain_pct:.1f}% Efficiency Lift")
    c_opt3.metric("Top Recommended Channel", channels[int(np.argmax(x))], f"₹ {np.max(x):.1f} Cr")

    col_c1, col_c2 = st.columns([1.2, 1])
    with col_c1:
        opt_df = pd.DataFrame({
            "Channel": channels,
            "Equal Split (₹ Cr)": np.round(total_mkt / 5.0, 2),
            "Optimized Spend (₹ Cr)": np.round(x, 2)
        })
        fig_mkt = go.Figure()
        fig_mkt.add_trace(go.Bar(
            name="Equal Split", x=opt_df["Channel"], y=opt_df["Equal Split (₹ Cr)"],
            marker_color="#64748B"
        ))
        fig_mkt.add_trace(go.Bar(
            name="Steepest Descent Optimized", x=opt_df["Channel"], y=opt_df["Optimized Spend (₹ Cr)"],
            marker_color="#F59E0B", text=opt_df["Optimized Spend (₹ Cr)"], texttemplate="₹%{text:.1f} Cr", textposition="outside"
        ))
        fig_mkt.update_layout(
            barmode="group",
            title="Channel Spend Reallocation (Diminishing Returns Model)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            yaxis=dict(title="Budget (₹ Cr)", gridcolor="rgba(148,163,184,0.12)"),
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_mkt, use_container_width=True)

    with col_c2:
        fig_conv = px.line(
            x=list(range(1, len(history) + 1)),
            y=history,
            labels={"x": "Iteration", "y": "Total Audience Response"},
            title="Steepest Descent Convergence Curve"
        )
        fig_conv.update_traces(line=dict(color="#38BDF8", width=3))
        fig_conv.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
            height=400
        )
        st.plotly_chart(fig_conv, use_container_width=True)

with tab3:
    st.markdown("#### Interactive Dataset Explorer (183 Real Films)")
    fig_scat = px.scatter(
        df,
        x="budget_cr",
        y="box_office_cr",
        size="lead_pop",
        color="genre",
        hover_name="title",
        hover_data={"budget_cr": ":.1f", "box_office_cr": ":.1f", "lead_pop": ":.1f", "director_pop": ":.1f"},
        log_x=True,
        log_y=True,
        labels={"budget_cr": "Production Budget (₹ Cr, Log Scale)", "box_office_cr": "Box Office Collection (₹ Cr, Log Scale)"},
        title="Budget vs. Box Office Collection (Bubble Size = Lead Star Popularity)"
    )
    fig_scat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        height=440
    )
    st.plotly_chart(fig_scat, use_container_width=True)

    with st.expander("View Saved High-Resolution Report Plots & Raw Dataset"):
        img_c1, img_c2 = st.columns(2)
        for idx, (path, cap) in enumerate([
            ("outputs_real/correlation_heatmap.png", "Correlation Matrix"),
            ("outputs_real/mlr_actual_vs_pred.png", "MLR Actual vs. Predicted"),
        ]):
            try:
                (img_c1 if idx == 0 else img_c2).image(path, caption=cap, use_container_width=True)
            except Exception:
                pass
        st.dataframe(df[["title", "genre", "budget_cr", "box_office_cr", "lead_pop", "director_pop"]].sort_values("box_office_cr", ascending=False), use_container_width=True)