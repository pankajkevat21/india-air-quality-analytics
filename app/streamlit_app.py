"""
India Air Quality Analytics — Streamlit App
Run locally: streamlit run app/streamlit_app.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ═══════════════════════════════════════════════════════════
# 1. PAGE CONFIG (must be the FIRST st.* call)
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="India Air Quality Analytics",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════
# 2. PATHS (works locally AND on Streamlit Cloud)
# ═══════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH  = ROOT / "data" / "cleaned" / "cleaned_aqi_featured.csv"
MODEL_PATH = ROOT / "models" / "aqi_rf_model.pkl"

# ═══════════════════════════════════════════════════════════
# 3. CACHED LOADERS (avoid reloading on every interaction)
# ═══════════════════════════════════════════════════════════
@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Load the featured CSV once, cache forever."""
    return pd.read_csv(path, parse_dates=["Date"])

@st.cache_resource
def load_model(path: Path):
    """Load the trained Random Forest bundle once."""
    return joblib.load(path)

# ═══════════════════════════════════════════════════════════
# 4. LOAD DATA & MODEL
# ═══════════════════════════════════════════════════════════
try:
    df = load_data(DATA_PATH)
    bundle = load_model(MODEL_PATH)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    metrics = bundle.get("metrics", {})
except FileNotFoundError as e:
    st.error(f"❌ Missing file: {e}. Run Steps 2–6 first.")
    st.stop()

# ═══════════════════════════════════════════════════════════
# 5. SIDEBAR FILTERS
# ═══════════════════════════════════════════════════════════
st.sidebar.title("🎛️ Filters")
st.sidebar.caption("Data: 2015–2020 | 26 cities | 24,849 records")

# City multiselect (default = all)
all_cities = sorted(df["City"].unique())
selected_cities = st.sidebar.multiselect(
    "🏙️ Cities",
    options=all_cities,
    default=all_cities
)

# Year slider
year_min, year_max = int(df["Year"].min()), int(df["Year"].max())
year_range = st.sidebar.slider(
    "📅 Year Range",
    min_value=year_min, max_value=year_max,
    value=(year_min, year_max), step=1
)

# Season selector
all_seasons = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
selected_seasons = st.sidebar.multiselect(
    "🌦️ Season",
    options=all_seasons,
    default=all_seasons
)

# AQI Category selector
all_categories = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
selected_categories = st.sidebar.multiselect(
    "🏷️ AQI Category",
    options=all_categories,
    default=all_categories
)

# Apply filters
mask = (
    df["City"].isin(selected_cities) &
    df["Year"].between(year_range[0], year_range[1]) &
    df["Season"].isin(selected_seasons) &
    df["AQI_Category"].isin(selected_categories)
)
filtered = df[mask].copy()

# Guard: empty filter → show warning and stop gracefully
if filtered.empty:
    st.warning("⚠️ No data matches your filters. Try widening the selection.")
    st.stop()

# ═══════════════════════════════════════════════════════════
# 6. HEADER + KPI ROW
# ═══════════════════════════════════════════════════════════
st.title("🌫️ India Air Quality Dashboard (2015–2020)")
st.markdown(
    f"Showing **{len(filtered):,}** daily records across "
    f"**{filtered['City'].nunique()}** cities."
)

col1, col2, col3, col4, col5 = st.columns(5)

avg_aqi = filtered["AQI"].mean()
max_aqi = filtered["AQI"].max()
unhealthy = int((filtered["AQI"] > 200).sum())

# Most polluted city in current filter
city_avgs = filtered.groupby("City")["AQI"].mean().sort_values(ascending=False)
top_city = city_avgs.index[0] if len(city_avgs) else "—"
top_city_aqi = city_avgs.iloc[0] if len(city_avgs) else 0

# YoY change within the filtered range
yearly = filtered.groupby("Year")["AQI"].mean()
yoy_change = "—"
if len(yearly) >= 2:
    pct = (yearly.iloc[-1] - yearly.iloc[0]) / yearly.iloc[0] * 100
    yoy_change = f"{pct:+.1f}%"

col1.metric("Avg AQI", f"{avg_aqi:.0f}", help="Mean AQI in current filter")
col2.metric("Max AQI", f"{max_aqi:.0f}", help="Worst single reading")
col3.metric("Most Polluted City", top_city, f"AQI {top_city_aqi:.0f}")
col4.metric("Unhealthy Days (AQI>200)", f"{unhealthy:,}")
col5.metric("Change (first→last yr)", yoy_change)

st.divider()

# ═══════════════════════════════════════════════════════════
# 7. CHARTS — ROW 1: Monthly trend + Top cities
# ═══════════════════════════════════════════════════════════
left, right = st.columns([3, 2])

with left:
    st.subheader("📈 Monthly AQI Trend")
    monthly = (
        filtered.groupby(["Month", "Month_Name"])["AQI"]
        .mean().reset_index().sort_values("Month")
    )
    fig = px.line(
        monthly, x="Month_Name", y="AQI",
        markers=True,
        labels={"Month_Name": "Month", "AQI": "Average AQI"},
        color_discrete_sequence=["#C0392B"]
    )
    fig.add_hline(y=200, line_dash="dash", line_color="orange",
                  annotation_text="Poor (200)")
    fig.add_hline(y=100, line_dash="dash", line_color="green",
                  annotation_text="Satisfactory (100)")
    fig.update_layout(height=400, showlegend=False,
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("🏆 Top 10 Cities by Avg AQI")
    top10 = filtered.groupby("City")["AQI"].mean().nlargest(10).sort_values()
    fig = px.bar(
        x=top10.values, y=top10.index,
        orientation="h",
        labels={"x": "Avg AQI", "y": ""},
        color=top10.values,
        color_continuous_scale="Reds",
        text=top10.values.round(0)
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=400, showlegend=False,
                      coloraxis_showscale=False,
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# 8. CHARTS — ROW 2: Category distribution + Heatmap
# ═══════════════════════════════════════════════════════════
left2, right2 = st.columns([2, 3])

with left2:
    st.subheader("🏷️ AQI Category Distribution")
    cat_order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    cat_counts = (
        filtered["AQI_Category"].value_counts()
        .reindex(cat_order, fill_value=0)
    )
    fig = px.bar(
        x=cat_counts.index, y=cat_counts.values,
        labels={"x": "Category", "y": "Days"},
        color=cat_counts.index,
        color_discrete_map={
            "Good": "#27AE60", "Satisfactory": "#A3E635",
            "Moderate": "#F1C40F", "Poor": "#F97316",
            "Very Poor": "#EF4444", "Severe": "#7F1D1D"
        }
    )
    fig.update_layout(height=400, showlegend=False,
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

with right2:
    st.subheader("🗺️ City × Month Heatmap")
    pivot = filtered.pivot_table(
        values="AQI", index="City", columns="Month_Name", aggfunc="mean"
    )
    month_order = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    pivot = pivot.reindex(columns=[m for m in month_order if m in pivot.columns])
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(
        pivot, aspect="auto", color_continuous_scale="YlOrRd",
        labels={"x": "Month", "y": "City", "color": "Avg AQI"}
    )
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ═══════════════════════════════════════════════════════════
# 9. LIVE ML PREDICTION
# ═══════════════════════════════════════════════════════════
st.subheader("🤖 Live AQI Predictor")
st.caption(
    f"Powered by Random Forest (R² = {metrics.get('r2', 0):.2f}, "
    f"MAE = {metrics.get('mae', 0):.1f} AQI points). "
    "Move sliders — prediction updates instantly."
)

# Use dataset percentiles to set sensible slider ranges
def pct_range(col):
    return (
        float(df[col].quantile(0.01)),
        float(df[col].quantile(0.99)),
        float(df[col].median())
    )

# Two columns of sliders for a compact layout
sc1, sc2 = st.columns(2)
inputs = {}

defaults = {
    "PM2.5":   ("PM2.5 (µg/m³)", 400),
    "PM10":    ("PM10 (µg/m³)", 500),
    "CO":      ("CO (mg/m³)", 10),
    "SO2":     ("SO2 (µg/m³)", 60),
    "O3":      ("O3 (µg/m³)", 150),
    "Benzene": ("Benzene (µg/m³)", 30),
    "Toluene": ("Toluene (µg/m³)", 60),
    "NH3":     ("NH3 (µg/m³)", 60),
}

for i, col in enumerate(feature_cols):
    label, max_v = defaults.get(col, (col, 100))
    lo, hi, med = pct_range(col)
    target_col = sc1 if i % 2 == 0 else sc2
    inputs[col] = target_col.slider(
        label,
        min_value=0.0, max_value=float(max_v),
        value=round(med, 1), step=0.5
    )

# Predict on button click
if st.button("🔮 Predict AQI", type="primary", use_container_width=True):
    X_new = pd.DataFrame([inputs])[feature_cols]
    pred_aqi = float(model.predict(X_new)[0])

    # Map to category (CPCB)
    def categorize(a):
        if a <= 50:   return "Good", "🟢"
        if a <= 100:  return "Satisfactory", "🟡"
        if a <= 200:  return "Moderate", "🟠"
        if a <= 300:  return "Poor", "🔴"
        if a <= 400:  return "Very Poor", "🟣"
        return "Severe", "⚫"

    cat, emoji = categorize(pred_aqi)

    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Predicted AQI", f"{pred_aqi:.0f}", f"{emoji} {cat}")
    with r2:
        st.info(
            f"**Interpretation:** With these pollutant levels, "
            f"the model predicts a **{cat}** air quality day. "
            f"Actual AQI may differ by ±{metrics.get('mae', 18):.0f} points "
            f"(typical model MAE)."
        )

# ═══════════════════════════════════════════════════════════
# 10. FOOTER
# ═══════════════════════════════════════════════════════════
st.divider()
st.caption(
    "Built with Streamlit + Scikit-learn | "
    "Data: [Kaggle – rohanrao/air-quality-data-in-india]"
    "(https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) | "
    "[GitHub repo](https://github.com/pankajkevat21/india-air-quality-analytics)"
)