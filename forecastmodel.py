"""
Sales Forecasting Dashboard
Supports: Simple Moving Average (SMA), Weighted Moving Average (WMA), Exponential Smoothing
Academic Assignment Tool — Streamlit App
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS Styling — clean, academic, readable
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
        color: #1a1a2e;
    }

    .stApp {
        background-color: #f4f6fb;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a1a2e;
        color: #e8eaf0;
    }
    section[data-testid="stSidebar"] * {
        color: #e8eaf0 !important;
    }
    section[data-testid="stSidebar"] .stSlider > div > div {
        background-color: #3a3a6e;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 20px 24px;
        border-left: 5px solid #4361ee;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        margin-bottom: 10px;
    }
    .metric-card.green { border-left-color: #27ae60; }
    .metric-card.red   { border-left-color: #e74c3c; }
    .metric-card.orange{ border-left-color: #f39c12; }

    .metric-label {
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #888;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 600;
        color: #1a1a2e;
        font-family: 'IBM Plex Mono', monospace;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #aaa;
        margin-top: 4px;
    }

    /* Section headers */
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1a1a2e;
        margin-bottom: 12px;
        padding-bottom: 6px;
        border-bottom: 2px solid #e0e4f0;
    }

    /* Info banner */
    .info-box {
        background: #eef2ff;
        border: 1px solid #c5cef5;
        border-radius: 8px;
        padding: 12px 16px;
        font-size: 0.85rem;
        color: #3a4a8a;
        margin-bottom: 16px;
    }

    /* MAE badge */
    .mae-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
        font-family: 'IBM Plex Mono', monospace;
    }
    .badge-sma   { background: #dde8ff; color: #2c4fbd; }
    .badge-wma   { background: #d4f5ee; color: #1a7a5e; }
    .badge-exp   { background: #fde8cc; color: #a05a00; }
    .badge-best  { background: #1a1a2e; color: white; }

    /* Dataframe table */
    .dataframe thead th {
        background-color: #1a1a2e !important;
        color: white !important;
        font-size: 0.8rem;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Forecasting Functions
# ─────────────────────────────────────────────
def compute_sma(data: list, n: int) -> list:
    """Simple Moving Average"""
    result = [None] * len(data)
    for i in range(n - 1, len(data)):
        result[i] = round(sum(data[i - n + 1 : i + 1]) / n, 2)
    return result


def compute_wma(data: list, n: int) -> list:
    """Weighted Moving Average — weights = 1, 2, ..., n"""
    weights = list(range(1, n + 1))
    w_sum = sum(weights)
    result = [None] * len(data)
    for i in range(n - 1, len(data)):
        window = data[i - n + 1 : i + 1]
        result[i] = round(sum(w * v for w, v in zip(weights, window)) / w_sum, 2)
    return result


def compute_exp_smoothing(data: list, alpha: float) -> list:
    """Exponential Smoothing"""
    result = [None] * len(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = round(alpha * data[i] + (1 - alpha) * result[i - 1], 2)
    return result


def compute_mae(actual: list, forecast: list) -> float:
    """Mean Absolute Error — ignores None values"""
    pairs = [(a, f) for a, f in zip(actual, forecast) if f is not None]
    if not pairs:
        return float("nan")
    return round(sum(abs(a - f) for a, f in pairs) / len(pairs), 2)


def compute_mse(actual: list, forecast: list) -> float:
    pairs = [(a, f) for a, f in zip(actual, forecast) if f is not None]
    if not pairs:
        return float("nan")
    return round(sum((a - f) ** 2 for a, f in pairs) / len(pairs), 2)


def compute_mape(actual: list, forecast: list) -> float:
    pairs = [(a, f) for a, f in zip(actual, forecast) if f is not None and a != 0]
    if not pairs:
        return float("nan")
    return round(sum(abs((a - f) / a) for a, f in pairs) / len(pairs) * 100, 2)


# ─────────────────────────────────────────────
# Sidebar — Parameters & Data Input
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Forecasting Dashboard")
    st.markdown("---")

    st.markdown("### ⚙️ Model Parameters")
    n = st.slider("Window Size (n) — for SMA & WMA", min_value=2, max_value=10, value=3, step=1)
    alpha = st.slider("Smoothing Factor (α) — for Exp.", min_value=0.01, max_value=0.99, value=0.50, step=0.01)

    st.markdown("---")
    st.markdown("### 📋 Display Options")
    show_sma = st.checkbox("Show SMA", value=True)
    show_wma = st.checkbox("Show WMA", value=True)
    show_exp = st.checkbox("Show Exponential Smoothing", value=True)
    show_error_chart = st.checkbox("Show Error (Residual) Chart", value=True)
    show_mae_chart = st.checkbox("Show MAE Comparison Bar", value=True)

    st.markdown("---")
    st.markdown("### 📥 Data Input Method")
    input_mode = st.radio("Choose:", ["Manual Entry (Table)", "Paste CSV Text", "Use Sample Data"])

    st.markdown("---")
    st.markdown("*Academic Forecasting Tool*")
    st.markdown("`SMA · WMA · Exp. Smoothing`")


# ─────────────────────────────────────────────
# Sample Data
# ─────────────────────────────────────────────
SAMPLE_DATA = {
    "Period": [
        "Jan 2023","Feb 2023","Mar 2023","Apr 2023","May 2023",
        "Jun 2023","Jul 2023","Aug 2023","Sep 2023","Oct 2023",
        "Nov 2023","Dec 2023","Jan 2024","Feb 2024","Mar 2024",
        "Apr 2024","May 2024","Jun 2024","Jul 2024","Aug 2024",
        "Sep 2024","Oct 2024","Nov 2024","Dec 2024",
    ],
    "Sales": [
        1520, 1380, 1650, 1720, 1590,
        1840, 1780, 1430, 1670, 1910,
        2020, 1750, 1600, 1480, 1710,
        1820, 1950, 2100, 1980, 1860,
        1740, 2050, 2200, 2350,
    ],
}

# ─────────────────────────────────────────────
# Main Title
# ─────────────────────────────────────────────
st.markdown("# 📈 Sales Forecasting Dashboard")
st.markdown(
    '<div class="info-box">Enter your time-series sales data below. '
    'Forecasts update automatically as you change parameters in the sidebar. '
    'Supports <b>SMA</b>, <b>WMA</b>, and <b>Exponential Smoothing</b>.</div>',
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Data Collection
# ─────────────────────────────────────────────
df_input = None

if input_mode == "Use Sample Data":
    df_input = pd.DataFrame(SAMPLE_DATA)
    st.success("✅ Sample data loaded (24 months of sales).")

elif input_mode == "Paste CSV Text":
    st.markdown('<div class="section-header">Paste CSV Data</div>', unsafe_allow_html=True)
    st.markdown("Format: two columns — `Period` (label) and `Sales` (numeric), with header row.")
    raw_csv = st.text_area(
        "Paste CSV here:",
        value="Period,Sales\nJan 2024,1500\nFeb 2024,1420\nMar 2024,1680",
        height=200,
    )
    try:
        from io import StringIO
        df_input = pd.read_csv(StringIO(raw_csv))
        df_input.columns = [c.strip() for c in df_input.columns]
        df_input["Sales"] = pd.to_numeric(df_input["Sales"], errors="coerce")
        df_input = df_input.dropna(subset=["Sales"])
        st.success(f"✅ {len(df_input)} rows loaded.")
    except Exception as e:
        st.error(f"Could not parse CSV: {e}")

else:  # Manual Entry
    st.markdown('<div class="section-header">Enter Data Manually</div>', unsafe_allow_html=True)
    st.markdown("Enter 20–30 rows of period labels and sales values.")

    num_rows = st.number_input("Number of rows", min_value=5, max_value=50, value=24, step=1)

    # Build default data for the editor
    default_periods = [f"Period {i+1}" for i in range(int(num_rows))]
    default_sales   = [1500 + np.random.randint(-300, 400) for _ in range(int(num_rows))]

    # Pre-fill with sample if sizes match
    if int(num_rows) == len(SAMPLE_DATA["Period"]):
        default_periods = SAMPLE_DATA["Period"]
        default_sales   = SAMPLE_DATA["Sales"]

    template_df = pd.DataFrame({"Period": default_periods, "Sales": default_sales})

    edited_df = st.data_editor(
        template_df,
        num_rows="fixed",
        use_container_width=True,
        column_config={
            "Period": st.column_config.TextColumn("Period / Month", width="medium"),
            "Sales":  st.column_config.NumberColumn("Sales", min_value=0, format="%d"),
        },
    )
    df_input = edited_df.dropna(subset=["Sales"])

# ─────────────────────────────────────────────
# Validate & Compute
# ─────────────────────────────────────────────
if df_input is None or len(df_input) < 3:
    st.warning("Please provide at least 3 data points to generate forecasts.")
    st.stop()

periods = df_input["Period"].astype(str).tolist()
sales   = df_input["Sales"].astype(float).tolist()

sma_vals = compute_sma(sales, n)
wma_vals = compute_wma(sales, n)
exp_vals = compute_exp_smoothing(sales, alpha)

mae_sma = compute_mae(sales, sma_vals)
mae_wma = compute_mae(sales, wma_vals)
mae_exp = compute_mae(sales, exp_vals)

mse_sma  = compute_mse(sales, sma_vals)
mse_wma  = compute_mse(sales, wma_vals)
mse_exp  = compute_mse(sales, exp_vals)

mape_sma = compute_mape(sales, sma_vals)
mape_wma = compute_mape(sales, wma_vals)
mape_exp = compute_mape(sales, exp_vals)

best_mae   = min(mae_sma, mae_wma, mae_exp)
best_model = (
    "SMA" if best_mae == mae_sma else
    "WMA" if best_mae == mae_wma else
    "Exponential"
)

# ─────────────────────────────────────────────
# KPI Cards
# ─────────────────────────────────────────────
st.markdown("---")
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Latest Sales</div>
        <div class="metric-value">{sales[-1]:,.0f}</div>
        <div class="metric-sub">{periods[-1]}</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card green">
        <div class="metric-label">Average Sales</div>
        <div class="metric-value">{np.mean(sales):,.0f}</div>
        <div class="metric-sub">Across {len(sales)} periods</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card orange">
        <div class="metric-label">Peak Sales</div>
        <div class="metric-value">{max(sales):,.0f}</div>
        <div class="metric-sub">{periods[sales.index(max(sales))]}</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card red">
        <div class="metric-label">Best Model (MAE)</div>
        <div class="metric-value" style="font-size:1.5rem">{best_model}</div>
        <div class="metric-sub">MAE = {best_mae}</div>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Chart 1 — Forecast Comparison Line Chart
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">📉 Forecast Comparison</div>', unsafe_allow_html=True)

fig_main = go.Figure()

fig_main.add_trace(go.Scatter(
    x=periods, y=sales,
    name="Actual Sales",
    line=dict(color="#1a1a2e", width=2),
    mode="lines+markers",
    marker=dict(size=5),
))

if show_sma:
    fig_main.add_trace(go.Scatter(
        x=periods, y=sma_vals,
        name=f"SMA (n={n})",
        line=dict(color="#4361ee", width=2, dash="solid"),
        mode="lines",
        connectgaps=False,
    ))

if show_wma:
    fig_main.add_trace(go.Scatter(
        x=periods, y=wma_vals,
        name=f"WMA (n={n})",
        line=dict(color="#2ec4b6", width=2, dash="dot"),
        mode="lines",
        connectgaps=False,
    ))

if show_exp:
    fig_main.add_trace(go.Scatter(
        x=periods, y=exp_vals,
        name=f"Exp. Smoothing (α={alpha})",
        line=dict(color="#f77f00", width=2, dash="dash"),
        mode="lines",
    ))

fig_main.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="#f4f6fb",
    font=dict(family="IBM Plex Sans", size=12, color="#1a1a2e"),
    legend=dict(orientation="h", y=-0.15, x=0),
    margin=dict(l=40, r=20, t=30, b=60),
    hovermode="x unified",
    xaxis=dict(
        showgrid=True, gridcolor="#e8eaf0",
        tickangle=-45, tickfont=dict(size=10),
    ),
    yaxis=dict(showgrid=True, gridcolor="#e8eaf0"),
    height=420,
)

st.plotly_chart(fig_main, use_container_width=True)


# ─────────────────────────────────────────────
# Chart 2 — Error/Residual Chart
# ─────────────────────────────────────────────
if show_error_chart:
    st.markdown('<div class="section-header">🔍 Forecast Errors (Residuals = Actual − Forecast)</div>', unsafe_allow_html=True)

    fig_err = go.Figure()

    if show_sma:
        sma_err = [round(sales[i] - sma_vals[i], 2) if sma_vals[i] is not None else None for i in range(len(sales))]
        fig_err.add_trace(go.Bar(
            x=periods, y=sma_err,
            name=f"SMA Error",
            marker_color="#4361ee",
            opacity=0.75,
        ))

    if show_wma:
        wma_err = [round(sales[i] - wma_vals[i], 2) if wma_vals[i] is not None else None for i in range(len(sales))]
        fig_err.add_trace(go.Bar(
            x=periods, y=wma_err,
            name=f"WMA Error",
            marker_color="#2ec4b6",
            opacity=0.75,
        ))

    if show_exp:
        exp_err = [round(sales[i] - exp_vals[i], 2) if exp_vals[i] is not None else None for i in range(len(sales))]
        fig_err.add_trace(go.Bar(
            x=periods, y=exp_err,
            name=f"Exp. Error",
            marker_color="#f77f00",
            opacity=0.75,
        ))

    fig_err.add_hline(y=0, line_dash="dot", line_color="#888")

    fig_err.update_layout(
        barmode="group",
        plot_bgcolor="white",
        paper_bgcolor="#f4f6fb",
        font=dict(family="IBM Plex Sans", size=12, color="#1a1a2e"),
        legend=dict(orientation="h", y=-0.2, x=0),
        margin=dict(l=40, r=20, t=20, b=60),
        xaxis=dict(tickangle=-45, tickfont=dict(size=10), showgrid=True, gridcolor="#e8eaf0"),
        yaxis=dict(showgrid=True, gridcolor="#e8eaf0"),
        height=320,
    )
    st.plotly_chart(fig_err, use_container_width=True)


# ─────────────────────────────────────────────
# Chart 3 — MAE Comparison Bar
# ─────────────────────────────────────────────
if show_mae_chart:
    st.markdown('<div class="section-header">📊 Model Accuracy Comparison (MAE, MSE, MAPE)</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 1])

    with col_a:
        models = ["SMA", "WMA", "Exp. Smoothing"]
        mae_vals_list = [mae_sma, mae_wma, mae_exp]
        colors = ["#4361ee", "#2ec4b6", "#f77f00"]

        fig_mae = go.Figure(go.Bar(
            x=models, y=mae_vals_list,
            marker_color=colors,
            text=mae_vals_list,
            textposition="outside",
            textfont=dict(size=12, family="IBM Plex Mono"),
        ))
        fig_mae.update_layout(
            title=dict(text="Mean Absolute Error (MAE)", font=dict(size=13)),
            plot_bgcolor="white",
            paper_bgcolor="#f4f6fb",
            font=dict(family="IBM Plex Sans", size=12, color="#1a1a2e"),
            margin=dict(l=20, r=20, t=40, b=20),
            yaxis=dict(showgrid=True, gridcolor="#e8eaf0"),
            height=280,
            showlegend=False,
        )
        st.plotly_chart(fig_mae, use_container_width=True)

    with col_b:
        mape_list = [mape_sma, mape_wma, mape_exp]
        fig_mape = go.Figure(go.Bar(
            x=models, y=mape_list,
            marker_color=colors,
            text=[f"{v}%" for v in mape_list],
            textposition="outside",
            textfont=dict(size=12, family="IBM Plex Mono"),
        ))
        fig_mape.update_layout(
            title=dict(text="Mean Absolute % Error (MAPE)", font=dict(size=13)),
            plot_bgcolor="white",
            paper_bgcolor="#f4f6fb",
            font=dict(family="IBM Plex Sans", size=12, color="#1a1a2e"),
            margin=dict(l=20, r=20, t=40, b=20),
            yaxis=dict(showgrid=True, gridcolor="#e8eaf0", ticksuffix="%"),
            height=280,
            showlegend=False,
        )
        st.plotly_chart(fig_mape, use_container_width=True)


# ─────────────────────────────────────────────
# Accuracy Summary Table
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">📋 Accuracy Metrics Summary</div>', unsafe_allow_html=True)

accuracy_df = pd.DataFrame({
    "Model":        ["SMA", "WMA", "Exponential Smoothing"],
    "Parameters":   [f"n = {n}", f"n = {n}", f"α = {alpha}"],
    "MAE":          [mae_sma, mae_wma, mae_exp],
    "MSE":          [mse_sma, mse_wma, mse_exp],
    "MAPE (%)":     [mape_sma, mape_wma, mape_exp],
    "Best Model?":  [
        "✅ Best" if best_model == "SMA" else "",
        "✅ Best" if best_model == "WMA" else "",
        "✅ Best" if best_model == "Exponential" else "",
    ]
})

st.dataframe(
    accuracy_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "MAE":      st.column_config.NumberColumn("MAE", format="%.2f"),
        "MSE":      st.column_config.NumberColumn("MSE", format="%.2f"),
        "MAPE (%)": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
    }
)


# ─────────────────────────────────────────────
# Data Table with Forecasts
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">🗃️ Detailed Data Table</div>', unsafe_allow_html=True)

result_df = pd.DataFrame({
    "Period":              periods,
    "Actual Sales":        sales,
    f"SMA (n={n})":        sma_vals,
    f"WMA (n={n})":        wma_vals,
    f"Exp. (α={alpha})":   exp_vals,
})

# Add error columns
result_df[f"SMA Error"] = [
    round(sales[i] - sma_vals[i], 2) if sma_vals[i] is not None else None
    for i in range(len(sales))
]
result_df[f"WMA Error"] = [
    round(sales[i] - wma_vals[i], 2) if wma_vals[i] is not None else None
    for i in range(len(sales))
]
result_df[f"Exp Error"] = [
    round(sales[i] - exp_vals[i], 2) if exp_vals[i] is not None else None
    for i in range(len(sales))
]

st.dataframe(
    result_df,
    use_container_width=True,
    hide_index=True,
    height=400,
)

# Download button
csv_out = result_df.to_csv(index=False)
st.download_button(
    label="⬇️ Download Results as CSV",
    data=csv_out,
    file_name="forecast_results.csv",
    mime="text/csv",
)


# ─────────────────────────────────────────────
# Formula Reference
# ─────────────────────────────────────────────
st.markdown("---")
with st.expander("📖 Formula Reference (Click to expand)"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Simple Moving Average (SMA)**")
        st.latex(r"F_{t} = \frac{1}{n} \sum_{i=t-n+1}^{t} D_i")
        st.markdown(f"Window size: **n = {n}**")
        st.markdown("Equal weights for all n periods.")

    with col2:
        st.markdown("**Weighted Moving Average (WMA)**")
        st.latex(r"F_t = \frac{\sum_{i=1}^{n} w_i \cdot D_{t-n+i}}{\sum_{i=1}^{n} w_i}")
        st.markdown(f"Window: **n = {n}**, weights = 1, 2, ..., {n}")
        st.markdown("Recent periods get higher weight.")

    with col3:
        st.markdown("**Exponential Smoothing**")
        st.latex(r"F_t = \alpha \cdot D_{t-1} + (1-\alpha) \cdot F_{t-1}")
        st.markdown(f"Smoothing factor: **α = {alpha}**")
        st.markdown("Higher α → more reactive to recent data.")

    st.markdown("---")
    st.markdown("**Error Metrics:**")
    colA, colB, colC = st.columns(3)
    with colA:
        st.markdown("**MAE** — Mean Absolute Error")
        st.latex(r"MAE = \frac{1}{n}\sum|D_t - F_t|")
    with colB:
        st.markdown("**MSE** — Mean Squared Error")
        st.latex(r"MSE = \frac{1}{n}\sum(D_t - F_t)^2")
    with colC:
        st.markdown("**MAPE** — Mean Abs. % Error")
        st.latex(r"MAPE = \frac{100\%}{n}\sum\left|\frac{D_t - F_t}{D_t}\right|")