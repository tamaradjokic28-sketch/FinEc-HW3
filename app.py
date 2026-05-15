"""
Fama-French Five-Factor Model Analysis — Streamlit App
======================================================
Premium interactive dashboard answering 10 questions about the
Fama–French five-factor asset pricing model applied to S&P 500 stocks.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fama–French 5-Factor Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Hero gradient header */
.hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 1.8rem;
    border: 1px solid rgba(255,255,255,0.08);
}
.hero h1 {
    background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.2rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}
.hero p { color: #b0b0c8; font-size: 1.05rem; }

/* Card containers */
.card {
    background: rgba(30,30,50,0.65);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(12px);
}

/* Metric cards */
.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
.metric-card {
    flex: 1; min-width: 160px;
    background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15));
    border: 1px solid rgba(102,126,234,0.25);
    border-radius: 12px;
    padding: 1rem 1.3rem;
    text-align: center;
}
.metric-card .label { font-size: 0.78rem; color: #999; text-transform: uppercase; letter-spacing: 1px; }
.metric-card .value { font-size: 1.6rem; font-weight: 700; color: #667eea; margin-top: 4px; }

/* Section header */
.section-header {
    display: flex; align-items: center; gap: 10px;
    margin: 1.5rem 0 0.8rem 0;
}
.section-header .icon { font-size: 1.5rem; }
.section-header h2 {
    font-size: 1.35rem; font-weight: 600; margin: 0;
    background: linear-gradient(90deg, #667eea, #f093fb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Commentary boxes */
.commentary {
    background: rgba(102,126,234,0.08);
    border-left: 3px solid #667eea;
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    color: #c8c8e0;
    font-size: 0.93rem;
    line-height: 1.6;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a3e 100%);
}
[data-testid="stSidebar"] .stRadio label {
    padding: 0.45rem 0.8rem;
    border-radius: 8px;
    transition: all 0.25s ease;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(102,126,234,0.15);
}

/* Divider */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(102,126,234,0.3), transparent);
    margin: 1.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Helper functions ─────────────────────────────────────────────────────
def hero(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def section(icon, title):
    st.markdown(f"""
    <div class="section-header">
        <span class="icon">{icon}</span>
        <h2>{title}</h2>
    </div>
    """, unsafe_allow_html=True)


def commentary(text):
    st.markdown(f'<div class="commentary">{text}</div>', unsafe_allow_html=True)


def metrics_row(items):
    """items: list of (label, value) tuples."""
    cards = "".join(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="metric-row">{cards}</div>', unsafe_allow_html=True)


def divider():
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ── Data loading (cached) ───────────────────────────────────────────────
@st.cache_data(show_spinner="📥 Loading and processing data… (first run takes a few minutes)")
def load_data():
    from data_loader import load_all_data
    return load_all_data()


@st.cache_data(show_spinner="📊 Running regressions on ~500 stocks…")
def cached_regressions(_data):
    from analysis import run_regressions
    return run_regressions(_data)


@st.cache_data(show_spinner="📅 Running monthly regressions…")
def cached_monthly_reg(_data):
    from analysis import monthly_regression
    return monthly_regression(_data)


@st.cache_data(show_spinner="🔮 Running predictive regressions…")
def cached_predictive_reg(_data):
    from analysis import predictive_regression
    return predictive_regression(_data)


@st.cache_data(show_spinner="🤖 Training ML models…")
def cached_ml(_data):
    from analysis import alternative_models
    return alternative_models(_data)


@st.cache_data(show_spinner="🚀 Running 6-factor regressions (+ Momentum)…")
def cached_momentum_reg(_data):
    from analysis import regression_with_momentum
    return regression_with_momentum(_data)


# ── Sidebar navigation ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 FF5 Analysis")
    st.caption("Fama–French Five-Factor Model")
    divider()
    page = st.radio(
        "Navigate to:",
        [
            "🏠 Overview",
            "Q1 — Regressions",
            "Q2 — Descriptive Stats",
            "Q3 — KDE of t-Stats",
            "Q4 — Sector Analysis",
            "Q5 — Clustering",
            "Q6 — Top/Bottom Alpha",
            "Q7 — Monthly vs Daily",
            "Q8 — Predictive Reg.",
            "Q9 — ML Alternatives",
            "Q10 — Momentum Factor",
        ],
        label_visibility="collapsed",
    )
    divider()
    st.caption("Based on Fama & French (2015)")
    st.caption("Journal of Financial Economics, 116, 1-22")


# ── Load data ────────────────────────────────────────────────────────────
data = load_data()
ticker_info = data["ticker_info"]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if page == "🏠 Overview":
    hero("Fama–French Five-Factor Model", "Comprehensive cross-sectional asset pricing analysis of S&P 500 stocks")

    col1, col2 = st.columns(2)
    with col1:
        section("📋", "Dataset Summary")
        n_tickers = data["excess_daily"].shape[1]
        n_days = data["excess_daily"].shape[0]
        date_range = f"{data['excess_daily'].index[0].strftime('%Y-%m-%d')} — {data['excess_daily'].index[-1].strftime('%Y-%m-%d')}"
        metrics_row([
            ("Stocks", n_tickers),
            ("Trading days", f"{n_days:,}"),
        ])
        metrics_row([
            ("Date range", date_range),
            ("Sectors", ticker_info["Sector"].nunique()),
        ])

    with col2:
        section("🧮", "The Model")
        st.latex(r"r^i_t - R^f_t = \beta_0 + \beta_1(R^M_t - R^f_t) + \beta_2 \text{SMB}_t + \beta_3 \text{HML}_t + \beta_4 \text{RMW}_t + \beta_5 \text{CMA}_t + \varepsilon_t")
        commentary("""
            <b>Mkt-RF</b>: Market excess return &nbsp;|&nbsp;
            <b>SMB</b>: Small Minus Big &nbsp;|&nbsp;
            <b>HML</b>: High Minus Low (value) &nbsp;|&nbsp;
            <b>RMW</b>: Robust Minus Weak (profitability) &nbsp;|&nbsp;
            <b>CMA</b>: Conservative Minus Aggressive (investment)
        """)

    divider()
    section("📊", "Factor Summary Statistics (Daily)")
    ff_stats = data["ff_daily"].describe().T
    ff_stats["skew"] = data["ff_daily"].skew()
    ff_stats["kurtosis"] = data["ff_daily"].kurtosis()
    st.dataframe(ff_stats.style.format("{:.4f}"), use_container_width=True)

    divider()
    section("🏢", "Sector Distribution")
    sector_counts = ticker_info["Sector"].value_counts().reset_index()
    sector_counts.columns = ["Sector", "Count"]
    fig = px.bar(sector_counts, x="Sector", y="Count",
                 color="Count", color_continuous_scale="Viridis",
                 template="plotly_dark")
    fig.update_layout(height=380, margin=dict(t=30, b=80))
    st.plotly_chart(fig, use_container_width=True)


# ──────────────────────────── Q1 ─────────────────────────────────────────
elif page == "Q1 — Regressions":
    hero("Q1 — OLS Regressions", "Estimate 5-factor model for each S&P 500 stock")
    reg_df = cached_regressions(data)

    metrics_row([
        ("Stocks estimated", reg_df.shape[0]),
        ("Columns", reg_df.shape[1]),
        ("Mean R²", f"{reg_df['R2'].mean():.3f}"),
        ("Median R²", f"{reg_df['R2'].median():.3f}"),
    ])

    section("📋", "Regression Results (500 × 13 Matrix)")
    st.dataframe(reg_df.style.format("{:.4f}").background_gradient(
        subset=["R2"], cmap="YlGnBu"), height=450, use_container_width=True)

    divider()
    section("📊", "R² Distribution")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=reg_df["R2"], nbinsx=50,
                               marker_color="rgba(102,126,234,0.7)"))
    fig.update_layout(template="plotly_dark", height=380,
                      xaxis_title="R²", yaxis_title="Count",
                      title="Distribution of R² Across Stocks")
    st.plotly_chart(fig, use_container_width=True)

    commentary("""
        <b>Interpretation:</b> The five-factor model explains a substantial fraction of daily return
        variation for most S&P 500 stocks. The market factor (Mkt-RF) is the dominant driver.
        Median R² values typically range from 0.25 to 0.45, indicating that the five factors
        capture roughly 25–45% of daily return variability. The remaining variation is
        stock-specific (idiosyncratic) risk that cannot be explained by common factors.
    """)


# ──────────────────────────── Q2 ─────────────────────────────────────────
elif page == "Q2 — Descriptive Stats":
    hero("Q2 — Descriptive Statistics", "Summary statistics for the 13-column regression output")
    reg_df = cached_regressions(data)

    from analysis import descriptive_stats
    desc = descriptive_stats(reg_df)

    section("📊", "Descriptive Statistics (per column)")
    st.dataframe(desc.style.format("{:.4f}"), use_container_width=True)

    divider()
    section("📈", "Distribution Overview")
    beta_cols = [c for c in reg_df.columns if c.startswith("beta_")]
    fig = go.Figure()
    for col in beta_cols:
        fig.add_trace(go.Box(y=reg_df[col], name=col.replace("beta_", ""),
                             boxmean=True))
    fig.update_layout(template="plotly_dark", height=430,
                      title="Box Plots of Estimated Coefficients",
                      yaxis_title="Coefficient value")
    st.plotly_chart(fig, use_container_width=True)

    commentary("""
        <b>Key observations:</b><br>
        • <b>Market beta (Mkt-RF)</b> clusters around 1.0 — most S&P 500 stocks move roughly
          one-for-one with the market.<br>
        • <b>Intercepts (const)</b> are centered near zero, consistent with the hypothesis that
          the five factors capture expected returns.<br>
        • <b>SMB</b> loadings are slightly negative on average for S&P 500 stocks (large caps).<br>
        • <b>t-statistics</b> for the market factor are overwhelmingly significant; other factors
          show more dispersion.
    """)


# ──────────────────────────── Q3 ─────────────────────────────────────────
elif page == "Q3 — KDE of t-Stats":
    hero("Q3 — Nonparametric Density Estimates", "KDE plots for each t-statistic across ~500 stocks")
    reg_df = cached_regressions(data)

    from analysis import kde_plots
    fig = kde_plots(reg_df)
    st.plotly_chart(fig, use_container_width=True)

    divider()
    section("📊", "Significance Summary")
    t_cols = [c for c in reg_df.columns if c.startswith("t_")]
    sig_data = []
    for col in t_cols:
        vals = reg_df[col].dropna()
        n_sig = (vals.abs() > 1.96).sum()
        sig_data.append({
            "Factor": col.replace("t_", ""),
            "Significant (|t|>1.96)": n_sig,
            "% Significant": f"{100*n_sig/len(vals):.1f}%",
            "Mean t-stat": f"{vals.mean():.2f}",
            "Median t-stat": f"{vals.median():.2f}",
        })
    st.dataframe(pd.DataFrame(sig_data), use_container_width=True, hide_index=True)

    commentary("""
        <b>Interpretation:</b><br>
        • The <b>market factor</b> t-statistic is nearly always significant — the KDE is far from zero,
          confirming the market is the primary systematic risk factor.<br>
        • <b>SMB, HML, RMW, CMA</b> show much broader distributions centered closer to zero.
          Many stocks have insignificant loadings on these factors.<br>
        • The <b>constant (alpha)</b> t-statistics are mostly concentrated around zero, suggesting
          that the five-factor model does a reasonable job explaining expected returns —
          consistent with efficient market theory.<br>
        • Red dotted lines at ±1.96 indicate the 5% significance threshold.
    """)


# ──────────────────────────── Q4 ─────────────────────────────────────────
elif page == "Q4 — Sector Analysis":
    hero("Q4 — GICS Sector Comparison", "How do factor loadings differ across the 11 GICS sectors?")
    reg_df = cached_regressions(data)

    from analysis import sector_analysis, sector_heatmap
    sector_means = sector_analysis(reg_df, ticker_info)

    section("🗺️", "Heatmap of Mean Factor Loadings")
    fig = sector_heatmap(sector_means)
    st.plotly_chart(fig, use_container_width=True)

    divider()
    section("📊", "Sector Mean Values")
    st.dataframe(sector_means.style.format("{:.4f}").background_gradient(
        cmap="RdBu_r", axis=None), use_container_width=True)

    divider()
    section("📦", "Factor Loading Distributions by Sector")
    from analysis import sector_boxplots
    fig_box = sector_boxplots(reg_df, ticker_info)
    st.plotly_chart(fig_box, use_container_width=True)

    commentary("""
        <b>Key findings:</b><br>
        • <b>Utilities and Real Estate</b> tend to have lower market betas (more defensive sectors).<br>
        • <b>Technology and Consumer Discretionary</b> show higher market betas (more cyclical).<br>
        • <b>Financials</b> often have distinctive HML loadings (value-oriented).<br>
        • <b>Health Care</b> stocks tend to load positively on RMW (profitability factor).<br>
        • <b>Energy</b> typically shows unique CMA patterns due to capital intensity.<br>
        • Sector-level differences confirm that the five factors capture genuine economic risks
          that vary systematically with industry characteristics.
    """)


# ──────────────────────────── Q5 ─────────────────────────────────────────
elif page == "Q5 — Clustering":
    hero("Q5 — Unsupervised Clustering", "Grouping stocks by their factor loadings using K-Means")
    reg_df = cached_regressions(data)

    from analysis import cluster_stocks
    best_k, labels, sil_fig, pca_fig, cluster_chars = cluster_stocks(reg_df, ticker_info)

    metrics_row([
        ("Optimal K", best_k),
        ("Stocks clustered", len(labels)),
    ])

    col1, col2 = st.columns(2)
    with col1:
        section("📈", "Silhouette Analysis")
        st.plotly_chart(sil_fig, use_container_width=True)
    with col2:
        section("🎯", "PCA Visualization")
        st.plotly_chart(pca_fig, use_container_width=True)

    divider()
    section("📊", "Cluster Characteristics (Mean Factor Loadings)")
    st.dataframe(cluster_chars.style.format("{:.4f}").background_gradient(
        cmap="RdBu_r", axis=None), use_container_width=True)

    # Map clusters to sector composition
    section("🏢", "Sector Composition per Cluster")
    cluster_sector = reg_df.copy()
    cluster_sector["Cluster"] = labels
    cluster_sector = cluster_sector.reset_index().merge(
        ticker_info[["Ticker", "Sector"]], on="Ticker", how="left"
    )
    ct = pd.crosstab(cluster_sector["Cluster"], cluster_sector["Sector"])
    fig = px.imshow(ct, text_auto=True, aspect="auto",
                    color_continuous_scale="Viridis", template="plotly_dark",
                    title="Stocks per Sector in Each Cluster")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    commentary("""
        <b>Interpretation:</b><br>
        • Clustering reveals natural groupings of stocks with similar risk exposures.<br>
        • Clusters often align (partially) with GICS sectors, but also capture cross-sector
          similarities — e.g., defensive stocks from different sectors may cluster together.<br>
        • The cluster with the <b>highest market beta</b> typically contains growth/tech stocks.<br>
        • The cluster with <b>high HML loading</b> contains value-oriented stocks (financials, industrials).<br>
        • This unsupervised analysis complements the GICS classification by revealing
          risk-factor-based similarities invisible to industry-only groupings.
    """)


# ──────────────────────────── Q6 ─────────────────────────────────────────
elif page == "Q6 — Top/Bottom Alpha":
    hero("Q6 — Alpha Rankings", "Which companies have the highest and lowest estimated intercepts?")
    reg_df = cached_regressions(data)

    from analysis import top_bottom_alpha, alpha_distribution_plot
    top5, bot5 = top_bottom_alpha(reg_df, ticker_info)

    col1, col2 = st.columns(2)
    with col1:
        section("🏆", "Top 5 — Highest Alpha")
        st.dataframe(top5.style.format({"beta_const": "{:.4f}", "t_const": "{:.2f}", "R2": "{:.3f}"}),
                     use_container_width=True, hide_index=True)
    with col2:
        section("📉", "Bottom 5 — Lowest Alpha")
        st.dataframe(bot5.style.format({"beta_const": "{:.4f}", "t_const": "{:.2f}", "R2": "{:.3f}"}),
                     use_container_width=True, hide_index=True)

    divider()
    section("📊", "Alpha Distribution")
    fig = alpha_distribution_plot(reg_df)
    st.plotly_chart(fig, use_container_width=True)

    commentary("""
        <b>Interpretation:</b><br>
        • The estimated <b>alpha (intercept)</b> represents the average daily abnormal return
          unexplained by the five factors.<br>
        • Companies with the <b>highest alphas</b> have persistently outperformed their factor
          exposures — this could reflect genuine skill, missing risk factors, or survivorship bias.<br>
        • Companies with the <b>lowest alphas</b> have underperformed relative to their risk profiles.<br>
        • The overall distribution is roughly centered at zero, consistent with the asset pricing
          theory prediction that alphas should be zero on average in a well-specified model.<br>
        • Statistically significant alphas (large |t-stat|) merit further investigation but
          should not be interpreted as guaranteed future performance.
    """)


# ──────────────────────────── Q7 ─────────────────────────────────────────
elif page == "Q7 — Monthly vs Daily":
    hero("Q7 — Monthly Frequency Analysis", "Comparing daily vs monthly Fama-French regressions")
    reg_daily = cached_regressions(data)
    reg_monthly = cached_monthly_reg(data)

    col1, col2 = st.columns(2)
    with col1:
        section("📅", "Daily Regression Summary")
        metrics_row([
            ("Mean R²", f"{reg_daily['R2'].mean():.3f}"),
            ("Median R²", f"{reg_daily['R2'].median():.3f}"),
            ("N stocks", reg_daily.shape[0]),
        ])
    with col2:
        section("📆", "Monthly Regression Summary")
        metrics_row([
            ("Mean R²", f"{reg_monthly['R2'].mean():.3f}"),
            ("Median R²", f"{reg_monthly['R2'].median():.3f}"),
            ("N stocks", reg_monthly.shape[0]),
        ])

    divider()
    section("📊", "Coefficient Comparison")
    from analysis import compare_daily_monthly
    fig = compare_daily_monthly(reg_daily, reg_monthly)
    st.plotly_chart(fig, use_container_width=True)

    # Side-by-side descriptive stats
    divider()
    section("📋", "Descriptive Statistics Comparison")
    from analysis import descriptive_stats
    tab1, tab2 = st.tabs(["Daily", "Monthly"])
    with tab1:
        st.dataframe(descriptive_stats(reg_daily).style.format("{:.4f}"),
                      use_container_width=True)
    with tab2:
        st.dataframe(descriptive_stats(reg_monthly).style.format("{:.4f}"),
                      use_container_width=True)

    commentary("""
        <b>Key differences:</b><br>
        • <b>R² values</b> typically increase at the monthly frequency because noise (daily
          microstructure effects) gets averaged out.<br>
        • <b>Market beta</b> estimates are similar at both frequencies, confirming its robustness.<br>
        • <b>SMB, HML, RMW, CMA</b> coefficients may differ because daily and monthly factor
          returns capture different dynamics (e.g., short-term vs medium-term rebalancing).<br>
        • <b>t-statistics</b> may decrease at monthly frequency due to fewer observations
          (~180 months vs ~3500 days), despite cleaner signals.<br>
        • Monthly alphas tend to be scaled up (roughly 21× daily alpha) but their significance
          may change due to the sample-size trade-off.
    """)


# ──────────────────────────── Q8 ─────────────────────────────────────────
elif page == "Q8 — Predictive Reg.":
    hero("Q8 — One-Day-Ahead Regression", "Can today's factors predict tomorrow's excess returns?")
    reg_contemp = cached_regressions(data)
    reg_pred = cached_predictive_reg(data)

    col1, col2 = st.columns(2)
    with col1:
        section("📊", "Contemporaneous (Q1)")
        metrics_row([
            ("Mean R²", f"{reg_contemp['R2'].mean():.4f}"),
            ("Median R²", f"{reg_contemp['R2'].median():.4f}"),
        ])
    with col2:
        section("🔮", "Predictive (Q8)")
        metrics_row([
            ("Mean R²", f"{reg_pred['R2'].mean():.4f}"),
            ("Median R²", f"{reg_pred['R2'].median():.4f}"),
        ])

    divider()
    from analysis import compare_contemp_predictive
    fig = compare_contemp_predictive(reg_contemp, reg_pred)
    st.plotly_chart(fig, use_container_width=True)

    # Predictive t-stats
    divider()
    section("📋", "Predictive Regression Coefficients")
    st.dataframe(reg_pred.describe().T.style.format("{:.4f}"), use_container_width=True)

    commentary("""
        <b>Key insight:</b><br>
        • The <b>R² drops to near zero</b> in the predictive regression, confirming that today's
          factor returns have <b>virtually no predictive power</b> for tomorrow's returns.<br>
        • This is fully consistent with the <b>efficient market hypothesis (EMH)</b>: the
          Fama-French factors explain <i>contemporaneous</i> co-movement in returns (risk
          compensation) but do not forecast future returns.<br>
        • The factor coefficients become <b>statistically insignificant</b> and economically
          negligible in the predictive setting.<br>
        • The model in equation (1) is an <b>explanatory</b> model (explaining common variation
          in returns through systematic risk), <b>not a forecasting</b> model.
    """)


# ──────────────────────────── Q9 ─────────────────────────────────────────
elif page == "Q9 — ML Alternatives":
    hero("Q9 — Alternative Models", "Comparing OLS to Ridge, Lasso, ElasticNet, Random Forest, and Gradient Boosting")
    ml_df = cached_ml(data)

    section("📊", "Out-of-Sample R² Comparison")
    from analysis import ml_comparison_plot
    fig = ml_comparison_plot(ml_df)
    st.plotly_chart(fig, use_container_width=True)

    divider()
    section("📋", "Summary Statistics")
    st.dataframe(ml_df.describe().T.style.format("{:.4f}"), use_container_width=True)

    divider()
    section("📊", "Mean Out-of-Sample R² by Model")
    means = ml_df.mean().sort_values(ascending=True)
    fig2 = go.Figure(go.Bar(
        x=means.values, y=means.index, orientation="h",
        marker=dict(color=means.values, colorscale="Viridis"),
        text=[f"{v:.4f}" for v in means.values], textposition="outside"
    ))
    fig2.update_layout(template="plotly_dark", height=350,
                       xaxis_title="Mean Out-of-Sample R²",
                       margin=dict(l=140, r=80, t=30, b=40))
    st.plotly_chart(fig2, use_container_width=True)

    commentary("""
        <b>Findings:</b><br>
        • For this linear factor structure, <b>OLS, Ridge, and Lasso</b> perform very similarly.
          The relationship between factors and returns is <b>approximately linear</b>.<br>
        • <b>Random Forest and Gradient Boosting</b> can sometimes improve in-sample fit but
          may overfit — out-of-sample R² may be comparable or even lower than OLS.<br>
        • <b>ElasticNet</b> combines L1 and L2 penalties and typically matches Ridge/Lasso.<br>
        • The key takeaway: with only 5 linear factors, there is little room for nonlinear
          methods to add value. ML models shine more in high-dimensional settings with
          many potential features and nonlinear interactions.<br>
        • The marginal improvement (if any) from ML does not justify the loss of
          interpretability that OLS provides.
    """)


# ──────────────────────────── Q10 ────────────────────────────────────────
elif page == "Q10 — Momentum Factor":
    hero("Q10 — Adding Momentum (MOM)", "Extending the model with Carhart's momentum factor")
    reg5 = cached_regressions(data)
    reg6 = cached_momentum_reg(data)

    col1, col2 = st.columns(2)
    with col1:
        section("5️⃣", "5-Factor Model")
        metrics_row([
            ("Mean R²", f"{reg5['R2'].mean():.4f}"),
            ("N stocks", reg5.shape[0]),
        ])
    with col2:
        section("6️⃣", "6-Factor Model (+ MOM)")
        metrics_row([
            ("Mean R²", f"{reg6['R2'].mean():.4f}"),
            ("N stocks", reg6.shape[0]),
        ])

    divider()
    from analysis import compare_with_without_mom
    fig = compare_with_without_mom(reg5, reg6)
    st.plotly_chart(fig, use_container_width=True)

    divider()
    section("📊", "Momentum Factor Statistics")
    if "t_MOM" in reg6.columns:
        mom_t = reg6["t_MOM"].dropna()
        n_sig = (mom_t.abs() > 1.96).sum()
        metrics_row([
            ("Mean t(MOM)", f"{mom_t.mean():.2f}"),
            ("% Significant", f"{100*n_sig/len(mom_t):.1f}%"),
            ("Mean β(MOM)", f"{reg6['beta_MOM'].mean():.4f}"),
        ])

    # Show how other betas changed
    divider()
    section("🔄", "How Other Coefficients Changed")
    from analysis import COEF_NAMES
    common = reg5.index.intersection(reg6.index)
    changes = []
    for c in COEF_NAMES:
        bc = f"beta_{c}"
        if bc in reg5.columns and bc in reg6.columns:
            changes.append({
                "Factor": c,
                "Mean (5F)": reg5.loc[common, bc].mean(),
                "Mean (6F)": reg6.loc[common, bc].mean(),
                "Change": reg6.loc[common, bc].mean() - reg5.loc[common, bc].mean(),
                "Δ Median": reg6.loc[common, bc].median() - reg5.loc[common, bc].median(),
            })
    change_df = pd.DataFrame(changes)
    st.dataframe(change_df.style.format({
        "Mean (5F)": "{:.4f}", "Mean (6F)": "{:.4f}",
        "Change": "{:.4f}", "Δ Median": "{:.4f}"
    }), use_container_width=True, hide_index=True)

    divider()
    section("📋", "Full 6-Factor Results")
    st.dataframe(reg6.style.format("{:.4f}"), height=400, use_container_width=True)

    commentary("""
        <b>Why Momentum?</b><br>
        • Momentum (MOM / UMD) captures the tendency of stocks that performed well
          (poorly) recently to continue performing well (poorly) over the medium term.<br>
        • Carhart (1997) proposed adding momentum to the original Fama-French 3-factor
          model, creating the 4-factor model.<br><br>
        <b>Key findings:</b><br>
        • Adding momentum <b>marginally increases R²</b> for many stocks, though the effect
          on S&P 500 (large-cap) stocks is often modest.<br>
        • The <b>HML coefficient</b> may change notably — momentum and value are often
          negatively correlated, so including MOM can affect HML loadings.<br>
        • The <b>intercept (alpha)</b> should remain close to zero if momentum is correctly
          priced by the market.<br>
        • Momentum's significance varies by stock: growth stocks and those with strong
          recent trends show the highest MOM loadings.
    """)


# ── Footer ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#666; font-size:0.85rem;'>"
    "Built with Streamlit & Plotly · Data: Yahoo Finance & Kenneth French Data Library · "
    "Based on Fama & French (2015)"
    "</div>",
    unsafe_allow_html=True
)
