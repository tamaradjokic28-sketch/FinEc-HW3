"""
analysis.py
===========
Analysis functions for all 10 Fama-French homework questions.
Each function is self-contained and returns data structures / Plotly figures
ready for consumption by the Streamlit app.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge, ElasticNet
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


FACTOR_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
COEF_NAMES  = ["const", "Mkt-RF", "SMB", "HML", "RMW", "CMA"]

# ======================================================================
# Q1 — OLS regressions → 500 × 13 matrix
# ======================================================================

def run_regressions(data: dict) -> pd.DataFrame:
    """
    For each stock, regress excess returns on the five FF factors.
    Returns a DataFrame (N_stocks × 13):
        columns = [β0..β5, t0..t5, R²]
    """
    excess = data["excess_daily"]
    ff = data["ff_daily"][FACTOR_COLS]
    X = sm.add_constant(ff)

    rows = []
    tickers_used = []
    for ticker in excess.columns:
        y = excess[ticker].dropna()
        common = y.index.intersection(X.index)
        if len(common) < 60:
            continue
        y_c = y.loc[common]
        X_c = X.loc[common]
        try:
            model = sm.OLS(y_c, X_c).fit()
            betas = model.params.values
            tstats = model.tvalues.values
            r2 = model.rsquared
            rows.append(np.concatenate([betas, tstats, [r2]]))
            tickers_used.append(ticker)
        except Exception:
            continue

    col_names = (
        [f"beta_{c}" for c in COEF_NAMES]
        + [f"t_{c}" for c in COEF_NAMES]
        + ["R2"]
    )
    result = pd.DataFrame(rows, index=tickers_used, columns=col_names)
    result.index.name = "Ticker"
    return result


# ======================================================================
# Q2 — Descriptive statistics
# ======================================================================

def descriptive_stats(reg_df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive stats (mean, std, min, q25, median, q75, max, skew, kurtosis)."""
    desc = reg_df.describe().T
    desc["skew"] = reg_df.skew()
    desc["kurtosis"] = reg_df.kurtosis()
    return desc


# ======================================================================
# Q3 — KDE density plots for t-statistics
# ======================================================================

def kde_plots(reg_df: pd.DataFrame) -> go.Figure:
    """Non-parametric density estimates for each t-statistic column."""
    t_cols = [c for c in reg_df.columns if c.startswith("t_")]

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[c.replace("t_", "t-stat: ") for c in t_cols],
        horizontal_spacing=0.08, vertical_spacing=0.12
    )

    colors = px.colors.qualitative.Plotly

    for i, col in enumerate(t_cols):
        row = i // 3 + 1
        col_idx = i % 3 + 1
        vals = reg_df[col].dropna().values

        # KDE
        kde = stats.gaussian_kde(vals)
        x_grid = np.linspace(vals.min() - 1, vals.max() + 1, 300)
        y_kde = kde(x_grid)

        fig.add_trace(
            go.Scatter(x=x_grid, y=y_kde, mode="lines",
                       line=dict(color=colors[i % len(colors)], width=2.5),
                       name=col, showlegend=False),
            row=row, col=col_idx,
        )
        # Add vertical line at 0
        fig.add_vline(x=0, line_dash="dash", line_color="gray",
                      row=row, col=col_idx)
        # Add ±1.96 critical values
        for cv in [-1.96, 1.96]:
            fig.add_vline(x=cv, line_dash="dot", line_color="red",
                          opacity=0.5, row=row, col=col_idx)

    fig.update_layout(
        height=550, title_text="KDE of t-Statistics (red dotted = ±1.96)",
        template="plotly_dark",
        margin=dict(t=80, b=40, l=50, r=30)
    )
    return fig


# ======================================================================
# Q4 — By-sector analysis
# ======================================================================

def sector_analysis(reg_df: pd.DataFrame, ticker_info: pd.DataFrame) -> pd.DataFrame:
    """Mean factor coefficients by GICS sector."""
    merged = reg_df.reset_index().merge(
        ticker_info[["Ticker", "Sector"]], on="Ticker", how="left"
    )
    beta_cols = [c for c in reg_df.columns if c.startswith("beta_")]
    sector_means = merged.groupby("Sector")[beta_cols + ["R2"]].mean()
    return sector_means


def sector_heatmap(sector_means: pd.DataFrame) -> go.Figure:
    """Heatmap of mean coefficients by sector."""
    fig = go.Figure(data=go.Heatmap(
        z=sector_means.values,
        x=[c.replace("beta_", "") for c in sector_means.columns],
        y=sector_means.index,
        colorscale="RdBu_r",
        zmid=0,
        text=np.round(sector_means.values, 3),
        texttemplate="%{text}",
        textfont=dict(size=10),
    ))
    fig.update_layout(
        title="Mean Factor Loadings by GICS Sector",
        height=520,
        template="plotly_dark",
        margin=dict(l=180, r=30, t=60, b=40),
    )
    return fig


def sector_boxplots(reg_df: pd.DataFrame, ticker_info: pd.DataFrame) -> go.Figure:
    """Box plots of beta coefficients by sector."""
    merged = reg_df.reset_index().merge(
        ticker_info[["Ticker", "Sector"]], on="Ticker", how="left"
    )
    beta_cols = [c for c in reg_df.columns if c.startswith("beta_") and c != "beta_const"]

    fig = make_subplots(rows=2, cols=3,
                        subplot_titles=[c.replace("beta_", "") for c in beta_cols[:6]],
                        horizontal_spacing=0.06, vertical_spacing=0.12)

    for i, col in enumerate(beta_cols[:6]):
        row = i // 3 + 1
        col_idx = i % 3 + 1
        for sector in sorted(merged["Sector"].unique()):
            vals = merged.loc[merged["Sector"] == sector, col]
            fig.add_trace(
                go.Box(y=vals, name=sector[:12], showlegend=(i == 0),
                       marker_color=px.colors.qualitative.Set3[
                           list(sorted(merged["Sector"].unique())).index(sector) % 12]),
                row=row, col=col_idx
            )

    fig.update_layout(height=700, template="plotly_dark",
                      title="Factor Loadings by Sector",
                      margin=dict(t=80, b=40))
    return fig


# ======================================================================
# Q5 — Clustering
# ======================================================================

def cluster_stocks(reg_df: pd.DataFrame, ticker_info: pd.DataFrame,
                   max_k: int = 10):
    """K-Means clustering on factor loadings. Returns cluster labels, silhouette fig, PCA fig."""
    beta_cols = [c for c in reg_df.columns if c.startswith("beta_")]
    X = reg_df[beta_cols].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Silhouette analysis
    sil_scores = []
    K_range = range(2, max_k + 1)
    for k in K_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil_scores.append(silhouette_score(X_scaled, labels))

    best_k = list(K_range)[np.argmax(sil_scores)]

    # Silhouette plot
    sil_fig = go.Figure()
    sil_fig.add_trace(go.Scatter(
        x=list(K_range), y=sil_scores, mode="lines+markers",
        marker=dict(size=10, color=list(K_range), colorscale="Viridis"),
        line=dict(width=2.5)
    ))
    sil_fig.add_vline(x=best_k, line_dash="dash", line_color="yellow")
    sil_fig.update_layout(
        title=f"Silhouette Score by K (best K = {best_k})",
        xaxis_title="Number of Clusters (K)", yaxis_title="Silhouette Score",
        template="plotly_dark", height=400
    )

    # Final clustering
    km_final = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = km_final.fit_predict(X_scaled)

    # PCA for visualization
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame({
        "PC1": coords[:, 0], "PC2": coords[:, 1],
        "Cluster": labels.astype(str), "Ticker": X.index,
    })
    pca_df = pca_df.merge(ticker_info[["Ticker", "Company", "Sector"]], on="Ticker", how="left")

    pca_fig = px.scatter(
        pca_df, x="PC1", y="PC2", color="Cluster",
        hover_data=["Ticker", "Company", "Sector"],
        title=f"PCA of Factor Loadings (K = {best_k})",
        template="plotly_dark", width=800, height=550
    )

    # Cluster characteristics
    cluster_df = X.copy()
    cluster_df["Cluster"] = labels
    cluster_chars = cluster_df.groupby("Cluster").mean()

    return best_k, labels, sil_fig, pca_fig, cluster_chars


# ======================================================================
# Q6 — Top / Bottom 5 by alpha (constant)
# ======================================================================

def top_bottom_alpha(reg_df: pd.DataFrame, ticker_info: pd.DataFrame) -> tuple:
    """Return top-5 and bottom-5 companies by estimated intercept."""
    sorted_df = reg_df.sort_values("beta_const", ascending=False)
    merged = sorted_df.reset_index().merge(
        ticker_info[["Ticker", "Company", "Sector"]], on="Ticker", how="left"
    )
    top5 = merged.head(5)[["Ticker", "Company", "Sector", "beta_const", "t_const", "R2"]]
    bot5 = merged.tail(5)[["Ticker", "Company", "Sector", "beta_const", "t_const", "R2"]]
    return top5, bot5


def alpha_distribution_plot(reg_df: pd.DataFrame) -> go.Figure:
    """Histogram + KDE of estimated alphas."""
    alphas = reg_df["beta_const"].dropna()
    kde = stats.gaussian_kde(alphas)
    x_grid = np.linspace(alphas.min() - 0.02, alphas.max() + 0.02, 300)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=alphas, nbinsx=50, name="Histogram",
        marker_color="rgba(99,110,250,0.6)", histnorm="probability density"
    ))
    fig.add_trace(go.Scatter(
        x=x_grid, y=kde(x_grid), mode="lines",
        line=dict(color="#EF553B", width=3), name="KDE"
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="white")
    fig.update_layout(
        title="Distribution of Estimated Alphas (Intercepts)",
        xaxis_title="Alpha (% daily)", yaxis_title="Density",
        template="plotly_dark", height=420
    )
    return fig


# ======================================================================
# Q7 — Monthly regressions
# ======================================================================

def monthly_regression(data: dict) -> pd.DataFrame:
    """Aggregate to monthly, run regressions, return same 13-column DataFrame."""
    log_returns = data["log_returns"]
    ff_monthly = data["ff_monthly"]

    # Aggregate daily log returns to monthly by summing
    monthly_ret = log_returns.resample("ME").sum()
    # Align with FF monthly data
    common_idx = monthly_ret.index.intersection(ff_monthly.index)
    monthly_ret = monthly_ret.loc[common_idx]
    ff_m = ff_monthly.loc[common_idx]

    # Excess returns
    excess_m = monthly_ret.subtract(ff_m["RF"], axis=0)
    X = sm.add_constant(ff_m[FACTOR_COLS])

    rows = []
    tickers_used = []
    for ticker in excess_m.columns:
        y = excess_m[ticker].dropna()
        common = y.index.intersection(X.index)
        if len(common) < 24:
            continue
        y_c = y.loc[common]
        X_c = X.loc[common]
        try:
            model = sm.OLS(y_c, X_c).fit()
            betas = model.params.values
            tstats = model.tvalues.values
            r2 = model.rsquared
            rows.append(np.concatenate([betas, tstats, [r2]]))
            tickers_used.append(ticker)
        except Exception:
            continue

    col_names = (
        [f"beta_{c}" for c in COEF_NAMES]
        + [f"t_{c}" for c in COEF_NAMES]
        + ["R2"]
    )
    return pd.DataFrame(rows, index=tickers_used, columns=col_names)


def compare_daily_monthly(daily_df: pd.DataFrame, monthly_df: pd.DataFrame) -> go.Figure:
    """Side-by-side comparison of daily vs monthly coefficient distributions."""
    beta_cols = [c for c in daily_df.columns if c.startswith("beta_")]

    fig = make_subplots(rows=2, cols=3,
                        subplot_titles=[c.replace("beta_", "") for c in beta_cols],
                        horizontal_spacing=0.08, vertical_spacing=0.12)

    for i, col in enumerate(beta_cols):
        row = i // 3 + 1
        col_idx = i % 3 + 1
        fig.add_trace(
            go.Histogram(x=daily_df[col].dropna(), name="Daily",
                         marker_color="rgba(99,110,250,0.5)",
                         histnorm="probability density", showlegend=(i == 0)),
            row=row, col=col_idx
        )
        fig.add_trace(
            go.Histogram(x=monthly_df[col].dropna(), name="Monthly",
                         marker_color="rgba(239,85,59,0.5)",
                         histnorm="probability density", showlegend=(i == 0)),
            row=row, col=col_idx
        )

    fig.update_layout(
        height=550, template="plotly_dark", barmode="overlay",
        title="Daily vs Monthly Factor Loading Distributions",
        margin=dict(t=80, b=40)
    )
    return fig


# ======================================================================
# Q8 — One-day-ahead (predictive) regression
# ======================================================================

def predictive_regression(data: dict) -> pd.DataFrame:
    """Regress r_{t+1} - RF_{t+1} on factors at time t."""
    excess = data["excess_daily"]
    ff = data["ff_daily"][FACTOR_COLS]
    X = sm.add_constant(ff)

    rows = []
    tickers_used = []
    for ticker in excess.columns:
        y = excess[ticker].dropna()
        common = y.index.intersection(X.index)
        if len(common) < 60:
            continue
        y_c = y.loc[common]
        X_c = X.loc[common]

        # Shift y forward by one day
        y_ahead = y_c.shift(-1).iloc[:-1]
        X_lag = X_c.iloc[:-1]
        # Align
        valid = y_ahead.dropna().index.intersection(X_lag.index)
        if len(valid) < 60:
            continue
        try:
            model = sm.OLS(y_ahead.loc[valid], X_lag.loc[valid]).fit()
            betas = model.params.values
            tstats = model.tvalues.values
            r2 = model.rsquared
            rows.append(np.concatenate([betas, tstats, [r2]]))
            tickers_used.append(ticker)
        except Exception:
            continue

    col_names = (
        [f"beta_{c}" for c in COEF_NAMES]
        + [f"t_{c}" for c in COEF_NAMES]
        + ["R2"]
    )
    return pd.DataFrame(rows, index=tickers_used, columns=col_names)


def compare_contemp_predictive(contemp: pd.DataFrame, pred: pd.DataFrame) -> go.Figure:
    """Compare R² distributions: contemporaneous vs predictive."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=contemp["R2"], name="Contemporaneous (Q1)",
        marker_color="rgba(99,110,250,0.6)", nbinsx=40,
        histnorm="probability density"
    ))
    fig.add_trace(go.Histogram(
        x=pred["R2"], name="Predictive (Q8)",
        marker_color="rgba(239,85,59,0.6)", nbinsx=40,
        histnorm="probability density"
    ))
    fig.update_layout(
        barmode="overlay", template="plotly_dark",
        title="R² Distribution: Contemporaneous vs One-Day-Ahead",
        xaxis_title="R²", yaxis_title="Density", height=420
    )
    return fig


# ======================================================================
# Q9 — Alternative ML models
# ======================================================================

def alternative_models(data: dict, sample_tickers: int = 50) -> pd.DataFrame:
    """Compare OLS, Lasso, Ridge, ElasticNet, Random Forest, Gradient Boosting."""
    excess = data["excess_daily"]
    ff = data["ff_daily"][FACTOR_COLS]

    # Use a subsample for speed
    available = [t for t in excess.columns if excess[t].dropna().shape[0] > 200]
    np.random.seed(42)
    tickers = np.random.choice(available, min(sample_tickers, len(available)), replace=False)

    results = []
    for ticker in tickers:
        y = excess[ticker].dropna()
        common = y.index.intersection(ff.index)
        y_c = y.loc[common].values
        X_c = ff.loc[common].values

        # Train/test split (80/20 chronological)
        split = int(0.8 * len(y_c))
        X_tr, X_te = X_c[:split], X_c[split:]
        y_tr, y_te = y_c[:split], y_c[split:]

        models = {
            "OLS": sm.OLS(y_tr, sm.add_constant(X_tr)).fit(),
        }
        # sklearn models
        sk_models = {
            "Ridge": Ridge(alpha=1.0),
            "Lasso": Lasso(alpha=0.01),
            "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5),
            "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        }

        row = {"Ticker": ticker}
        # OLS
        pred_ols = models["OLS"].predict(sm.add_constant(X_te))
        ss_res = np.sum((y_te - pred_ols) ** 2)
        ss_tot = np.sum((y_te - y_te.mean()) ** 2)
        row["OLS"] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        for name, mdl in sk_models.items():
            mdl.fit(X_tr, y_tr)
            pred = mdl.predict(X_te)
            ss_res = np.sum((y_te - pred) ** 2)
            row[name] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        results.append(row)

    return pd.DataFrame(results).set_index("Ticker")


def ml_comparison_plot(ml_df: pd.DataFrame) -> go.Figure:
    """Box plot of out-of-sample R² across models."""
    fig = go.Figure()
    colors = px.colors.qualitative.Vivid
    for i, col in enumerate(ml_df.columns):
        fig.add_trace(go.Box(
            y=ml_df[col], name=col,
            marker_color=colors[i % len(colors)],
            boxmean=True
        ))
    fig.update_layout(
        title="Out-of-Sample R² by Model",
        yaxis_title="R² (test set)", template="plotly_dark", height=450,
    )
    return fig


# ======================================================================
# Q10 — Adding Momentum factor
# ======================================================================

def regression_with_momentum(data: dict) -> pd.DataFrame:
    """Re-run regressions adding MOM as 6th factor."""
    excess = data["excess_daily"]
    ff = data["ff_daily"][FACTOR_COLS].copy()
    mom = data["mom_daily"]

    # Merge momentum
    common_idx = ff.index.intersection(mom.index)
    ff_mom = ff.loc[common_idx].copy()
    ff_mom["MOM"] = mom.loc[common_idx, "MOM"]

    X = sm.add_constant(ff_mom)
    factor_names = COEF_NAMES + ["MOM"]

    rows = []
    tickers_used = []
    for ticker in excess.columns:
        y = excess[ticker].dropna()
        common = y.index.intersection(X.index)
        if len(common) < 60:
            continue
        y_c = y.loc[common]
        X_c = X.loc[common]
        try:
            model = sm.OLS(y_c, X_c).fit()
            betas = model.params.values
            tstats = model.tvalues.values
            r2 = model.rsquared
            rows.append(np.concatenate([betas, tstats, [r2]]))
            tickers_used.append(ticker)
        except Exception:
            continue

    col_names = (
        [f"beta_{c}" for c in factor_names]
        + [f"t_{c}" for c in factor_names]
        + ["R2"]
    )
    return pd.DataFrame(rows, index=tickers_used, columns=col_names)


def compare_with_without_mom(reg5: pd.DataFrame, reg6: pd.DataFrame) -> go.Figure:
    """Compare R² with and without Momentum."""
    common_tickers = reg5.index.intersection(reg6.index)
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=reg5.loc[common_tickers, "R2"], name="5-Factor",
        marker_color="rgba(99,110,250,0.6)", nbinsx=40,
        histnorm="probability density"
    ))
    fig.add_trace(go.Histogram(
        x=reg6.loc[common_tickers, "R2"], name="6-Factor (+MOM)",
        marker_color="rgba(0,204,150,0.6)", nbinsx=40,
        histnorm="probability density"
    ))
    fig.update_layout(
        barmode="overlay", template="plotly_dark",
        title="R² Distribution: 5-Factor vs 6-Factor (+ Momentum)",
        xaxis_title="R²", yaxis_title="Density", height=420
    )
    return fig
