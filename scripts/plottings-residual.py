import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from matplotlib import ticker
import scipy.stats as st
from statsmodels.nonparametric.smoothers_lowess import lowess
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
import os
from typing import Dict, Any

# Set global Matplotlib parameters for LaTeX style
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 19,
    "axes.labelsize": 19,
    "axes.linewidth": 1.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.labelsize": 19,
    "ytick.labelsize": 19,
    "legend.fontsize": 15,
    "figure.titlesize": 19,
    "figure.autolayout": True,
    "figure.figsize": (10, 6),
    "xtick.direction": "in",
    "ytick.direction": "in"
})

atomic_config = {
    0: 'in',
    1: 'out'
}

def ols_hc3(y: np.ndarray, X: np.ndarray) -> Dict[str, np.ndarray]:
    """
    OLS with HC3 robust covariance.
    Returns dict with keys: beta, se, t, p, resid, hat.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float)
    n, p = X.shape

    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Hat matrix diagonal
    hat = np.sum(X * (X @ XtX_inv), axis=1)
    # Guard against numerical issues on 1 - h_ii
    denom = 1.0 - hat
    eps = 1e-12
    denom = np.where(denom < eps, eps, denom)

    w = (resid / denom) ** 2
    Xw = X * w[:, None]
    meat = X.T @ Xw
    cov_hc3 = XtX_inv @ meat @ XtX_inv

    se = np.sqrt(np.clip(np.diag(cov_hc3), a_min=0.0, a_max=None))
    with np.errstate(divide='ignore', invalid='ignore'):
        t_stats = np.where(se > 0, beta / se, np.nan)
    df = max(n - p, 1)
    p_vals = 2.0 * st.t.sf(np.abs(t_stats), df)

    return {"beta": beta, "se": se, "t": t_stats, "p": p_vals, "resid": resid, "hat": hat}

def _aicc(loglik: float, k: int, n: int) -> float:
    if n - k - 1 <= 0:
        return 2 * k - 2 * loglik
    return 2 * k - 2 * loglik + (2 * k * (k + 1)) / (n - k - 1)

def _fit_norm_t(x: np.ndarray) -> Dict[str, Any]:
    n = len(x)
    mu, sigma = st.norm.fit(x)
    ll_norm = float(np.sum(st.norm.logpdf(x, loc=mu, scale=sigma)))
    aicc_norm = _aicc(ll_norm, 2, n)
    df, loc, scale = st.t.fit(x)
    ll_t = float(np.sum(st.t.logpdf(x, df, loc=loc, scale=scale)))
    aicc_t = _aicc(ll_t, 3, n)
    return {
        'normal': {'loc': mu, 'scale': sigma, 'll': ll_norm, 'aicc': aicc_norm},
        't': {'df': df, 'loc': loc, 'scale': scale, 'll': ll_t, 'aicc': aicc_t}
    }

def _qqplot_with_bands(ax, x: np.ndarray, dist_name: str, params: Dict[str, float],
                       B: int = 200, alpha: float = 0.95, point_color: str = 'k') -> None:
    n = len(x)
    i = np.arange(1, n + 1)
    p = (i - 0.5) / n
    x_sorted = np.sort(x)

    if dist_name == 'normal':
        q = st.norm.ppf(p, loc=params['loc'], scale=params['scale'])
        sims = np.sort(st.norm.rvs(loc=params['loc'], scale=params['scale'], size=(B, n)), axis=1)
    else:
        q = st.t.ppf(p, params['df'], loc=params['loc'], scale=params['scale'])
        sims = np.sort(st.t.rvs(params['df'], loc=params['loc'], scale=params['scale'], size=(B, n)), axis=1)

    lower = np.quantile(sims, (1 - alpha) / 2, axis=0)
    upper = np.quantile(sims, 1 - (1 - alpha) / 2, axis=0)

    ax.scatter(q, x_sorted, c=point_color, marker='o', alpha=0.6)
    ax.plot(q, q, color='red', lw=2)
    ax.fill_between(q, lower, upper, color='red', alpha=0.15, label=f'{int(alpha * 100)}% band')

def plot_diagnostic_plots(df, output_dir):
    """Generate and save diagnostic plots for residuals with small-sample diagnostics."""
    fig, axes = plt.subplots(3, 2, figsize=(18, 24))
    
    for dim in [0, 1]:
        dim_df = df[df['output_dim'] == dim].copy()
        y_true = dim_df['y_true'].values
        y_pred = dim_df['y_pred'].values
        residuals = y_pred - y_true
        
        # --- 1. Numerical + robust summary ---
        n = len(residuals)
        bias = float(np.mean(residuals))
        std = float(np.std(residuals, ddof=1)) if n > 1 else float('nan')
        mae = float(np.mean(np.abs(residuals)))
        abs_p90 = float(np.percentile(np.abs(residuals), 90))
        median = float(np.median(residuals))
        madn = float(st.median_abs_deviation(residuals, scale='normal')) if n > 0 else float('nan')
        tmean = float(st.trim_mean(residuals, 0.1)) if n >= 10 else float('nan')
        # HC3 robust slope of residuals ~ fitted
        X_hc3 = np.column_stack([np.ones_like(y_pred), y_pred])
        hc3 = ols_hc3(residuals, X_hc3)
        slope, slope_se, slope_p = hc3["beta"][1], hc3["se"][1], hc3["p"][1]
        
        print(f"--- Metrics for Configuration '{atomic_config[dim]}' ---")
        print(f"N: {n:.0f}")
        print(f"Bias (Mean): {bias:.4f}   STD: {std:.4f}   MAE: {mae:.4f}   Abs 90pct: {abs_p90:.4f}")
        print(f"Median: {median:.4f}   MAD(n): {madn:.4f}   Trimmed Mean (10%): {tmean:.4f}")
        print(f"Slope(HC3) = {slope:.3f} ± {slope_se:.3f} p = {slope_p:.3g}")
        # HC3 variance-trend: log(residual^2) ~ fitted
        z = np.log(residuals**2 + 1e-12)
        X_var = np.column_stack([np.ones_like(y_pred), y_pred])
        hc3_var = ols_hc3(z, X_var)
        var_slope, var_se, var_p = hc3_var["beta"][1], hc3_var["se"][1], hc3_var["p"][1]
        # Breusch–Pagan heteroskedasticity test
        exog = sm.add_constant(y_pred)
        lm, lm_pvalue, fvalue, f_pvalue = het_breuschpagan(residuals, exog)
        print(f"Var-trend(HC3): slope={var_slope:.3f} ± {var_se:.3f}, p={var_p:.3g}")
        print(f"Breusch–Pagan: LM p={lm_pvalue:.3g}, F p={f_pvalue:.3g}")
        
        sh_w = sh_p = np.nan
        ad_stat = np.nan
        try:
            if n >= 3:
                sh_w, sh_p = st.shapiro(residuals)
            ad_res = st.anderson(residuals, dist='norm')
            ad_stat = float(ad_res.statistic)
            print(f"Shapiro–Wilk W={sh_w:.4f}, p={sh_p:.4f}   Anderson–Darling A^2={ad_stat:.4f}")
        except Exception as e:
            print(f"Normality tests skipped due to error: {e}")

        fits = _fit_norm_t(residuals)
        best_name = min(fits, key=lambda k: fits[k]['aicc'])
        best_fit = fits[best_name]
        delta_aicc = {k: fits[k]['aicc'] - best_fit['aicc'] for k in fits}
        print(f"AICc Normal={fits['normal']['aicc']:.2f}, Student-t={fits['t']['aicc']:.2f}  -> Best: {best_name} (ΔAICc Normal={delta_aicc['normal']:.2f}, t={delta_aicc['t']:.2f})")
        print("-" * 30)


        metrics_text = (
            f"N = {n}\n"
            f"Bias = {bias:.2f}\n"
            f"MAE = {mae:.2f}\n"
            f"Median = {median:.2f}\n"
            f"MAD(n) = {madn:.2f}\n"
            f"Slope(HC3) = {slope:.3f} ± {slope_se:.3f}\n"
            f"p = {slope_p:.3g}\n"
            f"VarTrend(HC3) = {var_slope:.3f} ± {var_se:.3f}\n"
            f"VarTrend p = {var_p:.3g}\n"
            f"BP p = {lm_pvalue:.3g}"
        )

        # --- 2. Residuals vs Fitted with LOWESS ---
        ticker_format = ticker.FormatStrFormatter('%.1f')
        ax = axes[0, dim]
        ax.xaxis.set_major_formatter(ticker_format)
        ax.yaxis.set_major_formatter(ticker_format)
        ax.scatter(y_pred, residuals, c='k', marker='o', alpha=0.6)
        sml = lowess(residuals, y_pred, frac=0.4)
        ax.plot(sml[:, 0], sml[:, 1], color='red', lw=2)
        ax.axhline(0, color='grey', linestyle='--')
        ax.set_xlabel('Predicted values [eV]')
        ax.set_ylabel('Residuals [eV]')
        ax.set_title(f'Residuals vs. Fitted - $\\textit{{\\textbf{{{atomic_config[dim]}}}}}$')
        ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # --- 3. Q–Q plot with bootstrap bands vs best-fitting (Normal or Student-t) ---
        ax = axes[1, dim]
        ax.xaxis.set_major_formatter(ticker_format)
        ax.yaxis.set_major_formatter(ticker_format)
        _qqplot_with_bands(ax, residuals, best_name, best_fit, B=300, alpha=0.95, point_color='k')
        if best_name == 'normal':
            subtitle = f'Q–Q vs Normal (best by AICc)'
        else:
            subtitle = f'Q–Q vs Student\'s t (df={best_fit["df"]:.1f}, best by AICc)'
        ax.set_title(f'{subtitle} - $\\textit{{\\textbf{{{atomic_config[dim]}}}}}$')
        ax.legend(loc='lower right')

        # --- 4. Scale-Location Plot ---
        ax = axes[2, dim]
        ax.xaxis.set_major_formatter(ticker_format)
        ax.yaxis.set_major_formatter(ticker_format)
        sqrt_abs_res = np.sqrt(np.abs(residuals))
        ax.scatter(y_pred, sqrt_abs_res, c='k', marker='o', alpha=0.6)
        sm_sl = lowess(sqrt_abs_res, y_pred, frac=0.4)
        ax.plot(sm_sl[:, 0], sm_sl[:, 1], color='red', lw=2)
        ax.set_xlabel('Predicted values [eV]')
        ax.set_ylabel('$\\sqrt{|\\mathrm{Residuals}|}$')
        ax.set_title(f'Scale-Location - $\\textit{{\\textbf{{{atomic_config[dim]}}}}}$')

    # Harmonize y-lims across columns
    y0_min = min(axes[0, 0].get_ylim()[0], axes[0, 1].get_ylim()[0])
    y0_max = max(axes[0, 0].get_ylim()[1], axes[0, 1].get_ylim()[1])
    axes[0, 0].set_ylim(y0_min, y0_max)
    axes[0, 1].set_ylim(y0_min, y0_max)

    y2_min = min(axes[2, 0].get_ylim()[0], axes[2, 1].get_ylim()[0])
    y2_max = max(axes[2, 0].get_ylim()[1], axes[2, 1].get_ylim()[1])
    axes[2, 0].set_ylim(y2_min, y2_max)
    axes[2, 1].set_ylim(y2_min, y2_max)

    fig.tight_layout(pad=3.0)
    # Save as PNG with 300 DPI
    output_path_png = os.path.join(output_dir, 'diagnostic_plots.png')
    fig.savefig(output_path_png, dpi=300)
    plt.close(fig)
    print(f'Saved diagnostic plots to {output_path_png}')




# ---- CLI ----
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot residuals")
    p.add_argument("--input_csv", required=False, 
    default='intnano-artifacts/20250822_083501/residuals/top_outliers.csv', 
    help="Path to input CSV file")

    p.add_argument("--output_dir", required=False, 
    default='analysis_output/rma', 
    help="Path to output directory")


    return p

def main():
    
    args = _build_arg_parser().parse_args()
    INPUT_CSV = args.input_csv
    OUTPUT_DIR = args.output_dir

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Read the CSV file
    outliers_df = pd.read_csv(INPUT_CSV)

    # Generate and save diagnostic plots
    plot_diagnostic_plots(outliers_df, OUTPUT_DIR)

    # Create separate figures for residual plots
    
    fig_ba, axes_ba = plt.subplots(1, 2, figsize=(18, 6))

    for dim in [0, 1]:
        # Filter data for current dimension
        dim_df = outliers_df[outliers_df['output_dim'] == dim]
        n_samples = len(dim_df)
        
        # Calculate CCC using the helper function
        y_true = dim_df['y_true'].values
        y_pred = dim_df['y_pred'].values

        # Bland-Altman plot
        mean_vals = (y_true + y_pred) / 2
        diff_vals = y_pred - y_true
        
        scatter_ba = axes_ba[dim].scatter(mean_vals, diff_vals, 
                                          #c=dim_df['abs_residual'], 
                                          #cmap=CMAP, s=s_values, 
                                          c='k',
                                          # 'o' markers
                                          marker='o')

        mean_diff = np.mean(diff_vals)
        std_diff = np.std(diff_vals, ddof=1)
        axes_ba[dim].axhline(mean_diff, color='r', linestyle='--', label=f'Mean Bias ({mean_diff:.2f})')
        axes_ba[dim].axhline(mean_diff + 1.96 * std_diff, color='gray', linestyle='--', label='95\\% LoA')
        axes_ba[dim].axhline(mean_diff - 1.96 * std_diff, color='gray', linestyle='--')
        axes_ba[dim].set_xlabel('(True + Predicted) / 2 [eV]')

        # harmonize y-lims across columns
        y0_min = min(axes_ba[dim].get_ylim()[0], axes_ba[dim].get_ylim()[0])
        y0_max = max(axes_ba[dim].get_ylim()[1], axes_ba[dim].get_ylim()[1])
        axes_ba[dim].set_ylim(y0_min - 0.5, y0_max + 0.5)

        # Apply consistent tick formatting
        ticker_format = ticker.FormatStrFormatter('%.1f')
        axes_ba[dim].xaxis.set_major_formatter(ticker_format)
        axes_ba[dim].yaxis.set_major_formatter(ticker_format)

        # HC3 test for proportional bias in Bland–Altman (diff ~ mean)
        X_ba = np.column_stack([np.ones_like(mean_vals), mean_vals])
        ba_hc3 = ols_hc3(diff_vals, X_ba)
        ba_slope, ba_se, ba_p = ba_hc3["beta"][1], ba_hc3["se"][1], ba_hc3["p"][1]
        
        print(f"--- Bland-Altman Metrics for Configuration '{atomic_config[dim]}' ---")
        print(f"Slope(HC3) = {ba_slope:.3f} ± {ba_se:.3f} p = {ba_p:.3g}")
        # HC3 variance-trend in Bland–Altman: log(diff^2) ~ mean
        z_ba = np.log(diff_vals**2 + 1e-12)
        X_var_ba = np.column_stack([np.ones_like(mean_vals), mean_vals])
        hc3_var_ba = ols_hc3(z_ba, X_var_ba)
        ba_var_slope, ba_var_se, ba_var_p = hc3_var_ba["beta"][1], hc3_var_ba["se"][1], hc3_var_ba["p"][1]
        # Breusch–Pagan for Bland–Altman
        exog_ba = sm.add_constant(mean_vals)
        lm_ba, lm_p_ba, f_ba, f_p_ba = het_breuschpagan(diff_vals, exog_ba)
        print(f"Var-trend(HC3): slope={ba_var_slope:.3f} ± {ba_var_se:.3f}, p={ba_var_p:.3g}")
        print(f"Breusch–Pagan: LM p={lm_p_ba:.3g}, F p={f_p_ba:.3g}")
        
        axes_ba[dim].text(
            0.02, 0.98,
            f"Slope(HC3) = {ba_slope:.3f} ± {ba_se:.3f}\n"
            f"p = {ba_p:.3g}\n"
            f"VarTrend(HC3) = {ba_var_slope:.3f} ± {ba_var_se:.3f}\n"
            f"VarTrend p = {ba_var_p:.3g}\n"
            f"BP p = {lm_p_ba:.3g}",
            transform=axes_ba[dim].transAxes,
            va="top",
            fontsize=14,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
        if dim == 0:
            axes_ba[dim].set_ylabel('Residual [eV]')
        axes_ba[dim].legend(loc='upper right')

        axes_ba[dim].set_title(
            f'Configuration $\\textit{{\\textbf{{{atomic_config[dim]}}}}}$'
        )
    # Save figure png
    fig_ba.savefig(os.path.join(OUTPUT_DIR, 'bland_altman_plots.png'), dpi=300)
    
    plt.close(fig_ba)
    print(f'Saved {os.path.join(OUTPUT_DIR, "bland_altman_plots.png")}')

if __name__ == "__main__":
    main()
