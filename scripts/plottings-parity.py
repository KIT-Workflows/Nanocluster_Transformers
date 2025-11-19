import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.utils import resample
from scipy import stats
import argparse
from matplotlib import ticker
from statsmodels.nonparametric.smoothers_lowess import lowess

# Set global Matplotlib parameters for LaTeX style
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 32,
    "axes.labelsize": 32,
    "axes.linewidth": 1.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.labelsize": 32,
    "ytick.labelsize": 32,
    "legend.fontsize": 19,
    "figure.titlesize": 32,
    "figure.autolayout": True,
    "figure.figsize": (10, 6),
    "xtick.direction": "in",
    "ytick.direction": "in"
})

atomic_config = {
    0: 'in',
    1: 'out'
}
# ---- CLI ----
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot parity plots")
    p.add_argument("--input_csv", required=False, 
    default='intnano-artifacts/20250928_110139/residuals/top_outliers.csv', 
    help="Path to input CSV file")

    p.add_argument("--output_dir", required=False, 
    default='intnano-artifacts/20250928_110139/postscripts-analyses', 
    help="Path to output directory")

    p.add_argument("--cmap", required=False, default='cool')
    return p

# ---- Metrics ----
def ccc(y_true, y_pred):
    # Concordance correlation coefficient
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mean_t = y_true.mean()
    mean_p = y_pred.mean()
    var_t = np.var(y_true, ddof=1)
    var_p = np.var(y_pred, ddof=1)
    cov = np.cov(y_true, y_pred, ddof=1)[0,1]
    num = 2 * cov
    den = var_t + var_p + (mean_t - mean_p)**2
    return num / den

def basic_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    bias = np.mean(y_pred - y_true)
    return dict(r2=r2, rmse=rmse, mae=mae, bias=bias, ccc=ccc(y_true, y_pred))

# ---- Coverage & Sharpness ----
def coverage_and_sharpness(y_true, lower, upper):
    inside = (y_true >= lower) & (y_true <= upper)
    coverage = inside.mean()
    sharpness = np.mean(upper - lower)
    return coverage, sharpness, inside

# ---- Reduced Major Axis (RMA) regression ----
def rma_regression(x, y):
    """Calculate reduced major axis regression line"""
    # Remove NaN values
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean = x[mask]
    y_clean = y[mask]
    
    # Calculate correlation coefficient
    r = np.corrcoef(x_clean, y_clean)[0, 1]
    
    # Calculate standard deviations
    sx = np.std(x_clean, ddof=1)
    sy = np.std(y_clean, ddof=1)
    
    # Calculate means
    mx = np.mean(x_clean)
    my = np.mean(y_clean)
    
    # RMA slope
    slope = np.sign(r) * sy / sx
    
    # RMA intercept
    intercept = my - slope * mx
    
    return slope, intercept

def bootstrap_ci(y_true, y_pred, metric_func, n_iterations=1000, alpha=0.95):
    """Calculate bootstrap confidence interval for a given metric."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    stats_list = []
    for _ in range(n_iterations):
        indices = resample(np.arange(len(y_true)))
        if len(indices) == 0:
            continue
        
        y_true_sample = y_true[indices]
        y_pred_sample = y_pred[indices]
        
        if metric_func.__name__ == 'rma_regression':
            # Handle functions that return multiple values
            slope, _ = metric_func(y_true_sample, y_pred_sample)
            stats_list.append(slope)
        else:
            stats_list.append(metric_func(y_true_sample, y_pred_sample))
            
    p_lower = (1.0 - alpha) / 2.0 * 100
    p_upper = (alpha + (1.0 - alpha) / 2.0) * 100
    return np.percentile(stats_list, p_lower), np.percentile(stats_list, p_upper)

def main():
    import os
    args = _build_arg_parser().parse_args()
    INPUT_CSV = args.input_csv
    OUTPUT_DIR = args.output_dir
    CMAP = args.cmap

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Read the CSV file
    outliers_df = pd.read_csv(INPUT_CSV)

    # Create a 2x2 grid for parity and scale-location plots
    fig, axes = plt.subplots(2, 2, figsize=(20, 18))

    # Store scatter plots for colorbars
    scatter_plot_parity = None

    for dim in [0, 1]:
        # Filter data for current dimension
        dim_df = outliers_df[outliers_df['output_dim'] == dim]
        
        # Calculate metrics
        y_true = dim_df['y_true'].values
        y_pred = dim_df['y_pred'].values
        ccc_val = ccc(y_true, y_pred)
        
        # Normalize absolute residuals for sizing markers
        s_values = (dim_df['abs_residual'] / dim_df['abs_residual'].max() * 500) + 20
        
        # Calculate prediction interval bounds
        y_pred_series = dim_df['y_pred']
        width_half = dim_df['width'] / 2
        y_lower = y_pred_series - width_half
        y_upper = y_pred_series + width_half
        y_true_series = dim_df['y_true']
        
        # Determine coverage and sharpness
        coverage, sharpness, inside = coverage_and_sharpness(y_true_series, y_lower, y_upper)
        missed_coverage = ~inside
        
        # --- Parity Plot (Top Row) ---
        ax_p = axes[0, dim]
        dim_min = min(dim_df['y_true'].min(), dim_df['y_pred'].min())
        dim_max = max(dim_df['y_true'].max(), dim_df['y_pred'].max())

        # Plot actual vs predicted, colored by residual
        scatter = ax_p.scatter(dim_df['y_true'], dim_df['y_pred'], 
                                   c=dim_df['abs_residual'], cmap=CMAP, 
                                   s=s_values, alpha=0.9, label='Predictions',
                                   vmin=0, vmax=4.9)
        
        if dim == 1:
            scatter_plot_parity = scatter
        
        # Plot diagonal and RMA lines
        ax_p.plot([dim_min, dim_max], [dim_min, dim_max], 'k--', label='True Value')
        rma_slope, rma_intercept = rma_regression(y_true, y_pred)
        x_range = np.array([dim_min, dim_max])
        y_rma = rma_slope * x_range + rma_intercept
        ax_p.plot(x_range, y_rma, 'b-', linewidth=2, alpha=0.8, label='RMA')
        
        # Plot prediction intervals
        if inside.any():
            ax_p.errorbar(dim_df.loc[inside, 'y_true'], 
                            dim_df.loc[inside, 'y_pred'],
                            yerr=dim_df.loc[inside, 'width']/2,
                            fmt='none', capsize=3,
                            alpha=0.7, color='gray', label='Prediction Intervals')
        
        if missed_coverage.any():
            ax_p.errorbar(dim_df.loc[missed_coverage, 'y_true'], 
                            dim_df.loc[missed_coverage, 'y_pred'],
                            yerr=dim_df.loc[missed_coverage, 'width']/2,
                            fmt='none', capsize=3,
                            alpha=0.8, color='red', label='Missed Coverage')
        
        # Customize subplot
        ax_p.set_xlabel('True Value [eV]')
        if dim == 0:
            ax_p.set_ylabel('Predicted Value [eV]')
        
        title_text = (
            f'Sharpness = {sharpness:.2f} [eV], Coverage = {coverage*100:.2f}\\%\n'
            f'RMA slope = {rma_slope:.3f}, CCC = {ccc_val:.3f}\n'
            f'${atomic_config[dim]}$ Configuration'
        )
        actual_title_text = (
            f'${atomic_config[dim]}$'
        )
        # Create text box below the plot spine
        ax_p.text(0.5, 0.97, actual_title_text,
                 horizontalalignment='center',
                 verticalalignment='top',
                 transform=ax_p.transAxes,
                 bbox=dict(facecolor='wheat', edgecolor='black', boxstyle='round,pad=0.2', alpha=0.8))
        # Save title to text file
        with open(f'{OUTPUT_DIR}/parity_scaleloc.txt', 'a') as f:
            f.write(f'Dimension {dim}:\n{title_text}\n\n')

        ticker_format = ticker.FormatStrFormatter('%.1f')
        ax_p.xaxis.set_major_formatter(ticker_format)
        ax_p.yaxis.set_major_formatter(ticker_format)
        
        # Create legend for parity plot
        handles, labels = ax_p.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        if dim == 0:
            ax_p.legend(unique.values(), unique.keys(), loc='upper left', frameon=False)

        # --- Scale-Location Plot (Bottom Row) ---
        ax_sl = axes[1, dim]
        residuals = y_pred - y_true
        sqrt_abs_res = np.sqrt(np.abs(residuals))
        
        ax_sl.scatter(y_pred, sqrt_abs_res, c='k', marker='o', alpha=0.6)
        
        # Add LOWESS smoother
        sm_sl = lowess(sqrt_abs_res, y_pred, frac=0.4)
        ax_sl.plot(sm_sl[:, 0], sm_sl[:, 1], color='red', lw=2)
        
        ax_sl.set_xlabel('Predicted values [eV]')
        if dim == 0:
            ax_sl.set_ylabel('$\\sqrt{|\\mathrm{Residuals}|}$')

        #ax_sl.set_title(f'Scale-Location - $\\textit{{\\textbf{{{atomic_config[dim]}}}}}$')
        
        ax_sl.xaxis.set_major_formatter(ticker_format)
        ax_sl.yaxis.set_major_formatter(ticker_format)

    # Harmonize y-lims for scale-location plots
    y1_min = min(axes[1, 0].get_ylim()[0], axes[1, 1].get_ylim()[0])
    y1_max = max(axes[1, 0].get_ylim()[1], axes[1, 1].get_ylim()[1])
    axes[1, 0].set_ylim(y1_min, y1_max)
    axes[1, 1].set_ylim(y1_min, y1_max)

    # Adjust the main plot layout, leaving space on the right for the colorbar
    fig.tight_layout(rect=[0, 0, 0.9, 1], h_pad=1.0, w_pad=1.)

    # Manually create a new axis for the colorbar in the reserved space
    # Get the position of the top-right plot after layout
    top_right_ax_pos = axes[0, 1].get_position()
    
    # Define the position for the new colorbar axis: [left, bottom, width, height]
    cax = fig.add_axes([
        top_right_ax_pos.x1 + 0.01,  # Position right of the plot with a small gap
        top_right_ax_pos.y0,         # Align bottom with the plot
        0.02,                        # Set the width of the colorbar
        top_right_ax_pos.height      # Match the height of the plot
    ])

    # Add the colorbar to this new, precisely positioned axis
    cbar = fig.colorbar(scatter_plot_parity, cax=cax, orientation='vertical')
    cbar.set_label(r'$|Prediction - True|$ [eV]', fontweight='bold')
    cbar.ax.tick_params(length=0)

    # Save figure, png
    output_filename = os.path.join(OUTPUT_DIR, 'parity_scaleloc_plots.png')
    fig.savefig(output_filename, dpi=300)
    # save as jpeg
    output_filename_jpeg = os.path.join(OUTPUT_DIR, 'parity_scaleloc_plots.jpg')
    fig.savefig(output_filename_jpeg, dpi=300)
    plt.close(fig)
    print(f'Saved {output_filename}')


if __name__ == "__main__":
    main()
