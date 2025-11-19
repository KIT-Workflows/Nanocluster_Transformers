import os
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist, squareform

def calculate_gower_distance_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Calculates the Gower distance matrix for a dataframe with mixed data types.
    """
    df = df.copy()
    
    # Separate numerical and categorical columns
    numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    # Pre-calculate ranges for numerical data
    ranges = df[numerical_cols].max() - df[numerical_cols].min()
    ranges[ranges == 0] = 1 # Avoid division by zero

    n_rows = len(df)
    dist_matrix = np.zeros((n_rows, n_rows))

    for i in range(n_rows):
        for j in range(i + 1, n_rows):
            # Numerical distance
            num_dist = np.sum(np.abs(df.iloc[i][numerical_cols] - df.iloc[j][numerical_cols]) / ranges)
            
            # Categorical distance
            cat_dist = np.sum(df.iloc[i][categorical_cols] != df.iloc[j][categorical_cols])
            
            dist_matrix[i, j] = (num_dist + cat_dist) / len(df.columns)
            dist_matrix[j, i] = dist_matrix[i, j]
            
    return dist_matrix

def calculate_complexity_score(row: pd.Series) -> int:
    """
    Calculates a proxy for model complexity based on its architecture.
    """
    try:
        mlp_factors = ast.literal_eval(row['mlp_hidden_factors'])
        mlp_complexity = sum(mlp_factors)
    except (ValueError, SyntaxError):
        mlp_complexity = 0

    # Complexity score:
    # (n_blocks * (attention_complexity + ffn_complexity)) + mlp_complexity
    complexity = (
        row['n_blocks'] * (row['cat_embedding_dim'] * row['n_heads'] + row['d_ff']) +
        row['cat_embedding_dim'] * mlp_complexity
    )
    return int(complexity)

def decision_algorithm(df: pd.DataFrame, performance_col: str, complexity_col: str, tolerance: float = 0.05) -> pd.Series:
    """
    Selects the best model based on performance and complexity.
    """
    best_perf_trial = df.loc[df[performance_col].idxmin()]
    best_performance = best_perf_trial[performance_col]
    
    # Set a performance threshold based on the tolerance
    performance_threshold = best_performance * (1 + tolerance)
    
    # Filter trials that are within the performance threshold
    candidates = df[df[performance_col] <= performance_threshold]
    
    # From the candidates, select the one with the lowest complexity
    optimal_trial = candidates.loc[candidates[complexity_col].idxmin()]
    
    return optimal_trial

def advanced_analysis(file_path: str):
    print(f"--- Starting Advanced Hyperparameter Analysis for {file_path} ---")

    # --- 1. Load and Preprocess Data ---
    df = pd.read_csv(file_path)
    # Map external column names to those expected by this script
    column_map = {
        'train_epoch_loss': 'train.epoch_loss',
        'val_epoch_loss': 'validation.epoch_loss',
        'train_epoch_mean_absolute_error': 'train.epoch_mean_absolute_error',
        'val_epoch_mean_absolute_error': 'validation.epoch_mean_absolute_error',
    }
    df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

    # Handle legacy CSVs that saved the DataFrame index as an unnamed column
    if df.columns[0].startswith('Unnamed') and 'trial_id' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'trial_id'})

    # Ensure trial_id exists and set it as the DataFrame index while keeping the column
    if 'trial_id' not in df.columns:
        raise ValueError("`trial_id` column is required but was not found in the input CSV.")
    df.set_index('trial_id', drop=False, inplace=True)

    # Drop rows without the primary metric
    df.dropna(subset=['validation.epoch_loss'], inplace=True)

    primary_metric = 'validation.epoch_loss'
    df = df.sort_values(by=primary_metric)  # keep real trial_id index

    # --- 2. Calculate Complexity ---
    df['complexity_score'] = df.apply(calculate_complexity_score, axis=1)

    # Separate out hyperparameter columns
    metric_cols = [
        'train.epoch_loss', 'validation.epoch_loss', 
        'train.epoch_mean_absolute_error', 'validation.epoch_mean_absolute_error', 
        'scalar_summary'
    ]
    hyperparameter_cols = [col for col in df.columns if col not in metric_cols + ['trial_id', 'complexity_score']]
    
    # Create a directory for plots
    plot_dir = os.path.join(os.path.dirname(file_path), "advanced_plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    # --- 3. Hierarchical Analysis with Gower Distance ---
    print("\nCalculating Gower distance and performing hierarchical clustering...")
    gower_matrix = calculate_gower_distance_matrix(df[hyperparameter_cols])
    
    # Perform hierarchical clustering
    linked = linkage(squareform(gower_matrix), method='ward')
    
    # Get the order of trials from the clustering for plotting
    dendro_for_order = dendrogram(linked, no_plot=True)
    reordered_df = df.iloc[dendro_for_order['leaves']]

    # --- 4. Visualizations ---
    print("Generating visualizations...")

    # New Combined Plot: Hierarchical Clustering with Performance/Complexity
    fig, (ax_dendro, ax_bars) = plt.subplots(
        2, 1, figsize=(20, 14), gridspec_kw={'height_ratios': [1, 2]}, sharex=True
    )
    
    # Plot Dendrogram on top
    dendrogram(
        linked,
        ax=ax_dendro
        # Labels are inherited from the shared x-axis (bottom plot)
        
    )
    ax_dendro.set_title('Hierarchical Clustering with Performance and Complexity', pad=20, fontsize=16)
    ax_dendro.set_ylabel('Gower Distance')
    
    # Plot Performance and Complexity on bottom (ordered by clustering)
    trial_ids_reordered = reordered_df.index.astype(str)
    
    # Get x-coordinates of leaves from dendrogram to align bars.
    x_coords = ax_dendro.get_xticks()
    
    ax_bars.bar(x_coords, reordered_df[primary_metric], color='skyblue', alpha=0.7, label='Validation Loss', width=8)
    ax_bars.set_xlabel('Trial ID (grouped by hyperparameter similarity)', fontsize=12)
    ax_bars.set_ylabel('Validation Loss (log scale)', color='skyblue', fontsize=12)
    ax_bars.tick_params(axis='y', labelcolor='skyblue')
    
    # Set the tick labels on the shared axis to match the bar positions
    ax_bars.set_xticks(x_coords)
    ax_bars.set_xticklabels(trial_ids_reordered, rotation=90, ha='center')
    
    ax_bars.set_yscale('log')
    ax_bars.grid(True, which="both", ls="--", alpha=0.5)

    ax2_bars = ax_bars.twinx()
    ax2_bars.plot(x_coords, reordered_df['complexity_score'], color='lightcoral', marker='o', linestyle='--', label='Complexity Score')
    ax2_bars.set_ylabel('Complexity Score', color='lightcoral', fontsize=12)
    ax2_bars.tick_params(axis='y', labelcolor='lightcoral')
    
    fig.tight_layout()
    # Adjust layout to prevent title overlap
    plt.subplots_adjust(top=0.95)
    plt.savefig(os.path.join(plot_dir, 'hierarchical_performance_complexity.png'), dpi=300)
    plt.close()

    # Performance and Complexity Bar Plot (Sorted by performance)
    fig, ax1 = plt.subplots(figsize=(18, 8))
    
    # Performance bars (primary y-axis)
    ax1.bar(df.index.astype(str), df[primary_metric], color='skyblue', alpha=0.7, label='Validation Loss')
    ax1.set_xlabel('Trial ID (sorted by performance)')
    ax1.set_ylabel('Validation Loss (log scale)', color='skyblue')
    ax1.tick_params(axis='y', labelcolor='skyblue')
    ax1.set_yscale('log')
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    
    # Complexity line (secondary y-axis)
    ax2 = ax1.twinx()
    ax2.plot(df.index.astype(str), df['complexity_score'], color='lightcoral', marker='o', linestyle='--', label='Complexity Score')
    ax2.set_ylabel('Complexity Score', color='lightcoral')
    ax2.tick_params(axis='y', labelcolor='lightcoral')
    
    plt.title('Performance vs. Complexity Across Trials', pad=20)
    fig.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'performance_vs_complexity.png'), dpi=300)
    plt.close()
    
    # Hyperparameter Heatmap
    df_norm = df.copy()
    numerical_cols = df[hyperparameter_cols].select_dtypes(include=np.number).columns
    for col in numerical_cols:
        df_norm[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min()) if (df[col].max() - df[col].min()) > 0 else 0.5
        
    plt.figure(figsize=(15, 8))
    sns.heatmap(
        df_norm[numerical_cols].T, cmap='RdYlBu_r', center=0.5,
        xticklabels=df.index, yticklabels=True
    )
    plt.title('Normalized Hyperparameter Values Across Trials', pad=20)
    plt.xlabel('Trial ID (sorted by performance)')
    plt.ylabel('Hyperparameter')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'hyperparameter_heatmap.png'), dpi=300)
    plt.close()

    # --- 5. Pareto Front Analysis ---
    print("\nCalculating Pareto front for loss vs. complexity...")

    def _pareto_front(df_in: pd.DataFrame, loss_col: str, comp_col: str) -> pd.DataFrame:
        """Return the Pareto-optimal subset where both loss and complexity are minimised."""
        # Sort by loss so complexity scan is linear
        df_sorted = df_in.sort_values(loss_col, kind="mergesort").reset_index(drop=True)
        best_comp = np.inf
        is_pareto = np.zeros(len(df_sorted), dtype=bool)
        for i, comp in enumerate(df_sorted[comp_col]):
            if comp < best_comp:
                best_comp = comp
                is_pareto[i] = True
        return df_sorted[is_pareto]

    pareto_df = _pareto_front(df, primary_metric, 'complexity_score')

    # Compute normalised Euclidean distance to (0,0) utopia point
    l_min, l_max = df[primary_metric].min(), df[primary_metric].max()
    c_min, c_max = df['complexity_score'].min(), df['complexity_score'].max()
    pareto_df = pareto_df.copy()
    pareto_df['loss_norm'] = (pareto_df[primary_metric] - l_min) / (l_max - l_min + 1e-12)
    pareto_df['comp_norm'] = (pareto_df['complexity_score'] - c_min) / (c_max - c_min + 1e-12)
    pareto_df['euclid'] = np.sqrt(pareto_df['loss_norm'] ** 2 + pareto_df['comp_norm'] ** 2)
    balanced_trial = pareto_df.loc[pareto_df['euclid'].idxmin()]

    # Plot Pareto front
    plt.figure(figsize=(8, 6))
    
    # Plot all trials with trial IDs
    for _, row in df.iterrows():
        plt.annotate(str(int(row['trial_id'])), 
                    (row[primary_metric], row['complexity_score']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, alpha=0.5)
    plt.scatter(df[primary_metric], df['complexity_score'], alpha=0.3, label='All trials')
    
    # Plot Pareto front
    plt.plot(pareto_df[primary_metric], pareto_df['complexity_score'], '-o', color='crimson', label='Pareto front')
    
    # Plot chosen trade-off with bold trial ID
    plt.scatter(balanced_trial[primary_metric], balanced_trial['complexity_score'], 
                color='gold', s=120, edgecolors='black', zorder=5, label='Chosen trade-off')
    plt.annotate(str(int(balanced_trial['trial_id'])),
                (balanced_trial[primary_metric], balanced_trial['complexity_score']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=10, fontweight='bold')
    
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Validation Loss ↓')
    plt.ylabel('Complexity Score ↓')
    plt.title('Pareto Front: Loss vs. Complexity')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'pareto_front.png'), dpi=300)
    plt.close()

    # --- 6. Decision Algorithms ---
    print("\nRunning decision algorithms...")
    tolerance_trial = decision_algorithm(df, primary_metric, 'complexity_score', tolerance=0.05)

    # --- 7. Results ---
    print("\n--- Results ---")
    print(f"Best performing trial (ID {df.iloc[0]['trial_id']}):")
    print(df.iloc[0][['trial_id', primary_metric, 'complexity_score']])

    print(f"\nOptimal trial by tolerance rule (ID {tolerance_trial['trial_id']}):")
    print(tolerance_trial[['trial_id', primary_metric, 'complexity_score']])

    print(f"\nBalanced trade-off trial on Pareto front (ID {balanced_trial['trial_id']}):")
    print(balanced_trial[['trial_id', primary_metric, 'complexity_score']])

    print(f"\nAnalysis complete. Visualizations saved in: {plot_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Perform advanced hyperparameter analysis')
    parser.add_argument('file_path', type=str, help='Path to the CSV file containing hyperparameter data')
    args = parser.parse_args()
    advanced_analysis(args.file_path)

