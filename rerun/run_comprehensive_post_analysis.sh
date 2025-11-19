#!/usr/bin/env bash
set -euo pipefail

print_usage() {
  cat <<EOF
Usage: $(basename "$0") --run-dir RUN_DIR [options]

Required:
  --run-dir PATH        Path to a single run directory (e.g., intnano-artifacts/20250928_110139)

Optional:
  --target NAME         Target name for SHAP analysis (default: energy_2)
  --dataset NAME        Dataset for SHAP beeswarm: finetune|holdout|both (default: both)
  --pretrained-dir PATH Path to pretrained model for weight inspection (default: RUN_DIR/../<prev_run>/full_model)
  --pdp-pairs N         Number of top SHAP pairs for 2D PDP (default: 4)
  --skip-weight-insp    Skip weight inspection analysis
  --skip-token-stats    Skip token statistics plotting
  --skip-umap          Skip UMAP/PCA analysis
  --skip-conda          Skip activating conda env (assumes already active)
  -h|--help             Show this help and exit

Notes:
  - Assumes conda env named 'optuna_form'. Use --skip-conda if already active.
  - Runs comprehensive post-processing: SHAP beeswarm, 2D PDP, train+holdout CP plots,
    parity/residual plots, weight inspection, token stats, and UMAP analysis.
EOF
}

RUN_DIR=""
TARGET="energy_2"
DATASET="both"
PRETRAINED_DIR=""
PDP_PAIRS="4"
SKIP_WEIGHT_INSP="0"
SKIP_TOKEN_STATS="0"
SKIP_UMAP="0"
SKIP_CONDA="0"

# Helper to resolve absolute paths
abspath() {
  python -c 'import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir)
      RUN_DIR=$(abspath "$2"); shift 2;;
    --target)
      TARGET="$2"; shift 2;;
    --dataset)
      DATASET="$2"; shift 2;;
    --pretrained-dir)
      PRETRAINED_DIR=$(abspath "$2"); shift 2;;
    --pdp-pairs)
      PDP_PAIRS="$2"; shift 2;;
    --skip-weight-insp)
      SKIP_WEIGHT_INSP="1"; shift 1;;
    --skip-token-stats)
      SKIP_TOKEN_STATS="1"; shift 1;;
    --skip-umap)
      SKIP_UMAP="1"; shift 1;;
    --skip-conda)
      SKIP_CONDA="1"; shift 1;;
    -h|--help)
      print_usage; exit 0;;
    *)
      echo "Unknown option: $1" >&2; print_usage; exit 1;;
  esac
done

if [[ -z "$RUN_DIR" ]]; then
  echo "Error: --run-dir is required." >&2
  print_usage
  exit 1
fi

# Determine output index from target
OUTPUT_IDX=0
if [[ "$TARGET" == "energy_1" ]]; then
  OUTPUT_IDX=0
elif [[ "$TARGET" == "energy_2" ]]; then
  OUTPUT_IDX=1
else
  echo "Error: Invalid target name '$TARGET'. Must be 'energy_1' or 'energy_2'." >&2
  exit 1
fi

# Establish paths
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd -P)
cd "$REPO_ROOT"

SHAP_DIR="$RUN_DIR/shap_results"
MODEL_DIR="$RUN_DIR/finetuned_model"
FULL_MODEL_DIR="$RUN_DIR/full_model"
OUT_DIR="$RUN_DIR/postscripts-analyses"
RESIDUALS_CSV="$RUN_DIR/residuals/top_outliers.csv"
CONFORMAL_CSV="$RUN_DIR/conformal_results/conformal_intervals.csv"
SUMMARY_JSON="$RUN_DIR/conformal_results/conformal_summary.json"

mkdir -p "$OUT_DIR"

# Activate conda if needed
if [[ "$SKIP_CONDA" != "1" ]]; then
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" || true
  elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
  fi
  conda activate optuna_form || echo "Warning: failed to activate 'optuna_form'. Proceeding..."
fi

echo "================================================================"
echo "     COMPREHENSIVE POST-ANALYSIS"
echo "================================================================"
echo "Repo:          $REPO_ROOT"
echo "Run dir:       $RUN_DIR"
echo "Output dir:    $OUT_DIR"
echo "Target:        $TARGET (output_idx=$OUTPUT_IDX)"
echo "Dataset:       $DATASET"
echo "================================================================"
echo

# ---------------------------------------------------------------------------
# 1) SHAP beeswarm plots
# ---------------------------------------------------------------------------
echo "[1/8] SHAP beeswarm plots..."
make_beeswarm() {
  local ds="$1"
  local out_png="$OUT_DIR/beeswarm_${ds}_target_${TARGET}.png"
  echo "  - Dataset: $ds -> $out_png"
  if [[ "$ds" == "finetune" ]]; then
    python scripts/plot_saved_shap.py \
      --shap_dir "$SHAP_DIR" \
      --target "$TARGET" \
      --dataset "$ds" \
      --out "$out_png" \
      --dpi 300 \
      --max_display 12 \
      --title " " \
      --font_size 20 \
      --use_latex \
      --figsize 10 8 \
      --diag_csv "$OUT_DIR/feature_diag_${TARGET}.csv" \
      --log_level INFO 2>&1 | sed 's/^/    /'
  else
    python scripts/plot_saved_shap.py \
      --shap_dir "$SHAP_DIR" \
      --target "$TARGET" \
      --dataset "$ds" \
      --out "$out_png" \
      --dpi 300 \
      --max_display 12 \
      --title " " \
      --font_size 20 \
      --use_latex \
      --figsize 10 8 \
      --log_level INFO 2>&1 | sed 's/^/    /'
  fi
}

case "$DATASET" in
  finetune) make_beeswarm finetune;;
  holdout) make_beeswarm holdout;;
  both) make_beeswarm finetune; make_beeswarm holdout;;
  *) echo "Invalid --dataset: $DATASET" >&2; exit 1;;
esac
echo

# ---------------------------------------------------------------------------
# 2) 2D PDP pairs
# ---------------------------------------------------------------------------
echo "[2/8] 2D PDP feature interaction plots..."
PDP_OUT_DIR="$OUT_DIR/pdp2d"
mkdir -p "$PDP_OUT_DIR"
DIAG_CSV="$OUT_DIR/feature_diag_${TARGET}.csv"
if [[ -f "$DIAG_CSV" ]]; then
  echo "  - Using diagnostics: $DIAG_CSV"
  python scripts/plot_2d_pdp_pairs.py \
    --model_dir "$MODEL_DIR" \
    --dataset finetune \
    --output_idx "$OUTPUT_IDX" \
    --features "avg_Electronegativity,abs_delta_Electronegativity,abs_delta_AtomicRadius,abs_delta_AtomicMass,avg_Density,ElectronConfiguration_2_core_n_electron,ElectronConfiguration_1_4d,ElectronConfiguration_2_5d" \
    --diag_csv "$DIAG_CSV" \
    --top_pairs "$PDP_PAIRS" \
    --out_dir "$PDP_OUT_DIR" \
    --grid_resolution 10 \
    --sample_rows 200 \
    --inverse_target \
    --make_grid \
    --grid_cols 2 \
    --axes_original_units \
    --target_unit eV \
    --show_high_residuals \
    --residual_quantile 0.9 \
    --residual_marker_size 22 \
    --max_residual_points 400 \
    --log_level INFO 2>&1 | sed 's/^/    /'
else
  echo "  - Skipping: diagnostics CSV not found ($DIAG_CSV)."
fi
echo

# ---------------------------------------------------------------------------
# 3) Train+Holdout CP combined plot
# ---------------------------------------------------------------------------
echo "[3/8] Train+Holdout conformal prediction plots..."
SERIES0_CSV="$OUT_DIR/train_holdout_series_output_0.csv"
SERIES1_CSV="$OUT_DIR/train_holdout_series_output_1.csv"
SERIES_COMBINED_CSV="$OUT_DIR/train_holdout_series.csv"

echo "  - Exporting train/holdout series..."
python - "$RUN_DIR" "$SERIES0_CSV" "$SERIES1_CSV" "$SERIES_COMBINED_CSV" <<'PY' 2>&1 | sed 's/^/    /'
import sys, pathlib, importlib.util, pandas as pd
run_dir, series0, series1, combined = sys.argv[1:5]
mod_path = pathlib.Path('scripts')/ 'train-cp-artifact-gen.py'
spec = importlib.util.spec_from_file_location('train_cp_artifact_gen', str(mod_path))
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)
p0 = mod.export_train_holdout_series(run_dir, output_dim=0, out_csv=series0)
p1 = mod.export_train_holdout_series(run_dir, output_dim=1, out_csv=series1)
df = pd.concat([pd.read_csv(p0), pd.read_csv(p1)], ignore_index=True)
pathlib.Path(combined).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(combined, index=False)
print(f"Wrote combined series -> {combined}")
PY

if [[ -f "$SERIES_COMBINED_CSV" && -f "$SUMMARY_JSON" ]]; then
  echo "  - Plotting train+holdout CP..."
  python scripts/plot_train_holdout_cp.py \
    "$SERIES_COMBINED_CSV" \
    --summary-json "$SUMMARY_JSON" \
    --output-dir "$OUT_DIR" 2>&1 | sed 's/^/    /'
else
  echo "  - Skipping: combined CSV or summary JSON missing."
fi
echo

# ---------------------------------------------------------------------------
# 4) Parity and residual diagnostics
# ---------------------------------------------------------------------------
echo "[4/8] Parity and residual diagnostic plots..."
if [[ -f "$RESIDUALS_CSV" ]]; then
  echo "  - Using residuals: $RESIDUALS_CSV"
  python scripts/plottings-parity.py \
    --input_csv "$RESIDUALS_CSV" \
    --output_dir "$OUT_DIR" 2>&1 | sed 's/^/    /'

  python scripts/plottings-residual.py \
    --input_csv "$RESIDUALS_CSV" \
    --output_dir "$OUT_DIR" 2>&1 | sed 's/^/    /'
else
  echo "  - Skipping: residuals CSV not found at $RESIDUALS_CSV"
fi
echo

# ---------------------------------------------------------------------------
# 5) Weight inspection
# ---------------------------------------------------------------------------
if [[ "$SKIP_WEIGHT_INSP" == "0" ]]; then
  echo "[5/8] Weight inspection analysis..."
  
  # Try to find pretrained model if not specified
  if [[ -z "$PRETRAINED_DIR" ]]; then
    if [[ -d "$FULL_MODEL_DIR" ]]; then
      PRETRAINED_DIR="$FULL_MODEL_DIR"
      echo "  - Using full model from same run: $PRETRAINED_DIR"
    else
      echo "  - Skipping: pretrained model not specified and $FULL_MODEL_DIR not found."
      echo "    Use --pretrained-dir to specify manually."
    fi
  fi
  
  if [[ -n "$PRETRAINED_DIR" && -d "$MODEL_DIR" ]]; then
    WEIGHT_OUT_DIR="$RUN_DIR/weight_inspection"
    mkdir -p "$WEIGHT_OUT_DIR"
    echo "  - Running weight inspection..."
    python scripts/inspect_model_weights.py \
      --model_dir "$MODEL_DIR" \
      --pretrained_dir "$PRETRAINED_DIR" \
      --out_dir "$WEIGHT_OUT_DIR" 2>&1 | sed 's/^/    /'
    echo "  - Saved to: $WEIGHT_OUT_DIR"
  fi
else
  echo "[5/8] Weight inspection analysis... SKIPPED"
fi
echo

# ---------------------------------------------------------------------------
# 6) Token statistics plotting
# ---------------------------------------------------------------------------
if [[ "$SKIP_TOKEN_STATS" == "0" ]]; then
  echo "[6/8] Token statistics plotting..."
  
  TOKEN_STATS_CSV="$RUN_DIR/weight_inspection/token_stats.csv"
  LOG_FILE=$(find "$RUN_DIR" -name "*.log" | head -n1)
  
  if [[ -f "$TOKEN_STATS_CSV" ]]; then
    TOKEN_PLOTS_DIR="$RUN_DIR/weight_inspection/token_plots"
    mkdir -p "$TOKEN_PLOTS_DIR"
    
    if [[ -n "$LOG_FILE" && -f "$LOG_FILE" ]]; then
      echo "  - Using log: $LOG_FILE"
      python scripts/plot_token_stats.py \
        --stats_csv "$TOKEN_STATS_CSV" \
        --log_path "$LOG_FILE" \
        --out_dir "$TOKEN_PLOTS_DIR" 2>&1 | sed 's/^/    /'
    else
      echo "  - Log file not found, plotting without log data..."
      python scripts/plot_token_stats.py \
        --stats_csv "$TOKEN_STATS_CSV" \
        --out_dir "$TOKEN_PLOTS_DIR" 2>&1 | sed 's/^/    /'
    fi
    echo "  - Saved to: $TOKEN_PLOTS_DIR"
  else
    echo "  - Skipping: token_stats.csv not found at $TOKEN_STATS_CSV"
  fi
else
  echo "[6/8] Token statistics plotting... SKIPPED"
fi
echo

# ---------------------------------------------------------------------------
# 7) UMAP/PCA analysis
# ---------------------------------------------------------------------------
if [[ "$SKIP_UMAP" == "0" ]]; then
  echo "[7/8] UMAP/PCA representation analysis..."
  
  UMAP_OUT_DIR="$RUN_DIR/umap_plots"
  UMAP_CSV="$UMAP_OUT_DIR/umap_activations.csv"
  ENRICHED_DATA="processed_data/bimetal_enriched.csv"
  
  if [[ -d "$MODEL_DIR" && -f "$ENRICHED_DATA" ]]; then
    mkdir -p "$UMAP_OUT_DIR"
    echo "  - Running MLP representation analysis..."
    python scripts/analyze_mlp_representation.py \
      --model_dir "$MODEL_DIR" \
      --data_csv "$ENRICHED_DATA" \
      --out_dir "$UMAP_OUT_DIR" \
      --out_csv "$UMAP_CSV" \
      --use_pca 2>&1 | sed 's/^/    /'
    echo "  - Saved to: $UMAP_OUT_DIR"
  else
    echo "  - Skipping: model or enriched data not found."
  fi
else
  echo "[7/8] UMAP/PCA analysis... SKIPPED"
fi
echo

# ---------------------------------------------------------------------------
# 8) Summary
# ---------------------------------------------------------------------------
echo "[8/8] Post-analysis complete!"
echo "================================================================"
echo "All outputs saved to: $OUT_DIR"
echo
echo "Generated artifacts:"
[[ -f "$OUT_DIR/beeswarm_finetune_target_${TARGET}.png" ]] && echo "  ✓ SHAP beeswarm plots"
[[ -d "$PDP_OUT_DIR" ]] && echo "  ✓ 2D PDP interaction plots"
[[ -f "$SERIES_COMBINED_CSV" ]] && echo "  ✓ Train+Holdout CP plots"
[[ -f "$OUT_DIR/parity_plot.png" ]] && echo "  ✓ Parity and residual plots"
[[ -d "$RUN_DIR/weight_inspection" ]] && echo "  ✓ Weight inspection"
[[ -d "$RUN_DIR/weight_inspection/token_plots" ]] && echo "  ✓ Token statistics"
[[ -d "$UMAP_OUT_DIR" ]] && echo "  ✓ UMAP/PCA analysis"
echo "================================================================"

