#!/usr/bin/env bash
set -euo pipefail

print_usage() {
  cat <<EOF
Usage: $(basename "$0") --run-dir RUN_DIR [options]

Required:
  --run-dir PATH        Path to a ridge run directory (e.g., analysis_output/ridge_run1)

Optional:
  --base-model-dir PATH Path to Keras model for plots that need a model (default: RUN_DIR/finetuned_model)
  --dataset NAME        Dataset for token SHAP: finetuning|holdout (default: holdout)
  --skip-conda          Skip activating conda env (assumes already active)
  -h|--help             Show this help and exit

Notes:
  - Assumes conda env named 'optuna_form'. Use --skip-conda if already active.
  - Expects ridge artifacts produced by scripts/finetune_ridge.py under RUN_DIR.
  - Will auto-create RUN_DIR/conformal_results from ridge holdout.csv if missing.
EOF
}

RUN_DIR=""
BASE_MODEL_DIR=""
DATASET="holdout"
SKIP_CONDA="0"

# Helper to resolve absolute paths
abspath() {
  python -c 'import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir)
      RUN_DIR=$(abspath "$2"); shift 2;;
    --base-model-dir)
      BASE_MODEL_DIR=$(abspath "$2"); shift 2;;
    --dataset)
      DATASET="$2"; shift 2;;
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

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd -P)
cd "$REPO_ROOT"

OUT_DIR="$RUN_DIR/postscripts-analyses"
CONF_DIR="$RUN_DIR/conformal_results"
MODEL_DIR_DEFAULT="$RUN_DIR/finetuned_model"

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
echo "     COMPREHENSIVE POST-ANALYSIS (RIDGE)"
echo "================================================================"
echo "Repo:          $REPO_ROOT"
echo "Run dir:       $RUN_DIR"
echo "Output dir:    $OUT_DIR"
echo "Dataset:       $DATASET"
echo "================================================================"
echo

# ---------------------------------------------------------------------------
# 0) Ensure conformal_results exist
# ---------------------------------------------------------------------------
if [[ ! -f "$CONF_DIR/conformal_intervals.csv" || ! -f "$CONF_DIR/conformal_summary.json" ]]; then
  echo "[0/6] Preparing conformal_results from ridge holdout.csv..."
  python scripts/ridge_prepare_intervals.py \
    --ridge_dir "$RUN_DIR" \
    --out_dir "$CONF_DIR" 2>&1 | sed 's/^/    /'
else
  echo "[0/6] conformal_results found: $CONF_DIR"
fi
echo

# ---------------------------------------------------------------------------
# 1) Train+Holdout plots and lambda sweep via ridge plotting utility
# ---------------------------------------------------------------------------
echo "[1/6] Ridge train+holdout plots and lambda sweep..."
python scripts/plot_ridge_results.py \
  --ridge_dir "$RUN_DIR" \
  --output_dir "$OUT_DIR" 2>&1 | sed 's/^/    /'

SERIES_CSV="$OUT_DIR/train_holdout_series.csv"
SUMMARY_JSON="$CONF_DIR/conformal_summary.json"
if [[ -f "$SERIES_CSV" && -f "$SUMMARY_JSON" ]]; then
  echo "  - Plotting combined CP figure from series + summary..."
  python scripts/plot_train_holdout_cp.py \
    "$SERIES_CSV" \
    --summary-json "$SUMMARY_JSON" \
    --output-dir "$OUT_DIR" 2>&1 | sed 's/^/    /'
else
  echo "  - Skipping combined CP plot (missing series or summary)."
fi
echo

# ---------------------------------------------------------------------------
# 2) Token-level SHAP-like bar plots for ridge head on z
# ---------------------------------------------------------------------------
echo "[2/6] Ridge token SHAP-like plots..."
RIDGE_WEIGHTS="$RUN_DIR/ridge_weights.npz"
BASE_DIR_USE="$MODEL_DIR_DEFAULT"
if [[ -n "$BASE_MODEL_DIR" ]]; then
  BASE_DIR_USE="$BASE_MODEL_DIR"
fi
if [[ -f "$RIDGE_WEIGHTS" && -d "$BASE_DIR_USE" ]]; then
  python scripts/ridge_shap_tokens.py \
    --base_model_dir "$BASE_DIR_USE" \
    --ridge_dir "$RUN_DIR" \
    --dataset "$DATASET" \
    --output_dir "$OUT_DIR" \
    --topk 20 2>&1 | sed 's/^/    /'
else
  echo "  - Skipping: ridge_weights or base model dir not found ($RIDGE_WEIGHTS | $BASE_DIR_USE)"
fi
echo

# ---------------------------------------------------------------------------
# 3) 2D PDP pairs (requires a Keras model and enriched data)
# ---------------------------------------------------------------------------
echo "[3/6] 2D PDP interaction plots..."
ENRICHED_DATA="processed_data/bimetal_enriched.csv"
PDP_OUT_DIR="$OUT_DIR/pdp2d"
mkdir -p "$PDP_OUT_DIR"
if [[ -d "$BASE_DIR_USE" && -f "$ENRICHED_DATA" ]]; then
  python scripts/plot_2d_pdp_pairs.py \
    --model_dir "$BASE_DIR_USE" \
    --dataset finetune \
    --output_idx 1 \
    --features "avg_Electronegativity,abs_delta_Electronegativity,abs_delta_AtomicRadius,abs_delta_AtomicMass,avg_Density,ElectronConfiguration_2_core_n_electron,ElectronConfiguration_1_4d,ElectronConfiguration_2_5d" \
    --top_pairs 4 \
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
    --max_residual_points 400 2>&1 | sed 's/^/    /'
else
  echo "  - Skipping: model dir or enriched data not found ($BASE_DIR_USE | $ENRICHED_DATA)."
fi
echo

# ---------------------------------------------------------------------------
# 4) UMAP/PCA representation (optional; requires model + enriched data)
# ---------------------------------------------------------------------------
echo "[4/6] UMAP/PCA representation analysis..."
UMAP_OUT_DIR="$OUT_DIR/umap_plots"
UMAP_CSV="$UMAP_OUT_DIR/umap_activations.csv"
if [[ -d "$BASE_DIR_USE" && -f "$ENRICHED_DATA" ]]; then
  mkdir -p "$UMAP_OUT_DIR"
  python scripts/analyze_mlp_representation.py \
    --model_dir "$BASE_DIR_USE" \
    --data_csv "$ENRICHED_DATA" \
    --out_dir "$UMAP_OUT_DIR" \
    --out_csv "$UMAP_CSV" \
    --use_pca 2>&1 | sed 's/^/    /'
else
  echo "  - Skipping: model dir or enriched data not found ($BASE_DIR_USE | $ENRICHED_DATA)."
fi
echo

# ---------------------------------------------------------------------------
# 5) Summary
# ---------------------------------------------------------------------------
echo "[5/6] Post-analysis (ridge) complete!"
echo "================================================================"
echo "All outputs saved to: $OUT_DIR"
echo
[[ -f "$OUT_DIR/ridge_train_holdout_cp_0.png" || -f "$OUT_DIR/ridge_train_holdout_cp_1.png" ]] && echo "  ✓ Train+Holdout CP plots"
[[ -f "$OUT_DIR/lambda_sweep.png" ]] && echo "  ✓ Lambda sweep plot"
[[ -f "$OUT_DIR/ridge_shap_tokens_out0.png" || -f "$OUT_DIR/ridge_shap_tokens_out1.png" ]] && echo "  ✓ Ridge token SHAP plots"
[[ -d "$PDP_OUT_DIR" ]] && echo "  ✓ 2D PDP interaction plots"
[[ -d "$UMAP_OUT_DIR" ]] && echo "  ✓ UMAP/PCA analysis"
echo "================================================================"


