#!/usr/bin/env bash
set -euo pipefail

print_usage() {
  cat <<EOF
Usage: $(basename "$0") --run-dir RUN_DIR --target TARGET [options]

Required:
  --run-dir PATH        Path to a single run directory (e.g., artifacts/runs/<RUN_NAME>)
  --target NAME         Target name used in SHAP artifacts (e.g., energy_2)

Optional:
  --dataset NAME        Dataset for SHAP beeswarm: finetune|holdout|both (default: both)
  --shap-dir PATH       Directory with SHAP npy/csv artifacts (default: RUN_DIR/shap_results)
  --model-dir PATH      Directory of saved model (default: RUN_DIR/finetuned_model)
  --out-dir PATH        Where to write plots (default: RUN_DIR/conformal_results/plots)
  --residuals-csv PATH  Residuals CSV for parity/residual plots (default: RUN_DIR/residuals/top_outliers.csv)
  --pdp-pairs N         Number of top SHAP pairs to plot for 2D PDP (default: 4)
  --skip-conda          Skip activating conda env (assumes already active)
  -h|--help             Show this help and exit

Notes:
  - Assumes conda env named 'optuna_form'. Use --skip-conda if you activate it yourself.
  - Expects conformal artifacts in RUN_DIR/conformal_results/ {conformal_intervals.csv, conformal_summary.json}.
EOF
}

RUN_DIR=""
TARGET=""
DATASET="both"
SHAP_DIR=""
MODEL_DIR=""
OUT_DIR=""
RESIDUALS_CSV=""
PDP_PAIRS="4"
SKIP_CONDA="0"

# Helper to resolve absolute paths reliably (works on macOS/Linux)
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
    --shap-dir)
      SHAP_DIR=$(abspath "$2"); shift 2;;
    --model-dir)
      MODEL_DIR=$(abspath "$2"); shift 2;;
    --out-dir)
      OUT_DIR=$(abspath "$2"); shift 2;;
    --residuals-csv)
      RESIDUALS_CSV=$(abspath "$2"); shift 2;;
    --pdp-pairs)
      PDP_PAIRS="$2"; shift 2;;
    --skip-conda)
      SKIP_CONDA="1"; shift 1;;
    -h|--help)
      print_usage; exit 0;;
    *)
      echo "Unknown option: $1" >&2; print_usage; exit 1;;
  esac
done

if [[ -z "$RUN_DIR" || -z "$TARGET" ]]; then
  echo "Error: --run-dir and --target are required." >&2
  print_usage
  exit 1
fi

OUTPUT_IDX=0
if [[ "$TARGET" == "energy_1" ]]; then
  OUTPUT_IDX=0
elif [[ "$TARGET" == "energy_2" ]]; then
  OUTPUT_IDX=1
else
  echo "Error: Invalid target name '$TARGET'. Must be 'energy_1' or 'energy_2'." >&2
  exit 1
fi

# Resolve defaults
SHAP_DIR=${SHAP_DIR:-"$RUN_DIR/shap_results"}
MODEL_DIR=${MODEL_DIR:-"$RUN_DIR/finetuned_model"}
OUT_DIR=${OUT_DIR:-"$RUN_DIR/postscripts-analyses"}
RESIDUALS_CSV=${RESIDUALS_CSV:-"$RUN_DIR/residuals/top_outliers.csv"}

# Establish repository root (parent of this script's directory)
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd -P)
cd "$REPO_ROOT"

mkdir -p "$OUT_DIR"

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

echo "[post-analysis] Repo: $REPO_ROOT"
echo "[post-analysis] Run dir: $RUN_DIR"
echo "[post-analysis] Output dir: $OUT_DIR"

# 1) SHAP beeswarm plots (+ diagnostics CSV from finetune)
make_beeswarm() {
  local ds="$1"
  local out_png="$OUT_DIR/beeswarm_${ds}_target_${TARGET}.png"
  echo "[beeswarm] dataset=${ds} -> $out_png"
  if [[ "$ds" == "finetune" ]]; then
    python scripts/plot_saved_shap.py \
      --shap_dir "$SHAP_DIR" \
      --target "$TARGET" \
      --dataset "$ds" \
      --out "$out_png" \
      --dpi 300 \
      --max_display 15 \
      --title " " \
      --figsize 10 8 \
      --diag_csv "$OUT_DIR/feature_diag_${TARGET}.csv" \
      --log_level INFO | cat
  else
    python scripts/plot_saved_shap.py \
      --shap_dir "$SHAP_DIR" \
      --target "$TARGET" \
      --dataset "$ds" \
      --out "$out_png" \
      --dpi 300 \
      --max_display 15 \
      --title " " \
      --figsize 10 8 \
      --log_level INFO | cat
  fi
}

case "$DATASET" in
  finetune) make_beeswarm finetune;;
  holdout) make_beeswarm holdout;;
  both) make_beeswarm finetune; make_beeswarm holdout;;
  *) echo "Invalid --dataset: $DATASET" >&2; exit 1;;
esac

# 2) 2D PDP pairs using SHAP diagnostics (finetune split) AtomicMass_1
# --features "avg_BoilingPoint,avg_IonizationEnergy,avg_ElectronAffinity,ElectronConfiguration_2_4d,abs_delta_BoilingPoint,abs_delta_MeltingPoint,ElectronConfiguration_2_3d,abs_delta_ElectronAffinity" \
PDP_OUT_DIR="$OUT_DIR/pdp2d"
mkdir -p "$PDP_OUT_DIR"
DIAG_CSV="$OUT_DIR/feature_diag_${TARGET}.csv"
if [[ -f "$DIAG_CSV" ]]; then
  echo "[pdp2d] Using diagnostics: $DIAG_CSV"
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
    --axes_original_units \
    --target_unit eV \
    --inverse_target \
    --show_high_residuals \
    --residual_quantile 0.9 \
    --residual_marker_size 19 \
    --max_residual_points 400 \
    --log_level INFO | cat
else
  echo "[pdp2d] Skipping: diagnostics CSV not found ($DIAG_CSV)."
fi

# 3) Train+Holdout CP combined plot
SERIES0_CSV="$OUT_DIR/train_holdout_series_output_0.csv"
SERIES1_CSV="$OUT_DIR/train_holdout_series_output_1.csv"
SERIES_COMBINED_CSV="$OUT_DIR/train_holdout_series.csv"

echo "[series] Exporting train/holdout series -> $SERIES_COMBINED_CSV"
python - "$RUN_DIR" "$SERIES0_CSV" "$SERIES1_CSV" "$SERIES_COMBINED_CSV" <<'PY'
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

SUMMARY_JSON="$RUN_DIR/conformal_results/conformal_summary.json"
if [[ -f "$SERIES_COMBINED_CSV" ]]; then
  python scripts/plot_train_holdout_cp.py \
    "$SERIES_COMBINED_CSV" \
    --summary-json "$SUMMARY_JSON" \
    --output-dir "$OUT_DIR" | cat
else
  echo "[series] Combined CSV missing; skipping CP plot."
fi

# 4) Parity and residual diagnostics from residuals CSV (if available)
if [[ -f "$RESIDUALS_CSV" ]]; then
  echo "[parity] Using residuals: $RESIDUALS_CSV"
  python scripts/plottings-parity.py \
    --input_csv "$RESIDUALS_CSV" \
    --output_dir "$OUT_DIR" | cat

  echo "[residuals] Using residuals: $RESIDUALS_CSV"
  python scripts/plottings-residual.py \
    --input_csv "$RESIDUALS_CSV" \
    --output_dir "$OUT_DIR" | cat
else
  echo "[residuals] Skipping parity/residual plots: residuals CSV not found at $RESIDUALS_CSV"
fi

echo "[done] Post-analysis complete. Outputs: $OUT_DIR"


