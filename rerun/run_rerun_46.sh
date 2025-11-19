#!/bin/bash
set -euo pipefail

# Activate conda env if available
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate optuna_form || true
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HP_JSON="$ROOT_DIR/best_trial_46.json"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$ROOT_DIR/artifacts/runs/rerun_46_${TIMESTAMP}"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$RUN_DIR" "$LOG_DIR"

FULL_EPOCHS=${FULL_EPOCHS:-400}
FINETUNE_EPOCHS=${FINETUNE_EPOCHS:-400}
CV_FOLDS=${CV_FOLDS:-5}
CP_ALPHA=${CP_ALPHA:-0.1}
CP_SCORE=${CP_SCORE:-per_component}
SEED=${SEED:-42}
VERBOSE=${VERBOSE:-1}
DECISION_MODE=${DECISION_MODE:-width_threshold}
WIDTH_THRESHOLD=${WIDTH_THRESHOLD:-5.0}
ENABLE_STAGES=${ENABLE_STAGES:-"post_cp_ood,embedding_analysis,consolidated_report,priority_scoring"}
SKIP_STAGES=${SKIP_STAGES:-""}

# Post-CP OOD / XAI parameters (align with submit_pipeline.sh defaults)
POST_CP_OOD_RARE_CAT_THRESH=${POST_CP_OOD_RARE_CAT_THRESH:-0.1}
POST_CP_OOD_Q_LOW=${POST_CP_OOD_Q_LOW:-0.2}
POST_CP_OOD_Q_HIGH=${POST_CP_OOD_Q_HIGH:-0.8}
KNN_NEIGHBORS=${KNN_NEIGHBORS:-10}
# JSON string; keep quotes intact
PRIORITY_WEIGHTS=${PRIORITY_WEIGHTS:-'{"width_z": 1.0, "ood_decile": 0.5, "neighbor_distance_z": 0.5}'}

export TF_NUM_INTRAOP_THREADS=${TF_NUM_INTRAOP_THREADS:-1}
export TF_NUM_INTEROP_THREADS=${TF_NUM_INTEROP_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

CMD=(
  python -m engine.pipeline.pipeline_launcher \
    --hparams_json "$HP_JSON" \
    --run_dir "$RUN_DIR" \
    --full_epochs "$FULL_EPOCHS" \
    --finetune_epochs "$FINETUNE_EPOCHS" \
    --cv_folds "$CV_FOLDS" \
    --cp_alpha "$CP_ALPHA" \
    --cp_score "$CP_SCORE" \
    --decision_mode "$DECISION_MODE" \
    --width_threshold "$WIDTH_THRESHOLD" \
    --post-cp-ood-rare-cat-thresh "$POST_CP_OOD_RARE_CAT_THRESH" \
    --post-cp-ood-q-low "$POST_CP_OOD_Q_LOW" \
    --post-cp-ood-q-high "$POST_CP_OOD_Q_HIGH" \
    --knn-neighbors "$KNN_NEIGHBORS" \
    --priority-weights "$PRIORITY_WEIGHTS" \
    --seed "$SEED" \
    --verbose "$VERBOSE"
)

if [[ -n "$ENABLE_STAGES" ]]; then
  CMD+=(--enable "$ENABLE_STAGES")
fi
if [[ -n "$SKIP_STAGES" ]]; then
  CMD+=(--skip "$SKIP_STAGES")
fi

echo "Running: ${CMD[*]}" | tee "$LOG_DIR/rerun_46_${TIMESTAMP}.log"
"${CMD[@]}" 2>&1 | tee -a "$LOG_DIR/rerun_46_${TIMESTAMP}.log"

# Save invocation metadata
cat > "$RUN_DIR/rerun_meta.json" <<META
{
  "hparams_json": "$HP_JSON",
  "timestamp": "$TIMESTAMP",
  "full_epochs": $FULL_EPOCHS,
  "finetune_epochs": $FINETUNE_EPOCHS,
  "cv_folds": $CV_FOLDS,
  "cp_alpha": $CP_ALPHA,
  "cp_score": "$CP_SCORE",
  "seed": $SEED,
  "verbose": $VERBOSE,
  "enable_stages": "$ENABLE_STAGES",
  "skip_stages": "$SKIP_STAGES"
}
META

echo "Run artifacts in: $RUN_DIR"
