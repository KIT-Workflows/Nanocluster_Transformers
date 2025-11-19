"""Main entry point for Optuna hyperparameter optimization."""

import sys
from pathlib import Path
import logging
from datetime import datetime
import json
import os
import socket
import time
import numpy as np

# Add the project root to the Python path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from dask.distributed import Client, get_client
from engine.ohp_search import parse_optuna_pretrain_args, OptunaTrainer
from engine.logmaker import setup_logger
from engine.config import config as cfg
from engine.data.datasets_creation_dask import create_datasets_dask

# NEW: use SQLAlchemy to validate storage URLs
from sqlalchemy import create_engine, text

# NEW: For typing hints
from engine.ohp_search.cli import OptunaPretrainArgs
import optuna


def ensure_db_connectivity(storage_url: str, connect_timeout: int = 30) -> None:
    """Fail fast if the Optuna DB is unreachable (supports SQLAlchemy URLs)."""
    try:
        engine = create_engine(
            storage_url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": connect_timeout} if storage_url.startswith("postgresql") else {},
        )
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as e:
        raise RuntimeError(
            f"Cannot connect to Optuna DB at {storage_url}. Set OPTUNA_DB_URL or pass --db-url with a reachable host."
        ) from e


def objective_wrapper(
    trial: optuna.Trial,
    args: OptunaPretrainArgs,
    data_info: dict,
    cat_cardinalities: dict,
    continuous_dim: int,
    output_dim: int,
) -> float:
    """
    A self-contained wrapper for the objective function.
    This function is sent to each Dask worker. It ensures that the trainer
    and data are instantiated *on the worker* for maximum isolation.
    """
    # Local imports to avoid serialization issues
    from engine.ohp_search.train import seed_everything, OptunaTrainer
    
    # Resolve any Dask Futures to concrete values (driver currently executes trials)
    try:
        client = get_client()
        data_paths = client.gather(data_info)
    except Exception:
        # Fallback if no active client in this context
        data_paths = data_info

    # Status tracking directory (shared filesystem)
    status_dir = Path(data_paths.get("status_dir", str(Path(cfg.ARTIFACTS_DIR) / "trial_status")))
    status_dir.mkdir(parents=True, exist_ok=True)

    # Helper for atomic JSON writes
    def _atomic_write_json(path: Path, payload: dict) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)

    # Gather worker/process info
    worker_info = {}
    try:
        from dask.distributed import get_worker
        w = get_worker()
        worker_info = {
            "name": getattr(w, "name", None),
            "address": getattr(w, "address", None),
            "nthreads": getattr(w, "nthreads", None),
            "memory_limit_bytes": getattr(w, "memory_limit", None),
        }
    except Exception:
        worker_info = {}

    proc_info = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
    }

    # Write START marker before heavy work
    start_time = time.time()
    start_rec = {
        "trial_number": int(trial.number),
        "event": "start",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "worker": worker_info,
        "process": proc_info,
        "study_name": args.study_name,
    }
    start_path = status_dir / f"trial_{trial.number:06d}.start.json"
    _atomic_write_json(start_path, start_rec)

    # Record metadata in Optuna for easier lookup
    try:
        trial.set_user_attr("worker", worker_info)
        trial.set_user_attr("process", proc_info)
        trial.set_user_attr("status_marker", str(start_path))
        trial.set_user_attr("trial_status", "started")
    except Exception:
        pass

    # Load arrays using memory-mapped mode to avoid copying large datasets per worker
    def _load_x(paths: dict) -> dict:
        return {
            "categorical": np.load(paths["categorical"], mmap_mode="r"),
            "continuous": np.load(paths["continuous"], mmap_mode="r"),
        }

    X_train = _load_x(data_paths["x_train"]) 
    y_train = np.load(data_paths["y_train"], mmap_mode="r")
    X_val = _load_x(data_paths["x_val"]) 
    y_val = np.load(data_paths["y_val"], mmap_mode="r")
    
    # Each worker gets its own trainer instance, initialized with CONCRETE schema info
    trainer = OptunaTrainer(
        args=args,
        cat_cardinalities=cat_cardinalities,
        continuous_dim=continuous_dim,
        output_dim=output_dim
    )
    
    # Ensure different RNG streams across workers for this trial
    # Use trial.number for a unique, deterministic seed per trial
    seed_everything(args.seed + trial.number)

    # Execute the actual objective logic with the data already in memory
    try:
        result = trainer.objective(trial, X_train, y_train, X_val, y_val)
        end_status = "completed"
        return result
    except optuna.TrialPruned:
        end_status = "pruned"
        raise
    except Exception:
        end_status = "failed"
        raise
    finally:
        # Write END marker if we are still alive (won't run if OS OOM killed the process)
        try:
            end_time = time.time()
            end_rec = {
                "trial_number": int(trial.number),
                "event": "end",
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "duration_sec": round(end_time - start_time, 3),
                "status": end_status,
            }
            end_path = status_dir / f"trial_{trial.number:06d}.end.json"
            _atomic_write_json(end_path, end_rec)
            try:
                trial.set_user_attr("trial_status", end_status)
                trial.set_user_attr("end_marker", str(end_path))
            except Exception:
                pass
        except Exception:
            pass


def worker_optimize(
    args: OptunaPretrainArgs,
    data_info: dict,
    cat_cardinalities: dict,
    continuous_dim: int,
    output_dim: int,
    storage_url: str,
    trial_budget: int,
    seed_offset: int,
) -> None:
    """
    Run a chunk of trials on a Dask worker process with n_jobs=1 to ensure Keras safety.
    """
    # Local imports to avoid serialization issues
    import optuna
    import time

    if trial_budget <= 0:
        return

    # Load the shared study via RDB storage (do NOT create here to avoid race)
    # Retry briefly in case the driver has just created it and commit is pending
    last_err = None
    for _ in range(10):
        try:
            study = optuna.load_study(study_name=args.study_name, storage=storage_url)
            break
        except optuna.exceptions.NoSuchStudyError as e:
            last_err = e
            time.sleep(0.5)
    else:
        raise last_err

    # Optimize sequentially on this worker (n_jobs=1)
    study.optimize(
        lambda trial: objective_wrapper(
            trial,
            args,
            data_info,
            cat_cardinalities,
            continuous_dim,
            output_dim,
        ),
        n_trials=trial_budget,
        n_jobs=1,
    )


def main():
    """Main entry point for the script."""
    args = parse_optuna_pretrain_args()
    
    # Set up logging to file and console
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = Path(cfg.LOGS_DIR) / f"{args.study_name}_{timestamp}.log"
    setup_logger(log_level="INFO", log_file=log_file_path)

    # Get a logger for this script
    logger = logging.getLogger(__name__)
    logger.info(f"Starting Optuna study: {args.study_name}")
    logger.info(f"Number of trials: {args.n_trials}")
    logger.info(f"Parallelism (n_jobs): {args.n_jobs}")

    logger.info("Connecting to external Dask scheduler...")
    client = Client(cfg.DASK_SCHEDULER_ADDRESS)
    logger.info(f"Connected to Dask scheduler: {client}")
    logger.info(f"Dask dashboard link: {client.dashboard_link}")
    
    # --- NEW: Load, process, and persist data ONCE from the driver ---
    logger.info("Preparing data and creating memory-mapped arrays for workers...")
    pipeline_data = create_datasets_dask(use_enriched_cache=args.use_enriched_cache)

    # Extract data needed for pre-training trials
    pretrain_train_data = pipeline_data.pretraining['train']
    pretrain_val_data = pipeline_data.pretraining['val']

    X_train_np = pretrain_train_data.X.to_model_input()
    y_train_np = pretrain_train_data.y.to_numpy()
    X_val_np = pretrain_val_data.X.to_model_input()
    y_val_np = pretrain_val_data.y.to_numpy()

    # Extract metadata to be passed directly (they are small)
    cat_cardinalities = pipeline_data.cat_cardinalities
    continuous_dim = pretrain_train_data.X.continuous_dim
    output_dim = y_train_np.shape[1]

    # Persist arrays as .npy on disk and scatter only file paths to workers.
    # Prefer node-local scratch to avoid NFS I/O bottlenecks.
    cache_base = os.environ.get("JOB_LOCAL_CACHE_DIR") or os.environ.get("TMPDIR")
    if cache_base:
        cache_dir = Path(cache_base) / "mmap_cache" / f"{args.study_name}_{timestamp}"
    else:
        cache_dir = Path(cfg.ARTIFACTS_DIR) / "mmap_cache" / f"{args.study_name}_{timestamp}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _save_array(path: Path, arr: np.ndarray) -> str:
        np.save(path, arr)
        return str(path)

    x_train_cat_path = cache_dir / "X_train_categorical.npy"
    x_train_cont_path = cache_dir / "X_train_continuous.npy"
    x_val_cat_path = cache_dir / "X_val_categorical.npy"
    x_val_cont_path = cache_dir / "X_val_continuous.npy"
    y_train_path = cache_dir / "y_train.npy"
    y_val_path = cache_dir / "y_val.npy"

    # Directory where workers will also write per-trial status markers
    status_dir = cache_dir / "trial_status"
    status_dir.mkdir(parents=True, exist_ok=True)

    data_paths = {
        "x_train": {
            "categorical": _save_array(x_train_cat_path, X_train_np["categorical"]),
            "continuous": _save_array(x_train_cont_path, X_train_np["continuous"]),
        },
        "x_val": {
            "categorical": _save_array(x_val_cat_path, X_val_np["categorical"]),
            "continuous": _save_array(x_val_cont_path, X_val_np["continuous"]),
        },
        "y_train": _save_array(y_train_path, y_train_np),
        "y_val": _save_array(y_val_path, y_val_np),
        "status_dir": str(status_dir),
    }

    data_info = client.scatter(data_paths, broadcast=True)
    logger.info("Scattered dataset file paths to all workers (memory-mapped loading on workers).")

    # Ensure a shared RDB storage is configured for distributed optimization
    from engine.ohp_search.optuna_utils import get_storage_url, setup_study
    storage_url = get_storage_url(args)
    if not storage_url:
        raise RuntimeError(
            "Distributed trials require a database storage. Provide --db-url or configure OPTUNA_DB_URL."
        )

    # Validate DB connectivity on the driver before scheduling trials
    ensure_db_connectivity(storage_url, args.db_timeout)

    # Create or load the study on the driver ONLY (single creator to avoid race)
    study = setup_study(args, storage_url)
    logger.info(f"Study '{study.study_name}' loaded successfully. Number of existing trials: {len(study.trials)}")

    # ---- NEW: Distribute trials across Dask workers as separate processes ----
    # We split the global trial budget across args.n_jobs worker tasks,
    # each running sequential trials with n_jobs=1 (Keras-safe).
    num_workers = max(1, int(args.n_jobs))
    base = args.n_trials // num_workers
    rem = args.n_trials % num_workers
    budgets = [base + (1 if i < rem else 0) for i in range(num_workers)]
    budgets = [b for b in budgets if b > 0]

    logger.info(
        f"Scheduling {len(budgets)} worker tasks over Dask with budgets: {budgets} (total {sum(budgets)})"
    )

    futures = [
        client.submit(
            worker_optimize,
            args,
            data_info,
            cat_cardinalities,
            continuous_dim,
            output_dim,
            storage_url,
            trial_budget,
            i,
            pure=False,
        )
        for i, trial_budget in enumerate(budgets)
    ]

    all_ok = True
    try:
        client.gather(futures)
        logger.info("All distributed trials completed.")
    except Exception as e:
        all_ok = False
        logger.error(f"At least one worker task failed or was killed: {e}", exc_info=True)
    finally:
        # Scan for trials that started but never wrote an end marker (likely OOM/kill)
        try:
            status_dir = cache_dir / "trial_status"
            def _parse_trial_ids(pattern: str) -> set:
                ids = set()
                for p in status_dir.glob(pattern):
                    name = p.name  # e.g., trial_000123.start.json
                    try:
                        core = name.split(".")[0]  # trial_000123
                        tid = int(core.replace("trial_", ""))
                        ids.add(tid)
                    except Exception:
                        continue
                return ids
            started_ids = _parse_trial_ids("trial_*.start.json")
            ended_ids = _parse_trial_ids("trial_*.end.json")
            missing_end = sorted(t for t in started_ids if t not in ended_ids)
            if missing_end:
                logger.warning(f"Trials suspected of abrupt termination (no end marker): {missing_end}")
                summary_path = status_dir / "status_summary.json"
                with open(summary_path, "w") as f:
                    json.dump({"suspected_aborted_trials": missing_end}, f, indent=2)
                logger.warning(f"Wrote trial status summary to: {summary_path}")
                # Actively mark them FAILED in the DB so the study is clean on resume
                try:
                    from engine.ohp_search.optuna_utils import mark_trials_without_end_as_failed
                    marked = mark_trials_without_end_as_failed(study, status_dir)
                    logger.warning(f"Marked {marked} RUNNING trials as FAILED due to missing end markers.")
                except Exception as _e:
                    logger.warning(f"Failed to mark missing-end trials as FAILED: {_e}")
        except Exception:
            pass

    if all_ok:
        # Log best value and parameters for convenience
        logger.info(f"Best trial number: {study.best_trial.number}")
        logger.info(f"Best validation loss: {study.best_value}")
        logger.info("Best hyperparameters:")
        for k, v in study.best_params.items():
            logger.info(f"  - {k}: {v}")

    # Train the final model once on the full pretraining set using the best params
    # This needs its own trainer instance to avoid any state from the optimization phase.
    if all_ok:
        logger.info("Initializing trainer for final model...")
        final_trainer = OptunaTrainer(
            args=args,
            cat_cardinalities=pipeline_data.cat_cardinalities,
            continuous_dim=pipeline_data.pretraining['train'].X.continuous_dim,
            output_dim=pipeline_data.pretraining['train'].y.shape[1],
            pipeline_data=pipeline_data # Pass full data for final training
        )
        final_trainer.train_final_model(study)
        logger.info("Final model training and saving completed.")

    # Exit non-zero if any distributed task failed so SLURM sees the failure
    if not all_ok:
        logger.error("Exiting with non-zero code due to distributed worker failures.")
        sys.exit(1)


if __name__ == "__main__":
    main()
