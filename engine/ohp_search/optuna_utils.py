"""Utilities for managing Optuna studies and trials."""

import os
from typing import Optional, Tuple, List
from sqlalchemy.exc import OperationalError
import sqlite3
import optuna
from pathlib import Path
import tensorflow as tf
from datetime import datetime
import json
from tensorboard.plugins.hparams import api as hp

from engine.config import config as cfg
from .cli import OptunaPretrainArgs
from .exceptions import StorageError

import logging
logger = logging.getLogger(__name__)


def get_storage_url(args: OptunaPretrainArgs) -> Optional[str]:
    """
    Get the storage URL for Optuna, with fallbacks and environment variable support.
    Also modifies study name if using in-memory storage.
    
    Args:
        args: Command line arguments
        
    Returns:
        Optional[str]: The storage URL or None for in-memory storage
    """
    if args.no_db:
        args.study_name = f"{args.study_name}_no_db"  # Append no_db to study name
        return None  # Use in-memory storage
        
    # Priority: 1. Command line argument, 2. Environment variable, 3. Config file
    storage_url = args.db_url or os.getenv("OPTUNA_DB_URL") or cfg.OPTUNA_URL
    
    # Ensure SQLite database directory exists
    if storage_url and storage_url.startswith("sqlite:///"):
        db_path = Path(storage_url.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    
    return storage_url


def setup_study(args: OptunaPretrainArgs, storage_url: Optional[str]) -> optuna.Study:
    """
    Set up the Optuna study with error handling for database connections.
    
    Args:
        args: Command line arguments
        storage_url: The storage URL for the study
        
    Returns:
        optuna.Study: The created or loaded study
        
    Raises:
        StorageError: If database connection fails and no-db fallback is disabled
    """
    logger.info(f"Setting up Optuna study '{args.study_name}'")
    
    if storage_url:
        logger.info("Using database storage")
        try:
            # Configure RDB storage with heartbeats if requested
            storage = storage_url
            if hasattr(args, "heartbeat_interval") and args.heartbeat_interval and args.heartbeat_interval > 0:
                storage = optuna.storages.RDBStorage(
                    url=storage_url,
                    heartbeat_interval=args.heartbeat_interval,
                    grace_period=args.heartbeat_grace_period,
                )

            study = optuna.create_study(
                study_name=args.study_name,
                storage=storage,
                direction="minimize",
                pruner=optuna.pruners.MedianPruner(n_warmup_steps=args.n_warmup_steps),
                load_if_exists=True  # Allow resuming existing studies
            )
            logger.info("Successfully connected to database")
            return study
        except OperationalError as e:
            logger.error(f"Failed to connect to database: {e}")
            if not args.no_db:
                logger.warning("Falling back to in-memory storage")
                return setup_study(args, None)
            raise StorageError("Failed to connect to database and no-db fallback is disabled") from e
    else:
        logger.info("Using in-memory storage")
        return optuna.create_study(
            study_name=args.study_name,
            direction="minimize",
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=args.n_warmup_steps)
        )


def save_study_artifacts(study: optuna.Study, args: OptunaPretrainArgs, save_path: Path) -> None:
    """
    Save study statistics and artifacts.
    
    Args:
        study: The completed Optuna study
        args: Command line arguments
        save_path: Path where artifacts should be saved
    """
    # Save study statistics
    study_stats = {
        'best_trial_number': study.best_trial.number,
        'best_value': study.best_value,
        'best_params': study.best_params,
        'n_trials': len(study.trials),
        'study_name': args.study_name,
        'timestamp': datetime.now().isoformat()
    }
    
    # Ensure directory exists
    save_path.mkdir(parents=True, exist_ok=True)
    
    with open(save_path / 'study_stats.json', 'w') as f:
        json.dump(study_stats, f, indent=4)
    logger.info(f"Study statistics saved to: {save_path / 'study_stats.json'}")


def setup_tensorboard(args: OptunaPretrainArgs, study_log_dir: Path) -> Tuple[List[hp.HParam], str]:
    """
    Configure TensorBoard for hyperparameter tracking.
    
    Args:
        args: Command line arguments
        study_log_dir: Directory for study logs
        
    Returns:
        tuple: HPARAMS list and metrics for TensorBoard
    """
    if not args.tensorboard:
        return [], None
        
    # Use study name in tensorboard directory
    hparams_log_dir = study_log_dir / "tensorboard_hparams"
    
    # Define HParams
    HPARAMS = []
    hp_search_space = cfg.OPTUNA_HP_SEARCH
    
    for p, config in hp_search_space.items():
        if isinstance(config, (list, tuple)):
            # Handle nested structures by converting to strings for TensorBoard
            if any(isinstance(item, (list, tuple)) for item in config):
                # Convert nested tuples/lists to string representations
                string_options = [str(item) for item in config]
                HPARAMS.append(hp.HParam(p, hp.Discrete(string_options)))
            else:
                # Simple list/tuple of primitives
                config_list = list(config)
                HPARAMS.append(hp.HParam(p, hp.Discrete(config_list)))
        elif isinstance(config, dict):
            if 'log' in config or config.get('type') != 'int':
                HPARAMS.append(hp.HParam(p, hp.RealInterval(config['min'], config['max'])))
            else:
                HPARAMS.append(hp.HParam(p, hp.IntInterval(config['min'], config['max'])))
    
    # Define Metric
    METRIC_VAL_LOSS = 'val_loss'
    
    # Configure HParams dashboard
    with tf.summary.create_file_writer(str(hparams_log_dir)).as_default():
        hp.hparams_config(
            hparams=HPARAMS,
            metrics=[hp.Metric(METRIC_VAL_LOSS, display_name='Validation Loss')],
        )
    logger.info(f"TensorBoard HParams configured. Log directory: {hparams_log_dir}")
    
    return HPARAMS, METRIC_VAL_LOSS 


def mark_trials_without_end_as_failed(study: optuna.Study, status_dir: Path) -> int:
    """
    Mark trials that are in RUNNING state but have no end marker as FAILED.

    Returns the number of trials marked failed.
    """
    try:
        from optuna.trial import TrialState
    except Exception:
        return 0

    def _parse_trial_ids(pattern: str) -> set:
        ids = set()
        for p in status_dir.glob(pattern):
            name = p.name
            try:
                core = name.split(".")[0]
                tid = int(core.replace("trial_", ""))
                ids.add(tid)
            except Exception:
                continue
        return ids

    started_ids = _parse_trial_ids("trial_*.start.json")
    ended_ids = _parse_trial_ids("trial_*.end.json")
    missing_end = started_ids - ended_ids

    if not missing_end:
        return 0

    marked = 0
    for t in study.get_trials(deepcopy=False):
        try:
            if t.state == TrialState.RUNNING and t.number in missing_end:
                trial_id = getattr(t, "trial_id", getattr(t, "_trial_id", None))
                if trial_id is None:
                    continue
                study._storage.set_trial_state(trial_id, TrialState.FAIL)
                try:
                    study._storage.set_trial_system_attr(trial_id, "cleanup_marked_failed", True)
                except Exception:
                    pass
                marked += 1
        except Exception:
            continue
    if marked:
        logger.warning(f"Marked {marked} RUNNING trials as FAILED due to missing end markers.")
    return marked