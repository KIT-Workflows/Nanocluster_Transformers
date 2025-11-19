"""Command line interface for the optuna pre-training script."""

import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class OptunaPretrainArgs:
    """Arguments for the optuna pre-training script."""
    # Optuna study parameters
    n_trials: int
    study_name: str
    timeout: int
    n_warmup_steps: int
    
    # Database configuration
    db_url: Optional[str]
    no_db: bool
    db_timeout: int
    
    # Training parameters
    epochs: int
    patience: int
    final_epochs: int
    verbose: int
    
    # Reproducibility
    seed: int
    
    # Data parameters
    use_enriched_cache: bool
    
    # Model save parameters
    save_dir: str
    
    # TensorBoard logging
    tensorboard: bool
    
    # NEW: Dask parallelism control
    n_jobs: int
    
    # Heartbeat configuration for Optuna RDB storage
    heartbeat_interval: int
    heartbeat_grace_period: int


def parse_optuna_pretrain_args() -> OptunaPretrainArgs:
    """Parse command line arguments for the optuna pre-training script."""
    parser = argparse.ArgumentParser(description="Optuna hyperparameter optimization for pre-training")
    
    # Optuna study parameters
    parser.add_argument("--n-trials", type=int, default=50, 
                       help="Number of hyperparameter combinations to test")
    parser.add_argument("--study-name", type=str, default="ft_transformer_pretrain",
                       help="Name of the Optuna study")
    parser.add_argument("--timeout", type=int, default=3600,
                       help="Timeout for the study in seconds")
    parser.add_argument("--n-warmup-steps", type=int, default=10,
                       help="Number of warmup steps for MedianPruner")
    
    # Database configuration
    parser.add_argument("--db-url", type=str, default=None,
                       help="Database URL for Optuna storage. If not provided, uses URL from config.")
    parser.add_argument("--no-db", action="store_true",
                       help="Use in-memory storage instead of database")
    parser.add_argument("--db-timeout", type=int, default=30,
                       help="Database connection timeout in seconds")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of epochs for training")
    parser.add_argument("--patience", type=int, default=15,
                       help="Patience for early stopping")
    parser.add_argument("--final-epochs", type=int, default=100,
                       help="Number of epochs for final model training")
    parser.add_argument("--verbose", type=int, default=1,
                       help="Verbosity level for training")
    
    # Reproducibility
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility.")

    # Data parameters
    parser.add_argument('--no-cache', dest='use_enriched_cache', action='store_false',
                        help="Disable the use of enriched cache for dataset creation")
    parser.set_defaults(use_enriched_cache=True)
    
    # Model save parameters
    parser.add_argument("--save-dir", type=str, default="pretrained_model_optimized",
                       help="Directory name to save the final model (relative to ARTIFACTS_DIR)")
    
    # TensorBoard logging
    parser.add_argument('--no-tensorboard', dest='tensorboard', action='store_false',
                        help="Disable TensorBoard logging for each trial.")
    parser.set_defaults(tensorboard=True)
    
    # NEW: Dask parallelism control
    parser.add_argument("--n-jobs", type=int, default=-1,
                          help="Number of parallel jobs for Optuna. -1 means use all available Dask workers.")

    # Heartbeat configuration (marks stale RUNNING trials as FAILED)
    parser.add_argument("--heartbeat-interval", type=int, default=60,
                        help="Optuna storage heartbeat interval in seconds (0 disables heartbeats)")
    parser.add_argument("--heartbeat-grace-period", type=int, default=300,
                        help="Seconds to wait before marking a stale trial as FAILED")

    args = parser.parse_args()
    return OptunaPretrainArgs(
        n_trials=args.n_trials,
        study_name=args.study_name,
        timeout=args.timeout,
        n_warmup_steps=args.n_warmup_steps,
        db_url=args.db_url,
        no_db=args.no_db,
        db_timeout=args.db_timeout,
        epochs=args.epochs,
        patience=args.patience,
        final_epochs=args.final_epochs,
        verbose=args.verbose,
        seed=args.seed,
        use_enriched_cache=args.use_enriched_cache,
        save_dir=args.save_dir,
        tensorboard=args.tensorboard,
        n_jobs=args.n_jobs,
        heartbeat_interval=args.heartbeat_interval,
        heartbeat_grace_period=args.heartbeat_grace_period
    ) 