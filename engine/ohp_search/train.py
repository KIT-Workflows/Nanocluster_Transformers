"""Core training logic for the Feature Tokenizer Transformer model."""

import logging
import threading
import tensorflow as tf
import optuna
from optuna.integration import TFKerasPruningCallback
import random
import numpy as np
import os
import gc
from pathlib import Path
from datetime import datetime
import joblib
from typing import Dict, Any, Tuple, Optional
import pandas as pd
from tensorboard.plugins.hparams import api as hp
import ast

from engine.config import config as cfg
from engine.config.models import settings
from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.data.data_types import TabularData

from .cli import OptunaPretrainArgs
from .exceptions import (
    handle_trial_error,
    log_trial_stats,
    setup_exception_handler,
    retry_on_db_error,
    DataError,
    ModelError
)
from .optuna_utils import (
    get_storage_url,
    setup_study,
    save_study_artifacts,
    setup_tensorboard
)

logger = logging.getLogger(__name__)
setup_exception_handler(logger)  # Set up global exception handler

# Guard Keras model creation/compile in multi-threaded environments
KERAS_BUILD_LOCK = threading.Lock()


class OptunaPruningCallbackSafe(tf.keras.callbacks.Callback):
    """
    Pruning/reporting callback that throttles DB writes and swallows storage errors.
    """
    def __init__(self, trial: optuna.Trial, monitor: str = "val_loss", report_every: int = 5):
        super().__init__()
        self.trial = trial
        self.monitor = monitor
        self.report_every = max(1, int(report_every))

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        logs = logs or {}
        current_score = logs.get(self.monitor)
        if current_score is None:
            return
        if (epoch + 1) % self.report_every != 0:
            return
        try:
            self.trial.report(float(current_score), step=int(epoch))
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        except optuna.exceptions.OptunaError as e:
            # Swallow storage-related errors to avoid killing workers
            logger.warning(f"Optuna reporting error at epoch {epoch}: {e}")

def seed_everything(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Enable deterministic execution where possible
    os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
    os.environ.setdefault('TF_CUDNN_DETERMINISTIC', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    try:
        tf.config.experimental.enable_op_determinism(True)
    except Exception:
        pass
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except Exception:
        pass
    logger.info(f"Seeded everything with seed {seed} (deterministic ops enabled)")


def _sanitize_hparams_for_tensorboard(hparams: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitize hyperparameters for TensorBoard logging.
    Converts lists, tuples, and other non-numeric types to strings.
    """
    sanitized_params = {}
    for key, value in hparams.items():
        if isinstance(value, (list, tuple)):
            sanitized_params[key] = str(value)
        elif not isinstance(value, (int, float, str, bool)):
            sanitized_params[key] = str(value)
        else:
            sanitized_params[key] = value
    return sanitized_params


class OptunaTrainer:
    """Manages the training process for the Feature Tokenizer Transformer model."""
    
    def __init__(
        self,
        args: OptunaPretrainArgs,
        cat_cardinalities: Dict[str, int],
        continuous_dim: int,
        output_dim: int,
        pipeline_data: Optional[Any] = None, # For final model training
    ):
        """Initialize the trainer with command line arguments and data schema."""
        self.args = args
        self.pipeline_data = pipeline_data
        self.cat_cardinalities = cat_cardinalities
        self.continuous_dim = continuous_dim
        self.output_dim = output_dim
        self.hparams = None
        self.metric_val_loss = None

        # Create required directories
        settings.paths.create_directories()

        # Setup paths
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(cfg.LOGS_DIR)
        self.study_log_dir = self.log_dir / args.study_name
        self.study_log_dir.mkdir(exist_ok=True)
        
        # Initialize GPU/CPU settings
        self._setup_gpu()
        
    def _setup_gpu(self):
        """Configure GPU if available, otherwise use CPU."""
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logger.info(f"Enabled memory growth for {len(gpus)} GPU(s).")
            except RuntimeError as e:
                logger.warning(f"Error setting memory growth: {e}. Falling back to CPU.")
                # Disable GPU
                tf.config.set_visible_devices([], 'GPU')
        else:
            logger.info("No GPU devices found. Running on CPU.")
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU mode
    
    def objective(self, trial: optuna.Trial, X_train: Dict, y_train: np.ndarray,
                 X_val: Dict, y_val: np.ndarray) -> float:
        """
        The objective function for Optuna optimization.
        
        Args:
            trial: Current Optuna trial
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            float: The validation loss for this trial
        """
        try:
            logger.info(f"\n--- Starting Optuna Trial: {trial.number} ---")
            
            # Define trial hyperparameters
            trial_hparams = {}
            for param_name, param_config in cfg.OPTUNA_HP_SEARCH.items():
                if param_name in ['learning_rate', 'batch_size', 'weight_decay', 'loss_function']:
                    continue  # Handle these separately
                
                if isinstance(param_config, (list, tuple)):
                    if any(isinstance(i, (list, tuple)) for i in param_config):
                        str_options = [str(i) for i in param_config]
                        choice_str = trial.suggest_categorical(param_name, str_options)
                        trial_hparams[param_name] = ast.literal_eval(choice_str)
                    else:
                        trial_hparams[param_name] = trial.suggest_categorical(param_name, param_config)
                elif isinstance(param_config, dict):
                    if 'log' in param_config:  # For log-uniform distribution
                        trial_hparams[param_name] = trial.suggest_float(
                            param_name, 
                            param_config['min'], 
                            param_config['max'], 
                            log=param_config['log']
                        )
                    elif param_config.get('type') == 'int':  # For integer parameters
                        trial_hparams[param_name] = trial.suggest_int(
                            param_name,
                            param_config['min'],
                            param_config['max']
                        )
                    else:  # For uniform distribution
                        trial_hparams[param_name] = trial.suggest_float(
                            param_name, 
                            param_config['min'], 
                            param_config['max']
                        )

                # Handle learning rate and batch size separately
                learning_rate = trial.suggest_float(
                    "learning_rate",
                    cfg.OPTUNA_HP_SEARCH['learning_rate']['min'],
                    cfg.OPTUNA_HP_SEARCH['learning_rate']['max'],
                    log=cfg.OPTUNA_HP_SEARCH['learning_rate']['log']
                )
                batch_size = trial.suggest_categorical("batch_size", cfg.OPTUNA_HP_SEARCH['batch_size'])
                weight_decay = trial.suggest_float(
                    "weight_decay",
                    cfg.OPTUNA_HP_SEARCH['weight_decay']['min'],
                    cfg.OPTUNA_HP_SEARCH['weight_decay']['max'],
                    log=cfg.OPTUNA_HP_SEARCH['weight_decay']['log']
                )
                loss_function = trial.suggest_categorical("loss_function", cfg.OPTUNA_HP_SEARCH['loss_function'])

            logger.info(f"Trial {trial.number} Hyperparameters: {trial_hparams}")
            logger.info(f"Trial {trial.number} Learning Rate: {learning_rate}, Batch Size: {batch_size}, "
                       f"Weight Decay: {weight_decay}, Loss Function: {loss_function}")

            # Build/compile and train under a lock to avoid TF/Keras thread-safety issues
            with KERAS_BUILD_LOCK:
                tf.keras.backend.clear_session()
                model = FeatureTokenizerTransformer(
                    cat_cardinalities=self.cat_cardinalities,
                    continuous_dim=self.continuous_dim,
                    output_dim=self.output_dim,
                    **trial_hparams
                )
                model.compile(
                    optimizer=tf.keras.optimizers.AdamW(
                        learning_rate=learning_rate,
                        weight_decay=weight_decay
                    ),
                    loss=loss_function,
                    metrics=["mean_absolute_error"]
                )

                # Setup callbacks
                callbacks = [
                    OptunaPruningCallbackSafe(trial, "val_loss", report_every=5),
                    tf.keras.callbacks.EarlyStopping(patience=self.args.patience, restore_best_weights=True),
                ]

                if self.args.tensorboard:
                    # Create a unique log directory for each trial
                    trial_log_dir = self.study_log_dir / "tensorboard_hparams" / f"trial_{trial.number}"
                    trial_log_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Collect hyperparameters for logging
                    hparams_for_tb = _sanitize_hparams_for_tensorboard(trial.params)

                    callbacks.append(tf.keras.callbacks.TensorBoard(
                        log_dir=str(trial_log_dir),
                        histogram_freq=0,
                        profile_batch=0
                    ))
                    logger.info(f"TensorBoard logs for this trial will be saved to: {trial_log_dir}")

                history = model.fit(
                    X_train,
                    y_train,
                    epochs=self.args.epochs,
                    batch_size=batch_size,
                    validation_data=(X_val, y_val),
                    callbacks=callbacks,
                    verbose=self.args.verbose,
                    shuffle=False,
                )
                val_loss = float(min(history.history['val_loss']))

                # --- Save model artifacts for this trial ---
                trial_model_dir = Path(cfg.ARTIFACTS_DIR) / self.args.study_name / "trial_models" / f"trial_{trial.number:06d}"
                try:
                    trial_model_dir.mkdir(parents=True, exist_ok=True)
                    model.save_with_hyperparameters(str(trial_model_dir))
                    logger.info(f"Saved model for trial {trial.number} to: {trial_model_dir}")

                    # Update running best model snapshot if this trial is the new best so far
                    # Note: At this point, study.best_value does NOT yet include current val_loss.
                    # Therefore, compare against the best value *before* this trial.
                    prev_best = trial.study.best_value if len(trial.study.trials) > 0 else None
                    if (prev_best is None) or (val_loss < prev_best):
                        best_model_dir = Path(cfg.ARTIFACTS_DIR) / self.args.study_name / "best_model"
                        # Remove previous best checkpoint if it exists by overwriting directory
                        if best_model_dir.exists():
                            import shutil
                            shutil.rmtree(best_model_dir)
                        shutil.copytree(trial_model_dir, best_model_dir)
                        logger.info(f"Trial {trial.number} is the new best with val_loss={val_loss:.6f}. Updated best_model snapshot at: {best_model_dir}")
                except Exception as e:
                    logger.warning(f"Failed to save model artifacts for trial {trial.number}: {e}")

            # Log hyperparameters and final metric to HParams
            if self.args.tensorboard:
                with tf.summary.create_file_writer(str(trial_log_dir)).as_default():
                    hp.hparams(hparams_for_tb, trial_id=str(trial.number))
                    tf.summary.scalar(self.metric_val_loss, val_loss, step=1)
            
            # Log trial completion
            log_trial_stats(logger, trial.number, {
                "val_loss": val_loss,
                "best_epoch": np.argmin(history.history['val_loss']) + 1,
                "stopped_epoch": len(history.history['val_loss']),
                "hyperparameters": trial.params
            })
            
            return val_loss

        except optuna.exceptions.TrialPruned:
            # Let pruning propagate to Optuna without treating as an error.
            # The 'finally' block will still run for cleanup.
            raise
        except Exception as e:
            # Log the error and let Optuna handle it.
            # The 'finally' block will still run for cleanup.
            return handle_trial_error(logger, trial.number, e)
        finally:
            # --- GUARANTEED CLEANUP ---
            # This block runs ALWAYS, even if the trial is pruned or errors out.
            logger.info(f"--- Finalizing Trial: {trial.number} ---")
            tf.keras.backend.clear_session()
            gc.collect()

    @retry_on_db_error(max_retries=3, delay=1.0)
    def train_final_model(self, study: optuna.Study) -> None:
        """
        Train the final model using the best hyperparameters from the study.
        
        Args:
            study: The completed Optuna study
            
        Raises:
            ModelError: If there are issues during model training
            StorageError: If there are issues saving the model or artifacts
        """
        logger.info("\n--- Training final model with best hyperparameters ---")

        if not self.pipeline_data:
            raise ModelError("Pipeline data not provided for final model training.")

        try:
            # Get best hyperparameters
            best_hp = study.best_params.copy()
            
            # Convert string representations back to tuples/lists
            for param_name, param_value in best_hp.items():
                if isinstance(param_value, str) and (param_value.startswith('(') or param_value.startswith('[')):
                    try:
                        best_hp[param_name] = ast.literal_eval(param_value)
                    except (ValueError, SyntaxError):
                        logger.warning(f"Could not parse hyperparameter '{param_name}' with value '{param_value}'. Keeping as string.")

            best_learning_rate = best_hp.pop("learning_rate")
            best_batch_size = best_hp.pop("batch_size")
            best_weight_decay = best_hp.pop("weight_decay")
            best_loss_function = best_hp.pop("loss_function")

            # Combine train and validation sets
            full_pretrain_df = pd.concat([
                self.pipeline_data.pretraining['train'].X.data,
                self.pipeline_data.pretraining['val'].X.data
            ], axis=0).reset_index(drop=True)

            full_pretrain_y = pd.concat([
                self.pipeline_data.pretraining['train'].y,
                self.pipeline_data.pretraining['val'].y
            ], axis=0).reset_index(drop=True)

            full_pretrain_X = TabularData(
                data=full_pretrain_df,
                cat_cols=self.pipeline_data.pretraining['train'].X.cat_cols,
                cont_cols=self.pipeline_data.pretraining['train'].X.cont_cols
            )

            full_pretrain_X_dict = full_pretrain_X.to_model_input()

            logger.info(f"Full pre-training data shapes: X={full_pretrain_X.shape}, y={full_pretrain_y.shape}")

            # Create and compile the final model
            tf.keras.backend.clear_session()
            final_model = FeatureTokenizerTransformer(
                cat_cardinalities=self.cat_cardinalities,
                continuous_dim=self.continuous_dim,
                output_dim=self.output_dim,
                **best_hp
            )
            final_model.compile(
                optimizer=tf.keras.optimizers.AdamW(
                    learning_rate=best_learning_rate,
                    weight_decay=best_weight_decay
                ),
                loss=best_loss_function
            )

            # Train on the full dataset
            final_model.fit(
                full_pretrain_X_dict,
                full_pretrain_y.to_numpy(),
                epochs=self.args.final_epochs,
                batch_size=best_batch_size,
                verbose=self.args.verbose,
                shuffle=False,
            )

            # Save artifacts
            save_path = cfg.ARTIFACTS_DIR / self.args.study_name / self.args.save_dir
            save_path.mkdir(parents=True, exist_ok=True)
            
            final_model.save_with_hyperparameters(str(save_path))
            logger.info(f"Final pre-trained model saved to: {save_path}")

            # Save the scalers from the pipeline_data object
            joblib.dump(self.pipeline_data.feature_scaler, str(save_path / "feature_scaler.gz"))
            joblib.dump(self.pipeline_data.target_scaler, str(save_path / "target_scaler.gz"))
            logger.info(f"Feature and target scalers saved to: {save_path}")

            # Save study statistics
            save_study_artifacts(study, self.args, save_path)
            
        except Exception as e:
            if isinstance(e, tf.errors.ResourceExhaustedError):
                raise ModelError("Failed to train final model due to resource exhaustion") from e
            else:
                raise ModelError("Failed to train or save final model") from e

    def run(self) -> None:
        """Run the complete training pipeline."""
        # This method is now largely controlled by the main script.
        # It's kept for potential single-machine runs or debugging,
        # but the main distributed logic is in `scripts/optuna-pretrain.py`.
        try:
            # Set random seeds
            seed_everything(self.args.seed)
            
            # Setup TensorBoard if enabled
            self.hparams, self.metric_val_loss = setup_tensorboard(self.args, self.study_log_dir)
            
            # Setup and run Optuna study
            logger.info(f"Starting Optuna study '{self.args.study_name}' with {self.args.n_trials} trials.")
            storage_url = get_storage_url(self.args)
            study = setup_study(self.args, storage_url)
            
            # Log study configuration
            logger.info(f"Storage type: {'Database' if storage_url else 'In-memory'}")
            if storage_url:
                # Log database URL (SQLite has no sensitive info to hide)
                logger.info(f"Database URL: {settings.database.get_safe_url()}")
            
            # DEPRECATED: The optimization logic is now in the main script.
            # This part of the code is no longer called in the distributed flow.
            # You would need to re-implement data loading here for a single-machine run.
            logger.warning("OptunaTrainer.run() was called, but data preparation is no longer part of it."
                           " This method is likely deprecated for distributed runs.")

            # Train final model
            self.train_final_model(study)
            
        except Exception as e:
            logger.error("Training pipeline failed", exc_info=True)
            raise 