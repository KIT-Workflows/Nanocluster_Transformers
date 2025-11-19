"""Configuration module for the FTTransformer project."""

from .models import settings

# Re-export all settings
ROOT_DIR = settings.paths.root_dir
ENGINE_DIR = settings.paths.engine_dir
LOGS_DIR = settings.paths.logs_dir
ARTIFACTS_DIR = settings.paths.artifacts_dir
DATA_DIR = settings.paths.data_dir
PROCESSED_DATA_DIR = settings.paths.processed_data_dir
EXTRA_FEATURES_DIR = settings.paths.extra_features_dir

# Dask settings
DASK_SCHEDULER_HOST = settings.dask.scheduler_host
DASK_SCHEDULER_PORT = settings.dask.scheduler_port
DASK_DASHBOARD_PORT = settings.dask.dashboard_port
DASK_N_WORKERS = settings.dask.n_workers
DASK_THREADS_PER_WORKER = settings.dask.threads_per_worker
DASK_MEMORY_LIMIT = settings.dask.memory_limit
DASK_SCHEDULER_ADDRESS = settings.dask.get_scheduler_address()
DASK_DASHBOARD_ADDRESS = settings.dask.get_dashboard_address()

# Data file paths
ONEMETAL_FILE = settings.data.onemetal_file
BIMETAL_FILE = settings.data.bimetal_file
PERIODIC_TABLE_FILE = settings.data.periodic_table_file
ONEMETAL_ENRICHED_FILE = settings.data.onemetal_enriched_file
BIMETAL_ENRICHED_FILE = settings.data.bimetal_enriched_file

# Feature & target columns
BASE_FEATURE_COLS = settings.data.base_feature_cols
TARGET_COLS = settings.data.target_cols
PRED_COLS = settings.data.pred_cols
BASE_CAT_COLS = settings.data.base_cat_cols
BASE_CONT_COLS = settings.data.base_cont_cols
# Optional chemistry grouping columns (unordered element pair)
ALLOY_ELEMENT_COLS = settings.data.alloy_element_cols

# Periodic table properties
PROPERTIES_TO_USE = settings.periodic_table.properties_to_use
NUMERIC_PROPS = settings.periodic_table.numeric_props
CAT_PROPS = settings.periodic_table.cat_props
ELECTRON_CONFIG_FEATURES = settings.periodic_table.electron_config_features

# Model & training config
BIMETAL_TEST_SIZE = settings.model.bimetal_test_size
CV_FOLDS = settings.model.cv_folds
ALPHA = settings.model.alpha
MODEL_NAME = settings.model.model_name
LOG_LEVEL = settings.model.log_level

# Database config
OPTUNA_DB = {
    "dialect": settings.database.dialect,
    "driver": settings.database.driver,
    "username": settings.database.username,
    "password": settings.database.password,
    "host": settings.database.host,
    "port": settings.database.port,
    "database": settings.database.database
}

# Get database URL
OPTUNA_URL = settings.database.get_url()

# Hyperparameter configurations
OPTUNA_HP_SEARCH = {
    "cat_embedding_dim": settings.optuna_hp.cat_embedding_dim,
    "n_heads": settings.optuna_hp.n_heads,
    "n_blocks": settings.optuna_hp.n_blocks,
    "d_ff": settings.optuna_hp.d_ff,
    "dropout_rate": settings.optuna_hp.dropout_rate,
    "transformer_activation": settings.optuna_hp.transformer_activation,
    "mlp_hidden_factors": settings.optuna_hp.mlp_hidden_factors,
    "mlp_activation": settings.optuna_hp.mlp_activation,
    "learning_rate": settings.optuna_hp.learning_rate,
    "batch_size": settings.optuna_hp.batch_size,
    "weight_decay": settings.optuna_hp.weight_decay,
    "loss_function": settings.optuna_hp.loss_function
}

PRETRAIN_HP = {
    "cat_embedding_dim": settings.pretrain_hp.cat_embedding_dim,
    "n_heads": settings.pretrain_hp.n_heads,
    "n_blocks": settings.pretrain_hp.n_blocks,
    "d_ff": settings.pretrain_hp.d_ff,
    "dropout_rate": settings.pretrain_hp.dropout_rate,
    "transformer_activation": settings.pretrain_hp.transformer_activation,
    "mlp_hidden_factors": settings.pretrain_hp.mlp_hidden_factors,
    "mlp_activation": settings.pretrain_hp.mlp_activation,
    "learning_rate": settings.pretrain_hp.learning_rate,
    "batch_size": settings.pretrain_hp.batch_size,
    "weight_decay": settings.pretrain_hp.weight_decay,
    "loss_function": settings.pretrain_hp.loss_function
}

FINETUNE_HP = {
    "learning_rate": settings.finetune_hp.learning_rate,
    "dropout_rate": settings.finetune_hp.dropout_rate,
    "batch_size": settings.finetune_hp.batch_size,
    "epochs": settings.finetune_hp.epochs
} 