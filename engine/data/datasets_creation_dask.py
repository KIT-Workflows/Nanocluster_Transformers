# engine/data/datasets_creation_dask.py
import logging
from pathlib import Path
import dask.dataframe as dd
from dask import compute
from dask.distributed import performance_report
from dask.diagnostics import ProgressBar
from sklearn.preprocessing import RobustScaler
import pandas as pd
from sklearn.model_selection import train_test_split

# local imports remain the same
from .feature_engineering import enrich_data
from ..config import config as cfg
from .data_types import TrainingPipelineData, TabularData, PretrainingData, FinetuningData, HoldoutData

logger = logging.getLogger(__name__)

def preprocess_data(
    df: pd.DataFrame,
    feature_cols: list,
    cont_cols: list,
    cat_cols: list,
    target_cols: list,
    feature_scaler: RobustScaler,
    target_scaler: RobustScaler,
):
    """
    Preprocesses data: separates features and scales them.
    This function encapsulates the repetitive logic for transforming data.

    Args:
        df (pd.DataFrame): The dataframe to process.
        feature_cols (list): All feature columns.
        cont_cols (list): Continuous feature columns to scale.
        cat_cols (list): Categorical feature columns.
        target_cols (list): The target columns.
        feature_scaler (RobustScaler): Scaler for continuous input features.
        target_scaler (RobustScaler): Scaler for target features.
    Returns:
        A dictionary containing the processed data.
    """
    logger.debug(f"Starting data preprocessing")

    # Ensure consistent column ordering
    df_ordered = df[feature_cols + target_cols]

    # Separate features and targets
    X_cat_df = df_ordered[cat_cols].reset_index(drop=True)
    X_cont_df = df_ordered[cont_cols].reset_index(drop=True)
    y = df_ordered[target_cols].reset_index(drop=True)

    y_unscaled = y.copy()

    # Scale continuous features and targets
    logger.info("Fitting and transforming with scalers")
    X_cont_scaled = feature_scaler.fit_transform(X_cont_df)
    y_scaled = target_scaler.fit_transform(y)

    X_cont_scaled_df = pd.DataFrame(X_cont_scaled, columns=cont_cols)
    y_scaled_df = pd.DataFrame(y_scaled, columns=target_cols)

    # Recombine categorical and scaled continuous features
    X_processed = pd.concat([X_cat_df, X_cont_scaled_df], axis=1)
    logger.debug(f"Processed features shape: {X_processed.shape}")

    # Store results in a dictionary for clarity
    processed_data = {
        'X': TabularData(
            data=X_processed,
            cat_cols=cat_cols,
            cont_cols=cont_cols
        ),
        'y': y_scaled_df,
        'y_unscaled': y_unscaled
    }
    return processed_data

# 1) Parallel CSV load
def load_data_dd(csv_path: Path) -> dd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    logger.info(f"Reading {csv_path} via Dask")
    return dd.read_csv(csv_path)               # each file-chunk becomes a partition

# 2) Partition-wise feature engineering
def enrich_dd(df_dd: dd.DataFrame) -> dd.DataFrame:
    """
    Apply existing `enrich_data(pd.DataFrame) -> pd.DataFrame`
    to each partition in parallel.
    """
    meta = enrich_data(df_dd.head())           # schema for Dask
    return df_dd.map_partitions(enrich_data, meta=meta)

# 3) Driver function (hugely simplified)
def create_datasets_dask(use_enriched_cache: bool = False) -> TrainingPipelineData:
    with performance_report(filename="dask-report.html"):
        with ProgressBar():                        # nice progress bars
            onemetal_dd  = enrich_dd(load_data_dd(cfg.ONEMETAL_FILE))
            bimetal_dd   = enrich_dd(load_data_dd(cfg.BIMETAL_FILE))

            # Bring into memory *once* just before scikit-learn steps
            onemetal_df, bimetal_df = compute(onemetal_dd, bimetal_dd)

    # ---- from here down you can reuse your existing pandas code ----
    # e.g. split, RobustScaler, preprocess_data, etc.
    # (If your data no longer fits in one node's RAM, switch to dask-ml’s RobustScaler)
    
    CAT_COLS = cfg.BASE_CAT_COLS + [f'{prop}_1' for prop in cfg.CAT_PROPS] + [f'{prop}_2' for prop in cfg.CAT_PROPS]
    
    # Continuous columns
    NEW_CONT_COLS = []
    for prop in cfg.NUMERIC_PROPS:
        NEW_CONT_COLS.extend([f'abs_delta_{prop}', f'avg_{prop}'])
    
    # Keep same_ features for all categorical properties
    for prop in cfg.CAT_PROPS:
        NEW_CONT_COLS.append(f'same_{prop}')

    # Add electron configuration numerical features
    for feature in cfg.ELECTRON_CONFIG_FEATURES:
        # Base features
        NEW_CONT_COLS.extend([
            f'ElectronConfiguration_1_{feature}',
            f'ElectronConfiguration_2_{feature}'
        ])
        # Derived features
        NEW_CONT_COLS.extend([
            f'abs_delta_electron_{feature}',
            f'avg_electron_{feature}'
        ])
        
    CONT_COLS = cfg.BASE_CONT_COLS + NEW_CONT_COLS
    
    # All feature columns including original electron configurations
    FEATURE_COLS = CAT_COLS + CONT_COLS
    
    # --- 3. Encode Categorical Features & Calculate Cardinalities ---
    logger.info("\n--- Encoding categorical features and calculating cardinalities ---")
    cat_cardinalities = {}

    for col in CAT_COLS:
        # Combine the column from both dataframes to ensure all possible values are included
        combined_series = pd.concat([onemetal_df[col], bimetal_df[col]], ignore_index=True)
        
        # Convert to pandas 'category' dtype. This finds unique values and creates a mapping.
        combined_cat = combined_series.astype('category')
        
        # Get the sorted list of unique categories, which defines the mapping.
        categories = combined_cat.cat.categories
        
        # The number of unique categories is the cardinality for the embedding layer.
        cat_cardinalities[col] = len(categories)
        
        # Create a categorical dtype with the fixed categories to ensure consistent encoding.
        cat_type = pd.CategoricalDtype(categories=categories, ordered=True)
        
        # Apply the mapping to transform original values into zero-indexed integer codes.
        onemetal_df[col] = onemetal_df[col].astype(cat_type).cat.codes
        bimetal_df[col] = bimetal_df[col].astype(cat_type).cat.codes
        
        logger.debug(f"Encoded column '{col}' with {cat_cardinalities[col]} categories.")

    logger.info(f"Calculated cardinalities: {cat_cardinalities}")

    # 4. Split Bimetal Data for CV+ and External Test
    logger.info("\n3. Splitting bimetal data into modeling pool and external test set...")
    
    bimetal_modeling_pool_df, bimetal_external_test_df = train_test_split(
        bimetal_df, test_size=cfg.BIMETAL_TEST_SIZE, random_state=42
    )
    
    logger.info(f"Bimetal modeling pool shape: {bimetal_modeling_pool_df.shape}")
    logger.info(f"Bimetal external test set shape: {bimetal_external_test_df.shape}")

    # 5. Initialize Scalers
    logger.info("\n4. Initializing scalers...")
    feature_scaler = RobustScaler()
    target_scaler = RobustScaler()

    # 6. Process Data for Each Stage of Transfer Learning
    # === STAGE 1: PRE-TRAINING ===
    logger.info("\n--- Processing Pre-training Data (onemetal) ---")
    
    # Split onemetal data into training and validation sets BEFORE scaling
    onemetal_train_df, onemetal_val_df = train_test_split(
        onemetal_df, test_size=0.2, random_state=42
    )
    logger.info(f"Split onemetal data into train ({onemetal_train_df.shape}) and validation ({onemetal_val_df.shape})")

    # Fit scalers on the training data ONLY
    logger.info("Fitting scalers on the pre-training (onemetal) training set.")
    feature_scaler.fit(onemetal_train_df[CONT_COLS])
    target_scaler.fit(onemetal_train_df[cfg.TARGET_COLS])
    
    # Process the pre-training train set
    pre_training_train_data = preprocess_data(
        onemetal_train_df,
        FEATURE_COLS,
        CONT_COLS,
        CAT_COLS,
        cfg.TARGET_COLS,
        feature_scaler,
        target_scaler,
    )

    # Process the pre-training validation set
    pre_training_val_data = preprocess_data(
        onemetal_val_df,
        FEATURE_COLS,
        CONT_COLS,
        CAT_COLS,
        cfg.TARGET_COLS,
        feature_scaler,
        target_scaler,
    )
    logger.info(f"Pre-training X_train shape: {pre_training_train_data['X'].shape}")
    logger.info(f"Pre-training y_train shape: {pre_training_train_data['y'].shape}")


    # === STAGE 2: PROCESS BIMETAL DATA POOL ===
    logger.info("\n--- Processing Bimetal Modeling Pool ---")
    bimetal_modeling_pool_processed = preprocess_data(
        bimetal_modeling_pool_df,
        FEATURE_COLS,
        CONT_COLS,
        CAT_COLS,
        cfg.TARGET_COLS,
        feature_scaler,
        target_scaler,
    )
    logger.info(f"Bimetal modeling pool processed shape: {bimetal_modeling_pool_processed['X'].shape}")

    # === STAGE 3: PROCESS EXTERNAL TEST DATA ===
    logger.info("\n--- Processing Bimetal External Test Set ---")
    bimetal_external_test_processed = preprocess_data(
        bimetal_external_test_df,
        FEATURE_COLS,
        CONT_COLS,
        CAT_COLS,
        cfg.TARGET_COLS,
        feature_scaler,
        target_scaler,
    )
    logger.info(f"Bimetal external test processed shape: {bimetal_external_test_processed['X'].shape}")


    # 7. Final Data Aggregation
    logger.info("5. Aggregating final data structures")

    # Wrap data in the new custom types
    pretraining_train = PretrainingData(
        X=pre_training_train_data['X'],
        y=pre_training_train_data['y'],
        y_unscaled=pre_training_train_data['y_unscaled']
    )
    pretraining_val = PretrainingData(
        X=pre_training_val_data['X'],
        y=pre_training_val_data['y'],
        y_unscaled=pre_training_val_data['y_unscaled']
    )

    finetuning_pool = FinetuningData(
        X=bimetal_modeling_pool_processed['X'],
        y=bimetal_modeling_pool_processed['y'],
        y_unscaled=bimetal_modeling_pool_processed['y_unscaled']
    )

    holdout_set = HoldoutData(
        X=bimetal_external_test_processed['X'],
        y=bimetal_external_test_processed['y'],
        y_unscaled=bimetal_external_test_processed['y_unscaled']
    )

    # Assemble the final data structure
    final_data = TrainingPipelineData(
        pretraining={'train': pretraining_train, 'val': pretraining_val},
        finetuning=finetuning_pool,
        holdout=holdout_set,
        cat_cardinalities=cat_cardinalities,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )

    logger.info("--- Data processing complete ---")
    logger.debug(f"Final data structure:\n{final_data}")
    
    return final_data
