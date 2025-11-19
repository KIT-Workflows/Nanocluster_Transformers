import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from pathlib import Path
from typing import Optional
import numpy as np
import logging
logger = logging.getLogger(__name__)
from .feature_engineering import enrich_data
from ..config import config as cfg
from .data_types import (
    PretrainingData,
    FinetuningData,
    HoldoutData,
    TrainingPipelineData,
    TabularData
)

# --- HELPER FUNCTIONS ---

def load_data(file_path: Path) -> pd.DataFrame:
    """Loads data from a CSV file, raising an error if not found."""
    logger.debug(f"Attempting to load data from: {file_path}")
    if not file_path.exists():
        logger.error(f"Data file not found at: {file_path}")
        raise FileNotFoundError(f"Data file not found at: {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Successfully loaded data from {file_path} with shape: {df.shape}")
    return df

def split_dataframe(data: pd.DataFrame, frac: float = 0.5, random_state: int = 42):
    """
    Splits a DataFrame into two subsets without side effects.
    
    Args:
        data (pd.DataFrame): The input data to split.
        frac (float): The fraction of data for the first subset.
        random_state (int): The random state for reproducibility.

    Returns:
        A tuple containing the two dataframes (df1, df2).
    """
    logger.debug(f"Splitting dataframe with frac={frac}, random_state={random_state}")
    df1 = data.sample(frac=frac, random_state=random_state)
    df2 = data.drop(df1.index)
    df1, df2 = df1.reset_index(drop=True), df2.reset_index(drop=True)
    logger.debug(f"Split complete - df1 shape: {df1.shape}, df2 shape: {df2.shape}")
    return df1, df2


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
    # NOTE: Scalers should be FIT once upstream, and only TRANSFORM here to
    # keep transformations consistent across splits. This enables reliable
    # inverse-transform for visualization in original units.
    logger.info("Transforming with pre-fitted scalers")
    X_cont_scaled = feature_scaler.transform(X_cont_df)
    y_scaled = target_scaler.transform(y)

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


def create_datasets(
    use_enriched_cache: bool = True,
    an26_holdout_fraction: Optional[float] = None,
    random_state: int = 42,
) -> TrainingPipelineData:
    """
    Create and process datasets for transfer learning pipeline.

    Args:
        use_enriched_cache (bool): If True, loads pre-enriched data if available.
                                   If False, re-generates and saves enriched data.
        an26_holdout_fraction (Optional[float]): If set, overrides default splitting to
            compose the holdout set such that approximately this fraction of rows
            have atomic_number_1 == 26. 1.0 means holdout contains only AN=26
            rows (subject to availability); 0.0 means no AN=26 in holdout.
            Must be in [0.0, 1.0]. If None, standard split logic applies.
        random_state (int): Random seed used when sampling for custom AN=26 split
            and in default splitting where applicable.
    
    Returns:
        TrainingPipelineData: A container with all processed data and metadata.
    """
    # Create processed data directory if it doesn't exist
    #cfg.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # --- 1. Load or Create Enriched Datasets ---
    logger.info("1. Loading or creating enriched datasets...")
    if use_enriched_cache and cfg.ONEMETAL_ENRICHED_FILE.exists() and cfg.BIMETAL_ENRICHED_FILE.exists():
        logger.info("Loading enriched data from cache...")
        onemetal_df = load_data(cfg.ONEMETAL_ENRICHED_FILE)
        bimetal_df = load_data(cfg.BIMETAL_ENRICHED_FILE)
    else:
        logger.info("Generating enriched data...")
        # Load raw data
        onemetal_raw = load_data(cfg.ONEMETAL_FILE)
        bimetal_raw = load_data(cfg.BIMETAL_FILE)
        
        # Engineer features
        onemetal_df = enrich_data(onemetal_raw)
        bimetal_df = enrich_data(bimetal_raw)
        
        # Save enriched data for future runs
        logger.info(f"Saving enriched onemetal data to {cfg.ONEMETAL_ENRICHED_FILE}")
        onemetal_df.to_csv(cfg.ONEMETAL_ENRICHED_FILE, index=False)
        logger.info(f"Saving enriched bimetal data to {cfg.BIMETAL_ENRICHED_FILE}")
        bimetal_df.to_csv(cfg.BIMETAL_ENRICHED_FILE, index=False)

    logger.info(f"Loaded onemetal data with shape: {onemetal_df.shape}")
    logger.info(f"Loaded bimetal data with shape: {bimetal_df.shape}")
    
    # --- 2. Define Column Lists AFTER Feature Engineering ---
    logger.info("\n2. Defining column lists from enriched data...")
    
    # Categorical columns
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

    # Preserve original categorical values for later export before encoding to integer codes
    try:
        onemetal_cats_orig = onemetal_df[CAT_COLS].copy()
        bimetal_cats_orig = bimetal_df[CAT_COLS].copy()
    except KeyError as e:
        logger.warning("Some categorical columns missing before encoding: %s", e)
        onemetal_cats_orig = onemetal_df[CAT_COLS.intersection(onemetal_df.columns)] if hasattr(CAT_COLS, 'intersection') else onemetal_df[[c for c in CAT_COLS if c in onemetal_df.columns]]
        bimetal_cats_orig = bimetal_df[CAT_COLS.intersection(bimetal_df.columns)] if hasattr(CAT_COLS, 'intersection') else bimetal_df[[c for c in CAT_COLS if c in bimetal_df.columns]]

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
    from .chem_groups import make_alloy_groups
    element_cols = getattr(cfg, 'ALLOY_ELEMENT_COLS', None)
    # Prepare placeholders for original categorical splits
    bimetal_modeling_pool_cats_orig = None
    bimetal_external_test_cats_orig = None

    # Optionally override splitting to control the fraction of AN=26 rows in holdout
    if an26_holdout_fraction is not None:
        if not (0.0 <= an26_holdout_fraction <= 1.0):
            raise ValueError(f"an26_holdout_fraction must be within [0.0, 1.0], got {an26_holdout_fraction}")
        if 'atomic_number_1' not in bimetal_cats_orig.columns:
            logger.warning("Column 'atomic_number_1' not found in preserved categorical DataFrame; "
                           "falling back to standard split.")
        else:
            logger.info(
                "Using custom holdout composition targeting AN=26 fraction=%.3f (overrides group split if configured)",
                an26_holdout_fraction,
            )
            n_total = len(bimetal_df)
            holdout_size = int(round(cfg.BIMETAL_TEST_SIZE * n_total))
            rng = np.random.default_rng(random_state)

            is_an26 = (bimetal_cats_orig['atomic_number_1'] == 26)
            an26_idx = bimetal_df.index[is_an26]
            non_idx = bimetal_df.index[~is_an26]

            n_an26 = len(an26_idx)
            n_non = len(non_idx)
            # Determine AN=26 portion: select a fraction of all AN=26 rows (not capped by test size)
            if np.isclose(an26_holdout_fraction, 1.0):
                desired_an26 = n_an26
            elif np.isclose(an26_holdout_fraction, 0.0):
                desired_an26 = 0
            else:
                desired_an26 = int(round(an26_holdout_fraction * n_an26))
                desired_an26 = max(0, min(desired_an26, n_an26))

            # Determine baseline target size, but DO NOT cap if desired_an26 exceeds it.
            baseline_target = int(round(cfg.BIMETAL_TEST_SIZE * len(bimetal_df)))
            # Fill remaining up to baseline_target with random non-AN26 (if needed/available)
            desired_non = 0
            if baseline_target > desired_an26:
                desired_non = min(baseline_target - desired_an26, n_non)

            an26_sample = (
                rng.choice(an26_idx, size=desired_an26, replace=False) if desired_an26 > 0
                else np.array([], dtype=an26_idx.dtype)
            )
            non_sample = (
                rng.choice(non_idx, size=desired_non, replace=False) if desired_non > 0
                else np.array([], dtype=non_idx.dtype)
            )
            holdout_idx = np.concatenate([an26_sample, non_sample])
            holdout_mask = bimetal_df.index.isin(holdout_idx)

            bimetal_external_test_df = bimetal_df.loc[holdout_mask].reset_index(drop=True)
            bimetal_modeling_pool_df = bimetal_df.loc[~holdout_mask].reset_index(drop=True)

            # Align original categorical values using the same masks
            try:
                bimetal_external_test_cats_orig = bimetal_cats_orig.loc[holdout_mask].reset_index(drop=True)
                bimetal_modeling_pool_cats_orig = bimetal_cats_orig.loc[~holdout_mask].reset_index(drop=True)
            except Exception as e:
                logger.warning("Failed to slice original categorical splits with custom AN=26 masks: %s", e)

    # Standard splitting (group-aware if configured) when no custom AN=26 control or fallback
    if 'bimetal_modeling_pool_df' not in locals() or 'bimetal_external_test_df' not in locals():
        if element_cols is not None and all(col in bimetal_df.columns for col in element_cols):
            logger.info(f"Using GroupShuffleSplit with element columns: {element_cols}")
            groups = make_alloy_groups(bimetal_df, element_cols)
            gss = GroupShuffleSplit(n_splits=1, test_size=cfg.BIMETAL_TEST_SIZE, random_state=random_state)
            idx_train, idx_test = next(gss.split(bimetal_df, groups=groups))
            bimetal_modeling_pool_df = bimetal_df.iloc[idx_train].reset_index(drop=True)
            bimetal_external_test_df = bimetal_df.iloc[idx_test].reset_index(drop=True)
            # Align original categorical values using the same indices
            try:
                bimetal_modeling_pool_cats_orig = bimetal_cats_orig.iloc[idx_train].reset_index(drop=True)
                bimetal_external_test_cats_orig = bimetal_cats_orig.iloc[idx_test].reset_index(drop=True)
            except Exception as e:
                logger.warning("Failed to slice original categorical splits with group indices: %s", e)
        else:
            bimetal_modeling_pool_df, bimetal_external_test_df = train_test_split(
                bimetal_df, test_size=cfg.BIMETAL_TEST_SIZE, random_state=random_state
            )
            # Perform identical split on original categorical values to preserve alignment
            try:
                bimetal_modeling_pool_cats_orig, bimetal_external_test_cats_orig = train_test_split(
                    bimetal_cats_orig, test_size=cfg.BIMETAL_TEST_SIZE, random_state=random_state
                )
                # Reset indices to match the processed splits
                bimetal_modeling_pool_cats_orig = bimetal_modeling_pool_cats_orig.reset_index(drop=True)
                bimetal_external_test_cats_orig = bimetal_external_test_cats_orig.reset_index(drop=True)
            except Exception as e:
                logger.warning("Failed to split original categorical DataFrame in parallel: %s", e)
    
    logger.info(f"Bimetal modeling pool shape: {bimetal_modeling_pool_df.shape}")
    logger.info(f"Bimetal external test set shape: {bimetal_external_test_df.shape}")

    # Save raw (pre-scaling) finetune/holdout splits for downstream export
    # These contain encoded categorical features, unscaled continuous features, and unscaled targets
    finetune_raw_df = bimetal_modeling_pool_df[FEATURE_COLS + cfg.TARGET_COLS].copy()
    holdout_raw_df = bimetal_external_test_df[FEATURE_COLS + cfg.TARGET_COLS].copy()
    # Replace encoded categorical columns with their original string/category values when available
    try:
        if bimetal_modeling_pool_cats_orig is not None and set(CAT_COLS).issubset(finetune_raw_df.columns):
            finetune_raw_df.loc[:, CAT_COLS] = bimetal_modeling_pool_cats_orig[CAT_COLS].values
        if bimetal_external_test_cats_orig is not None and set(CAT_COLS).issubset(holdout_raw_df.columns):
            holdout_raw_df.loc[:, CAT_COLS] = bimetal_external_test_cats_orig[CAT_COLS].values
    except Exception as e:
        logger.warning("Failed to restore original categorical values in raw exports: %s", e)
    logger.info(
        "Prepared raw finetune/holdout DataFrames prior to scaling: finetune=%s, holdout=%s",
        finetune_raw_df.shape,
        holdout_raw_df.shape,
    )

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

    # Attach raw (pre-scaling) splits to the returned bundle for optional export
    # Note: attributes are optional and won't affect existing consumers
    try:
        setattr(final_data, 'finetuning_raw_df', finetune_raw_df)
        setattr(final_data, 'holdout_raw_df', holdout_raw_df)
    except Exception as e:
        logger.warning("Failed to attach raw DataFrames to TrainingPipelineData: %s", e)

    logger.info("--- Data processing complete ---")
    logger.debug(f"Final data structure:\n{final_data}")
    
    return final_data

