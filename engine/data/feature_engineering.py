import pandas as pd
import numpy as np
import re
import logging
from ..logmaker import setup_logger
from ..config import config as cfg
from .periodic_props import periodic_table_data

# Set up logger for this module
logger = logging.getLogger(__name__)

# --- FEATURE ENGINEERING PIPELINE ---

def parse_electron_configurations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse electron configurations for both atoms and add numerical features.
    
    Args:
        df: DataFrame containing ElectronConfiguration_1 and optionally ElectronConfiguration_2
    
    Returns:
        DataFrame with parsed electron configuration features
    """
    logger.debug("Parsing electron configurations...")
    
    # Noble gas electron counts
    noble_gas_electrons = {
        'He': 2, 'Ne': 10, 'Ar': 18, 'Kr': 36, 'Xe': 54, 'Rn': 86
    }
    
    def parse_single_config(config):
        """Helper function to parse a single electron configuration"""
        if not isinstance(config, str) or not config:
            return {
                'core_n_electron': 0,
                '3d': 0, '4s': 0, '4d': 0, '4f': 0,
                '5s': 0, '5d': 0, '6s': 0
            }
            
        # Extract noble gas core
        noble_gas_match = re.search(r'\[(\w+)\]', config)
        core_electrons = noble_gas_electrons.get(noble_gas_match.group(1), 0) if noble_gas_match else 0
        
        # Remove noble gas part and parse remaining configuration
        remaining_config = config.replace(f'[{noble_gas_match.group(1)}]', '') if noble_gas_match else config
        
        # Initialize shell values
        shells = {'3d': 0, '4s': 0, '4d': 0, '4f': 0, '5s': 0, '5d': 0, '6s': 0}
        
        # Find all orbital matches
        orbital_matches = re.findall(r'(\d+)([spdf])(\d+)', remaining_config)
        
        for n, orbital_type, count in orbital_matches:
            shell_key = f'{n}{orbital_type}'
            if shell_key in shells:
                shells[shell_key] = int(count)
        
        return {'core_n_electron': core_electrons, **shells}
    
    # Process first atom
    if 'ElectronConfiguration_1' in df.columns:
        config_1_data = df['ElectronConfiguration_1'].apply(parse_single_config).apply(pd.Series)
        config_1_data = config_1_data.add_prefix('ElectronConfiguration_1_')
        df = pd.concat([df, config_1_data], axis=1)
    
    # Process second atom if exists
    if 'ElectronConfiguration_2' in df.columns:
        config_2_data = df['ElectronConfiguration_2'].apply(parse_single_config).apply(pd.Series)
        config_2_data = config_2_data.add_prefix('ElectronConfiguration_2_')
        df = pd.concat([df, config_2_data], axis=1)
    
    logger.debug("Electron configuration parsing complete.")
    return df

def enrich_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enriches the raw dataset with element properties and engineered features.
    """
    logger.info("Starting data enrichment process...")
    df_enriched = df.copy()

    # Validate required columns exist
    _validate_input_columns(df_enriched)

    # 1. Handle single-metal case
    logger.debug("Handling single-metal case by filling 'atomic_number_2'.")
    df_enriched['atomic_number_2'] = df_enriched['atomic_number_2'].fillna(0).astype(int)

    # 2. Join with periodic table properties
    logger.debug("Joining with periodic table properties.")
    df_enriched = _join_element_properties(df_enriched, periodic_table_data)

    # 3. Parse electron configurations
    logger.debug("Parsing electron configurations.")
    df_enriched = parse_electron_configurations(df_enriched)

    # 4. Engineer pairwise features
    logger.debug("Engineering pairwise numeric features (delta, ratio).")
    df_enriched = _create_pairwise_features(df_enriched)

    # 5. Create categorical match flags
    logger.debug("Creating categorical match flags.")
    df_enriched = _create_categorical_flags(df_enriched)

    # 6. Final cleanup
    logger.debug("Performing final cleanup by filling NA values with 0.")
    df_enriched = df_enriched.fillna(0)

    logger.info("Data enrichment complete.")
    return df_enriched

def _validate_input_columns(df: pd.DataFrame):
    """Checks if the required base columns exist in the DataFrame."""
    logger.debug("Validating required input columns.")
    required_cols = ['atomic_number_1', 'atomic_number_2']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        error_msg = f"Missing required columns in input DataFrame: {missing_cols}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    logger.debug("Input columns validated successfully.")


def _join_element_properties(df: pd.DataFrame, props_df: pd.DataFrame) -> pd.DataFrame:
    """Joins the periodic table properties onto the main dataframe for each atom."""
    
    # Select only the properties we need
    try:
        props_to_join = props_df[cfg.PROPERTIES_TO_USE]
    except KeyError as e:
        logger.error(f"A property in PROPERTIES_TO_USE not found in periodic table data: {e}")
        raise
    
    # Join for atom 1
    df = df.merge(
        props_to_join,
        left_on='atomic_number_1',
        right_index=True,
        how='left',
        suffixes=('', '_1')
    )
    rename_dict_1 = {prop: f"{prop}_1" for prop in cfg.PROPERTIES_TO_USE}
    df = df.rename(columns=rename_dict_1)

    # Join for atom 2
    df = df.merge(
        props_to_join,
        left_on='atomic_number_2',
        right_index=True,
        how='left',
        suffixes=('', '_2')
    )
    rename_dict_2 = {prop: f"{prop}_2" for prop in cfg.PROPERTIES_TO_USE}
    df = df.rename(columns=rename_dict_2)
    
    return df

def _create_pairwise_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates absolute difference and average features for all numeric properties."""
    
    # Process standard numeric properties
    for prop in cfg.NUMERIC_PROPS:
        prop_1 = f"{prop}_1"
        prop_2 = f"{prop}_2"
        
        df[prop_1] = pd.to_numeric(df[prop_1], errors='coerce').fillna(0)
        df[prop_2] = pd.to_numeric(df[prop_2], errors='coerce').fillna(0)

        df[f'abs_delta_{prop}'] = np.abs(df[prop_1] - df[prop_2])
        df[f'avg_{prop}'] = (df[prop_1] + df[prop_2]) / 2

    logger.debug(f"Created pairwise features for {len(cfg.NUMERIC_PROPS)} numeric properties.")

    # Process electron configuration features
    for feature in cfg.ELECTRON_CONFIG_FEATURES:
        feat_1 = f"ElectronConfiguration_1_{feature}"
        feat_2 = f"ElectronConfiguration_2_{feature}"
        
        if feat_1 in df.columns and feat_2 in df.columns:
            df[f'abs_delta_electron_{feature}'] = np.abs(df[feat_1] - df[feat_2])
            df[f'avg_electron_{feature}'] = (df[feat_1] + df[feat_2]) / 2
            
    logger.debug(f"Created pairwise features for {len(cfg.ELECTRON_CONFIG_FEATURES)} electron configuration features.")
    return df

def _create_categorical_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Creates boolean flags indicating if categorical properties are the same for both atoms."""
    
    for prop in cfg.CAT_PROPS:
        prop_1 = f"{prop}_1"
        prop_2 = f"{prop}_2"
        
        df[f'same_{prop}'] = (df[prop_1] == df[prop_2]).astype(int)
        
    logger.debug(f"Created categorical flags for {len(cfg.CAT_PROPS)} categorical properties.")
    return df 