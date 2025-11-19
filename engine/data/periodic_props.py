import pandas as pd
import logging
from ..config import config as cfg

# Set up logger for this module
logger = logging.getLogger(__name__)

# --- Data Loading and Processing ---

def load_periodic_table(path: str = None) -> pd.DataFrame:
    """
    Loads the periodic table data from the specified CSV file.

    Args:
        path (str, optional): The file path to the periodic table CSV. 
                              If None, the path from the config is used.

    Returns:
        pd.DataFrame: A cleaned DataFrame with atomic number as the index.
        
    Raises:
        FileNotFoundError: If the periodic table file cannot be found.
        Exception: For other errors during file loading or processing.
    """
    if path is None:
        path = cfg.PERIODIC_TABLE_FILE

    logger.debug(f"Attempting to load periodic table from: {path}")

    try:
        # Read CSV with proper handling of spaces in column names
        df = pd.read_csv(path, skipinitialspace=True)
        
        # Clean up column names (just strip spaces)
        df.columns = df.columns.str.strip()
        
        # Convert AtomicNumber to atomic_number for consistency with our data
        if "AtomicNumber" in df.columns:
            df = df.rename(columns={"AtomicNumber": "atomic_number"})
            
        # Set atomic_number as index
        if "atomic_number" not in df.columns:
            raise ValueError("'atomic_number' column not found in periodic table data.")
            
        df['atomic_number'] = pd.to_numeric(df['atomic_number'], errors='coerce').astype('Int64')
        df = df.dropna(subset=['atomic_number'])
        df = df.set_index("atomic_number")
        
        logger.info(f"Successfully loaded periodic table data from {path}")
        return df
        
    except FileNotFoundError:
        logger.error(f"Periodic table file not found at path: {path}")
        raise
    except Exception as e:
        logger.error(f"An error occurred while loading the periodic table: {e}")
        raise

# Load the data once when the module is imported
periodic_table_data = load_periodic_table() 