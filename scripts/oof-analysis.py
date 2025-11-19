import os
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_output_dirs(base_dir: str) -> None:
    """Create output directories if they don't exist."""
    Path(f"{base_dir}/rma").mkdir(parents=True, exist_ok=True)
    Path(f"{base_dir}/rma/original").mkdir(parents=True, exist_ok=True) 
    Path(f"{base_dir}/rma/calibrated").mkdir(parents=True, exist_ok=True)
    Path(f"{base_dir}/rma/offset").mkdir(parents=True, exist_ok=True)

def load_and_prepare_data(orig_path: str, cal_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and prepare original and calibrated data."""
    orig = pd.read_csv(orig_path)
    cal = pd.read_csv(cal_path)
    
    orig2 = orig[['output_dim', 'y_true', 'y_pred']]
    cal2 = cal[['output_dim', 'y_true', 'y_pred_cal']].rename(columns={'y_pred_cal': 'y_pred'})
    
    return orig2, cal2

def calculate_bias(oof_data: pd.DataFrame) -> Dict[int, float]:
    """Calculate bias by output dimension."""
    # Explicitly select columns after groupby to avoid FutureWarning
    return oof_data.groupby('output_dim')[['y_pred', 'y_true']].apply(
        lambda g: (g['y_pred'] - g['y_true']).mean()
    ).to_dict()

def apply_bias_correction(holdout_data: pd.DataFrame, bias_by_dim: Dict[int, float]) -> pd.DataFrame:
    """Apply bias correction to holdout data."""
    rows: List[Dict[str, Any]] = []
    for _, row in holdout_data.iterrows():
        bias = bias_by_dim.get(int(row['output_dim']), 0.0)
        row_dict = row.to_dict()
        row_dict['y_pred_cal'] = row['y_pred'] - bias
        rows.append(row_dict)
    return pd.DataFrame(rows)

import argparse
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts_dir", required=True, help="Path to artifacts directory from pipeline run")
    p.add_argument("--analysis_dir", required=True, help="Path to analysis directory for analysis output")
    return p

def main() -> None:
    args = _build_arg_parser().parse_args()
    # Define paths
    ARTIFACTS_DIR = args.artifacts_dir
    ANALYSIS_DIR = args.analysis_dir
    
    # Create output directories
    create_output_dirs(ANALYSIS_DIR)
    
    # Load and prepare initial data
    orig_path = f'{ARTIFACTS_DIR}/conformal_results/conformal_intervals.csv' # conformal_intervals.csv
    cal_path = f'{ARTIFACTS_DIR}/calibration/holdout_calibrated.csv' # holdout_calibrated_offset.csv
    orig_data, cal_data = load_and_prepare_data(orig_path, cal_path)
    
    # Save prepared data
    orig_data.to_csv(f'{ANALYSIS_DIR}/rma/original_for_plots.csv', index=False)
    cal_data.to_csv(f'{ANALYSIS_DIR}/rma/calibrated_for_plots.csv', index=False)
    logger.info('Wrote original and calibrated data for plots')
    
    # Run residual plotting for original and calibrated data
    for data_type in ['original', 'calibrated']:
        cmd = f'python scripts/plottings-residual.py --input_csv {ANALYSIS_DIR}/rma/{data_type}_for_plots.csv --output_dir {ANALYSIS_DIR}/rma/{data_type}'
        os.system(cmd)
    
    # Process conformal predictions and calibration
    cp_dir = f'{ARTIFACTS_DIR}/conformal_results'
    cal_dir = f'{ARTIFACTS_DIR}/calibration'
    Path(cal_dir).mkdir(exist_ok=True)
    
    # Load OOF and holdout data
    oof = pd.read_csv(f'{cp_dir}/finetune_oof_predictions.csv')
    holdout = pd.read_csv(f'{cp_dir}/conformal_intervals.csv')
    
    # Calculate and apply bias correction
    bias_by_dim = calculate_bias(oof)
    logger.info('Bias by output_dim (eV): %s', bias_by_dim)
    
    calibrated = apply_bias_correction(holdout, bias_by_dim)
    calibrated.to_csv(f'{cal_dir}/holdout_calibrated_offset.csv', index=False)
    logger.info('Wrote holdout_calibrated_offset.csv')
    
    # Prepare and save offset analysis data
    offset_data = calibrated[['output_dim', 'y_true', 'y_pred_cal']].rename(columns={'y_pred_cal': 'y_pred'})
    offset_data.to_csv(f'{ANALYSIS_DIR}/rma/offset/for_plots.csv', index=False)
    logger.info('Prepared offset analysis data')
    
    # Run residual plotting for offset data
    os.system(f'python scripts/plottings-residual.py --input_csv {ANALYSIS_DIR}/rma/offset/for_plots.csv --output_dir {ANALYSIS_DIR}/rma/offset')

if __name__ == "__main__":
    main()