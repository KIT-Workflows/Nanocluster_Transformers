#!/usr/bin/env python3
"""
Parse TensorBoard logs from trials, including hyperparameters and metrics.
Combines hyperparameters, training metrics, and validation metrics into a single CSV.
"""

import argparse
import logging
import os
import struct
from glob import glob
from typing import Dict, List, Optional, Union, Tuple

import pandas as pd
import tensorflow as tf
import numpy as np


def setup_logging(verbose: bool = False) -> None:
    """Configure logging settings."""
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def parse_protobuf_value(content: bytes) -> Dict[str, Union[float, str]]:
    """Parse the protobuf content to extract hyperparameter values."""
    hparams = {}
    pos = 2  # Skip message type
    
    while pos < len(content):
        # Find field markers (0x0a is field type 1 with wire type 2)
        while pos < len(content) and content[pos] != 0x0a:
            pos += 1
            
        if pos >= len(content):
            break
            
        pos += 1  # Skip field marker
        
        if pos >= len(content):
            break
            
        field_length = content[pos]
        pos += 1
        
        if pos + field_length > len(content):
            break
            
        field_content = content[pos:pos + field_length]
        
        try:
            # First byte should be 0x0a for name
            if field_content[0] == 0x0a:
                name_length = field_content[1]
                name = field_content[2:2+name_length].decode('utf-8')
                
                # Next byte should be 0x12 for value
                value_marker_pos = 2 + name_length
                if value_marker_pos < len(field_content) and field_content[value_marker_pos] == 0x12:
                    value_length = field_content[value_marker_pos + 1]
                    value_start = value_marker_pos + 2
                    
                    if field_content[value_start] == 0x11:  # Float value
                        value_bytes = field_content[value_start+1:value_start+9]
                        value = struct.unpack('<d', value_bytes)[0]
                        hparams[name] = value
                    elif field_content[value_start] == 0x1a:  # String value
                        str_length = field_content[value_start + 1]
                        str_value = field_content[value_start+2:value_start+2+str_length].decode('utf-8')
                        hparams[name] = str_value
        except Exception as e:
            logging.debug(f"Error parsing field: {e}")
            continue
            
        pos += field_length
    
    return hparams

def extract_metrics_from_events(event_file: str) -> Dict[str, float]:
    """Extract the final metrics from a TensorBoard events file.
    
    Args:
        event_file: Path to the events file
        
    Returns:
        Dictionary of metric names and their final values
    """
    metrics = {}
    metric_steps = {}  # Keep track of steps for each metric
    
    try:
        for event in tf.compat.v1.train.summary_iterator(event_file):
            for value in event.summary.value:
                metric_name = value.tag
                step = event.step
                metric_value = None
                
                # Try to extract value from different formats
                # Prefer tensor-based value (it is how Keras writes scalars)
                if value.HasField('tensor'):
                    tensor = value.tensor
                    try:
                        tensor_array = tf.make_ndarray(tensor)
                        if tensor_array.size > 0:
                            metric_value = float(tensor_array.flat[0])
                    except Exception as e:
                        logging.debug(f"Failed to extract tensor value for {metric_name}: {e}")
                elif value.HasField('simple_value'):
                    # Fallback to simple_value for legacy scalars
                    metric_value = value.simple_value
                
                # Update metrics with the latest value for each step
                if metric_value is not None:
                    if metric_name not in metric_steps or step > metric_steps[metric_name]:
                        metrics[metric_name] = metric_value
                        metric_steps[metric_name] = step
                        
    except Exception as e:
        logging.debug(f"Error reading metrics from {event_file}: {e}")
    
    return metrics

def get_metrics_from_dir(metrics_dir: str, prefix: str = '') -> Dict[str, float]:
    """Extract metrics from all event files in a directory.
    
    Args:
        metrics_dir: Directory containing event files
        prefix: Prefix to add to metric names (e.g., 'train_' or 'val_')
        
    Returns:
        Dictionary of metric names and their values
    """
    if not os.path.exists(metrics_dir):
        return {}
        
    event_files = glob(os.path.join(metrics_dir, 'events.out.tfevents.*'))
    if not event_files:
        return {}
        
    # Use the most recent event file
    latest_file = max(event_files, key=os.path.getmtime)
    metrics = extract_metrics_from_events(latest_file)
    
    # Add prefix to metric names
    return {f"{prefix}{k}": v for k, v in metrics.items()}

def parse_trial_data(trial_dir: str) -> Optional[Dict[str, Union[float, str]]]:
    """Parse hyperparameters and metrics from a trial directory.
    
    Args:
        trial_dir: Path to the trial directory
        
    Returns:
        Dictionary containing trial_id, hyperparameters, and metrics
    """
    try:
        trial_id = int(os.path.basename(trial_dir).replace('trial_', ''))
    except ValueError as e:
        logging.error(f"Invalid trial directory name: {trial_dir}")
        return None
    
    # Get hyperparameters from main event file
    event_files = [f for f in os.listdir(trial_dir) if f.startswith('events.out.tfevents')]
    if not event_files:
        logging.debug(f"No event files found in {trial_dir}")
        return None
        
    event_file = os.path.join(trial_dir, event_files[0])
    data = {'trial_id': trial_id}
    found_hparams = False
    
    # Parse hyperparameters
    try:
        for event in tf.compat.v1.train.summary_iterator(event_file):
            for value in event.summary.value:
                if hasattr(value, 'metadata'):
                    metadata = value.metadata
                    if hasattr(metadata, 'plugin_data'):
                        plugin_data = metadata.plugin_data
                        if plugin_data.plugin_name == 'hparams':
                            found_hparams = True
                            parsed_hparams = parse_protobuf_value(plugin_data.content)
                            data.update(parsed_hparams)
    except Exception as e:
        logging.error(f"Error processing hyperparameters for trial {trial_id}: {e}")
        return None
    
    if not found_hparams:
        return None
    
    # Get training metrics
    train_metrics = get_metrics_from_dir(
        os.path.join(trial_dir, 'train'),
        prefix='train_'
    )
    data.update(train_metrics)
    
    # Get validation metrics
    val_metrics = get_metrics_from_dir(
        os.path.join(trial_dir, 'validation'),
        prefix='val_'
    )
    data.update(val_metrics)
    
    return data

def process_trials(base_dir: str) -> pd.DataFrame:
    """Process all trial directories and combine data into a DataFrame.
    
    Args:
        base_dir: Base directory containing trial directories
        
    Returns:
        DataFrame containing hyperparameters and metrics from all trials
    """
    trial_dirs = glob(os.path.join(base_dir, 'trial_*'))
    
    if not trial_dirs:
        logging.error(f"No trial directories found in {base_dir}")
        return pd.DataFrame()
    
    all_data = []
    for trial_dir in sorted(trial_dirs):
        logging.debug(f"Processing {os.path.basename(trial_dir)}")
        trial_data = parse_trial_data(trial_dir)
        if trial_data:
            all_data.append(trial_data)
            logging.debug(f"Found {len(trial_data)-1} parameters/metrics")
    
    if not all_data:
        logging.error("No data found in any trial")
        return pd.DataFrame()
        
    df = pd.DataFrame(all_data)
    
    # Sort columns: trial_id first, then hyperparameters, then metrics
    cols = ['trial_id']
    metric_cols = [col for col in df.columns if col.startswith(('train_', 'val_'))]
    hparam_cols = [col for col in df.columns if col not in metric_cols and col != 'trial_id']
    cols.extend(sorted(hparam_cols))
    cols.extend(sorted(metric_cols))
    
    return df[cols].sort_values('trial_id')

def main():
    parser = argparse.ArgumentParser(
        description="Parse TensorBoard logs from trials, including hyperparameters and metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        'log_dir',
        help='Directory containing TensorBoard logs with trial subdirectories'
    )
    parser.add_argument(
        '-o', '--output',
        help='Output CSV file path. If not provided, will save as trial_summary.csv in log_dir'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    if not os.path.isdir(args.log_dir):
        logging.error(f"Log directory does not exist: {args.log_dir}")
        return 1
    
    df = process_trials(args.log_dir)

    # ------------------------------------------------------------
    # Post-processing: remove columns that are not needed in the
    # final analysis output. This step mimics the manual clean-up
    # previously applied in a separate notebook.
    # ------------------------------------------------------------
    columns_to_remove = [
        "val_evaluation_loss_vs_iterations",
        "val_evaluation_mean_absolute_error_vs_iterations",
        "train_epoch_learning_rate",
    ]

    removed_cols = [col for col in columns_to_remove if col in df.columns]
    if removed_cols:
        df.drop(columns=removed_cols, inplace=True)
        logging.info(
            "Post-processing: removed %d column(s): %s",
            len(removed_cols),
            ", ".join(removed_cols),
        )
    else:
        logging.debug("Post-processing: no columns removed; none of the target columns were present.")
    
    if df.empty:
        logging.error("No data to save")
        return 1
    
    # Determine output path
    output_file = args.output or os.path.join(args.log_dir, 'trial_summary.csv')
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    logging.info(f"Saved trial summary to: {output_file}")
    logging.info(f"Total trials with data: {len(df)}")
    
    # Group columns by type for better overview
    hparams = [col for col in df.columns if not col.startswith(('train_', 'val_')) and col != 'trial_id']
    train_metrics = [col for col in df.columns if col.startswith('train_')]
    val_metrics = [col for col in df.columns if col.startswith('val_')]
    
    logging.info("\nColumns in output:")
    logging.info(f"Hyperparameters ({len(hparams)}): {', '.join(hparams)}")
    logging.info(f"Training metrics ({len(train_metrics)}): {', '.join(train_metrics)}")
    logging.info(f"Validation metrics ({len(val_metrics)}): {', '.join(val_metrics)}")
    
    return 0

if __name__ == "__main__":
    exit(main())