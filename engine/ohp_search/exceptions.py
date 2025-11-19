"""Custom exceptions and error handling utilities for the FTTransformer project."""

from typing import Optional, Type, Dict, Any
import traceback
import logging
from functools import wraps
import optuna
import tensorflow as tf
import types


class FTTransformerError(Exception):
    """Base exception class for FTTransformer-specific errors."""
    pass


class DataError(FTTransformerError):
    """Raised when there are issues with data loading or preprocessing."""
    pass


class ModelError(FTTransformerError):
    """Raised when there are issues with model creation or training."""
    pass


class OptunaError(FTTransformerError):
    """Raised when there are issues with Optuna study management."""
    pass


class StorageError(FTTransformerError):
    """Raised when there are issues with storage (database, filesystem, etc.)."""
    pass


def classify_exception(e: Exception) -> Type[FTTransformerError]:
    """
    Classify an exception into one of our custom exception types.
    
    Args:
        e: The exception to classify
        
    Returns:
        The appropriate FTTransformer exception class
    """
    if isinstance(e, (ValueError, KeyError, IndexError)) and "data" in str(e).lower():
        return DataError
    elif isinstance(e, tf.errors.ResourceExhaustedError):
        return ModelError
    elif isinstance(e, optuna.exceptions.StorageInternalError):
        return StorageError
    else:
        return FTTransformerError


def handle_trial_error(logger: logging.Logger, trial_number: int, error: Exception) -> float:
    """
    Handle errors that occur during a trial, logging appropriate information
    and returning an appropriate value for Optuna.
    
    Args:
        logger: The logger instance
        trial_number: The current trial number
        error: The exception that was raised
        
    Returns:
        float: A value indicating to Optuna that this trial failed (float('inf'))
    """
    error_type = classify_exception(error)
    
    if error_type == ModelError:
        logger.warning(
            f"Trial {trial_number} failed due to model error: {str(error)}. "
            "This might be due to invalid hyperparameters or resource constraints."
        )
    elif error_type == DataError:
        logger.error(
            f"Trial {trial_number} failed due to data error: {str(error)}. "
            "This indicates a problem with data preprocessing or loading."
        )
    else:
        logger.error(
            f"Trial {trial_number} failed with unexpected error: {str(error)}\n"
            f"Stack trace:\n{traceback.format_exc()}"
        )
    
    return float('inf')  # Tell Optuna this trial failed


def retry_on_db_error(max_retries: int = 3, delay: float = 1.0):
    """
    Decorator that implements retry logic for database operations.
    
    Args:
        max_retries: Maximum number of retry attempts
        delay: Delay between retries in seconds
        
    Returns:
        Decorator function
    """
    from time import sleep
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except optuna.exceptions.StorageInternalError as e:
                    last_error = e
                    if attempt < max_retries - 1:  # Don't sleep on the last attempt
                        sleep(delay * (attempt + 1))  # Exponential backoff
                    continue
            
            # If we get here, all retries failed
            raise StorageError(f"Failed after {max_retries} attempts. Last error: {str(last_error)}")
        
        return wrapper
    return decorator


def log_trial_stats(logger: logging.Logger, trial_number: int, stats: Dict[str, Any]) -> None:
    """
    Log trial statistics in a structured format.
    
    Args:
        logger: The logger instance
        trial_number: The current trial number
        stats: Dictionary of statistics to log
    """
    logger.info(
        "Trial completed",
        extra={
            "trial_number": trial_number,
            "stats": stats,
            "event_type": "trial_completion"
        }
    )


def setup_exception_handler(logger: logging.Logger) -> None:
    """
    Set up global exception handlers for uncaught exceptions.
    
    Args:
        logger: The logger instance to use for logging uncaught exceptions
    """
    import sys
    
    def handle_exception(exc_type: Type[Exception], exc_value: Exception,
                        exc_traceback: types.TracebackType) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            # Call the default handler for keyboard interrupt
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        
        logger.critical(
            "Uncaught exception",
            exc_info=(exc_type, exc_value, exc_traceback),
            extra={"event_type": "uncaught_exception"}
        )
    
    sys.excepthook = handle_exception 