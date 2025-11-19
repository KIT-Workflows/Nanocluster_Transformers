"""
Initialize the logging configuration for the project.
"""
import logging
import logging.handlers
import os
from datetime import datetime
from pathlib import Path

def setup_logger(
    log_level: str = "INFO",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """
    Set up the root logger with console and optional file handlers.
    
    Args:
        log_level (str): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file (str | Path | None): Optional path to log file. If None, only console logging.
        
    Returns:
        logging.Logger: The root logger
    """
    # Define project root and logs directory
    project_root = Path(__file__).resolve().parents[2]
    log_dir = project_root / "logs"
    log_dir.mkdir(exist_ok=True)
    
    # Determine log file path
    log_path = None
    if log_file is not None:
        log_path = Path(log_file)
        if not log_path.is_absolute():
            log_path = log_dir / log_path
    else:
        # If no log_file, we won't add file handler
        pass

    # Get root logger
    logger = logging.getLogger()  # Root logger

    # Create formatter (shared across handlers)
    formatter = logging.Formatter('%(name)s | %(levelname)s | %(message)s')

    # Configure root logger only once (console handler)
    if not logger.handlers:
        logger.setLevel(getattr(logging, log_level.upper()))
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # Add a file handler if requested and not already present
    if log_path:
        # Ensure logs directory exists (already created above, but double-check if path changed)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Avoid adding duplicate file handlers for the same file
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path for h in logger.handlers):
            file_handler = logging.FileHandler(log_path)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    # Return root logger
    return logger

# Note: Logging is now configured at root level. Modules should use logging.getLogger(__name__) 