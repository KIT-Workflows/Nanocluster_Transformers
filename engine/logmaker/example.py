"""
Example module demonstrating how to use the logger.
"""
import logging

# Create a logger for this module
logger = logging.getLogger(__name__)

def example_function():
    """Example function with different log levels."""
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")

if __name__ == "__main__":
    example_function() 