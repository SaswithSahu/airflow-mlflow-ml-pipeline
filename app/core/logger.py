import logging
from pathlib import Path
from app.config.settings import LOG_DIR, LOG_LEVEL, LOG_FORMAT


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the specified name.

    Args:
        name (str): The name of the logger.

    Returns:
        logging.Logger: Configured logger instance.
    """
    try:
        logger = logging.getLogger(name)
        logger.setLevel(LOG_LEVEL)

        # Create log directory if it doesn't exist
        Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

        # Create file handler
        file_handler = logging.FileHandler(Path(LOG_DIR) / f"{name}.log")
        file_handler.setLevel(LOG_LEVEL)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(LOG_LEVEL)

        # Create formatter and add it to the handlers
        formatter = logging.Formatter(LOG_FORMAT)
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Add handlers to the logger
        if not logger.hasHandlers():
            logger.addHandler(file_handler)
            logger.addHandler(console_handler)

        return logger   
    except Exception as e:
        print(f"Error setting up logger: {e}")
        raise