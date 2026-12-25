"""
logger.py - one shared way to write log messages.

Every module calls get_logger("Name") and writes messages like
logger.info("Loaded 22895 rows"). The messages are saved in logs/app.log,
so we can see what happened even after the app is closed.
"""

import logging
import os

from core.config import LOG_FILE


def get_logger(name):
    """Return a logger that writes to logs/app.log."""
    logger = logging.getLogger(name)

    # Only add the file handler once, otherwise every message is written twice
    if not logger.handlers:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    return logger
