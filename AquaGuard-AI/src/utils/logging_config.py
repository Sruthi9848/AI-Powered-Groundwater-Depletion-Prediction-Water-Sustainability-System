"""One logging format for the whole project."""
import logging

from config.settings import settings


def get_logger(name: str) -> logging.Logger:
    """Return a logger; safe to call repeatedly."""
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(settings.log_level.upper())
    return logger
