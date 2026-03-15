import logging
import sys


def get_console_handler() -> logging.StreamHandler:
    """Get console handler.
    :return: logging.StreamHandler instance, console handler logs into console stdout.
    """

    console_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    return console_handler

def get_logger(name: str, log_level: int = logging.DEBUG) -> logging.Logger:
    """Get logger.
    :param name: str instance, logger name.
    :param log_level: int instance, logger level.
    :return: logger.Logger, logger instance.
    """

    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    if logger.hasHandlers():
        logger.handlers.clear()

    logger.addHandler(get_console_handler())
    logger.propagate = False

    return logger