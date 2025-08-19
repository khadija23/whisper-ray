import sys
import logging
from loguru import logger

# Clear any existing configuration
logger.remove()

# Console sink for colored output
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | "
           "<level>{level: <8}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
           "<level>{message}</level>",
    colorize=True
)

# File sink for rotating logs
logger.add(
    "logs/app.log",
    rotation="10 MB",
    retention="7 days",
    compression="zip",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    colorize=False,
    level="INFO",
    enqueue=True,  # Important for multiprocessing with Ray
)

# Set global extra data
logger.configure(extra={"user": "someone"})

# Intercepter les logs standards de Python
class InterceptHandler(logging.Handler):
    def emit(self, record):
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )

# Remplacer les handlers de logging standards par notre intercepteur
logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

# Exporter le logger configuré pour être utilisé dans d'autres modules
app_logger = logger

# Exemple d'utilisation
if __name__ == '__main__':
    app_logger.info("Ceci est un message d'information coloré.")
    app_logger.warning("Ceci est un avertissement.")
    app_logger.error("Ceci est une erreur.")
    app_logger.debug("Ceci est un message de débogage.")
    
    # Test de l'interception du logging standard
    import logging as std_logging
    std_logging.warning("Ceci est un log standard intercepté par Loguru.")
