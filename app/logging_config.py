"""Configuración del registro (log) de la API en ``logs/api.log``."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
LOG_FILE = LOG_DIR / "api.log"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(uuid)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER_NAME = "predict_future_sales_api"


class _UuidPorDefecto(logging.Filter):
    """Agrega ``uuid = "-"`` a los mensajes que no traen identificador."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Completa el campo ``uuid`` del registro si no existe.

        Args:
            record: Registro que se va a escribir.

        Returns:
            Siempre ``True`` (no descarta ningún mensaje).
        """
        if not hasattr(record, "uuid"):
            record.uuid = "-"
        return True


def get_logger() -> logging.Logger:
    """Devuelve el logger de la API, configurándolo la primera vez.

    Escribe en ``logs/api.log`` con rotación (5 archivos de 2 MB) y en la
    consola, con el formato ``fecha | nivel | uuid | mensaje``.

    Returns:
        Logger listo para usar.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formato = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    archivo = RotatingFileHandler(
        LOG_FILE, maxBytes=2_000_000, backupCount=5, encoding="utf-8"
    )
    consola = logging.StreamHandler()
    for handler in (archivo, consola):
        handler.setFormatter(formato)
        handler.addFilter(_UuidPorDefecto())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
