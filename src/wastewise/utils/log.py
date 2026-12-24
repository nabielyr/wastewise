"""Logging setup shared by every pipeline command.

Modules log with ``logging.getLogger(__name__)`` and never configure logging on import; only the
command-line entry points call ``setup_logging``.
"""

from __future__ import annotations

import logging

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    """Show our own messages from ``level`` up, and only warnings from other libraries.

    Does nothing to the handlers if logging is already configured (e.g. by pytest).
    """
    logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, datefmt="%H:%M:%S")
    # a module run with ``python -m`` is named "__main__" instead of "wastewise.<module>"
    for name in ("wastewise", "__main__"):
        logging.getLogger(name).setLevel(level)
