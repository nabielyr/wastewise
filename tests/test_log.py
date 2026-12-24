"""Tests for the shared logging setup."""

import logging
import subprocess
import sys

from wastewise.utils.log import setup_logging


def test_setup_shows_our_messages_but_not_library_info():
    setup_logging()
    assert logging.getLogger("wastewise.data.clean").isEnabledFor(logging.INFO)
    assert not logging.getLogger("some_library").isEnabledFor(logging.INFO)


def test_importing_the_package_does_not_configure_logging():
    code = "import logging, wastewise.data.clean; print(len(logging.getLogger().handlers))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "0"
