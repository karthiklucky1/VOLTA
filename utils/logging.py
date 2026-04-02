"""
Structured pipeline logger for VOLTA.
Each layer gets its own named logger with colour-coded output.
"""

import logging
import sys
from typing import Optional

from config import CONFIG
from .security import redact_sensitive_text

PIPELINE_SEPARATOR = "─" * 72

# ANSI colour codes (disabled automatically on non-TTY)
_COLOURS = {
    "DEBUG":    "\033[36m",   # cyan
    "INFO":     "\033[32m",   # green
    "WARNING":  "\033[33m",   # yellow
    "ERROR":    "\033[31m",   # red
    "CRITICAL": "\033[35m",   # magenta
    "RESET":    "\033[0m",
    "BOLD":     "\033[1m",
    "DIM":      "\033[2m",
}


def _configured_level() -> int:
    desired = (CONFIG.log_level or "INFO").upper()
    return getattr(logging, desired, logging.INFO)


class _ColourFormatter(logging.Formatter):
    _use_colour = sys.stdout.isatty()

    def format(self, record: logging.LogRecord) -> str:
        colour   = _COLOURS.get(record.levelname, "") if self._use_colour else ""
        reset    = _COLOURS["RESET"] if self._use_colour else ""
        bold     = _COLOURS["BOLD"] if self._use_colour else ""
        dim      = _COLOURS["DIM"]  if self._use_colour else ""

        name_part   = f"{dim}[{record.name}]{reset}"
        level_part  = f"{colour}{bold}{record.levelname:<8}{reset}"
        msg_part    = redact_sensitive_text(record.getMessage())  # Redact tokens/secrets before anything reaches stdout.

        return f"{level_part} {name_part} {msg_part}"


_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(_ColourFormatter())
_handler.setLevel(_configured_level())

_root = logging.getLogger("volta")
_root.setLevel(_configured_level())
_root.addHandler(_handler)
_root.propagate = False   # don't double-log


def get_logger(name: str) -> logging.Logger:
    """Return a child logger namespaced under 'volta'."""
    return _root.getChild(name)


def log_separator(logger: Optional[logging.Logger] = None, label: str = "") -> None:
    msg = PIPELINE_SEPARATOR if not label else f"── {label} {PIPELINE_SEPARATOR[len(label)+4:]}"
    if logger:
        logger.info(msg)
    else:
        print(msg)
