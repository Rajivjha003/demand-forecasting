"""Structured logging setup using Loguru.

Provides:
- JSON-line file sink for machine parsing (``logs/forecast_YYYY-MM-DD.jsonl``)
- Plain-text file sink for human reading (``logs/forecast_YYYY-MM-DD.log``)
- Coloured console sink
- ``@log_duration`` decorator for timing any function
- ``get_logger(phase)`` for context-bound loggers
"""

from __future__ import annotations

import functools
import sys
import time
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeVar

from loguru import logger

P = ParamSpec("P")
R = TypeVar("R")


def setup_logger(
    log_dir: str | Path = "logs",
    log_level: str = "DEBUG",
    rotation: str = "50 MB",
    retention: str = "30 days",
    serialize_json: bool = True,
    console_enabled: bool = True,
) -> None:
    """Configure Loguru with structured, rotated sinks.

    Call once at application startup (in ``main.py``).

    Parameters
    ----------
    log_dir : str | Path
        Directory for log files. Created if missing.
    log_level : str
        Minimum severity: ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``.
    rotation : str
        When to rotate files (e.g. ``"50 MB"`` or ``"00:00"``).
    retention : str
        How long to keep old logs (e.g. ``"30 days"``).
    serialize_json : bool
        If ``True``, emit a ``.jsonl`` sink for machine parsing.
    console_enabled : bool
        If ``True``, emit coloured output to stderr.
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Remove all default handlers
    logger.remove()

    # --- Console sink (with phase context when available) ---
    if console_enabled:
        fmt_with_phase = (
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level:<8}</level> | "
            "<cyan>{extra[phase]:<14}</cyan> | "
            "<level>{message}</level>"
        )
        fmt_plain = (
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level:<8}</level> | "
            "<level>{message}</level>"
        )
        logger.add(
            sys.stderr,
            level=log_level,
            format=fmt_with_phase,
            filter=lambda r: "phase" in r["extra"],
            colorize=True,
        )
        logger.add(
            sys.stderr,
            level=log_level,
            format=fmt_plain,
            filter=lambda r: "phase" not in r["extra"],
            colorize=True,
        )

    # --- JSON-lines file sink (machine-readable) ---
    if serialize_json:
        logger.add(
            str(log_path / "forecast_{time:YYYY-MM-DD}.jsonl"),
            level=log_level,
            rotation=rotation,
            retention=retention,
            serialize=True,
            enqueue=True,  # thread-safe
        )

    # --- Plain-text file sink (human-readable) ---
    logger.add(
        str(log_path / "forecast_{time:YYYY-MM-DD}.log"),
        level=log_level,
        rotation=rotation,
        retention=retention,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {message}",
        enqueue=True,
    )

    # Set default extra fields for structured context
    logger.configure(extra={"phase": "init", "run_id": ""})
    logger.info("Logger initialised — sinks: console={}, json={}", console_enabled, serialize_json)


def get_logger(phase: str = "general") -> Any:
    """Return a logger instance bound to a pipeline *phase*.

    Example
    -------
    >>> log = get_logger("data_load")
    >>> log.info("Loaded {} rows", 2565)
    """
    return logger.bind(phase=phase)


def log_duration(phase: str = "general") -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that logs wall-clock execution time of a function.

    Parameters
    ----------
    phase : str
        Pipeline phase label (e.g. ``"train"``, ``"inference"``).
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            bound = logger.bind(phase=phase)
            bound.info("Starting {}", func.__qualname__)
            t0 = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - t0
                bound.info("Completed {} in {:.2f}s", func.__qualname__, elapsed)
                return result
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                bound.error("Failed {} after {:.2f}s — {}", func.__qualname__, elapsed, exc)
                raise

        return wrapper

    return decorator
