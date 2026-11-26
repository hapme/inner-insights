"""Shared, standard-library-only timing logs for the search CLIs.

Configure before importing heavy libraries so a cold-start trace includes imports.
Only our named logger is configured; query text, credentials, SQL parameters, and
passage contents are deliberately not written to these logs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import logging
from pathlib import Path
import sys
import time


LOG = logging.getLogger("inner_insights.search.stages")
LOG.addHandler(logging.NullHandler())
LOG.propagate = False
LOG.setLevel(logging.WARNING)
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def add_logging_arguments(parser):
    parser.add_argument("--log-level", type=str.upper, choices=LEVELS, default="WARNING",
                        help="Stage logging verbosity on stderr; INFO for timings, DEBUG for detail")
    parser.add_argument("--log-file", type=Path,
                        help="Append stage logs to a UTF-8 file; use with --log-level INFO or DEBUG")


def configure_cli_logging():
    """Read only logging options early; the full CLI parser validates the rest."""
    early = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_logging_arguments(early)
    args, _ = early.parse_known_args()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s pid=%(process)d %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S")
    for handler in list(LOG.handlers):
        LOG.removeHandler(handler)
        handler.close()
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    LOG.addHandler(console)
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(args.log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        LOG.addHandler(file_handler)
    LOG.setLevel(args.log_level)
    LOG.debug("event=script_started script=%s", Path(sys.argv[0]).name)


@contextmanager
def stage(name, level=logging.INFO):
    """Log completion duration, or a failure's type without sensitive exception text."""
    started = time.perf_counter()
    LOG.debug("stage=%s event=started", name)
    try:
        yield
    except BaseException as error:
        LOG.error("stage=%s event=failed duration_seconds=%.6f exception_type=%s",
                  name, time.perf_counter() - started, type(error).__name__)
        raise
    else:
        LOG.log(level, "stage=%s event=completed duration_seconds=%.6f",
                name, time.perf_counter() - started)


def run_with_total(main, script_started):
    """Include imports and output in total time, starting near the first script line."""
    outcome = "completed"
    try:
        return main()
    except BaseException as error:
        if not (isinstance(error, SystemExit) and error.code in (None, 0)):
            outcome = "failed"
        raise
    finally:
        LOG.info("stage=total event=%s duration_seconds=%.6f",
                 outcome, time.perf_counter() - script_started)
