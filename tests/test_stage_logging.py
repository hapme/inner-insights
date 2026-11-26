"""Logging checks only; no database, model loading, GPU calls, or network access."""
from contextlib import contextmanager
import io
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from stage_logging import LOG, configure_cli_logging, run_with_total, stage


@contextmanager
def capture_logs(arguments):
    old_handlers, old_level = list(LOG.handlers), LOG.level
    stdout, stderr = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", ["rrf_search.py", "private query", *arguments]), \
            patch.object(sys, "stdout", stdout), patch.object(sys, "stderr", stderr):
        try:
            configure_cli_logging()
            yield stdout, stderr
        finally:
            # Close optional file handlers before TemporaryDirectory cleanup on Windows.
            for handler in list(LOG.handlers):
                LOG.removeHandler(handler)
                handler.close()
            for handler in old_handlers:
                LOG.addHandler(handler)
            LOG.setLevel(old_level)


class StageLoggingTests(unittest.TestCase):
    def test_default_does_not_emit_stage_timings(self):
        with capture_logs([]) as (stdout, stderr):
            with stage("database.connect"):
                pass
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(stderr.getvalue(), "")

    def test_info_records_completion_on_stderr_not_stdout(self):
        with capture_logs(["--log-level", "info", "--json"]) as (stdout, stderr):
            with stage("database.connect"):
                pass
            self.assertIn("stage=database.connect event=completed duration_seconds=", stderr.getvalue())
            self.assertNotIn("event=started", stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")

    def test_debug_and_file_logging_do_not_record_query(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "stages.log"
            with capture_logs(["--log-level", "debug", "--log-file", str(path)]) as (stdout, stderr):
                with stage("query.encode"):
                    pass
                for text in (stderr.getvalue(), path.read_text(encoding="utf-8")):
                    self.assertIn("stage=query.encode event=started", text)
                    self.assertIn("stage=query.encode event=completed", text)
                    self.assertNotIn("private query", text)
                self.assertEqual(stdout.getvalue(), "")

    def test_failure_logs_type_without_sensitive_exception_text(self):
        with capture_logs(["--log-level", "INFO"]) as (_, stderr):
            with self.assertRaises(ValueError):
                with stage("database.connect"):
                    raise ValueError("password=example-secret")
            text = stderr.getvalue()
            self.assertIn("event=failed", text)
            self.assertIn("exception_type=ValueError", text)
            self.assertNotIn("example-secret", text)

    def test_total_preserves_return_and_records_failed_exit(self):
        with capture_logs(["--log-level", "INFO"]) as (_, stderr):
            self.assertEqual(run_with_total(lambda: 7, time.perf_counter()), 7)
            self.assertIn("stage=total event=completed", stderr.getvalue())
            with self.assertRaises(SystemExit):
                run_with_total(lambda: sys.exit(2), time.perf_counter())
            self.assertIn("stage=total event=failed", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
