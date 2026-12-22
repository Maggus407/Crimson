"""Verify that capacity diagnostics stay offline and account for both arms."""

import io
import json
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import xtx_pilot as fx


class OfflinePilot(unittest.TestCase):
    def setUp(self):
        manifest = Path(__file__).resolve().parents[2] / "bench/pilot.example.json"
        self.m = dict(fx.load(manifest), model=str(manifest))
        self.heap = Path("example-snapshot.json")

    def test_refusal_shows_both_arms_without_live_execution(self):
        refusal = {"fits": False, "error": "host budget exhausted"}
        result = subprocess.CompletedProcess([], 2, json.dumps(refusal).encode())
        text = io.StringIO()
        with (
            patch.object(fx.sp, "run", return_value=result) as run,
            redirect_stdout(text),
            self.assertRaises(SystemExit) as error,
        ):
            fx.offline(self.m, self.heap)
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(
            text.getvalue().splitlines(),
            ["A refused host budget exhausted", "B refused host budget exhausted"],
        )
        for call, mode in zip(run.call_args_list, "AB", strict=True):
            args = call.args[0]
            self.assertEqual(
                args[-3:], ["--print-plan", "--heap-snapshot", str(self.heap)]
            )
            self.assertEqual(args[args.index("--spec") + 1], str(self.m[mode][0]))

    def test_exit_two_requires_a_negative_plan_and_a_reason(self):
        for record in ({"fits": True, "error": "other"}, {"fits": False}):
            result = subprocess.CompletedProcess([], 2, json.dumps(record))
            with (
                patch.object(fx.sp, "run", return_value=result),
                self.assertRaisesRegex(RuntimeError, "unexplained"),
            ):
                fx.offline(self.m, self.heap)

    def test_server_failure_is_not_an_admission_result(self):
        with (
            patch.object(
                fx.sp, "run", return_value=subprocess.CompletedProcess([], 1, b"")
            ),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            fx.offline(self.m, self.heap)
