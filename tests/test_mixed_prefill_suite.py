"""Protect the paired benchmark from silently comparing different outputs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.mixed_prefill_suite import main


def profile_payload(*, tokens: list[int], plan_seconds: float, stage_seconds: dict) -> dict:
    return {
        "passed": True,
        "correctness_passed": True,
        "overlap_observed": True,
        "requests": {
            "long": {"ttft_seconds": 0.1},
            "short": {"ttft_seconds": 0.02, "total_seconds": 0.2},
        },
        "token_ids": {"long": tokens, "short": [12095, 13, 576, 6722]},
        "mixed_chunk_decode_steps_delta": 2,
        "chunk_attention_plan_calls_delta": 3 if plan_seconds else 0,
        "chunk_attention_plan_seconds_delta": plan_seconds,
        "chunk_attention_plan_stages_seconds_delta": stage_seconds,
        "actual_stagger_ms": 10.0,
    }


class MixedPrefillSuiteTests(unittest.TestCase):
    def run_suite(self, output: Path, payloads: list[dict]) -> None:
        results = [
            subprocess.CompletedProcess([], 0, json.dumps(payload), "")
            for payload in payloads
        ]
        argv = ["mixed_prefill_suite", "--model", "model", "--output", str(output),
                "--pairs", "1", "--compare-chunk-backends"]
        with patch.object(sys, "argv", argv), patch(
            "experiments.mixed_prefill_suite.subprocess.run", side_effect=results,
        ):
            main()

    def test_records_plan_stages_for_matching_pair(self):
        zero = {"metadata": 0.0, "tensor": 0.0, "wrapper_plan": 0.0}
        stages = {"metadata": 0.001, "tensor": 0.002, "wrapper_plan": 0.003}
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "matched"
            self.run_suite(output, [
                profile_payload(tokens=[3555, 374, 279, 1790], plan_seconds=0, stage_seconds=zero),
                profile_payload(tokens=[3555, 374, 279, 1790], plan_seconds=0.006,
                                stage_seconds=stages),
            ])
            summary = json.loads((output / "summary.json").read_text())
            self.assertTrue(summary["all_passed"])
            self.assertEqual(summary["plan_stage_medians_seconds"]["chunk_flashinfer"], stages)
            self.assertAlmostEqual(summary["paired_deltas"][0]["chunk_attention_plan_seconds"],
                                   0.006)

    def test_rejects_pair_with_different_tokens_after_correct_prefix(self):
        zero = {"metadata": 0.0, "tensor": 0.0, "wrapper_plan": 0.0}
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "mismatch"
            with self.assertRaisesRegex(RuntimeError, "token mismatch"):
                self.run_suite(output, [
                    profile_payload(tokens=[3555, 374, 279, 1790, 1],
                                    plan_seconds=0, stage_seconds=zero),
                    profile_payload(tokens=[3555, 374, 279, 1790, 2],
                                    plan_seconds=0.006, stage_seconds=zero),
                ])
            summary = json.loads((output / "summary.json").read_text())
            self.assertFalse(summary["all_passed"])
            self.assertEqual(len(summary["runs"]), 2)


if __name__ == "__main__":
    unittest.main()
