"""CPU checks for request/step alignment and divergence evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.analyze_sglang_batch_diagnostic import analyze, MARKER


class BatchDiagnosticTest(unittest.TestCase):
    def test_rejects_empty_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "no complete request evidence"):
                analyze(Path(directory))

    def make_arm(self, root, name, token, chosen=None, duplicate=False):
        arm = root / name
        (arm / "measure").mkdir(parents=True)
        row = {"request_id": name, "output_position": 0, "seq_len": 25,
               "argmax": token if chosen is None else chosen,
               "top_ids": [10, 20, 30, 40, 50],
               "top_logits": [1.0, 1.0, 0.5, 0.4, 0.3]}
        record = {"batch_size": 1, "forward_mode": "EXTEND",
                  "can_run_graph": False, "rows": [row]}
        line = "prefix " + MARKER + json.dumps(record) + "\n"
        (arm / "server.log").write_text(line * (2 if duplicate else 1))
        (arm / "measure/summary.json").write_text(json.dumps({"runs": [
            {"requests": [{"request_id": name, "token_ids": [token]}]}]}))

    def test_first_divergence_preserves_tie_and_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_arm(root, "arm0-native-custom", 10)
            self.make_arm(root, "arm1-load", 20)
            result = analyze(root)
            diff = result["first_divergences"][0]
            self.assertEqual(diff["first_difference_one_based"], 1)
            self.assertEqual(diff["tokens"], [10, 20])
            self.assertTrue(all(e["top1_minus_top2"] == 0 for e in diff["examples"]))
            self.assertTrue(all(e["batch_size"] == 1 for e in diff["examples"]))
            self.assertEqual(result["arms"][0]["tokens_joined_and_argmax_verified"], 1)

    def test_rejects_wrong_request_step_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_arm(root, "arm0-native-custom", 10, chosen=20)
            with self.assertRaisesRegex(ValueError, "differs from captured argmax"):
                analyze(root)

    def test_rejects_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_arm(root, "arm0-native-custom", 10, duplicate=True)
            with self.assertRaisesRegex(ValueError, "duplicate diagnostic row"):
                analyze(root)


if __name__ == "__main__":
    unittest.main()
