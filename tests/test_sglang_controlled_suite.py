import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from experiments.sglang_controlled_suite import read_stream
from experiments.analyze_sglang_controlled_suite import analyze, MARKER


def event(index, ids, finish=None):
    payload = dict(index=index, output_ids=ids,
                   meta_info=dict(id=f"r{index}", finish_reason=finish))
    return [f"data: {json.dumps(payload)}\n".encode(), b"\n"]


class ControlledSuiteTest(unittest.TestCase):
    def test_interleaved_stream_and_eos(self):
        lines = event(1, [3]) + event(0, [1], {"type": "stop", "matched": 1})
        lines += event(1, [3, 4], {"type": "length", "length": 2})
        result = read_stream(lines + [b"data: [DONE]\n", b"\n"], 2, 2, False)
        self.assertEqual([r["token_ids"] for r in result], [[1], [3, 4]])

    def test_rejects_incomplete_or_changed_stream(self):
        for lines in (event(0, [1]), event(0, [1]) + event(0, [2])):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                read_stream(lines + [b"data: [DONE]\n", b"\n"], 1, 2, True)

    def write_arm(self, root, name, token=9, bs=1):
        arm = root / name
        (arm / "measure").mkdir(parents=True)
        (arm / "measure/summary.json").write_text(json.dumps({"all_passed": True, "cases": [
            dict(key="eos", run=0, prompts=["test"], ignore_eos=False,
                 requests=[dict(request_id="r0", token_ids=[token], finish_reason={"type":"stop"})])]}))
        record = dict(forward_mode="EXTEND", batch_size=bs, can_run_graph=False,
                      rows=[dict(request_id="r0", output_position=0, batch_row=0)])
        (arm / "server.log").write_text(MARKER + json.dumps(record) + "\n")

    def test_exact_comparison_retains_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_arm(root, "arm0-native")
            self.write_arm(root, "arm1-save")
            self.assertTrue(analyze(root)["all_passed"])
            self.write_arm(root, "arm2-load", token=10)
            result = analyze(root)
            self.assertFalse(result["all_passed"])
            self.assertFalse(result["comparisons"][1]["differences"][0]["output_equal"])

    def test_rejects_uncontrolled_prefill(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_arm(root, "arm0-native")
            self.write_arm(root, "arm1-load", bs=2)
            with self.assertRaisesRegex(ValueError, "prefill was not"):
                analyze(root)

    def test_analysis_cli_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_arm(root, 'arm0-native')
            self.write_arm(root, 'arm1-load', token=10)
            result = subprocess.run([sys.executable, '-m', 'experiments.analyze_sglang_controlled_suite',
                                     str(root), '--output', str(root / 'analysis.json')],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(json.loads((root / 'analysis.json').read_text())['all_passed'])

    def test_rejects_missing_requested_graph_transition(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('arm0-native', 'arm1-load'):
                self.write_arm(root, name)
                path = root / name / 'measure/summary.json'
                data = json.loads(path.read_text())
                data['cases'][0]['expected_decode_sizes'] = [64, 38]
                path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'transition missing'):
                analyze(root)


if __name__ == "__main__":
    unittest.main()
