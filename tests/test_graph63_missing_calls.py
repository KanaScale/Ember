import json
from pathlib import Path
import unittest

from ember.research.graph63_missing_calls import bind_trace, missing_nodes, offline_source_matrix
from experiments.build_graph63_missing_recipes import build


ORACLE = Path(__file__).resolve().parents[1] / "experiments/results/h20-2026-11-30-s1-single-bucket-oracle"


class Graph63MissingCallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = json.loads(next(ORACLE.glob("graph_63*.json")).read_text())
        cls.old = json.loads((ORACLE / "ember-gemm-calls-63.json").read_text())

    def live_trace(self):
        scopes = {"event": "graph", "embedding": "embedding", "push": "push",
                  "rmsnorm": "norm", "fused_rmsnorm": "norm",
                  "attention": "attention", "merge": "attention",
                  "all_gather": "all_gather", "softcap": "softcap"}
        missing = missing_nodes(self.graph, self.old)
        merges = [i for i, f in missing.items() if f == "merge"]
        calls = []
        attention_index = 0
        for i, f in missing.items():
            if f in ("event", "merge"):
                continue
            nodes = [i]
            if f == "attention":
                nodes.append(merges[attention_index])
                attention_index += 1
            calls.append({"scope": scopes[f], "nodes": nodes,
                          "metadata": {"synthetic": True}})
        return {"capture_index": 63, "graph_nodes": 1095, "calls": calls,
                "node_functions": [n["params"].get("function_name", n["type"])
                                   for n in self.graph["nodes"]]}

    def test_exact_oracle_coverage_and_slot_layout(self):
        matrix = offline_source_matrix(self.graph, self.old)
        self.assertEqual(len(matrix), 390)
        self.assertEqual(sum(x["family"] == "push" for x in matrix), 129)
        self.assertTrue(all(x["parameter_slots"] == [{"index": 0, "bytes": 80,
            "source": "push_group_ready.current_packed(rank, sequence, call_id)",
            "binding": "current_provider_pack"}] for x in matrix if x["family"] == "push"))
        self.assertEqual(len(bind_trace(self.graph, self.old, self.live_trace())), 390)

    def test_missing_or_duplicate_call_rejected(self):
        trace = self.live_trace()
        trace["calls"].pop()
        with self.assertRaisesRegex(ValueError, "lacks nodes"):
            bind_trace(self.graph, self.old, trace)
        trace = self.live_trace()
        trace["calls"].append(dict(trace["calls"][0]))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            bind_trace(self.graph, self.old, trace)

    def test_reordered_graph_and_wrong_scope_rejected(self):
        trace = self.live_trace()
        trace["node_functions"][1] = "wrong"
        with self.assertRaisesRegex(ValueError, "differs"):
            bind_trace(self.graph, self.old, trace)
        trace = self.live_trace()
        trace["calls"][0]["scope"] = "push"
        with self.assertRaisesRegex(ValueError, "lacks nodes"):
            bind_trace(self.graph, self.old, trace)

    def test_fresh_graph_structure_gate(self):
        trace = self.live_trace()
        result = build(self.graph, self.old, self.graph, trace)
        self.assertFalse(result["target_rank_current_params_available"])
        altered = json.loads(json.dumps(self.graph))
        altered["dependencies"].pop()
        with self.assertRaisesRegex(ValueError, "edge/PDL"):
            build(self.graph, self.old, altered, trace)


if __name__ == "__main__":
    unittest.main()
