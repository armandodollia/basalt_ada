"""Finite-choice validation, compiled paths and probability accounting."""
import math
import threading
import unittest
from types import SimpleNamespace

from serve.api.decision import decide, request_parts, score_tree
from serve.engine.errors import ClientGone
from serve.util.text import ByteTokenizer


class Decision(unittest.TestCase):
    def test_every_candidate_is_scored_beyond_twenty(self):
        tree = {token: token for token in range(32)}
        calls = []

        def score(prefix, tokens):
            calls.append((prefix, tokens))
            return [float(token) for token in tokens]

        distribution, nodes = score_tree(tree, [100], score, True)
        self.assertEqual(calls, [([100], list(range(32)))])
        self.assertEqual(nodes, 1)
        self.assertEqual(len(distribution), 32)
        self.assertEqual(max(distribution, key=distribution.get), 31)
        self.assertAlmostEqual(sum(distribution.values()), 1)
        self.assertGreater(distribution[0], 0)

    def test_multitoken_paths_multiply_conditionals(self):
        tree = {1: {2: 0, 3: 1}, 4: 2}

        def score(prefix, tokens):
            if prefix == [99]:
                self.assertEqual(tokens, [1, 4])
                return [math.log(3), 0]
            self.assertEqual(prefix, [99, 1])
            return [0, math.log(2)]

        distribution, nodes = score_tree(tree, [99], score, True)
        self.assertEqual(nodes, 2)
        self.assertAlmostEqual(distribution[0], 0.25)
        self.assertAlmostEqual(distribution[1], 0.5)
        self.assertAlmostEqual(distribution[2], 0.25)

    def test_contract_with_two_contexts_and_typed_values(self):
        tok = ByteTokenizer()
        svc = SimpleNamespace(
            model="test", tok=tok, engine=SimpleNamespace(last={}),
            encode_prompt=lambda messages, _tools, _options: tok.encode(messages[-1]["content"]),
        )
        parts = request_parts({
            "schema": {"properties": {
                "ready": {"type": "boolean"},
                "step": {"type": "number", "minimum": 2.1, "maximum": 2.3, "multipleOf": 0.1,
                         "x-aggregate": "median"},
            }},
            "contexts": ["alpha", "beta"],
        })
        reply = decide(svc, parts, lambda _prefix, tokens, _cancel: [0] * len(tokens), threading.Event())
        self.assertEqual(reply["object"], "decision")
        self.assertEqual(reply["model"], "test")
        self.assertEqual(len(reply["results"]), 2)
        for entry in reply["results"]:
            self.assertEqual(entry["decision"], {"ready": True, "step": 2.2})
            self.assertEqual(entry["fields"]["step"]["interval_p10_p90"], [2.1, 2.3])
            self.assertAlmostEqual(entry["fields"]["step"]["probability"], 1 / 3)
            self.assertEqual(entry["usage"]["scored_rows"], 2)
        self.assertEqual(reply["timings"]["rounds"], 4)

    def test_cancellation_does_not_start_a_row(self):
        tok = ByteTokenizer()
        svc = SimpleNamespace(model="test", tok=tok, encode_prompt=lambda *_: tok.encode("test"))
        parts = request_parts({"schema": {"x": {"type": "boolean", "description": "test"}}, "contexts": ["test"]})
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(ClientGone):
            decide(svc, parts, lambda *_: self.fail("cancelled row was scored"), cancel)

    def test_rejects_invalid_choices(self):
        for choices in ([], ["same", "same"], [1], [""] * 256):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                request_parts({"schema": {"x": {"type": "choice", "choices": choices, "description": "test"}},
                               "contexts": ["test"]})


if __name__ == "__main__":
    unittest.main()
