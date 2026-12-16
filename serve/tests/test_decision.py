"""Finite-choice validation, compiled paths and probability accounting."""
import contextlib
import math
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from serve.api.decision import decide, request_parts, score_tree
from serve.engine.errors import ClientGone
from serve.engine.process import ProcessEngine
from serve.service_load import ServiceLoad
from serve.util.text import ByteTokenizer


class Decision(unittest.TestCase):
    def test_every_candidate_is_scored_beyond_twenty(self):
        tree = {token: token for token in range(32)}
        calls = []

        def score(prefix, points):
            calls.append((prefix, points))
            return [[float(token) for token in tokens] for _, tokens in points]

        distribution, nodes = score_tree(tree, [100], score, True)
        self.assertEqual(calls, [([100], [((), list(range(32)))])])
        self.assertEqual(nodes, 1)
        self.assertEqual(len(distribution), 32)
        self.assertEqual(max(distribution, key=distribution.get), 31)
        self.assertAlmostEqual(sum(distribution.values()), 1)
        self.assertGreater(distribution[0], 0)

    def test_multitoken_paths_multiply_conditionals(self):
        tree = {1: {2: 0, 3: 1}, 4: 2}

        def score(prefix, points):
            self.assertEqual(prefix, [99])
            self.assertEqual(points, [((), [1, 4]), ((1,), [2, 3])])
            return [[math.log(3), 0], [0, math.log(2)]]

        distribution, nodes = score_tree(tree, [99], score, True)
        self.assertEqual(nodes, 2)
        self.assertAlmostEqual(distribution[0], 0.25)
        self.assertAlmostEqual(distribution[1], 0.5)
        self.assertAlmostEqual(distribution[2], 0.25)

    def test_greedy_only_scores_the_chosen_path(self):
        tree = {1: {2: 0, 3: 1}, 4: {5: 2, 6: 3}}
        calls = []

        def score(_prefix, points):
            calls.extend(points)
            return [[-1, 0]]

        distribution, nodes = score_tree(tree, [99], score, False)
        self.assertEqual(calls, [((), [1, 4]), ((4,), [5, 6])])
        self.assertEqual(nodes, 2)
        self.assertEqual(set(distribution), {3})
        self.assertAlmostEqual(distribution[3], (1 / (1 + math.exp(-1))) ** 2)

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
        def score(_prefix, points, _cancel):
            return [[0] * len(tokens) for _, tokens in points], {"windows": 1}

        reply = decide(svc, parts, score, threading.Event())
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

    def test_engine_retries_serially_when_branch_sessions_do_not_fit(self):
        script = """
import sys
print('INFO decision_scores=1 decision_context=4096')
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('GEN 1 score_paths=:1,2;3:4,5 99'):
        print('SCORE_UNAVAILABLE')
    elif line.startswith('GEN 1 score_choices=1,2 99'):
        print('SCORE 0 1')
    elif line.startswith('GEN 1 score_choices=4,5 99,3'):
        print('SCORE 2 3')
    elif line.startswith('QUIT'):
        break
    else:
        continue
    print('DONE 0 1 1 1 length', flush=True)
"""
        popen = subprocess.Popen
        with mock.patch.object(subprocess, "Popen",
                               lambda _args, **kwargs: popen([sys.executable, "-c", script], **kwargs)):
            engine = ProcessEngine("basalt", [])
        self.addCleanup(engine.close)
        scores, timing = engine.score_paths([99], [((), [1, 2]), ((3,), [4, 5])], threading.Event())
        self.assertEqual(scores, [[0, 1], [2, 3]])
        self.assertEqual(timing["windows"], 2)

    def _slot_engine(self):
        """A 0.7.3-style single-slot engine: it runs every request in slot 0 and scores a plain GEN."""
        script = """
import sys
print('INFO decision_scores=1 batch_slots=1 slot_cache=1 slot0_solo=1 solo_any_slot=1 continuous=1')
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('GEN 1 score_choices=1,2 99'):
        print('SCORE 0 1')
    elif line.startswith('QUIT'):
        break
    else:
        continue
    print('DONE 0 1 1 1 length', flush=True)
"""
        popen = subprocess.Popen
        with mock.patch.object(subprocess, "Popen",
                               lambda _args, **kwargs: popen([sys.executable, "-c", script], **kwargs)):
            engine = ProcessEngine("basalt", [])
        self.addCleanup(engine.close)
        return engine

    def test_a_single_slot_engine_scores_plain_rows_and_marks_slot_0_stale(self):
        engine = self._slot_engine()
        self.assertEqual(engine.batch, 1)
        engine.slot_held[0] = 7
        epoch = engine.slot_epoch[0]
        with engine.solo_turn(threading.Event()):
            scores, _ = engine.score_paths([99], [((), [1, 2])], threading.Event())
        self.assertEqual(scores, [[0, 1]])
        self.assertEqual((engine.slot_held[0], engine.slot_epoch[0]), (0, epoch + 1))
        self.assertTrue(engine.ctl.acquire(blocking=False))    # the control lines were given back
        engine.ctl.release()

    def test_the_solo_turn_waits_for_a_running_slot(self):
        engine = self._slot_engine()
        with engine.slot_cv:
            engine.slot_busy[0] = True
        entered = threading.Event()

        def take():
            with engine.solo_turn(threading.Event()):
                entered.set()
        worker = threading.Thread(target=take)
        worker.start()
        self.assertFalse(entered.wait(1.0))
        with engine.slot_cv:
            engine.slot_busy[0] = False
            engine.slot_cv.notify_all()
        self.assertTrue(entered.wait(5.0))
        worker.join(5.0)

    def test_the_scorer_takes_one_slot_and_refuses_more(self):
        """decision_scorer: a one-slot batch engine scores inside its solo turn; more slots are refused."""
        turns = []

        @contextlib.contextmanager
        def solo_turn(_cancel):
            turns.append("in")
            yield
            turns.append("out")

        def svc(batch):
            engine = SimpleNamespace(info={"decision_scores": 1}, batch=batch, score_paths="score", solo_turn=solo_turn)
            return SimpleNamespace(engine=engine, fifo=threading.Lock(), _vram_gate=lambda _c: iter(()),
                                   ensure_loaded=lambda: None, last_request_at=0)
        one = svc(1)
        with ServiceLoad.decision_scorer(one, threading.Event()) as score:
            self.assertEqual((score, turns), ("score", ["in"]))
        self.assertEqual(turns, ["in", "out"])
        self.assertFalse(one.fifo.locked())
        with self.assertRaisesRegex(ValueError, "one serving slot"):
            with ServiceLoad.decision_scorer(svc(2), threading.Event()):
                pass


if __name__ == "__main__":
    unittest.main()
