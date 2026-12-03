import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest


PLANNER = sys.argv.pop(1)
RESIDUAL_WIDTH = 4 * 2560


class LoopAdapterPlanTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.checkpoint = pathlib.Path(temp.name) / "adapter.safetensors"
        self.sidecar = {
            "version": 3,
            "arch": "qwen4_exp",
            "loop_config": {
                "mode": "gated_workspace",
                "core_start": 2,
                "core_end": 4,
                "entry_rank": 1,
                "mixer_rank": 1,
                "max_passes": 8,
                "coda_lora_layers": 0,
                "lora_alpha": 32.0,
                "per_pass_conditioning": True,
            },
        }
        self.checkpoint.with_suffix(".json").write_text(json.dumps(self.sidecar), encoding="utf-8")
        shapes = {
            "workspace_entry.entry_a": [1, 2 * RESIDUAL_WIDTH],
            "workspace_entry.entry_b": [RESIDUAL_WIDTH, 1],
        }
        for step in range(2):
            shapes[f"core_steps.{step}.mixer.mix_a"] = [1, RESIDUAL_WIDTH]
            shapes[f"core_steps.{step}.mixer.mix_b"] = [RESIDUAL_WIDTH, 1]

        header = {"__metadata__": None}
        end = 0
        for name, shape in shapes.items():
            start, end = end, end + 4 * shape[0] * shape[1]
            header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, end]}
        encoded = json.dumps(header).encode()
        self.checkpoint.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(end))

    def plan(self, *args):
        return subprocess.run(
            [PLANNER, "--loop-adapter", str(self.checkpoint), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_default_loop_accounts_for_one_additional_pass(self):
        result = self.plan()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 passes: 1 extra GDN states, 1 extra QSA caches", result.stdout)

    def test_each_extra_pass_gets_its_own_state(self):
        result = self.plan("--loop-passes", "3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("3 passes: 2 extra GDN states, 2 extra QSA caches", result.stdout)

    def test_one_pass_uses_only_base_state(self):
        result = self.plan("--loop-passes", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 passes: 0 extra GDN states, 0 extra QSA caches", result.stdout)

    def test_loop_state_can_exceed_a_pool_that_fits_the_base_model(self):
        args = ["--max-context", "32768", "--pool", "560000000"]
        stock = subprocess.run([PLANNER, *args], capture_output=True, text=True, timeout=10)
        self.assertEqual(stock.returncode, 0, stock.stderr)
        result = self.plan(*args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("VRAM pool; reduce --max-context", result.stderr)

    def test_passes_cannot_exceed_checkpoint_limit(self):
        result = self.plan("--loop-passes", "9")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("passes are outside", result.stderr)

    def test_truncated_tensor_payload_is_rejected(self):
        with self.checkpoint.open("r+b") as checkpoint:
            checkpoint.truncate(self.checkpoint.stat().st_size - 1)
        result = self.plan()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid FP32 tensor range or shape", result.stderr)


if __name__ == "__main__":
    unittest.main()
