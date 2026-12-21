"""NemoChonk GGUF conventions and mixed gateless expert layout."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import mistral5_gguf as G
import checkpoint_mistral5 as M
from gguf_reader import GGML_TYPES, TensorInfo
from gguf_writer import GGUFWriter


class MistralGGUFTest(unittest.TestCase):
    def test_gdp_updates(self):
        for width in (1, 64, 128):
            x = np.arange(24 * 3 * width * 4).reshape(24, 3, width, 4)
            src = x.transpose(1, 0, 2, 3).reshape(-1, 4)
            np.testing.assert_array_equal(G.head_major(src, 24, 3), x.reshape(-1, 4))

    def test_folded_streams(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        x = np.array([-3., 1., 0.])
        for role, factor in (("read", 1), ("write", 2)):
            np.testing.assert_allclose(G.residual_logits(factor * sigmoid(x), role, 0.1), x, atol=1e-6)
        retain = np.diag(1 - 0.1 * sigmoid(-x)).astype(np.float16)
        y = G.residual_logits(retain.astype(np.float32), "retain", 0.1)
        np.testing.assert_allclose(1 - 0.1 * sigmoid(-y), retain.diagonal(), atol=1e-6)
        retain[1, 2] = 1
        with self.assertRaises(M.S.ConvertError):
            G.residual_logits(retain, "retain", 0.1)

    def test_native_layout(self):
        # Native up/down combinations in the six Unsloth Nano GGUFs and the fork's mixed packs.
        pairs = [(17, 21), (17, 17),
                 (11, 10), (11, 18), (11, 22), (16, 17), (16, 19), (16, 22),
                 (17, 16), (17, 18), (17, 19), (17, 22),
                 (18, 10), (18, 17), (18, 18), (18, 21), (18, 22), (18, 39),
                 (21, 10), (21, 18), (21, 21), (22, 21), (22, 22), (39, 18),
                 (39, 21), (39, 22), (39, 39),
                 (19, 16), (16, 16), (10, 11), (11, 12), (12, 14)]
        g = SimpleNamespace(latent=256, ff_exp=256, n_expert=2, moe=list(range(0, 2 * len(pairs), 2)), mtp=None)
        src = G.Source.__new__(G.Source)
        src.block, src.tensors = [i for i in range(len(pairs)) for _ in range(2)], {}
        expected = bytearray()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows"
            with p.open("wb") as f:
                for i, (up, down) in enumerate(pairs):
                    matrices = []
                    for role, fmt in (("up", up), ("down", down)):
                        name = f"blk.{i}.ffn_{role}_exps.weight"
                        t = TensorInfo(name, [256, 256, 2, 1], fmt, GGML_TYPES[fmt], f.tell())
                        src.tensors[name] = (str(p), t.offset, t)
                        rows = [bytes([i * 4 + len(matrices) * 2 + e]) * (t.expected_bytes() // 2) for e in range(2)]
                        f.write(b"".join(rows))
                        matrices.append(rows)
                    for pair in zip(*matrices):
                        expected.extend(b"".join(pair))
            plan = G.Experts(None, g, src)
            self.assertEqual(b"".join(M._job(j) for j in plan.jobs()), expected)
            self.assertEqual(plan.total, len(expected))
            self.assertIn(b"0 17 21 0 47104", plan.layout_text())
            self.assertIn(b"1 17 17 94208 37888", plan.layout_text())
            with self.assertRaises(M.S.ConvertError):
                src.need("blk.0.ffn_up_exps.weight", [2, 256, 512])

    def test_split_source(self):
        g = SimpleNamespace(pattern="ME", n_embd=256, n_expert=2, top_k=1, latent=256, n_head=1,
                            ff_exp=256, ff=256, gdp_heads=1, gdp_conv=4, moe=[0], mtp=None)
        metadata = {"block_count": 1, "embedding_length": 256, "expert_count": 2, "expert_used_count": 1,
                    "moe_latent_size": 256, "attention.head_count": 1, "attention.head_count_kv": [0],
                    "expert_feed_forward_length": [256], "feed_forward_length": [0], "ssm.group_count": 1,
                    "ssm.conv_kernel": 4, "hyper_connection.count": 3, "router_bias_space": "score"}
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, role in enumerate(("up", "down")):
                w = GGUFWriter()
                w.add("split.no", i, "u32")
                w.add("split.count", 2, "u32")
                w.add("split.tensors.count", 2, "u32")
                if i == 0:
                    w.add("general.architecture", "nemochonk")
                    for key, value in metadata.items():
                        fmt = "array:u32" if isinstance(value, list) else "u32" if isinstance(value, int) else None
                        w.add("nemochonk." + key, value, fmt)
                data = bytes([i + 1]) * (2 * 256 * G.R.row_bytes("MXFP4", 256))
                w.add_raw(f"blk.0.ffn_{role}_exps.weight", [256, 256, 2, 1], "MXFP4", data)
                path = Path(directory) / f"tiny-{i+1:05d}-of-00002.gguf"
                w.write(path)
                paths.append(path)
            source = G.Source(M.S.expand_shards(paths[0]), g)
            jobs = G.Experts(None, g, source).jobs()
            self.assertEqual(M._job(next(jobs)), (bytes([1]) * 34816 + bytes([2]) * 34816) * 2)
            for bad in (paths[:1], paths[::-1]):
                with self.assertRaises(M.S.ConvertError):
                    G.Source(bad, g)
            paths[1].write_bytes(paths[1].read_bytes()[:-64])
            with self.assertRaisesRegex(M.S.ConvertError, "truncated"):
                G.Source(paths, g)

    def test_dense_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matrix"
            x = np.zeros((3, 256), dtype=np.float32)
            for fmt in ("F32", "F16", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_XS"):
                with self.subTest(fmt=fmt):
                    path.write_bytes(bytes(3 * G.R.row_bytes(fmt, 256)))
                    # Q6_K decodes a zero block to negative zero. BF16 preserves its sign.
                    bf16 = G.dense_job((str(path), 0, fmt, 256, 3, "BF16", 0, 0))
                    np.testing.assert_array_equal(M.bf16_to_f32(bf16, x.shape), x)
                    mx = G.dense_job((str(path), 0, fmt, 256, 3, "MXFP8", 0, 0))
                    self.assertEqual(mx, M.mxfp8_scaled(x, None))

    def test_unsupported_expert(self):
        g = SimpleNamespace(latent=256, ff_exp=256, n_expert=2, moe=[0], mtp=None)
        src = G.Source.__new__(G.Source)
        name = "blk.0.ffn_up_exps.weight"
        src.block, src.tensors = [0], {name: ("", 0, TensorInfo(name, [256, 256, 2], 0, "F32", 0))}
        with self.assertRaisesRegex(M.S.ConvertError, "unsupported expert type F32"):
            G.Experts(None, g, src)
