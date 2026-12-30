# DeepSeek-V4.1-Flash SSD Warm-Up, Weighted VRAM, Sub-0.02 KL Pure-Prior, and Worker Pool Benchmarks (RTX 4090)

Paired 450 W RTX 4090 speed sweeps, consecutive 4-run ABBA confirmations, and full-vocabulary paired teacher-forced KL measurements on a single NVIDIA RTX 4090 (24 GiB, CUDA 13.5, Linux x64, `-DCMAKE_CUDA_ARCHITECTURES=89`), AMD Ryzen 7 7800X3D (8c/16t), 64 GiB DDR5-6000, SPCC NVMe Gen4 x4, running `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` under SSD spill (`--kv fp8 --vram-reserve-mib 0 --ram-reserve-mib 1024 --spec 6 --draft-experts 32`).

- **Campaign 1 (Standalone SSD Warm-Up + Pure-Prior KL):** baseline `7fe552aadda7c99887fc9df21612df47c8d1cccd` vs candidate `1ad6c705739ac424e5b1421df0def2af3f780505` (`t3/deepseek-ssd-warm-weighted-vram`, not merged). Note: weighted VRAM did not activate on `1ad6c7057` because this v5 EXL3 pack has per-layer varying uniform blob sizes (22 layers at 8,891,904 B and 18 layers at 11,103,744 B) without per-expert size tables.
- **Campaign 2 (Weighted VRAM + `LP1`/`LP2` Speed + 7800X3D Worker Sweep):** baseline `afeb62bf7f66879e43b8031e1d14505c57343498` (`v0.12.0-ada.2` + tier-aware routing) vs candidate `ad2eae5f81044c9156a99c40ffe3dfeaa5ac8b2a` (`t3/deepseek-weighted-vram`, not merged). Weighted VRAM activated and logged `23 of 384 experts per layer [20..29 weighted] (10 beside the prompt workspaces)`.
- **Raw CSV data (byte-exact SHA-256 verified against Desktop exports):**
  - Campaign 1: [warm-speed.csv](deepseek-v41-flash-ssd-warm-and-weighted-vram/warm-speed.csv), [warm-abba.csv](deepseek-v41-flash-ssd-warm-and-weighted-vram/warm-abba.csv), [warm-quality.csv](deepseek-v41-flash-ssd-warm-and-weighted-vram/warm-quality.csv), [warm-tiers.csv](deepseek-v41-flash-ssd-warm-and-weighted-vram/warm-tiers.csv)
  - Campaign 2: [weighted-speed.csv](deepseek-v41-flash-ssd-warm-and-weighted-vram/weighted-speed.csv), [weighted-abba.csv](deepseek-v41-flash-ssd-warm-and-weighted-vram/weighted-abba.csv), [weighted-tiers.csv](deepseek-v41-flash-ssd-warm-and-weighted-vram/weighted-tiers.csv)

- **Interactive chart:** [config explorer](https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html). **All benchmarks:** [index](README.md)

## Summary Verdicts

1. **Zero-skip pure-prior `LP1` and `LP2` (already available on `7fe552aad` / `afeb62bf7` with zero code changes): Clear winner for sub-0.02 KL speed.**
   - **`LP2`** (`--route-prior 0.45 --route-prior-ram 0.18`, zero expert skipping): **85.95 tok/s** (+29% over original `A0` baseline `66.4 tok/s` and 95% of `Q4`'s `90.47 tok/s`), **0.01808 mean KL** (less than half of `Q4`'s `0.03947`), **94.03% Top-1** (matching original `A0`), 0 repeated 16-grams.
   - **`LP1`** (`--route-prior 0.35 --route-prior-ram 0.14`, zero expert skipping): **80.31 tok/s** (+21% over original `A0`), **0.01246 mean KL** and **96.50% Top-1** (more accurate than original `A0` at `0.01757` KL / `94.03%` Top-1), 0 repeated 16-grams.
2. **Standalone `CoActivation` SSD warm-up (`1ad6c7057`): Rejected for merge.** Predictor hit 63.2% to 66.5% on `A0` (92.7% on `Q4`), but covered only ~8% of `A0`'s ~16,500 SSD misses. Dedicated `A0` ABBA measured +1.44% tok/s (smaller than baseline spread), +0.59% slower window latency (`56.08` vs `55.75 ms`), and +3.1% more demand SSD reads.
3. **Weighted elastic `ext_` VRAM slots (`ad2eae5f8`, `23 [20..29 weighted]`): Rejected for merge.** All 3 RTX 4090 GPU tests passed (`expert_tier_grow_test`, `expert_tier_test`, `expert_tier_reclaim_test`) and weighted placement activated cleanly, but dedicated `Q4` ABBA measured **−1.40% tok/s** (`89.21` vs `90.47 tok/s`, window latency −0.54%, VRAM hit rate flat at `76.65%` vs `76.60%`) and `LP2` was flat (**−0.085%**, `85.88` vs `85.95 tok/s`).
4. **7800X3D `--pool-workers` sweep (`afeb62bf7`, `Q4`): Keep automatic 11 workers.** `--pool-workers 7` regressed **−2.64%** (`88.09 tok/s`, 32.8 GB/s) and `--pool-workers 8` regressed **−1.97%** (`88.69 tok/s`, 33.0 GB/s) against automatic 11 workers (`90.47 tok/s`, 33.45 GB/s).

## Campaign 1: Standalone SSD Warm-Up (`7fe552aad` vs `1ad6c7057`, 450 W, no `--vision`)

All runs used `14` VRAM base homes expanding to flat `23` decode slots.

| Run | Revision | tok/s | ms/window | vs Base | VRAM / Bus / CPU / File % | Demand SSD Reads | Warm (started/used, hit%) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `Q4_base` | `7fe552aad` | 92.158 | 42.996 | base | 76.9 / 9.1 / 14.0 / 0.4 | 6,205 | 2,135 / — |
| `Q4_cand` | `1ad6c7057` | 88.446 | 43.146 | −4.03% | 76.1 / 9.5 / 14.4 / 0.4 | 6,755 | 2,371 / 2,199 (92.7%) |
| `A0_base` | `7fe552aad` | 66.263 | 55.850 | base | 69.9 / 12.4 / 17.7 / 1.3 | 16,211 | — |
| `A0_cand_warm` | `1ad6c7057` | 68.176 | 55.476 | +2.89% | 70.1 / 12.3 / 17.5 / 1.2 | 16,348 | 1,366 / 863 (63.2%) |

**Dedicated `A0` ABBA (`14/136/234` homes exact):**

| Arm | Runs (tok/s) | Mean tok/s | Spread | Mean ms/window | Demand SSD Reads |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline `7fe552aad` | 65.499 / 66.864 | 66.181 | 1.364 | 55.750 | 16,097 mean |
| Candidate `1ad6c7057` | 66.777 / 67.494 | 67.136 (+1.44%) | 0.717 | 56.077 (+0.59%) | 16,589 mean |

## Full-Vocabulary Paired Quality (129,280 vocab, 486 positions, 81 six-token windows)

| Arm | Flags | Mean KL | KL SE | Top-1 | PPL / Exact | 16-gram Loops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A_exact` | none | 0.00000 | 0.00000 | 100.00% | 1.0000 | 0 |
| `LP1_warm` | `prior 0.35`, `prior-ram 0.14`, `warm` (no skip) | **0.01246** | 0.00132 | **96.50%** | **1.0112** | 0 |
| `A0_live` | `prior 0.10`, `tail-skip 4` | 0.01757 | 0.00211 | 94.03% | 1.0284 | 0 |
| `LP2_warm` | `prior 0.45`, `prior-ram 0.18`, `warm` (no skip) | **0.01808** | 0.00200 | **94.03%** | **1.0304** | 0 |
| `A0_cand_warm` | `A0` + `warm` | 0.01836 | 0.00210 | 94.24% | 1.0323 | 0 |
| `Q2` | `0.28 / 0.12 / ssd-skip 0.25 / warm` | 0.03208 | 0.00458 | 92.39% | 1.0543 | 0 |
| `Q4` | `0.40 / 0.16 / ssd-skip 0.25 / warm` | 0.03947 | 0.00598 | 92.18% | 1.0615 | 0 |

## Campaign 2: Weighted VRAM (`afeb62bf7` vs `ad2eae5f8`), `LP1`/`LP2`, and Worker Pool (450 W, `--vision`)

All runs used `--vision` (matching live `"vision": "dynamic"`), placing `10` VRAM base homes beside the 1.5 GiB vision room and expanding to `23` decode slots (flat `23` on `afeb62bf7`, `[20..29 weighted]` on `ad2eae5f8`). `Q4_A1` and `Q4_w7` placed 136 RAM homes while the remaining seven runs placed 135 RAM homes. On `afeb62bf7` / `ad2eae5f8`, `--route-ssd-warm` auto-disables when no skip flag is active, so `LP1` and `LP2` speed runs exercised pure prior routing with zero warm reads.

**Dedicated `Q4` ABBA (`afeb62bf7` vs `ad2eae5f8`):**

| Arm | Runs (tok/s) | Mean tok/s | SD / Spread | ms/window | VRAM / Bus / CPU / File % | Mean SSD Reads |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Baseline `afeb62bf7` (flat `23`) | 91.124 / 89.826 | **90.475** | 0.918 / 1.298 | 43.219 | 76.60 / 9.30 / 14.10 / 0.35 | 6,451.5 |
| Weighted `ad2eae5f8` (`[20..29]`) | 88.879 / 89.531 | 89.205 (−1.40%) | 0.461 / 0.651 | 42.984 (−0.54%) | 76.65 / 9.30 / 14.05 / 0.40 | 6,581.5 |

**`LP1`, `LP2`, and 7800X3D Worker Pool Runs:**

| Run | Revision | Workers | Layout | tok/s | ms/window | vs Ref | VRAM / Bus / CPU / File % | SSD Reads | CPU GB/s |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `LP2_base` | `afeb62bf7` | 11 | flat `23` | **85.954** | 45.652 | base | 77.0 / 9.1 / 13.9 / 0.7 | 8,658 | 33.2 |
| `LP2_cand` | `ad2eae5f8` | 11 | `[20..29]` | 85.881 | 45.929 | −0.085% | 76.9 / 9.2 / 14.0 / 0.7 | 8,510 | 33.3 |
| `LP1_cand` | `ad2eae5f8` | 11 | `[20..29]` | **80.314** | 49.737 | — | 74.3 / 10.5 / 15.2 / 0.8 | 9,662 | 33.4 |
| `Q4_w7` | `afeb62bf7` | 7 | flat `23` | 88.090 | 44.540 | −2.64% vs `Q4_A` | 75.9 / 9.8 / 14.3 / 0.4 | 6,710 | 32.8 |
| `Q4_w8` | `afeb62bf7` | 8 | flat `23` | 88.689 | 43.368 | −1.97% vs `Q4_A` | 76.3 / 9.5 / 14.2 / 0.3 | 6,539 | 33.0 |

## Verification & Council Records

- **Campaign 1 (`1ad6c7057`):** Council of 3 (9.8 bar, 3 rounds): Opus 5.6 **9.8**, GPT-6.3-Astra **9.9**, Gemini 4 Neon **9.9**. All 5 RTX 4090 GPU tests and `check_spills.py` (0 new spills) passed.
- **Campaign 2 (`ad2eae5f8`):** Council of 3 (9.8 bar, 2 rounds): Opus 5.6 **9.8**, GPT-6.3-Astra **9.9**, Gemini 4 Neon **10.0**. All 3 RTX 4090 GPU tests (`expert_tier_grow_test` including Case 8b `LayerMixed` VMM/plain/lend guards, `expert_tier_test`, `expert_tier_reclaim_test`) passed.
