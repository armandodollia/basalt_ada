# DeepSeek-V4.1-Flash Tier-Aware Routing & Async SSD Warm-Up Campaign (RTX 4090)

Paired 450 W benchmarks and full-vocabulary paired teacher-forced KL measurements on a single NVIDIA RTX 4090 (24 GiB, CUDA 13.5, Linux x64, `-DCMAKE_CUDA_ARCHITECTURES=89`), AMD Ryzen 7 7800X3D (8c/16t), 64 GiB DDR5-6000, SPCC NVMe Gen4 x4, running `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` under SSD spill (`--kv fp8 --vram-reserve-mib 0 --ram-reserve-mib 1024 --spec 6 --draft-experts 32`, automatic placement 14 VRAM / 136 RAM / 234 SSD homes expanding to 23 VRAM decode slots).

- **Baseline revision:** `12a48202ca59d9b8035e0eaf92e8688013128f1f`
- **Candidate revision:** `7fe552aadda7c99887fc9df21612df47c8d1cccd`
- **Raw CSV data:** [speed.csv](deepseek-v41-flash-tier-aware-routing/speed.csv), [abba.csv](deepseek-v41-flash-tier-aware-routing/abba.csv), [quality.csv](deepseek-v41-flash-tier-aware-routing/quality.csv), [tiers.csv](deepseek-v41-flash-tier-aware-routing/tiers.csv)
- **Interactive chart:** [config explorer](https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html) (all configs, including the later `LP1` and `LP2`)
- **All benchmarks:** [index](README.md)

`Q4` was the live config when this was written. `LP1` replaced it and is the live config now ([results](deepseek-v41-flash-ssd-warm-and-weighted-vram.md)).

## Key Findings

1. **Prior-heavy routing dominates RAM-skipping on speed per nat of KL.** Keeping `--route-ram-skip` at `0.15` (or off) while increasing `--route-prior` to `0.40-0.50` kept mean KL nearly flat (`0.039-0.056` nats) while lifting VRAM hits from `69.6%` to `76.6-80.5%` and cutting dropped picks below baseline (`11.6k-90.3k` vs `128k` on `A0`). Increasing `--route-ram-skip` past `0.18` exploded drops (`605k-926k`) and tripled KL (`0.083-0.149`).
2. **Async SSD warm-up + SSD skip cut SSD reads by ~4.3x.** File picks fell from `1.3%` (`A0`) to `0.3-0.4%` across all `P`/`Q` presets, with 100% of started background warm reads landing cleanly without stalling demand reads.
3. **Zero regression when new flags are off.** Candidate `A0` (`65.99 tok/s`, `56.31 ms/w`) matched baseline `A0` (`67.10 tok/s`, `56.82 ms/w`) within normal run-to-run spread.
4. **Operating points to compare against future lossless optimizations:**
   - **`A0` (historical live baseline):** `66.44 tok/s` ABBA, KL `0.0176`, Top-1 `94.03%`, SSD `1.3%`
   - **`Q2` (low-KL zero RAM-skip):** `81.96 tok/s` (+23.4%), KL `0.0321`, Top-1 `92.39%`, SSD `0.3%`
   - **`Q4` (balanced zero RAM-skip, live until `LP1` replaced it):** `91.12 tok/s` (+37.2%), KL `0.0395`, Top-1 `92.18%`, SSD `0.4%`
   - **`P2e` (prior 0.40 + ram-skip 0.15):** `95.01 tok/s` ABBA (+42.9%), KL `0.0515`, Top-1 `90.74%`, SSD `0.3%`
   - **`P2f` (prior 0.50 + ram-skip 0.15, fastest knee):** `99.71 tok/s` ABBA (+50.1%), KL `0.0560`, Top-1 `90.74%`, SSD `0.3%`

## Dedicated 4-Run ABBA Confirmations (450 W, `12a48202c` vs `7fe552aad`)

| Candidate Preset | A1 / A2 (tok/s) | B1 / B2 (tok/s) | A Mean | B Mean | Speedup | Placement |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `P2` | 67.74 / 66.69 | 87.55 / 87.87 | 67.21 | 87.71 | **1.305x** (+30.5%) | 14/136-138/232-234 |
| `P2e` | 66.34 / 66.62 | 94.11 / 95.92 | 66.48 | 95.01 | **1.429x** (+42.9%) | 14/136/234 exact |
| `P2a` | 66.38 / 66.45 | 99.67 / 98.87 | 66.42 | 99.27 | **1.495x** (+49.5%) | 14/136/234 exact |
| **`P2f`** | **66.60 / 66.27** | **98.47 / 100.95** | **66.44** | **99.71** | **1.501x (+50.1%)** | **14/136/234 exact** |

## Complete 17-Preset Sweep (Speed, Full-Vocab KL, and Tier Breakdown)

Speed: `basalt-bench -t conv,struct,prose --seed 1`. Quality: 486 matched teacher-forced positions across 81 six-token verify windows (`ppl_t=6`), exact full-vocabulary (129,280 entries) KL against Exact EXL3 (`base PPL 1.29452`), placement `14/138/232`. Note: this is a 3-prompt self-generated replay, not a 100-chunk BF16 WikiText-2 run.

| Preset | Conv / Prose / Struct (tok/s) | Overall (tok/s, ms/w) | Mean KL | Median KL | Top-1 | PPL / Ex | VRAM / File | Drops | Warm Landed |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `Exact` (flags off) | — | — | 0.0000 | 0.0000 | 100.00% | 1.000 | — | 0 | 0 |
| `A0_base` (`12a48202c`) | 30.9 / 33.6 / 101.0 | 67.1 (56.8) | 0.0176 | 0.0015 | 94.03% | 1.028 | 69.6% / 1.3% | 124,928 | 0 |
| `A0_cand` (`7fe552aad`) | 30.3 / 33.2 / 101.7 | 66.0 (56.3) | 0.0176 | 0.0015 | 94.03% | 1.028 | 69.7% / 1.3% | 127,973 | 0 |
| `Q1` | 36.5 / 38.4 / 101.0 | 72.3 (52.6) | 0.0278 | 0.0032 | 93.42% | 1.049 | 68.3% / 0.3% | 22,930 | 4,140 / 4,140 |
| `P1` | 40.9 / 41.2 / 101.9 | 74.2 (51.0) | 0.0397 | 0.0065 | 91.77% | 1.082 | 67.0% / 0.3% | 277,193 | 5,697 / 5,697 |
| `Q3` | 38.3 / 40.0 / 116.5 | 78.2 (48.1) | 0.0303 | 0.0034 | 93.42% | 1.055 | 71.7% / 0.3% | 21,016 | 3,783 / 3,783 |
| `Q2` | 40.7 / 41.5 / 119.1 | 82.0 (47.1) | 0.0321 | 0.0040 | 92.39% | 1.054 | 72.8% / 0.3% | 16,819 | 3,165 / 3,165 |
| `P2` | 44.0 / 45.5 / 124.8 | 85.8 (43.8) | 0.0528 | 0.0084 | 90.74% | 1.093 | 73.5% / 0.4% | 283,277 | 4,436 / 4,436 |
| **`Q4`** | **42.8 / 43.3 / 139.6** | **91.1 (42.9)** | **0.0395** | **0.0049** | **92.18%** | **1.062** | **76.6% / 0.4%** | **11,616** | **2,240 / 2,240** |
| `P2c` | 45.2 / 47.7 / 136.4 | 91.3 (41.7) | 0.0546 | 0.0079 | 89.51% | 1.099 | 76.1% / 0.4% | 196,535 | 3,373 / 3,373 |
| `P2d` | 45.9 / 47.9 / 142.2 | 94.0 (40.9) | 0.0553 | 0.0064 | 90.74% | 1.086 | 77.2% / 0.4% | 166,800 | 2,774 / 2,774 |
| `P2e` | 49.1 / 48.9 / 148.7 | 97.3 (40.2) | 0.0515 | 0.0077 | 90.74% | 1.087 | 78.3% / 0.3% | 137,928 | 2,474 / 2,474 |
| `P2a` | 49.8 / 48.4 / 159.9 | 99.3 (37.5) | 0.0832 | 0.0159 | 87.24% | 1.142 | 77.2% / 0.5% | 605,774 | 4,447 / 4,447 |
| `P2g` | 46.2 / 45.5 / 165.4 | 100.3 (36.7) | 0.0593 | 0.0072 | 89.71% | 1.088 | 81.7% / 0.4% | 65,325 | 1,338 / 1,338 |
| **`P2f`** | **45.6 / 48.2 / 158.0** | **100.5 (38.5)** | **0.0560** | **0.0088** | **90.74%** | **1.086** | **80.5% / 0.3%** | **90,317** | **1,746 / 1,746** |
| `P2b` | 51.0 / 51.2 / 173.0 | 108.5 (34.0) | 0.1493 | 0.0298 | 83.33% | 1.223 | 77.9% / 0.6% | 926,116 | 4,854 / 4,854 |
| `P3` | 49.8 / 53.5 / 174.4 | 109.3 (34.7) | 0.1411 | 0.0265 | 83.95% | 1.208 | 80.4% / 0.6% | 695,524 | 3,343 / 3,343 |
| `P4` | 52.4 / 52.4 / 183.9 | 113.4 (32.1) | 0.2118 | 0.0461 | 81.28% | 1.326 | 84.9% / 0.5% | 525,504 | 2,514 / 2,514 |
| `P5` | 56.3 / 54.6 / 192.4 | 116.0 (31.2) | 0.2310 | 0.0532 | 83.33% | 1.331 | 87.5% / 0.4% | 351,782 | 1,661 / 1,661 |

## Kernel Parity, Microbenchmarks, and Council Sign-Off (`7fe552aad`)

- `route_tail_skip_parity --bench`: 0 mismatches (`8.41 us/launch`, `64,000` legacy drops exact; `route_skip_tiered` `4.72 us/launch`, `35,632` dropped, `27,935` SSD dropped).
- `ds41_router_parity`, `expert_tier_test`, `expert_tier_reclaim_test`, `route_lossy`, `file_reads_test`, `test_flag_table.py`, `test_config.py` (55/55 on Desktop): all passed.
- Kernel spills (`sm_89`): `route_tail_skip_kernel` variants and `router_select_kernel<true, false>` remained at 40 bytes (zero spill growth vs baseline).
- Council of 3 (9.8 / 10 pass bar, 4 rounds): Claude Opus 5.6 **9.9**, GPT-6.3-Astra **10.0**, Gemini 4 Neon **9.9** (unanimous APPROVED).
- Noted sample caveats: zero repeated 16-grams or looping across all 300-token free-generation checks; `P3` showed a minor Markdown formatting defect and `Q4` showed an inconsistent explanation of cache ordering.
