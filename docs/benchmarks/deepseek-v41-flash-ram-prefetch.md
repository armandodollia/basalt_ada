# DeepSeek-V4.1-Flash RAM-to-VRAM Predictive Prefetch Campaign (RTX 4090)

Paired 450 W benchmarks and full-vocabulary paired teacher-forced KL measurements on a single NVIDIA RTX 4090 (24 GiB, CUDA 13.5, Linux x64, `-DCMAKE_CUDA_ARCHITECTURES=89`), AMD Ryzen 7 7800X3D (8c/16t), 64 GiB DDR5-6000, SPCC NVMe Gen4 x4, running `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` under SSD spill (`--kv fp8 --vram-reserve-mib 0 --ram-reserve-mib 1024 --spec 6 --draft-experts 32`, automatic placement 14 VRAM / 136 RAM / 234 SSD homes expanding to 23 VRAM decode slots).

- **Baseline revision:** `7fe552aadda7c99887fc9df21612df47c8d1cccd`
- **Candidate revision (not merged):** `a3ff436bd88f81a93a96b653f6d5cd777d64664c` (`t3/deepseek-ram-prefetch`)
- **Raw CSV data:** [speed.csv](deepseek-v41-flash-ram-prefetch/speed.csv), [abba.csv](deepseek-v41-flash-ram-prefetch/abba.csv), [quality.csv](deepseek-v41-flash-ram-prefetch/quality.csv), [tiers.csv](deepseek-v41-flash-ram-prefetch/tiers.csv)

- **Interactive chart:** [config explorer](https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html#tests). **All benchmarks:** [index](README.md)

## Verdict

**Rejected for merge.** Despite achieving a 70% to 76% RAM-to-VRAM prediction hit rate and staying accuracy-neutral (all paired ΔKL 95% intervals include zero), `--prefetch-ram` regressed decode speed in dedicated 450 W ABBA on both `Q4` (**−6.20%**) and `A0 + warm` (**−4.09%**), while leaving `P2f` flat (**−0.01%** in single sweep).

## Root Causes

1. **PCIe DMA vs DDR5 CPU contention.** At `--prefetch-ram 4`, `Q4` transferred ~736 GiB ahead over PCIe (~185 GiB unused misses) concurrently with the 7800X3D executing 11.5% CPU experts (34.1 GB/s CPU pool throughput on dual-channel DDR5-6000). Both pull from the same host memory controller, so speculative DMA directly slows CPU expert execution.
2. **Per-layer lookahead overhead.** `Q4` window time grew by +2.09 ms/window across 40 layers (~52 µs/layer), consistent with launching layer `L+1`'s early router on a side stream and waiting up to 100 µs on the host every layer.
3. **Adaptive `bus_share_` distortion.** In-flight prefetches skipped `bus_share_` observations and occupied scratch bank room ahead of unpredicted misses, pulling small-window `bus_share_` down from 49% (`51/44%` in ABBA) to 24% (`27/30%` in ABBA, 16% on `P2f`).

## Dedicated 4-Run ABBA Confirmations (450 W, `7fe552aad` vs `a3ff436bd`, `--prefetch-ram 4`)

| Preset | A1 / A2 (tok/s) | B1 / B2 (tok/s) | A Mean | B Mean | Change | Placement |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `Q4` | 91.35 / 90.86 | 85.42 / 85.49 | 91.10 | 85.45 | **−6.20%** | 14/136/234 exact |
| `A0 + warm` | 68.09 / 65.37 | 63.81 / 64.20 | 66.73 | 64.00 | **−4.09%** | 14/136/234 exact |

Note: `A0` baseline ABBA had a 4.08% spread (`68.09` vs `65.37 tok/s`) and offline quality scoring briefly overlapped the start of `A0_A1`. Both `B` runs still regressed below both `A` runs.

## Speed Sweep & Telemetry (450 W, `conv,struct,prose --seed 1`)

| Run | Conv / Struct / Prose (tok/s) | Overall (tok/s, ms/w) | vs Base | VRAM / Bus / CPU / File % | Prefetch Hit | Warm Hit | Bus Share (S/L) |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| `Q4_base` (`7fe552aad`) | 41.8 / 138.3 / 44.1 | 89.61 (42.94) | base | 76.5 / 9.3 / 14.3 / 0.3 | — | n/a (2,283 landed) | 49 / 50 |
| `Q4_pf0` (`--prefetch-ram 0`) | 43.4 / 140.1 / 44.9 | 90.85 (43.03) | +1.38% | 76.4 / 9.3 / 14.3 / 0.4 | — | 93.6% (2,000 / 2,138) | 47 / 50 |
| `Q4_pf4` (`--prefetch-ram 4`) | 38.6 / 135.5 / 39.5 | 85.83 (45.48) | −4.22% | 76.6 / 12.0 / 11.5 / 0.3 | 75.6% (59,417 / 78,649) | 95.0% (2,726 / 2,871) | 24 / 51 |
| `Q4_pf8` (`--prefetch-ram 8`) | 38.4 / 135.3 / 40.0 | 85.62 (45.75) | −4.45% | 76.9 / 11.9 / 11.2 / 0.3 | 73.9% (66,293 / 89,729) | 94.4% (2,524 / 2,674) | 23 / 50 |
| `Q4_pf16` (`--prefetch-ram 16`) | 37.4 / 134.8 / 39.3 | 83.92 (45.63) | −6.35% | 76.3 / 12.0 / 11.7 / 0.3 | 74.6% (59,957 / 80,381) | 94.4% (2,599 / 2,754) | 50 / 51 |
| `A0_base` (`7fe552aad`) | 30.3 / 101.5 / 33.1 | 66.26 (55.77) | base | 69.7 / 12.4 / 18.0 / 1.3 | — | 0 | 22 / 52 |
| `A0_pf` (`N=4`) | 28.9 / 97.5 / 33.0 | 64.00 (58.85) | −3.42% | 69.8 / 15.8 / 14.4 / 1.3 | 69.6% (79,209 / 113,841) | 85.1% (709 / 833) | 20 / 48 |
| `A0_pf_warm` (`N=4` + warm) | 29.2 / 96.4 / 32.9 | 64.18 (58.60) | −3.15% | 69.7 / 15.7 / 14.6 / 1.2 | 69.8% (71,055 / 101,741) | 75.3% (1,789 / 2,375) | 50 / 50 |
| `P2f_base` (`7fe552aad`) | 48.6 / 157.6 / 47.0 | 99.54 (38.66) | base | 79.9 / 7.5 / 12.6 / 0.4 | — | n/a (1,838 landed) | 23 / 50 |
| `P2f_pf` (`N=4`) | 46.5 / 155.7 / 48.4 | 99.53 (39.31) | −0.01% | 80.7 / 9.2 / 10.1 / 0.3 | 74.9% (38,326 / 51,145) | 91.2% (1,927 / 2,114) | 16 / 49 |

## Full-Vocab Paired Quality (486 positions, 129,280 vocab, `14/138/232` placement)

| Arm | Archived KL | Candidate KL | ΔKL (95% CI) | Archived Top-1 | Candidate Top-1 | PPL / Exact | 16-gram Loops |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `Q4_pf` | 0.03947 | 0.03984 | +0.00038 (−0.00437..+0.00468) | 92.18% | 92.80% | 1.05722 | 0 |
| `A0_pf_warm` | 0.01757 | 0.01823 | +0.00066 (−0.00038..+0.00172) | 94.03% | 94.65% | 1.02997 | 0 |
| `P2f_pf` | 0.05600 | 0.05517 | −0.00083 (−0.00345..+0.00184) | 90.74% | 90.53% | 1.08295 | 0 |

## Positive Carryover Findings

- The **no-waste SSD warm-up + `warm_used` hit-rate telemetry** (part of `a3ff436bd`) achieved **93.6% to 95.0%** warm hit rate on `Q4` and **75.3% to 85.1%** on `A0`, eliminating ~2,141 synchronous demand SSD reads on `A0_pf_warm`.
- All 5 RTX 4090 GPU tests (`expert_tier_test`, `expert_tier_reclaim_test`, `route_tail_skip_parity --bench`, `ds41_router_parity`, `kv_disk_prefetch_test`) passed with zero spill growth vs `7fe552aad`.
- Council of 3 (9.8 bar, 3 rounds): Claude Opus 5.6 **9.8**, GPT-6.3-Astra **10.0**, Gemini 4 Neon **9.9** (unanimous PASS on code correctness; rejected solely on measured RTX 4090 ABBA speed regression).
