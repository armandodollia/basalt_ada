# DeepSeek-V4.1-Flash Lossless Speedup Campaign (RTX 4090)

Paired 450 W ABBA benchmarks on a single NVIDIA RTX 4090 (+700 MHz memory OC, Linux x64, `-DCMAKE_CUDA_ARCHITECTURES=89`) running `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` under SSD spill (`--diag-tier-ram 132 --diag-tier-vram 24 --kv fp8 --spec 6 --draft-experts 32 --route-prior 0.1 --route-tail-skip 4 --script-filter auto`, seed 1).

Baseline: `761c8817c` -> Combined stack (Items 3 + 2 + 1): `af900a4c1`.

Interactive HTML report: [deepseek-v41-flash-lossless-speedups.html](https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-lossless-speedups.html). Compared with later tests: [config explorer](https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html#tests). All benchmarks: [index](README.md).

![DeepSeek-V4.1-Flash RTX 4090 Campaign Charts](deepseek-v41-flash-lossless-speedups.png)

## Summary (Paired ABBA Means vs Baseline `761c8817c`)

| Run | Decision | Commit | Std tok/s | Structured | Coding (28.9K) | Std ms/win | Cold TTFT28 |
|---|---|---|---:|---:|---:|---:|---:|
| **Combined Stack (3+2+1)** | **Merged** | `af900a4c1` | **+31.98%** | **+38.69%** | **+29.38%** | **-20.67%** | **-9.92%** |
| Item 1 · Concurrent RAM fetch | Merged | `8d1178bac` | +20.32% | +34.97% | +9.69% | -16.09% | +12.69% |
| Item 3 · AVX-512 VNNI EXL3 `mul1` | Merged | `68b2431aa` | +5.85% | +5.74% | +5.47% | -2.95% | +5.60% |
| Item 2 · Reclaim duplicate RAM | Merged | `561c6e75b` | +2.22% | +1.03% | +7.47% | -0.11% | -1.79% |
| Item 5 (v5) · Uniform direct SSD | Excluded | `82f79f0f2` | +0.34% | +0.97% | +5.94% | +1.99% | +0.74% |
| Item 8 · Spec window traffic price | Excluded | `f60787056` | +0.53% | -1.31% | +3.47% | +3.38% | +0.31% |
| Item 5 (v8) · Direct SSD (v8 only) | Excluded | `d0e687e45` | +0.42% | +0.86% | -1.94% | -1.26% | n/a |
| Item 6 · Cold expert prediction | Excluded | `6eaa300a8` | -0.18% | -1.03% | -1.46% | -0.51% | -2.17% |
| Item 7 · EXL3 gate/up/down pipe | Excluded | `c3beecc8f` | -0.40% | -0.73% | +3.35% | -0.05% | -3.77% |
| Item 4 · SSD-cost RAM admission | Excluded | `30202b7b3` | -1.51% | -0.30% | +3.84% | +2.39% | +6.95% |
| Item 9 · Extend prefill pipeline | Excluded | `a0821d066` | -2.68% | -0.95% | +1.87% | -0.11% | +0.05% |

## Why the Stack Compounds (Matched A/B Profile)

- **CPU join time:** `118.74 s -> 66.54 s` (-44.0%)
- **PCIe demand fetch:** `1.372 TB` transferred at `26.55 GB/s` (CUDA-timed)
- **Duplicate RAM slots:** `23.42 -> 1.03 / layer` (-95.6%)
- **SSD reads:** `218.20 -> 169.17 GB` (-22.5%, reads/window `9.08 -> 7.43`, -18.2%)
- **SSD wait:** held flat at `26.07 s -> 26.07 s` (solo Item 1 rose to `31.38 s` without Item 2)

## Tests and Quality Calibration (`af900a4c1`)

- **CPU CTest:** 159/159 passed, 0 skips (including `exl3_cpu_parity`).
- **GPU tests:** 6/6 passed twice each (`expert_tier_spill_fetch_test` including bitwise fetched-GPU vs permanent-VRAM parity and `reclaim_beside`, `expert_tier_faults_test` with all 10 CUDA wrappers, `expert_tier_reclaim_test`, `expert_tier_test`, `expert_tier_grow_test`, `expert_tier_v8_homes_test`).
- **Frozen parity:** 411/411 full-vocabulary logit rows bitwise equal (0/0 nats KL).
- **Active KL calibration:** Routing-off teacher-forced matched 128/128 top-1 with mean KL `0.00351` nats (5,873 fetches). Live preset matched 124/128 top-1 with mean KL `0.00651` nats (2,788 fetches). On the unchanged baseline binary itself, changing `--diag-tier-vram` from 24 to 16 (0 fetches) produced mean KL `0.00646` nats, matching the fp16/fp32 GPU EXL3 vs int16/int32 CPU EXL3 precision delta.
- **Flagged outlier:** One stack coding prefill leg took `23.94 s` vs `21.43 s` (baseline `21.42 s` / `21.34 s`) during a coincident storage throughput drop.
