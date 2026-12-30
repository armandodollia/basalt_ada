# DeepSeek-V4.1-Flash benchmarks (RTX 4090)

`LP1` (`deepseek-v4.1-flash`) is the default live config at 78.54 tok/s sweep (77.55 ABBA, 40.6 tok/s live coding) and 0.01246 mean KL. `P2f` (`deepseek-v4.1-flash-fast`, `reasoning-effort: medium`) is also live as an explicit fast alias at 100.53 tok/s sweep (99.71 ABBA, 57.6 tok/s live coding, 0 loops) and 0.05600 mean KL.

**[Open the interactive config explorer](https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html)** to compare all 23 routing configs, switch axes (mean KL, Top-1, PPL ratio, SSD share), filter families, and copy JSON or CLI settings. It also works offline from a local checkout at [deepseek-v41-flash-explorer.html](deepseek-v41-flash-explorer.html).

## Speed vs. accuracy frontier

Click the chart to open the interactive explorer.

<a href="https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/pareto-kl-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="img/pareto-kl-light.png">
    <img alt="DeepSeek-V4.1-Flash RTX 4090 speed against mean KL Pareto frontier across all 23 routing configs" src="img/pareto-kl-dark.png" width="840">
  </picture>
</a>

## Pick a config

| Config | Use it for | Speed (tok/s) | Mean KL | Top-1 |
|---|---|---:|---:|---:|
| **`LP1` (live default)** | Best quality. It never skips an expert (`deepseek-v4.1-flash`) | 78.54 sweep, 77.55 ABBA | 0.01246 | 96.50% |
| `LP2` | Most speed under 0.020 mean KL. It never skips an expert | 85.95 | 0.01808 | 94.03% |
| `LP4` | Fast zero-skip pick. Beats `Q4` on speed, KL and Top-1 | 92.01 sweep, 92.60 ABBA | 0.03643 | 92.80% |
| **`P2f` (live fast)** | Most speed before quality falls off (`deepseek-v4.1-flash-fast`, 57.6 tok/s live coding) | 100.53 sweep, 99.71 ABBA | 0.05600 | 90.74% |
| `A0` | The old baseline, kept for comparison | 67.10 sweep, 66.44 ABBA | 0.01757 | 94.03% |

Put the keys in the DeepSeek entry under `models` in `basalt_home.json`, and remove any other `route-` keys first.

| Config | JSON keys |
|---|---|
| **`LP1` (live default)** | `"route-prior": 0.35, "route-prior-ram": 0.14, "reasoning-effort": "high"` |
| `LP2` | `"route-prior": 0.45, "route-prior-ram": 0.18` |
| `LP4` | `"route-prior": 0.65, "route-prior-ram": 0.35` |
| **`P2f` (live fast)** | `"route-prior": 0.5, "route-prior-ram": 0.24, "route-ssd-skip": 0.28, "route-ram-skip": 0.15, "route-ssd-warm": true, "reasoning-effort": "medium"` |
| `A0` | `"route-prior": 0.1, "route-tail-skip": 4` |

## How these were measured

- **Speed:** a sweep is one run of the conversation, structured and prose prompts at 450 W. An ABBA number is the mean of that config's two runs in a
  dedicated 4-run test. `LP1` and `LP4` have a dedicated `c1eba8c92` ABBA (`77.55` vs `92.60` tok/s, `+19.41%`). `LP2` has one run on `afeb62bf7`.
- **Vision:** all `LP` runs and the `Q4` ABBA used `--vision`, which moved the VRAM base homes from 14 to 10. Decode slots stayed at 23. The
  other numbers in the table are without vision.
- **Quality:** 486 replayed positions compared with exact EXL3 over the full vocabulary. This is not the 100-chunk BF16 WikiText-2 test on the
  [precision page](../precision/deepseek41.md), so the two sets of KL numbers can't be compared.
- **LP2 and `A0`:** their mean KL is within one standard error (about 0.002), so treat their quality as equal.

## Lossless and system tests

Click the chart to inspect individual A/B pairs in the interactive explorer.

<a href="https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html#tests">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/lossless-tests-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="img/lossless-tests-light.png">
    <img alt="DeepSeek-V4.1-Flash RTX 4090 lossless speedups and post-routing system tests" src="img/lossless-tests-dark.png" width="840">
  </picture>
</a>

## Reports and raw data

| Report | Result | Data |
|---|---|---|
| [Zero-skip LP sweep & long loop check](deepseek-v41-flash-lp-sweep.md) | 4 new zero-skip presets (`LP1b`, `LP2b`, `LP3`, `LP4`). `LP4` hits 92.60 tok/s ABBA (+19.41% over `LP1`) at 0.03643 KL, beating `Q4` on every metric. 0 sustained loops in 4,096-token thinking+code check | [CSV folder](deepseek-v41-flash-lp-sweep/) |
| [Tier-aware routing](deepseek-v41-flash-tier-aware-routing.md) | 17 presets. `P2f` ran 1.501x as fast as `A0` in ABBA | [CSV folder](deepseek-v41-flash-tier-aware-routing/) |
| [SSD warm-up, weighted VRAM, LP1 and LP2](deepseek-v41-flash-ssd-warm-and-weighted-vram.md) | LP1 and LP2 came from here. SSD warm-up on its own, weighted VRAM and fewer CPU workers were rejected | [CSV folder](deepseek-v41-flash-ssd-warm-and-weighted-vram/) |
| [RAM-to-VRAM prefetch](deepseek-v41-flash-ram-prefetch.md) | Rejected. It cost 6.20% on `Q4` and 4.09% on `A0` with warm-up | [CSV folder](deepseek-v41-flash-ram-prefetch/) |
| [Lossless speedups](deepseek-v41-flash-lossless-speedups.md) | Three changes merged, 31.98% faster together | [HTML report](deepseek-v41-flash-lossless-speedups.html), no CSVs |
