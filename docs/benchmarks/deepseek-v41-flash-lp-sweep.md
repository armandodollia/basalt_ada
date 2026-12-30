# DeepSeek-V4.1-Flash Zero-Skip Pure-Prior (`LP`) Sweep & Long-Generation Diagnostic (RTX 4090)

450 W RTX 4090 speed sweep, full-vocabulary paired teacher-forced KL evaluation, dedicated 4-run ABBA confirmation, and 4,096-token high-effort thinking + coding loop diagnostic on the live `c1eba8c92` (`v0.12.0-ada.2`) build, running `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` under SSD spill (`--kv fp8 --spec 6 --draft-experts 32 --vision --vram-reserve-mib 0 --ram-reserve-mib 1024`, zero expert skipping).

- **Live binary:** `c1eba8c927c6c6c2b12670bb0f5e6b6addacdc21` (`v0.12.0`)
- **Interactive chart:** [config explorer](https://armandodollia.github.io/basalt_ada/benchmarks/deepseek-v41-flash-explorer.html). **All benchmarks:** [index](README.md)
- **Raw CSV data (byte-exact SHA-256 verified against Desktop):** [speed.csv](deepseek-v41-flash-lp-sweep/speed.csv), [abba.csv](deepseek-v41-flash-lp-sweep/abba.csv), [quality.csv](deepseek-v41-flash-lp-sweep/quality.csv), [tiers.csv](deepseek-v41-flash-lp-sweep/tiers.csv)

## Key Findings

1. **`LP1` (`0.35 / 0.14`) and `LP2` (`0.45 / 0.18`) remain the only sub-0.020 KL winners.** Raising `route-prior-ram` close to `route-prior` (`LP1b` `0.35 / 0.24`, `LP2b` `0.40 / 0.28`) shrank the VRAM-over-RAM advantage from `0.21` to `0.11–0.12`, causing RAM experts to pull ~4 pp of lookups away from the 23 fast VRAM slots (`73.9% -> 69.7%–70.6%`) and slowing decode by 7% to 9% despite saving 800 to 1,600 SSD reads.
2. **`LP4` (`0.65 / 0.35`, zero skip) dominates `Q4` on every metric.** `LP4` hit **92.01 tok/s** sweep / **92.60 tok/s** ABBA (+19.41% over `LP1` ABBA `77.55 tok/s`) at **0.03643 mean KL** and **92.80% Top-1** with zero dropped experts, beating `Q4` (`91.12` sweep / `90.47` ABBA, `0.03947` KL, `92.18%` Top-1, ~12,000 dropped SSD experts). `LP3` (`0.55 / 0.28`, `87.47 tok/s`, `0.03201` KL, `93.00%` Top-1) also joins the Pareto frontier. Pure-prior zero-skip configs (`LP1 -> LP2 -> LP3 -> LP4`) now own the entire frontier up to 92.6 tok/s.
3. **4,096-token thinking + coding diagnostic (`reasoning-effort: high`, seed 1):** Neither `LP1` nor `LP4` hit a sustained repetition loop (`LP1`: 0 thinking / 3 answer / 0 cross-boundary 16-word repeats; `LP4`: 0 / 0 / 0). Live decode ran **40.6 tok/s** on `LP1` (**38.3 tok/s** reasoning, **49.8 tok/s** answer) and **48.9 tok/s** on `LP4` (**45.0 tok/s** reasoning, **66.3 tok/s** answer), matching benchmark `conv`/`prose` rates (~1.81 tok/window vs 5.97 tok/window on structured JSON, plus 3->22 VRAM slots under 1M live serving context vs 10->23 in short-context bench).

## Speed Sweep (450 W, `--vision`, live `c1eba8c92`)

| Preset | Prior / RAM | Conv | Struct | Prose | Overall tok/s | ms/window | tok/window | VRAM / Bus / CPU / File % | SSD Reads |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `LP1_ctrl` | `0.35 / 0.14` | 35.13 | 122.66 | 36.33 | 78.54 | 49.96 | 3.92 | 73.9 / 10.7 / 15.4 / 0.8 | 9,934 |
| `LP1b` | `0.35 / 0.24` | 33.36 | 106.76 | 35.12 | 71.47 | 54.11 | 3.87 | 69.7 / 12.6 / 17.7 / 0.7 | 9,113 |
| `LP2b` | `0.40 / 0.28` | 33.54 | 109.85 | 36.89 | 72.71 | 52.70 | 3.83 | 70.6 / 12.4 / 17.0 / 0.6 | 8,343 |
| `LP3` | `0.55 / 0.28` | 38.23 | 143.81 | 40.45 | 87.47 | 43.27 | 3.79 | 77.7 / 8.6 / 13.7 / 0.6 | 7,338 |
| **`LP4`** | **`0.65 / 0.35`** | **39.95** | **154.91** | **43.00** | **92.01** | **40.46** | **3.72** | **79.9 / 7.5 / 12.6 / 0.5** | **6,554** |

Automatic placement was `10/135/239` except `LP2b` and ABBA `B1` at `10/136/238` (all 23 decode slots). Automatic CPU worker selection varied between 7 and 11 workers across runs.

## Full-Vocabulary Paired KL (129,280 vocab, 486 positions, 81 six-token windows)

| Arm | Mean KL | KL SE | Median | p95 | p99 | Top-1 % | PPL / Exact | 300-tok Repeat16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_exact` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 100.00% | 1.0000 | 0 |
| `LP1_warm` | **0.01246** | 0.00132 | 0.00129 | 0.05987 | 0.12203 | **96.50%** | 1.0112 | 0 |
| `LP1b` | 0.01532 | 0.00193 | 0.00158 | 0.08057 | 0.14019 | 94.86% | **1.0080** | 0 |
| `LP2b` | 0.01683 | 0.00197 | 0.00172 | 0.08325 | 0.16697 | 94.44% | 1.0109 | 0 |
| `A0_live` | 0.01757 | 0.00211 | 0.00151 | 0.08612 | 0.16591 | 94.03% | 1.0284 | 0 |
| `LP2_warm` | 0.01808 | 0.00200 | 0.00207 | 0.08710 | 0.17946 | 94.03% | 1.0304 | 0 |
| `LP3` | 0.03201 | 0.00446 | 0.00423 | 0.15610 | 0.32449 | 93.00% | 1.0367 | 0 |
| **`LP4`** | **0.03643** | 0.00429 | 0.00534 | 0.15724 | 0.42443 | **92.80%** | **1.0516** | 0 |
| `Q4` | 0.03947 | 0.00598 | 0.00492 | 0.18154 | 0.42831 | 92.18% | 1.0615 | 0 |

## Dedicated Diagnostic ABBA (`LP1` vs `LP4`, 450 W, `--vision`)

| Arm | Runs (tok/s) | Mean tok/s | SD / Spread | ms/window | tok/window | VRAM / Bus / CPU / File % | Mean SSD Reads |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `A` (`LP1`, `0.35 / 0.14`) | 77.25 / 77.85 | 77.55 | 0.42 / 0.60 | 49.39 | 3.83 | 74.05 / 10.60 / 15.30 / 0.80 | 10,163.5 |
| `B` (`LP4`, `0.65 / 0.35`) | 92.23 / 92.97 | **92.60 (+19.41%)** | 0.52 / 0.74 | 41.06 (−16.86%) | 3.80 | 79.60 / 7.75 / 12.70 / 0.50 | 6,361.0 (−37.41%) |

## Long Thinking + Coding Diagnostic (live `c1eba8c92`, seed 1)

| Metric | Live `LP1` (`0.35 / 0.14`, `high`, 4,096 tok) | Isolated `LP4` (`0.65 / 0.35`, `high`, 4,096 tok) | Live `P2f` (`deepseek-v4.1-flash-fast`, `medium`, 2,048 tok) |
| --- | ---: | ---: | ---: |
| Prompt / completion tokens | 238 / 4,096 (3,074 reasoning + 1,022 answer) | 238 / 4,096 (3,074 reasoning + 1,022 answer) | 48 / 2,048 (1,538 reasoning + 510 answer) |
| Overall decode tok/s | **40.6** (38.3 reasoning / 49.8 answer) | **48.9** (45.0 reasoning / 66.3 answer) | **57.6** |
| 16-word repeats (thinking / answer / cross) | 0 / 3 / 0 | 0 / 0 / 0 | 0 / 0 / 23 (all `count=2`, draft copied once into answer) |
| 16-token repeats (thinking / answer / cross) | 0 / 24 / 0 | 3 / 1 / 0 | n/a |
