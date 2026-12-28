# E0-04 · Which transfers can start early?

[На русском](results.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Methods](methodology.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

**At 1,024 MiB the second candidate saved 0.743 ms per step** (95% interval 0.614 to 0.891). Mean step times on six new prompts were 10.596 ms for stock A, 9.530 for one candidate F and 8.787 for two candidates J. J saved 16.78% vs A [15.33%, 18.12%]. Its p95 fell 17.02% vs A. The paired percentages below average within-prompt changes.

| MiB | J vs F | 95% interval | J vs A | J vs C | p95 change vs F | Wins vs F |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 8.08% | 7.05 to 8.96% | 17.90% | 21.59% | −7.07% | 6/6 |
| **1,024** | **7.79%** | **6.90 to 8.81%** | **16.78%** | **22.89%** | **−7.35%** | **6/6** |
| 1,025 | 9.58% | 8.71 to 10.74% | 18.45% | 23.89% | −8.41% | 6/6 |
| 1,536 | 5.37% | 3.89 to 6.86% | 15.01% | 23.37% | −8.58% | 6/6 |

[Per prompt](data/V_paired.csv) · [Effects](data/V_effects.csv) · [Traffic](data/V_summary.csv) · [Decisions](data/decision.csv)

## Why width helped

At 1,024 MiB F and J both had 64,252 misses. They made identical first-candidate decisions. J considered 15,362 second candidates, rejected 560 unsafe writes and used the other 14,802. The early share rose from 44.91 to 79.76 MiB out of 152.55 MiB per step. The two paths covered 19,090 and 33,892 misses respectively. [Candidate counts](data/width_decomposition.csv)

## Why extra lookahead did less

![Screen vs matched reserve control](figures/screen_C.png)

In the four-prompt screen, increasing the horizon at fixed width cost time at each budget. At 1,024 MiB, D took 3.39% longer than F. J saved 9.10% vs F and K saved 6.08%. In a separate S01 diagnostic, median lead before demand rose from about 85 µs for J to 694 µs for K. The longer lead applied to fewer transfers.

![Coverage and rejected placements](figures/coverage.png)

A post-selection analysis traced 1,756 of 2,170 lost transfers to skipping the first transition of each token. Another 414 conflicted with active readers at the earlier start. All 804 intervening-layer vetoes were already vetoes at the shorter horizon. Counting them again would overstate the cost. These counts do not measure each cause in milliseconds. All four interaction intervals include zero.

[Screen vs stock](figures/screen_A.png) · [Screen estimates](data/S_effects.csv) · [Interaction](data/S_interaction.csv) · [Loss counts](data/depth_decomposition.csv) · [Probes](data/diagnostics.csv)

## Capacity and uncertainty

The 4 MiB reserve changed slots per pool from 140 to 139 at 1,025 MiB and 210 to 209 at 1,536 MiB. At 768 and 1,024 MiB capacity stayed at 104 and 139. All C vs B time intervals include zero. C, F and J had identical traces within each arm at 1,024 and 1,025 MiB. Timing variation across that boundary cannot be attributed to an extra slot for those arms. [Boundary](data/V_boundary.csv)

Removing the one affected validation block at 1,024 MiB left all six prompts and a 7.90% saving vs F. A supplemental leave-one-prompt-out check gave 7.39% to 8.02%. J saved 7.69% when it ran before F and 7.88% when it ran after. [Sensitivity](data/V_robustness.csv)

Both J and F passed their gates at all budgets. Carry J forward and retain F as the reference. The incremental 0.743 ms measures the observed margin under perfect information. A real predictor may consume this margin or reduce coverage. More than two candidates, real memory pressure, Linux, SSD and other machines remain untested here.
