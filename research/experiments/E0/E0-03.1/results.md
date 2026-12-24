# E0-03.1 · Six tests of scheduling and transfer

[На русском](results.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Methods](methodology.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

**Keep the host scheduler F.** On new prompts, K required an extra 0.974 ms per step vs F. Its p95 rose 13.32%, above the 5% limit. H also failed the replacement criteria. Positive percentages below mean a shorter step for the first path.

| Test | Path / control | Time saved | 95% interval | Wins |
| --- | --- | ---: | ---: | ---: |
| T2 | Q / H | −0.72% | [−2.27%, +0.81%] | 4/8 |
| T1 | P / G | −0.28% | [−1.62%, +0.95%] | 4/8 |
| T3 | K / H | +1.78% | [−0.37%, +4.21%] | 5/8 |
| T4 | L / H | +0.40% | [−2.54%, +3.28%] | 4/8 |
| T5 | Y / H | +6.52% | [+4.67%, +8.38%] | 8/8 |
| T5 | Y / F | −12.87% | [−15.04%, −11.02%] | 0/8 |
| T6 | K / H | +0.60% | [−0.95%, +2.11%] | 8/12 |
| T6 | K / A | −1.23% | [−2.71%, +0.06%] | 6/12 |
| T6 | **K / F** | **−10.26%** | **[−11.68%, −8.97%]** | **0/12** |
| T6 | H / F | −10.96% | [−12.11%, −10.02%] | 0/12 |
| T6 | F / A | +8.19% | [+7.38%, +8.95%] | 12/12 |

![Screening estimates and intervals](figures/screen.png)

**T2 and T1.** With precomputed placements Q took 10.383 ms vs 10.327 ms for H. On diagnostic prompt S01 the median planning window fell from 49.152 to 3.072 µs. A smaller planning window did not translate into a measurable end-to-end benefit. P made 25,716 proposals and transferred none early.

**T3 and T4.** Kernel fusion K ranked above the later wait L. Both screening intervals include zero. K had a small, uncertain advantage over H on held-out prompts too.

**T5.** The hybrid Y beat H on all eight prompts but lost to F on all eight. Its p95 fell 7.60% vs H and rose 11.09% vs F. CUDA Graph capture was off in this series. Dispatch changes both how data moves and where synchronization happens. The contribution of either factor remains unresolved.

## T6 · Held-out comparison

![Twelve held-out prompts and four paths](figures/final.png)

| Path | Step, ms | p95, ms |
| --- | ---: | ---: |
| A · stock | 10.165 | 16.459 |
| F · host | 9.326 | 14.998 |
| H · GPU | 10.346 | 16.933 |
| K · fused GPU | 10.301 | 17.010 |

Each of F, H and K consumed all 77,492 early transfers. Of 92,160 transitions, 11,160 required no transfer and the guard vetoed 3,508. Each path loaded 988,547,579,904 bytes of weights including 293,492,097,024 early bytes. These counts represent tensor payloads. A does not expose equivalent counters.

F vs A compares two entire paths. The controlled comparison of prefetch on and off within each scheduler is in [E0-03](../E0-03/results.md). Different prompt sets account for different estimates. Neither study measures a trained predictor, SSD offload or performance across hardware.

[T2](data/T2_effects.csv) · [T1/T3/T4](data/T134_effects.csv) · [T5](data/T5_effects.csv) · [T6](data/T6_effects.csv) · [Per-prompt times](data/T6_paired.csv) · [S01 diagnostics](data/diagnostics.csv)
