# E0-03 · Same transfers, different savings

[На русском](results.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Methods](methodology.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

The primary difference in savings was **−1.761 ms per step** (95% interval [−2.092, −1.471]). All 12 prompts favored host prefetch on this measure. Within the host path the saving was 1.760 ms [1.674, 1.854]. In the GPU graph it was −0.001 ms [−0.267, +0.237].

| Path | Mean step, ms | p95, ms |
| --- | ---: | ---: |
| A · stock | 10.207 | 16.664 |
| C0 · host demand | 10.891 | 16.621 |
| C1 · host prefetch | 9.131 | 14.611 |
| G0 · graph demand | 10.415 | 17.160 |
| G1 · graph prefetch | 10.416 | 17.128 |

C1 reduced time by **10.41%** vs A [9.61%, 11.13%]. G1 took 13.64% longer than C1 [11.49%, 16.02%], and its p95 rose 17.13%. G1 failed the replacement criteria. The relative saving of G1 vs G0 (+0.22%) and the absolute saving (−0.001 ms) average different quantities. Both intervals contain zero.

![Paired step and tail changes](figures/effects.png)

Across 48 runs per instrumented path, there were 249,132 misses and 951,620,665,344 bytes of expert weights read from RAM. This counts tensor bytes. Of 92,160 possible prefetch opportunities per path, 12,324 needed no transfer and 3,416 were blocked by the guard. All 76,420 permitted transfers were consumed. There was no staging copy within VRAM.

## Separate timing probe

![One early and one late transfer on S01](figures/timeline.png)

On S01, 1,455 of 1,732 G1 transfers finished by demand. C1 reported 1,732 ready at the host checkpoint. The checkpoints differ. These counts cannot isolate the cause of the gap or estimate readiness across the timed runs.

[Paired data](data/paired.csv) · [Effects and sensitivity](data/effects.csv) · [Summary](data/summary.csv) · [Diagnostic events](data/timeline.csv) · [Per-block checks](data/replay.csv)
