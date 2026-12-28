# E0 · How much can perfect routing information buy?

[На русском](README.ru.md) · [Home](../../../README.md) · [Research questions](../../questions.md)

**[Read the stage report](report.md)** · [research-e0](https://github.com/Hirogava/moe-predict/releases/tag/research-e0) · [CSV](comparisons.csv)

![Paired savings by study](figures/effects.png)

Before training a predictor, we replay the real router's decisions. This tells us how much time a particular transfer policy could save if it knew which experts would be needed. The model still runs its own router. The cost of learning a prediction remains an open question.

| Study | Question | Research tag | Status |
| --- | --- | --- | --- |
| [E0-01](E0-01/README.md) | Can a one-layer hint hide the transfer through a staging buffer? | [research-e0.1](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.1) | Complete |
| [E0-02](E0-02/README.md) | Can we safely write directly to the destination slot? | [research-e0.2](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.2) | Complete |
| [E0-03](E0-03/README.md) | Who should schedule an expert transfer? | [research-e0.3](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.3) | Complete |
| [E0-03.1](E0-03.1/README.md) | Can GPU scheduling close the gap? | [research-e0.3.1](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.3.1) | Complete |
| [E0-04](E0-04/README.md) | Where do lookahead, candidate count and cache size help? | [research-e0.4](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.4) | Complete |

**First finding.** All 81,484 early copies in the primary series were ready at the next lookup. Mean paired step time fell by 0.62% against the host control, with an interval spanning zero. Stock in-graph caching was faster on all 12 prompts. [Read the evidence](E0-01/results.md) or [recompute the figures](E0-01/reproduction/README.md).

**Second finding.** With exact hints, direct placement cut step time by 15.03% versus guarded staging and 8.09% versus tuned in-graph lookup. [Read the evidence](E0-02/results.md) or [recompute the estimates](E0-02/reproduction/README.md).

**[E0-03](E0-03/results.md)**. Identical prefetch decisions produced different savings. The GPU path saved 1.761 ms less per step than the host path relative to their own controls.

**[E0-03.1](E0-03.1/results.md)**. Precomputed placements did not close the gap. A hybrid beat the graph control with capture off but still trailed host prefetch. The fused GPU scheduler took 10.26% more time than the host on 12 held-out prompts.

**[E0-04](E0-04/results.md)**. A second candidate at a one-layer horizon saved 7.79% vs one candidate and 16.78% vs stock on six held-out prompts at 1,024 MiB.

## What comes next

Further investigations can start at E0-05. Each will link to the observation that prompted it. Research tags track evidence separately from software versions such as `v0.1.0`.
