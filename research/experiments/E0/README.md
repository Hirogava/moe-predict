# E0 · How much can perfect routing information buy?

[На русском](README.ru.md) · [Home](../../../README.md) · [Research questions](../../questions.md)

Before training a predictor, we replay the real router's decisions. This tells us how much time a particular transfer policy could save if it knew which experts would be needed. The model still runs its own router. The cost of learning a prediction remains an open question.

| Study | Question | Research tag | Status |
| --- | --- | --- | --- |
| [E0-01](E0-01/README.md) | Can a one-layer hint hide the transfer through a staging buffer? | [research-e0.1](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.1) | Complete |
| [E0-02](E0-02/README.md) | Can we safely write directly to the destination slot? | [research-e0.2](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.2) | Complete |
| E0-03 | How does scheduling inside the GPU graph compare with host scheduling? | `research-e0.3` | Planned |
| E0-04 | Where do lookahead, candidate count and cache size help? | `research-e0.4` | Planned |

**First finding.** All 81,484 early copies in the primary series were ready at the next lookup. Mean paired step time fell by 0.62% against the host control, with an interval spanning zero. Stock in-graph caching was faster on all 12 prompts. [Read the evidence](E0-01/results.md) or [recompute the figures](E0-01/reproduction/README.md).

**Second finding.** With exact hints, direct placement cut step time by 15.03% versus guarded staging and 8.09% versus tuned in-graph lookup. [Read the evidence](E0-02/results.md) or [recompute the estimates](E0-02/reproduction/README.md).

## What comes next

- **E0-03.** Enable and disable prefetch separately on the host and in the GPU graph. Compare the savings within each path before comparing paths. Record work that still runs on the CPU.
- **E0-04.** Vary depth, number of experts and cache budget. Include budgets where the reserve displaces a slot. Test the chosen settings on held-out prompts.

Further investigations can start at E0-05. Each will link to the observation that prompted it. The planned `research-e0` synthesis will cover the whole stage. Research tags track evidence separately from software versions such as `v0.1.0`.
