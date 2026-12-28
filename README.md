![moe-predict · A predicted expert moves from RAM into a free VRAM slot](docs/memory.svg)

[На русском](README.ru.md) · [Research review](research/literature.md) · [Architecture](docs/architecture.md) · [Roadmap](ROADMAP.md)

# moe-predict

**When does loading an expert early make a local language model faster?**

A mixture-of-experts (MoE) model selects a few experts for each token at each MoE layer. When their weights do not fit on the GPU, generation can stall while the next expert arrives. A good prediction can hide some of that delay. An unnecessary transfer can block the very expert the model needs.

This project studies that trade-off on a single consumer GPU, one sequence at a time. The model's router still selects every expert and its weight.

## Research progress

**[Stage E0 · When does early loading pay off?](research/experiments/E0/report.md)**

All 81,484 early transfers arrived on time in our first study, yet decoding was slower than stock. Five studies and **1,712 cache-limited runs** later, the host schedules up to two experts directly into protected GPU slots for the next layer.

![Step time savings by study versus stock caching](research/experiments/E0/figures/effects.png)

In the final test on six held-out prompts, the selected path reduced paired step time by **16.78% vs tuned stock caching** and **7.79% vs one candidate** at a 1,024 MiB expert cache budget. OLMoE Q4_K_M fits on the RTX 3060. We forced transfers with a cache cap and supplied exact routing hints. Live prediction costs and errors remain unmeasured.

[Stage report](research/experiments/E0/report.md) · [Data](research/experiments/E0/comparisons.csv) · [Latest experiment](research/experiments/E0/E0-04/results.md) · [Recompute without a GPU](research/experiments/E0/E0-04/reproduction/README.md) · [research-e0](https://github.com/Hirogava/moe-predict/releases/tag/research-e0)

| [E0 studies](research/experiments/E0/README.md) | Status |
| --- | --- |
| [E0-01](research/experiments/E0/E0-01/README.md) · One-layer oracle and staging buffer | Complete |
| [E0-02](research/experiments/E0/E0-02/README.md) · Direct placement in a protected GPU slot | Complete |
| [E0-03](research/experiments/E0/E0-03/README.md) · Host scheduling vs GPU graph scheduling | Complete |
| [E0-03.1](research/experiments/E0/E0-03.1/README.md) · Six tests of planning, synchronization and transfers | Complete |
| [E0-04](research/experiments/E0/E0-04/README.md) · Lookahead, candidate count and cache size | Complete |

## Two memory limits

| Where the weights fit | What we want to measure |
| --- | --- |
| **RAM → VRAM** · Host memory holds the remaining weights | Can we overlap copies with computation after paying for prediction, extra traffic and smaller caches? |
| **SSD → RAM → VRAM** · Even combined memory falls short | Does starting the disk read earlier help when the GPU transfer can already be scheduled separately? |

The studies ran on **Windows with an NVIDIA RTX 3060 (12 GiB VRAM)**. Linux support is planned. The research harness is experimental. An installable runtime is still in development.

## What the evidence says

[ProMoE](https://arxiv.org/abs/2410.22134v3) reports faster decoding with proactive loading. [WiSP](https://arxiv.org/html/2606.21868v2) reports a slowdown when speculative transfers compete for bandwidth. [Read the comparison](research/literature.md) for the machines, baselines and metrics behind these results.

## Project map

| Planned component | Responsibility |
| --- | --- |
| **moe-predict** | Predict missing experts, estimate deadlines and decide when to skip a transfer. |
| **moe-bench** | Measure the machine, compare policies and export a local report. |
| **moe-research** | Document hypotheses, collect references and publish reproducible analyses. |

Start with the [six research questions](research/questions.md) or browse the [source index](research/sources.csv). To suggest a paper, point out a missing baseline or discuss a measurement, see [Contributing](CONTRIBUTING.md).
