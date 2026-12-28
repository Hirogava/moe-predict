![moe-predict · A predicted expert moves from RAM into a free VRAM slot](docs/memory.svg)

[На русском](README.ru.md) · [Research review](research/literature.md) · [Architecture](docs/architecture.md) · [Roadmap](ROADMAP.md)

# moe-predict

**When does loading an expert early make a local language model faster?**

A mixture-of-experts (MoE) model selects a few experts for each token at each MoE layer. When their weights do not fit on the GPU, generation can stall while the next expert arrives. A good prediction can hide some of that delay. An unnecessary transfer can block the very expert the model needs.

This project studies that trade-off on a single consumer GPU, one sequence at a time. The model's router still selects every expert and its weight.

## Research progress

**[E0-04 · A second expert or an extra layer?](research/experiments/E0/E0-04/README.md)**

We tested four prefetch settings at four cache budgets. On six new prompts at 1,024 MiB, fetching up to two experts for the next layer reduced paired decode step time by **7.79% vs one candidate** and **16.78% vs tuned stock caching**. The host scheduled transfers and the GPU ran the experts.

![Held-out comparison](research/experiments/E0/E0-04/figures/validation.png)

OLMoE Q4_K_M fits on the RTX 3060. We capped the expert cache and supplied exact routing hints. The cost and errors of live prediction remain unmeasured.

[Methods](research/experiments/E0/E0-04/methodology.md) · [Results](research/experiments/E0/E0-04/results.md) · [Lab notes](research/experiments/E0/E0-04/journal.md) · [Recompute without a GPU](research/experiments/E0/E0-04/reproduction/README.md) · [research-e0.4](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.4)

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
