![moe-predict · A predicted expert moves from RAM into a free VRAM slot](docs/memory.svg)

[На русском](README.ru.md) · [Research review](research/literature.md) · [Architecture](docs/architecture.md) · [Roadmap](ROADMAP.md)

# moe-predict

**When does loading an expert early make a local language model faster?**

A mixture-of-experts (MoE) model selects a few experts for each token at each MoE layer. When their weights do not fit on the GPU, generation can stall while the next expert arrives. A good prediction can hide some of that delay. An unnecessary transfer can block the very expert the model needs.

This project studies that trade-off on a single consumer GPU, one sequence at a time. The model's router still selects every expert and its weight.

## Research progress

**[E0-01 · Every early copy arrived on time. Did decoding get faster?](research/experiments/E0/E0-01/README.md)**

On an RTX 3060, all 81,484 prefetched experts were ready at lookup. With recorded routing hints, mean paired step time fell by **0.62%** against the host control (95% interval −0.32% to +1.52%). It was **6.95% longer** than with stock in-graph caching. The model fit in VRAM. We capped the expert pool at 1,024 MiB to study transfers.

![Step times and time reduction across 12 prompts](research/experiments/E0/E0-01/figures/decode.png)

[Methods](research/experiments/E0/E0-01/methodology.md) · [Results and CUDA timeline](research/experiments/E0/E0-01/results.md) · [Recompute without a GPU](research/experiments/E0/E0-01/reproduction/README.md) · [Research release](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.1)

| [E0 studies](research/experiments/E0/README.md) | Status |
| --- | --- |
| E0-01 · One-layer oracle and staging buffer | Complete |
| E0-02 · Direct placement in a protected GPU slot | Planned |
| E0-03 · Scheduling inside the GPU graph | Planned |
| E0-04 · Lookahead, candidate count and cache size | Planned |

## Two memory limits

| Where the weights fit | What we want to measure |
| --- | --- |
| **RAM → VRAM** · Host memory holds the remaining weights | Can we overlap copies with computation after paying for prediction, extra traffic and smaller caches? |
| **SSD → RAM → VRAM** · Even combined memory falls short | Does starting the disk read earlier help when the GPU transfer can already be scheduled separately? |

The first study ran on **Windows with an NVIDIA RTX 3060 (12 GiB VRAM)**. Linux support is planned. The research harness is experimental. An installable runtime is still in development.

## What the evidence says

[ProMoE](https://arxiv.org/abs/2410.22134v3) reports faster decoding with proactive loading. [WiSP](https://arxiv.org/html/2606.21868v2) reports a slowdown when speculative transfers compete for bandwidth. [Read the comparison](research/literature.md) for the machines, baselines and metrics behind these results.

## Project map

| Planned component | Responsibility |
| --- | --- |
| **moe-predict** | Predict missing experts, estimate deadlines and decide when to skip a transfer. |
| **moe-bench** | Measure the machine, compare policies and export a local report. |
| **moe-research** | Document hypotheses, collect references and publish reproducible analyses. |

Start with the [six research questions](research/questions.md) or browse the [source index](research/sources.csv). To suggest a paper, point out a missing baseline or discuss a measurement, see [Contributing](CONTRIBUTING.md).
