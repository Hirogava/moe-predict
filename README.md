![moe-predict · A predicted expert moves from RAM into a free VRAM slot](docs/memory.svg)

[На русском](README.ru.md) · [Research review](research/literature.md) · [Architecture](docs/architecture.md) · [Roadmap](ROADMAP.md)

# moe-predict

**When does loading an expert early make a local language model faster?**

A mixture-of-experts (MoE) model selects a few experts for each token at each MoE layer. When their weights do not fit on the GPU, generation can stall while the next expert arrives. A good prediction can hide some of that delay. An unnecessary transfer can block the very expert the model needs.

This project studies that trade-off on a single consumer GPU, one sequence at a time. The model's router still selects every expert and its weight.

## Research progress

**[E0-02 · What changes when an expert lands directly in its GPU cache slot?](research/experiments/E0/E0-02/README.md)**

On an RTX 3060, direct placement reduced decode step time by **15.03%** versus staging with the same slot selection and guard. Against tuned in-graph caching in llama.cpp the reduction was **8.09%**. We measured 30,720 steps in 240 runs on 12 prompts.

We recorded the next layer's routing decisions in advance. OLMoE Q4_K_M fits on the card. We capped the expert pool at 1,024 MiB to study transfers. The cost and errors of live prediction remain open questions.

![Step times for five paths and savings on 12 prompts](research/experiments/E0/E0-02/figures/comparison.png)

[Methods](research/experiments/E0/E0-02/methodology.md) · [Results](research/experiments/E0/E0-02/results.md) · [Recompute without a GPU](research/experiments/E0/E0-02/reproduction/README.md) · [Research release](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.2)

| [E0 studies](research/experiments/E0/README.md) | Status |
| --- | --- |
| [E0-01](research/experiments/E0/E0-01/README.md) · One-layer oracle and staging buffer | Complete |
| [E0-02](research/experiments/E0/E0-02/README.md) · Direct placement in a protected GPU slot | Complete |
| E0-03 · Scheduling inside the GPU graph | Planned |
| E0-04 · Lookahead, candidate count and cache size | Planned |

## Two memory limits

| Where the weights fit | What we want to measure |
| --- | --- |
| **RAM → VRAM** · Host memory holds the remaining weights | Can we overlap copies with computation after paying for prediction, extra traffic and smaller caches? |
| **SSD → RAM → VRAM** · Even combined memory falls short | Does starting the disk read earlier help when the GPU transfer can already be scheduled separately? |

Both studies ran on **Windows with an NVIDIA RTX 3060 (12 GiB VRAM)**. Linux support is planned. The research harness is experimental. An installable runtime is still in development.

## What the evidence says

[ProMoE](https://arxiv.org/abs/2410.22134v3) reports faster decoding with proactive loading. [WiSP](https://arxiv.org/html/2606.21868v2) reports a slowdown when speculative transfers compete for bandwidth. [Read the comparison](research/literature.md) for the machines, baselines and metrics behind these results.

## Project map

| Planned component | Responsibility |
| --- | --- |
| **moe-predict** | Predict missing experts, estimate deadlines and decide when to skip a transfer. |
| **moe-bench** | Measure the machine, compare policies and export a local report. |
| **moe-research** | Document hypotheses, collect references and publish reproducible analyses. |

Start with the [six research questions](research/questions.md) or browse the [source index](research/sources.csv). To suggest a paper, point out a missing baseline or discuss a measurement, see [Contributing](CONTRIBUTING.md).
