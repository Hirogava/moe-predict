![moe-predict · A predicted expert moves from RAM into a free VRAM slot](docs/memory.svg)

[На-русском](README.ru.md) · [Research review](research/literature.md) · [Architecture](docs/architecture.md) · [Roadmap](ROADMAP.md)

# moe-predict

**When does loading an expert early make a local language model faster?**

A mixture-of-experts (MoE) model selects a few experts for each token at each MoE layer. When their weights do not fit on the GPU, generation can stall while the next expert arrives. A good prediction can hide some of that delay. An unnecessary transfer can block the very expert the model needs.

This project studies that trade-off on a single consumer GPU, one sequence at a time. The model's router still selects every expert and its weight.

> **Research stage.** The literature review, design and research questions are available now. There is no installable runtime or verified speedup yet.

## Two memory limits

| Where the weights fit | What we want to measure |
| --- | --- |
| **RAM → VRAM** · Host memory holds the remaining weights | Can we overlap copies with computation after paying for prediction, extra traffic and smaller caches? |
| **SSD → RAM → VRAM** · Even combined memory falls short | Does starting the disk read earlier help when the GPU transfer can already be scheduled separately? |

We plan to run the first tests on **Windows with an NVIDIA RTX 3060 (12 GB VRAM)**. Linux support is a portability goal. Neither platform has a released build.

## What the evidence says

[ProMoE](https://arxiv.org/abs/2410.22134v3) reports faster decoding with proactive loading. [WiSP](https://arxiv.org/html/2606.21868v2) reports a slowdown when speculative transfers compete for bandwidth. [Read the comparison](research/literature.md) for the machines, baselines and metrics behind these results.

## Project map

| Planned component | Responsibility |
| --- | --- |
| **moe-predict** | Predict missing experts, estimate deadlines and decide when to skip a transfer. |
| **moe-bench** | Measure the machine, compare policies and export a local report. |
| **moe-research** | Document hypotheses, collect references and publish reproducible analyses. |

Start with the [six research questions](research/questions.md) or browse the [source index](research/sources.csv). To suggest a paper, point out a missing baseline or discuss a measurement, see [Contributing](CONTRIBUTING.md).
