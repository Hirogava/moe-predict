# Roadmap

[Home](README.md) · [На русском](ROADMAP.ru.md) · [Research questions](research/questions.md)

The milestones describe intended deliverables. Version ranges are provisional. A release requires measurements on its stated platforms.

## Research releases

[Stage E0](research/experiments/E0/README.md) · [research-e0.1](research/experiments/E0/E0-01/README.md) · [research-e0.2](research/experiments/E0/E0-02/README.md) · [research-e0.3](research/experiments/E0/E0-03/README.md) · [research-e0.3.1](research/experiments/E0/E0-03.1/README.md) · [research-e0.4](research/experiments/E0/E0-04/README.md)

[Stage E0 report](research/experiments/E0/report.md) · [research-e0](https://github.com/Hirogava/moe-predict/releases/tag/research-e0)

All planned E0 measurements are complete. Next, measure prediction errors and costs against both the stock cache and exact hints.

## Software milestones

| Stage | Deliverable | Decision it supports |
| --- | --- | --- |
| Foundations | [Literature review](research/literature.md), [source index](research/sources.csv) and [design](docs/architecture.md) | Which existing systems and cache policies should serve as baselines? |
| v0.1-0.2 | Reproducible routing analysis and a Windows hardware profile | Which expert requests and transfer sizes matter for local decoding? |
| v0.3-0.4 | Paired benchmark, versioned JSON export and voluntary GitHub reports | Can independent contributors repeat a comparison? |
| v0.5-0.7 | RAM-to-VRAM prototype, simple and learned predictors, hardware calibration | Where does prefetching improve latency under a fixed memory budget? |
| v0.8 | Independent SSD reads and GPU transfers | What benefit comes from reading ahead on disk? |
| v0.9-1.0 | Replication, paper materials and releases for validated configurations | Which policies are safe to enable by default? |

Windows with NVIDIA CUDA is the main development and measurement platform. Keep OS-specific memory, file I/O and timing behind interfaces so a Linux port can be tested independently. Report Linux support once verified.

The initial scope is one local request on one GPU. Server throughput and cost per token require separate workloads.
