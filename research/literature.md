# When does expert prefetching pay off?

[Home](../README.md) · [Русская версия](literature.ru.md) · [Source index](sources.csv) · [Research questions](questions.md) · [BibTeX](references.bib)

Preliminary review, 22 December 2026. All performance figures below come from the cited papers. We have not replicated them.

**Takeaway.** Prior work covers both expert prediction and three-tier memory management. A useful question remains for a PC owner. Can transfer time, link contention and cache capacity tell us when to turn prefetching on, and when to leave it off?

## Three results with different denominators

| Study | Comparison | What the numbers mean |
| --- | --- | --- |
| [ProMoE](https://arxiv.org/abs/2410.22134v3) · [src](https://github.com/promoe-opensource/promoe) | Predict upcoming experts from intermediate representations. The [v3 evaluation](https://arxiv.org/html/2410.22134v3) uses an RTX 4090, 24 GB VRAM, 128 GB RAM, PCIe 4.0, Transformers and llama.cpp variants. | The authors report a mean 2.07× decode speedup against their offloading baselines. A current tuned llama.cpp build on a 3060 remains a separate comparison. |
| [WiSP](https://arxiv.org/abs/2606.21868v2) | Turn an online co-activation predictor on or off for Qwen3-30B-A3B, one stream, RTX 3090, 24 GiB, PCIe 4.0. | In [Figure 2](https://arxiv.org/html/2606.21868v2), throughput falls from 5.47 to 3.37 tokens/s at cap 8 and from 6.94 to 2.79 at cap 16. The authors attribute the loss to competing PCIe traffic. |
| [SeqMoE](https://arxiv.org/abs/2609.12978v1) | Combine multi-step prediction, deadline scheduling, eviction and graph execution across RTX 4090, 5090 and RTX PRO 6000 platforms. | With 45% expert residency the authors report a 96.97% hit rate and 80.22% of fully resident performance on average. These two percentages measure different things. |

The first result compares systems, the second toggles one predictor, and the third uses full residency as a reference. Pooling these ratios would give a misleading estimate for a new PC.

**An illustrative case.** Suppose a copy takes 400 µs and 150 µs of useful computation remain before demand. At most 150 µs can be hidden even with a correct forecast and an idle link. If the copy delays another mandatory operation on the same critical path by 200 µs, the net loss is at least 50 µs. A timeline needs queueing, transfer and first-use timestamps to distinguish these cases.

## What changes the result?

| Source | Mechanism or evidence | Implication |
| --- | --- | --- |
| [Mixtral offloading](https://arxiv.org/abs/2312.17238v1) · [src](https://github.com/dvmazur/mixtral-offloading) | Mixtral-8×7B with mixed quantization and caching on hardware including an RTX 3060. | A hardware reference. Hold weight format and model fixed for causal comparisons. |
| [SpecMD](https://proceedings.mlr.press/v306/hoang26d.html) | Least-Stale eviction reduces time to first token by up to 34.7% on OLMoE. | Include a strong eviction baseline. Measure first-token latency separately from decode. |
| [Bevy](https://arxiv.org/abs/2611.04794v1) | A cache removes easy predictions, leaving harder misses. The proposed system interleaves concurrent requests. | Score predictions on missing experts and keep multi-request throughput separate. |
| [DALI](https://arxiv.org/abs/2602.03495v1) | Combines CPU/GPU assignment, residual-based prediction and eviction. | Consider the option to execute a missing expert on the CPU. |
| [APEX](https://arxiv.org/abs/2608.11688v1) | Confidence determines how many candidates to load before attention. The study models transfer timing and offers two routing modes. | Use the routing-preserving variant as a reference and validate modeled latency on hardware. |
| [Specter](https://arxiv.org/abs/2511.14102v3) · [src](https://github.com/wwwwwf/specter_asplos) | A quantized draft model provides multi-step lookahead. | Charge draft compute and the cache space displaced by its weights. |
| [FreeToken](https://arxiv.org/abs/2608.16157v1) | Adapts placement and execution to available resources across six machines from an RTX 4060 laptop to a workstation. | Hold prediction fixed to isolate calibration on unseen PCs. |
| [LayerScope](https://arxiv.org/abs/2509.23638v2) | Cross-layer scheduling for multi-batch server workloads. | Useful scheduling ideas, with different opportunities for overlap. |

## Separating the effect of SSD reads

| Source | What already exists | Control needed |
| --- | --- | --- |
| [FlashMoE](https://arxiv.org/abs/2601.17063v2) | Learned replacement combining recency and frequency to reduce reads. | Keep replacement policy fixed when switching early reads on. |
| [SSD-LLaMA](https://arxiv.org/abs/2609.18110v1) | SSD, host and GPU tiers with hybrid execution of all selected experts. | Record physical read volume and CPU usage. Several mechanisms contribute to overall speed. |
| [Tideway](https://arxiv.org/abs/2611.14848v1) · [src](https://github.com/Afterglow231/Tideway) | Phase-aware joint management of RAM and VRAM on an RTX 5090 with 16 to 128 GiB host budgets. | Separate prefill and decode, cold and warm caches. |
| [APRO-MoE](https://arxiv.org/abs/2612.16084v1) | A low-precision base remains in memory and refinements come from storage. | Treat variable precision as a separate quality trade-off. |

A file on disk may be served entirely from the OS page cache. Without physical reads during baseline decode, the run cannot establish the value of reading ahead from storage.

## Baselines and reusable data

- [llama.cpp MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) already documents `--moe-cache-fit` and `scripts/moe-cache-tune.py`. The latter measures cache and CPU-share settings and replays routes to estimate other combinations. Compare against a stock configuration selected on separate tuning data. Pin the commit, load mode and host pinning behavior on Windows before measurement.
- [moe-anywhere](https://github.com/carl0sfelipe/moe-anywhere) and its [public routing traces](https://huggingface.co/datasets/carlosfelipe/moe-anywhere-routing-traces) support analysis of expert sequences. Split by complete prompts. Indices alone cannot recover PCIe contention, physical reads or wall-clock token latency.
- Calibration has a cost. A hypothetical 30-second setup saving 0.5 seconds per request breaks even at 60 requests. Profiles invalidated earlier may never pay back.

## Scope of the review

Targeted search across arXiv, ICML proceedings in PMLR and author repositories. Search phrases included `MoE expert caching prefetch offloading inference consumer GPUs`, `expert prediction PCIe single-stream decode` and `MoE SSD RAM VRAM NVMe prefetch`. We selected mechanisms relevant to prediction, replacement, placement or adaptation. Concurrent and approximate systems provide context.

The [index](sources.csv) records versions, authors, hypotheses and selected code links. We checked full-text evaluation sections for key comparisons and used author abstracts for some adjacent work. arXiv links identify manuscripts and do not establish peer review. This selective review cannot establish priority.
