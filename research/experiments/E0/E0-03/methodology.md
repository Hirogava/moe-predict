# E0-03 · Paired comparison of two schedulers

[На русском](methodology.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Results](results.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

[Windows 11, RTX 3060 12 GiB, Core i5-11400F, 16 GiB RAM](data/inputs/stand.json). CUDA 12.9, driver 621.14. The pinned llama.cpp revision ran OLMoE-1B-7B-0125-Instruct Q4_K_M with 16 MoE layers, eight selected experts out of 64 per layer and two pools of 139 slots. The 4 MiB instrumentation reserve left the slot count unchanged.

| Paper | CSV | Scheduling and transfer |
| --- | --- | --- |
| A | A | Stock in-graph lookup, CPU miss share zero |
| C0 | B | CPU scheduling on demand |
| C1 | F | CPU scheduling with direct asynchronous copies |
| G0 | G | Instrumented GPU graph on demand |
| G1 | H | GPU graph with a side stream and kernel reads from host memory |

For each [prompt](data/inputs/prompts.jsonl), separate passes generated a greedy continuation and recorded router IDs. Prefetch used the first missing expert of the next layer in the same token. The allocator ran on a shadow copy. An active reader vetoed a write. The next lookup checked both ID and slot before suppressing a redundant read. Divergence stops replay. A has no comparable slot counters.

The [schedule](data/inputs/schedule.csv) contains four rounds of 12 matched blocks. Each run starts empty. Exclude 32 warm-up steps and time 128 single-token calls through logits and final synchronization. Take the median of four run means per prompt and path. For p95 take rank 487 of the pooled 512 intervals. Average paired differences or percentages across prompts.

The primary contrast is (G0 − G1) − (C0 − C1) in milliseconds. Use a paired bootstrap over 12 whole prompts with replacement, 10,000 resamples, NumPy seed 20261225 and percentiles 2.5 and 97.5. To replace C1, G1 must match outputs, have a positive lower bound for time savings vs C1, beat A and limit p95 growth to 5% against both. Treat the intervals as descriptive.
