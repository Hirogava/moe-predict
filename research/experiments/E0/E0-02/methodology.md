# E0-02 · Protocol and implementation

[На русском](methodology.ru.md) · [Study](README.md) · [Lab notes](journal.md) · [Results](results.md) · [Reproduce](reproduction/README.md)

## Primary question

Does writing an expert straight to its destination reduce step time when early placement, guard decisions, routes, misses and host bytes match? We designed E0-02 after seeing [E0-01](../E0-01/methodology.md). We set the comparisons and decision rules locally before measurement on 24 December 2026. This page summarizes that protocol and how we implemented it.

| Arm | Cache lookup and transfer |
| --- | --- |
| A | Tuned llama.cpp in-graph lookup from E0-01, zero CPU share of expert computation on misses |
| B | CPU lookup, on-demand transfer, GPU execution |
| D | CPU lookup, next-layer hint, staging buffer, slot selected at demand |
| E | Same buffer, early slot selection and active-reader guard |
| F | Same selection and guard as E, direct write from RAM to the final slot |

A/B get 1,024 MiB. D/E/F get 1,020 MiB plus a 4 MiB reserve that stays allocated but idle in F. Each of two weight layouts has 139 slots in every arm. A was fixed from the previous calibration. We did not tune it on these prompts.

## One layer ahead

The model runs its own router throughout. D/E/F read the next layer's eight recorded IDs for the same token. Take the first missing expert in router order or skip a fully cached set. Stop at the last layer. Only one prefetch can be outstanding.

E/F simulate eviction on a private copy of the slot maps and policy state. The policy updates hit priorities and orders misses, so knowing the candidate ID alone is insufficient to predict its slot. The live policy advances at demand.

The existing synchronization when reading indices completes earlier layers' work. The current layer may still need a slot. If both layers share a pool and the target is among the eight active slots, skip prefetch and load at demand. Otherwise, E stages the tensors and copies them into the slot at demand. F writes all three tensors directly at their final bank offsets. Both retain the same stream dependency, compare the actual slot with the plan and use a CUDA readiness event. A mismatch stops the experiment. Deploying a fallible predictor requires a recovery mechanism.

## Workload and checks

Windows 11, RTX 3060 12 GiB, Core i5-11400F, 16 GiB RAM. See the [model checksum, engine revision and layout](data/inputs/stand.json). OLMoE Q4_K_M fits in VRAM. Six threads, context 2,048, FP16 KV, batch and microbatch 32, Flash Attention off. Each run starts with a fresh context and empty expert cache (`LLAMA_MOE_CACHE_WARMUP=0`). Use a greedy B continuation and a separate route pass. Check for early EOS. Exclude prefill, route acquisition and 32 unhinted warmup calls. Time 128 single-token steps including planning, checks, logits retrieval and final synchronization.

S01 is for admission and separate diagnostics, including logits, greedy choices, IDs and router weights. Compare like-for-like traces with and without diagnostic reads. No extra diagnostic events in timed runs. Compare B/D/E/F routes and slots, E/F decisions and all five final outputs.

Use [12 new English and Russian prompts](data/inputs/prompts.jsonl) in [48 complete blocks](data/inputs/schedule.csv), four per prompt. Require at least 5.5 GiB RAM and 4 GiB VRAM free at admission. Stop on a failed check, process data reads in the measured window, available RAM below 1 GiB, working set above 5 GiB or a sampled drop of more than 3,072 MiB free VRAM. Retain failed records and repeat the entire block under a new ID after a recoverable failure. Keep slow blocks. Report sensitivity to removing blocks with page faults.

## Analysis and decision

For each prompt and arm take the median of four run means. Average `100 × (1 − test/base)` across prompts. Compute p95 using the 487th sorted interval of 512, then average `100 × (test/base − 1)` for p95 growth. Draw 10,000 paired bootstrap samples of whole prompts with NumPy default_rng seed 20261224. Report the 2.5th and 97.5th percentiles as descriptive limits.

The primary comparison is F/E. An interval crossing zero leaves its direction unresolved. Further development also requires correct outputs, at least 5% time reduction over B, at most 5% p95 growth over B and a time advantage over A. E0-03 and E0-04 are separate studies.
