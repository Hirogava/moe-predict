# E0-01 · Methods

[На русском](methodology.ru.md) · [Overview](README.md) · [Results](results.md) · [Reproduction](reproduction/README.md)

## Setup

Windows 11 Pro 26300, Core i5-11400F, 16 GiB RAM, RTX 3060 12 GiB, driver 621.14. CUDA 12.9, sm_86, MSVC 19.44, CMake 4.2.3, Release. We used [llama.cpp 50f577f](https://github.com/ggml-org/llama.cpp/tree/50f577f42b3af918376c551880d189300f94dacb) with [experimental hooks](reproduction/src/instrument.py) and [AllenAI OLMoE-1B-7B-0125-Instruct GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/tree/2ac1d27317927518c9ef7bd99f91f3f1e4ee288d), Q4_K_M. The [manifest](data/inputs/stand.json) pins the model hash. Context 2,048, batch and microbatch 32, FP16 KV, six threads, Flash Attention off.

The router selects eight of 64 experts in each of 16 layers. Expert weights occupy 3,720 MiB in pinned host memory. Two groups hold 139 GPU slots each. The 1,024 MiB budget applies to expert cache and reserve only. The rest of the model, KV and runtime buffers also require memory.

| Arm | Placement and lookup |
| --- | --- |
| A | Stock in-graph lookup. Experimental hook disabled. |
| B | Host lookup, GPU computation and on-demand weight transfer. |
| C | B with a 4 MiB staging buffer allocated within the budget. |
| D | C with one exact next-layer hint and early transfer. |
| R | All weights on GPU, outside the budget. |

After the current layer's routing decision, D scans the recorded top eight of the next layer in order. It copies the first missing expert's three tensors to the buffer on a second CUDA stream. The next layer still runs its router and assigns a normal cache slot. The main stream waits on an event, then copies the tensors into that slot. Another event protects buffer reuse. There is no cross-token lookahead. Timing includes scheduling, waits and both copies. Recording the reference routes took 27.069 s across 12 separate passes including prompt processing. This preparation is excluded.

## Controls and changes

- [S01](data/inputs/prompts.jsonl) checked correctness. Reading intermediate tensors changed routes even in a repeated control. We used a separate diagnostic reference for that path and removed tensor callbacks from timed runs. We compared full logits and greedy outputs on S01, plus IDs and coefficients in the diagnostic path. B/C/D matched 20,480 route indices per run on evaluation prompts. We checked final logit hashes for A/B/C/D/R.
- On T01 to T04, [48 calibration runs](data/calibration.csv) crossed two lookup settings and three CPU shares. Two faster settings failed exact equivalence on S01. The [fastest eligible setting](data/settings.json) used in-graph lookup and zero CPU computation of misses. We checked the stock path against clean libraries on S01.
- The first series automatically filled 278 slots per context. We discovered this after inspection of the first results. We retained that series as supplementary and reran the entire [schedule](data/inputs/schedule.csv) with `LLAMA_MOE_CACHE_WARMUP=0` to match the planned empty start. Prompts, settings and binaries were unchanged. The two series share prompts and ran in a fixed order.
- P01 to P12 each use a fixed continuation generated greedily in B. Each run creates a fresh context. After prefill and 32 warmup calls, we time 128 single-token calls through logits retrieval and final synchronization. Each prompt has four blocks of A/B/C/D and one shared R reference. CUDA timelines come from separate S01 diagnostics.

## Estimator and decision

For each prompt and arm take the median of four run means. Average `100 × (1 − D/B)` over prompts with equal weights. A positive value means less time. For p95 pool the 512 intervals per prompt and arm and take rank 487 in ascending order. Report `100 × (p95_D / p95_B − 1)`, where positive means worse. Resample whole prompts in pairs 10,000 times with NumPy default_rng seed 20261223. Report the 2.5th and 97.5th percentiles of the mean. Intervals describe this small hand-written set.

The engineering gate was at least 5% lower time against B, at most 5% p95 growth and a win over A. A small effect spanning zero remains inconclusive. This gate concerns the tested transfer mechanism. It does not establish a general limit on predictors.
