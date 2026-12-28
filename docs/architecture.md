# How an expert request would move through the system

[Home](../README.md) · [На русском](architecture.ru.md) · [Hypotheses](../research/questions.md) · [Prior work](../research/literature.md)

Proposed design for one sequence and one GPU. The modules below describe responsibilities. No runtime is shipped yet.

![Example expert residency in three memory tiers](memory.svg)

Each square represents an expert in one layer. The violet expert is already in RAM. Its dashed outline in VRAM marks a possible copy. A prediction gives the scheduler an option to copy weights. Only the original router can authorize execution.

## One decision

1. **Profile the machine.** Read the model layout and available memory. Reserve space for the context-dependent key/value cache, shared weights, workspace, predictor and in-flight buffers. Measure transfers at actual expert sizes. Reuse a local profile only while the hardware, engine build, model, context budget and relevant settings match.
2. **Predict demand.** From signals available so far, rank candidates by target layer and expert ID. Include a probability estimate and a time window. Remove resident and in-flight blocks. Keep different layers and model revisions distinct.
3. **Decide whether to copy.** Estimate how much wait could be hidden before first use. Account for queued mandatory work, the cost of evicting an existing block, predictor time and the alternative of computing on CPU. Permit an empty decision.
4. **Schedule the transfer.** A missing expert requested by the router takes priority. Coalesce duplicate reads, protect active buffers until completion and cancel queued speculative work when it loses value. An issued copy may still occupy the channel. Count those bytes.
5. **Honor the router.** Execute exactly the selected experts with their original coefficients and precision. On a miss, wait for the required weights or use a validated CPU path. A transfer failure must be retried safely or reported.
6. **Measure and adapt.** Record prediction, enqueue, transfer, first demand, readiness and eviction events. Lower the speculative budget or disable it when it delays mandatory work. Use separate instrumented and low-overhead timing runs to check measurement cost.

## Where the tiers differ

| Path | Decision | Evidence needed |
| --- | --- | --- |
| RAM → VRAM | Copy now, wait or compute on CPU | Exposed wait after overlap, bus traffic, CPU cost and cache evictions |
| SSD → RAM | Read into a bounded host buffer early or defer | Physical I/O, queue time, page-cache state and RAM pressure |
| RAM → VRAM after a read | Re-evaluate the forecast using newer routing information | Bytes read from disk but never used, late copies and useful hits |

One early disk read does not commit the system to a GPU copy. An expert may be ready in RAM without being worth a VRAM slot.

## Project boundaries

- **moe-predict** owns the inference-engine adapter, predictor, scheduler and residency tracking. The initial target is Windows with NVIDIA CUDA. Timing, memory accounting and disk access need OS-specific adapters for a possible Linux port.
- **moe-bench** owns local calibration and reproducible comparisons. A short profile may inform normal startup. Full comparisons and report export should be explicit user actions.
- **moe-research** owns trace analysis, study protocols and aggregate results. Routing traces for prediction studies and hardware reports for calibration have different purposes and privacy constraints. A benchmark report should contain no prompt text or raw per-token routes.

The [E0-01 harness](../research/experiments/E0/E0-01/methodology.md) uses [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/50f577f42b3af918376c551880d189300f94dacb) to record routes, misses and CUDA events. In [E0-02](../research/experiments/E0/E0-02/methodology.md), a copy of the cache state selects a slot in advance. The guard blocks writes to active slots. Divergence from the exact route stops the experiment.

[E0-03](../research/experiments/E0/E0-03/methodology.md). Both schedulers use the same guard. The host queues asynchronous copies. The GPU graph issues kernel reads on a separate stream. Both keep expert computation on the GPU.

[E0-03.1](../research/experiments/E0/E0-03.1/methodology.md). The follow-up tested precomputed placement, planning without copies, kernel fusion, a later wait and a GPU-to-host dispatch queue. Host scheduling with protected direct placement remains the reference for the parameter study.

[E0-04](../research/experiments/E0/E0-04/methodology.md). With exact hints, the host now considers up to two misses at the next layer. The guard checks each target independently. The selected policy is an experimental reference for testing live prediction.
