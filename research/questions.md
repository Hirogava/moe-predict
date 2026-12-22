# Six hypotheses for local MoE inference

[Home](../README.md) · [На русском](questions.ru.md) · [Architecture](../docs/architecture.md) · [Evidence](literature.md)

**Working title**

Evaluating hardware-calibrated predictive memory management for local MoE inference under memory constraints

Working hypotheses for a single GPU and one sequence. These are proposed tests. No hypothesis has been confirmed by this project.

## Primary outcomes

**H1 · Limited VRAM.** When weights outside VRAM remain accessible in RAM, selective prefetching reduces mean decode time per token compared with the best eligible stock configuration selected on separate tuning requests. Include a matched cache with prefetch disabled to isolate the effect of scheduling.

**H2 · Limited VRAM and RAM.** When generation requires physical SSD reads, early reads reduce time per token beyond the benefit of GPU prefetch alone. Hold RAM and VRAM limits fixed. Cross early disk reads on/off with early GPU copies on/off. The principal comparison switches only early disk reads while GPU prefetch stays on. Retain the other two combinations to assess interaction.

## Explanatory questions

| ID | Hypothesis | What would support it? |
| --- | --- | --- |
| H3 | Earlier layers help predict missing experts beyond a per-layer frequency ranking. | More useful missing bytes predicted at the same transfer budget on held-out requests. Record timely and late arrivals separately. |
| H4 | Reserving more space for speculative copies can reverse the benefit by evicting useful experts. | A change from fewer demand loads to more as the reserve rises at fixed total capacity. Check the effect on latency independently. |
| H5 | Calibrating transfer costs improves policy choice across machines. | With the same predictor, compare a fixed threshold, startup calibration and online adjustment on previously unseen machines. Count regressions and requests needed to recover setup time. |
| H6 | A small learned predictor can outperform a transition table after accounting for its own cost. | Lower token latency with equal information and memory, including feature extraction, prediction and lost cache capacity. |

## Measurement rules

- For an answer of *n* ≥ 2 tokens, use *T* = (time of last token − time of first token) / (*n* − 1). Timestamp output at the engine. Record startup, calibration, first-token latency, p95 inter-token gaps and total response time separately.
- Take the median *T* over repeated runs per request. Pair the same requests, randomize order and average **100 × (1 − T_method / T_control)** across independent requests with equal weights. Resample complete paired requests for uncertainty intervals. For H5, keep whole machines apart for fitting and evaluation.
- Provisional targets for H1 and H2 are a lower one-sided 97.5% confidence bound above 5% for time saved and an upper one-sided 97.5% bound below 5% for relative p95 regression. Compute p95 across repeated inter-token gaps per request and condition, then average the paired relative changes. Freeze thresholds and sample size before confirmatory data collection.
- Match model revision, quantization, context, memory limits, engine build and workload. Check routes, coefficients and logits on fixed inputs with tolerances derived from baseline repeatability. Check deterministic greedy outputs. Report failures, out-of-memory events and unexplained differences.
- Record cold and warm runs separately. Count physical reads for H2 and include speculative bytes, the predictor and temporary buffers in every resource comparison. Report null and negative outcomes alongside positive results.
