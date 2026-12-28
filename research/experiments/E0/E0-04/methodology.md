# E0-04 · Design and decision rule

[На русском](methodology.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Results](results.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

[Original frozen protocol, Russian](data/protocol.ru.txt) · [Hardware and revisions](data/inputs/stand.json) · [Inputs](data/inputs/prompts.jsonl) · [Schedule](data/inputs/schedule.csv)

## What is timed

RTX 3060 12 GiB, Core i5-11400F, 16 GiB RAM, Windows 11, CUDA 12.9. OLMoE-1B-7B-0125-Instruct Q4_K_M routes to eight of 64 experts in each of 16 layers. An independent pass supplies the greedy tokens and exact future expert IDs. The live router still runs. Start with an empty expert cache. After 32 unhinted warm-up calls, measure 128 single-token calls through logits and final synchronization. Context setup, prompt processing, tracing and file output are outside the timer.

| Arm | Placement | Reserved within the cap |
| --- | --- | ---: |
| A | Tuned stock in-graph lookup, zero CPU miss share | 0 |
| B / C | Host on demand | 0 / 4 MiB |
| F / J | One layer ahead, at most one / two misses | 4 MiB |
| D / K | Two layers ahead, at most one / two misses | 4 MiB |

All experts execute on GPU. The host simulates upcoming placement and takes the first k misses in router order. A slot in use by the source or intervening layer is vetoed without backfilling. Each allowed expert goes straight to its three final tensor locations on one copy stream. No cross-token prefetch. Each cache pool holds floor((budget − reserve) / 7.265625) − 1 slots in MiB units. The last subtraction accounts for a service slot. [Implementation](reproduction/src/llama-moe-cache.cpp)

## Selection and validation

- S01 supplied 28 full calibration runs and 16 timing probes outside the speed comparison. On four familiar prompts S tested seven arms at 768, 1,024, 1,025 and 1,536 MiB. Two rounds reverse arm order within each prompt and budget. Total 224 runs.
- For each budget choose W among J, D, K by largest mean relative reduction versus F with p95 growth at most 5% versus both F and A. Break ties in that order. All qualified. Freeze [selection](data/selection.json) before generating any validation continuations.
- V used six new prompts, three per language, with A/B/C/F/W at the same budgets in two rounds. Total 240 runs. The primary comparison was W vs F at 1,024 MiB. Other budgets are exploratory. D and K did not advance to V.

Use the median of two run means per prompt and arm. For p95 take rank 244 of 256 pooled steps. Average 100 × (1 − test/control) over prompts. Report p95 growth with the opposite sign. Each descriptive 95% interval uses percentiles 2.5 and 97.5 of 10,000 paired resamples of whole prompts, seed 20261227. Recompute without entire blocks containing page faults as a sensitivity check.

Replacement requires equal outputs, positive lower bounds vs F and A, positive mean savings vs B and C, and at most 5% p95 growth vs F and A. F separately needs a positive lower bound vs A, positive savings vs B and C and at most 5% p95 growth vs A. [Decision table](data/decision.csv)
