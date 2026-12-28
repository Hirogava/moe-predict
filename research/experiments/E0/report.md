# E0 · When does early loading pay off?

[На русском](report.ru.md) · [Study index](README.md) · [Comparison data](comparisons.csv) · [Rebuild the figures](synthesis.py) · [Research release](https://github.com/Hirogava/moe-predict/releases/tag/research-e0)

**An expert can arrive on time and still make decoding slower.** In the first study all 81,484 early transfers finished before the next lookup. Step time rose 6.95% against the tuned stock cache. By the last study, the host could schedule up to two experts directly into their final GPU slots. On six held-out prompts, that path reduced step time by **16.78%** vs stock and **7.79%** vs one candidate.

The change between those studies spans different prompts, builds and algorithms. The strongest evidence for *why* comes from comparisons within each study.

![Paired time savings at 1,024 MiB. Staging is slower. Direct host scheduling is faster.](figures/effects.png)

Each row compares a path with its own stock in-graph control A. Points are mean paired reductions in decode step time. Lines are descriptive 95% intervals. The figure uses the empty-start series for E0-01, T6 for E0-03.1 and validation for E0-04. It shows a selection of paths. The original reports include every comparison.

## What we isolated

OLMoE-1B-7B-0125-Instruct Q4_K_M selects eight of 64 experts in each of 16 layers. The model fits on our RTX 3060 (12 GiB). We capped the expert cache to force transfers from RAM. A 1,024 MiB cap covers the cache and any reserve, excluding other weights, runtime buffers and KV memory. E0-04 also tested three other caps.

We obtained future routes in a separate pass and replayed fixed greedy continuations. The model still calculated routing and expert outputs. Every measured step included scheduling, transfers on the critical path, computation and logits retrieval, with final synchronization. It excluded prompt processing and obtaining the hints. The tested host and GPU schedulers both computed experts on the GPU. The distinction concerns who plans and dispatches transfers.

All studies used Windows 11, Core i5-11400F, 16 GiB RAM, CUDA 12.9, one sequence and a [pinned llama.cpp revision](E0-04/data/inputs/stand.json). The [initial calibration](E0-01/methodology.md) retained the fastest eligible stock configuration with matching outputs, in-graph lookup and no CPU computation of misses. This baseline describes this setup only.

## Five decisions

### 1. Account for the last copy

[E0-01](E0-01/results.md) staged a missing expert in temporary VRAM. The next layer assigned its slot and copied the weights again inside the GPU. Of 156.49 MiB transferred per step, 47.90 MiB moved earlier and then again inside VRAM. Against the host demand path the saving was 0.62% [−0.32%, 1.52%]. The next test held placement decisions constant and changed the destination.

### 2. Write to a protected final slot

[E0-02](E0-02/results.md) simulated the upcoming assignment and rejected overwrites of live slots. With the same guard, direct placement F saved 15.03% [14.74%, 15.32%] vs staging E. Both variants planned ahead. This comparison isolated the change in transfer path more closely than either comparison with stock. Direct placement saved 8.09% vs stock.

### 3. Give each scheduler a matching control

[E0-03](E0-03/results.md) issued the same 76,420 permitted transfers per prefetch path. Turning on prefetch saved 1.760 ms on the host path and −0.001 ms in the GPU graph, each against its own demand control. The difference in savings was −1.761 ms [−2.092, −1.471]. The GPU implementation also changed how transfers ran. The result applies to those implementations.

### 4. Check whether faster planning closes the gap

[E0-03.1](E0-03.1/results.md) tested precomputed placement, planning alone, kernel fusion, later waits and a hybrid queue, then checked finalists on fresh prompts. On a diagnostic input, precomputation shortened the median planning window from 49.152 to 3.072 µs. Timed runs showed no clear improvement from that change. On 12 new prompts the fused GPU path took 10.26% longer than the host path. We retained host scheduling.

### 5. Spend the next transfer on a second candidate

[E0-04](E0-04/results.md) screened four combinations of one or two layers and one or two candidates. A two-layer horizon allowed more lead time yet skipped the first transition of every token. At 1,024 MiB that boundary accounted for 1,756 of 2,170 lost early transfers at width two. The counts explain coverage, not milliseconds. The winner at all budgets was one layer ahead with up to two candidates.

![Held-out E0-04 step times for stock, one and two candidates](figures/paired.png)

At the primary 1,024 MiB setting, each path with hints saw 64,252 misses. The second candidate raised coverage from 29.71% to 52.75% at unchanged weight traffic. Mean step time fell from 9.530 to 8.787 ms. Stock took 10.596 ms. The incremental saving was 0.743 ms [0.614, 0.891] or 7.79% [6.90%, 8.81%]. Paired p95 fell by 7.35% vs one candidate and 17.02% vs stock. Every held-out prompt favored the selected policy in both comparisons.

## Evidence and uncertainty

| Study | Cache-limited runs | Timed steps | Scope and deviations |
| --- | ---: | ---: | --- |
| [E0-01](E0-01/methodology.md) | 384 | 49,152 | 192 empty-start runs plus 192 supplementary runs with automatic cache fill. Same inputs. |
| [E0-02](E0-02/methodology.md) | 240 | 30,720 | Five arms on 12 prompts. |
| [E0-03](E0-03/methodology.md) | 240 | 30,720 | Two demand controls, two prefetch paths and stock. |
| [E0-03.1](E0-03.1/journal.md) | 384 | 49,152 | T1 through T6. A CSV race invalidated three attempts. The full affected block was repeated. |
| [E0-04](E0-04/journal.md) | 464 | 59,392 | 224 screening and 240 validation runs. All blocks retained. |
| **Total** | **1,712** | **219,136** | **128 timed steps after 32 warm-up calls per run** |

The 12 full-GPU reference runs shared by both E0-01 tables are excluded, as are calibration, diagnostic and audit runs. Steps on a shared prompt are correlated. Each study uses prompt-level paired changes and resamples whole prompts. Percentages average ratios within prompts, so they can differ from ratios of displayed means. Prompt sets overlap across studies. We do not pool intervals, add percentages or treat 219,136 steps as independent trials. Letter codes are local to each experiment. [CSV mapping](comparisons.csv) includes both paper and data labels.

## What remains open

The observed 1.810 ms margin versus stock at 1,024 MiB includes perfect hints on this implementation. It gives a reference for the next test. It is neither a guarantee nor a universal ceiling. Wrong predictions can transfer unused weights and evict useful ones. A live predictor also consumes compute time and memory.

1. Compare frequency and cross-layer predictors on disjoint tuning and evaluation prompts. Keep the same memory cap, account for predictor memory and time, and test recovery from wrong guesses. Track useful bytes, wasted transfers, p95, output agreement and end-to-end generation.
2. Repeat on models exceeding physical VRAM and independent PCs. Compare a fixed policy with startup calibration and online adaptation. Charge calibration time to the workload.
3. When RAM is also insufficient, verify physical SSD reads and measure disk read-ahead separately from RAM to GPU transfers. Test Linux separately.

The [six project hypotheses](../../questions.md) remain open for live inference. E0 establishes an implementation to test and matched controls for that work.

## Reproduce the report

From this directory use Python with NumPy 2.4.4 and Matplotlib 3.10.8. The first command recomputes [comparisons.csv](comparisons.csv) from published tables, verifies run counts and redraws both language versions. The loop checks the underlying experiments without a GPU. See each study for its hardware procedure.

~~~powershell
python synthesis.py --figures
foreach ($study in 'E0-01','E0-02','E0-03','E0-03.1','E0-04') {
    Push-Location $study
    try {
        python reproduction/verify.py
        if ($LASTEXITCODE) { throw $study }
    } finally { Pop-Location }
}
~~~
