# E0-01 · Results

[На русском](results.ru.md) · [Overview](README.md) · [Methods and arms](methodology.md) · [Reproduce](reproduction/README.md)

**A timely copy was insufficient.** D saved 0.052 ms per step on average against B. It lost to A on all 12 prompts. The engineering gate for training a predictor was missed.

| Arm | Runs | Mean of prompt medians, ms | Mean prompt p95, ms |
| --- | ---: | ---: | ---: |
| A | 48 | 10.587 | 17.338 |
| B | 48 | 11.361 | 17.420 |
| C | 48 | 11.330 | 17.563 |
| D | 48 | 11.309 | 18.275 |
| R | 12 | 3.488 | 4.021 |

R is a single full-GPU reference per prompt and sits outside the limit. The other arms each include 6,144 measured steps. Compare [summary](data/cold/summary.csv), [prompt pairs](data/cold/paired.csv) and [effects](data/cold/effects.csv). Percentages are means of paired changes. Positive time reduction is good. Positive p95 growth is bad.

| Test / control | Time reduction | 95% interval | Wins | p95 growth |
| --- | ---: | ---: | ---: | ---: |
| D / B | +0.62% | [−0.32%, +1.52%] | 8/12 | +4.89% |
| D / C | +0.41% | [−0.64%, +1.48%] | 6/12 | +4.02% |
| C / B | +0.21% | [−0.24%, +0.75%] | 6/12 | +0.88% |
| D / A | −6.95% | [−8.17%, −5.87%] | 0/12 | +5.74% |

The p95 growth interval for D versus B was +3.58% to +6.33%, crossing the 5% threshold. The [supplementary series](data/prefilled/effects.csv) showed +0.67% time reduction versus B and −6.61% versus A. These series share prompts.

## Where the bytes went

Across 92,160 layer transitions, all candidates were already cached 10,676 times. D started 81,484 transfers. All had finished at the next lookup and were consumed. This covered 30.89% of 263,824 normal cache misses. B, C and D each transferred 156.49 MiB from RAM per step. D moved 47.90 MiB of that traffic earlier and copied that amount again **within the GPU**, totalling 287.38 GiB of extra device copies. The reserve cost no slots at this budget. [Transfer accounting](data/cold/balance.json) · [Checks](data/cold/audit.json)

![Separate S01 CUDA diagnostic at step 33](figures/timeline.png)

On a separate S01 pass the median slack on 15 transitions was 91.42 µs. The median sum of three device-copy windows was 110.50 µs. Subtracting these measurements would not recover the critical path. The graph shows only the first five layers. The CUDA traces for [C](data/cold/timelineC.csv) and [D](data/cold/timelineD.csv) each start at their own layer 0 request. Scheduling on the host, additional copies and contention remain possible explanations.

## Limits

Final logit hashes agreed across all arms per prompt. Process read counters stayed flat during timing. There were 204 page faults across 11 runs and available RAM increased during the series. Omitting whole affected blocks in a [post hoc check](data/cold/sensitivity.json) gave +0.77% against B. All blocks remain in the main estimate. Pinned memory checks passed. We lack independent disk tracing and continuous per-process VRAM peaks. The artificial cache limit, single GPU and small prompt set restrict generalization. [E0-02](../README.md) will test direct placement.
