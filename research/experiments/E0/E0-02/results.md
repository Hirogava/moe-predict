# E0-02 · Direct placement with a known route

[На русском](results.ru.md) · [Study](README.md) · [Methods](methodology.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

24 December 2026 · RTX 3060 12 GiB · Windows 11 · OLMoE Q4_K_M · 1,024 MiB expert budget

**Direct placement reduced paired decode step time by 15.03% versus guarded staging.** Against tuned in-graph caching the reduction was **8.09%**. The next layer's routing decisions were available from a separate pass.

![Step time and direct placement savings by prompt](figures/comparison.png)

In [E0-01](../E0-01/results.md), weights arrived on time but needed a second copy inside the GPU. Here E and F plan the same destination in advance. E uses a temporary buffer. F writes directly to the three final tensor locations. Both use host-side planning and skip slots still in use.

## Step times

| Arm | ms/step | Implied steps/s | p95, ms |
| --- | ---: | ---: | ---: |
| A · In graph | 10.196 | 98.08 | 16.623 |
| B · Host lookup on demand | 11.113 | 89.98 | 17.139 |
| D · Staging, late placement | 11.040 | 90.58 | 17.620 |
| E · Staging, guarded placement | 11.031 | 90.66 | 17.633 |
| F · Direct, guarded placement | **9.371** | **106.71** | **15.110** |

We timed 30,720 steps in 240 runs across 48 blocks. Each row averages 12 prompt medians across four run means. The rate is the reciprocal of this time. The p95 column averages per-prompt p95 values across the 512 intervals for each prompt and arm.

[Summary](data/summary.csv) · [Runs](data/observations.csv) · [Steps](data/steps.csv) · [Prompt pairs](data/paired.csv) · [All estimates](data/effects.csv)

## Paired effects

Positive time savings and negative p95 changes are favorable. Ratios were computed within each prompt before averaging. Intervals use 10,000 paired resamples of the 12 prompts.

| Test / base | Time saved | 95% interval | ms saved | p95 change | Prompts won |
| --- | ---: | ---: | ---: | ---: | ---: |
| F / E · Primary | +15.03% | [+14.74%, +15.32%] | 1.659 | −14.36% | 12/12 |
| F / D | +15.13% | [+14.43%, +15.80%] | 1.669 | −14.30% | 12/12 |
| E / D | +0.11% | [−0.49%, +0.71%] | 0.009 | +0.07% | 6/12 |
| F / B | +15.87% | [+14.73%, +16.84%] | 1.742 | −11.94% | 12/12 |
| F / A | +8.09% | [+7.51%, +8.57%] | 0.825 | −9.04% | 12/12 |
| B / A | −9.30% | [−10.45%, −8.07%] | −0.917 | +3.33% | 0/12 |
| D / B | +0.88% | [−0.19%, +1.89%] | 0.073 | +2.79% | 7/12 |

![Paired time savings and p95 changes with intervals](figures/effects.png)

F beat E and A in all 48 blocks. Repeats of one prompt are dependent. F/E savings ranged from 14.07% on N07 to 16.02% on N04. Earlier planning with staging retained (E/D) showed no clear advantage and changed the number of transfers. B/A includes differences in instrumentation and execution. F/E captures scheduling and dependency changes along with the copy removal.

## Where the bytes went

B/D/E/F each recorded 526,020 hits, 260,412 misses and 995,030,532,096 bytes from RAM. Their routes and slot assignments matched within blocks. A uses a different lookup path without equivalent counters.

| Counter | D | E | F |
| --- | ---: | ---: | ---: |
| Opportunities | 92,160 | 92,160 | 92,160 |
| Fully cached | 11,456 | 11,456 | 11,456 |
| Active-slot conflicts skipped | 0 | 3,692 | 3,692 |
| Early transfers ready and consumed | 80,704 | 77,012 | 77,012 |
| Early RAM to GPU, MiB/step | 47.45 | 45.28 | 45.28 |
| Extra buffer to slot, MiB/step | 47.45 | 45.28 | 0 |

F avoided **271.66 GiB** of additional staging copies across its 48 runs relative to E. The guard deferred 3,692 conflicting writes to demand. Replaying D's decisions against active slots reproduced E and F. In [separate S01 diagnostics](data/diagnostics.csv), the median sum of three CUDA copy intervals per staged expert at step 33 was 124.896 µs in E. F omitted those calls. Successful planning took a median 2.9 µs in E and 2.6 µs in F. These event measurements have their own overhead.

## Checks and limits

- All 240 final output hashes matched per prompt. [Separate full checks](data/verify1.csv) covered A/B/E/F across 160 steps on each prompt. Greedy choices and all 96,583,680 logit values per arm matched by digest.
- [Engine counters](data/configuration.json) confirm 240 empty starts, two pools of 139 slots and 9,216 pinned memory checks. The [audit](data/audit.json) recorded at least 4.673 GiB available RAM and up to 1,671 MiB change in free VRAM at checkpoints. These samples can miss peaks.
- All blocks were retained. Dropping the five blocks with recorded page faults left 43 blocks covering all prompts. F/E and F/A savings were 15.04% and 8.06%.
- The 12 separate trace passes took 26.826 seconds including input processing, outside the timed windows. This replay used a model that fits, a capped cache and exact future routes. Wrong guesses, live prediction, larger-than-VRAM models and SSD traffic remain untested.

The predeclared criteria were met. The mean advantage over A was **0.825 ms per step** on this workload. That gives a reference for the cost of future prediction and recovery. [E0-03](../README.md) remains planned.
