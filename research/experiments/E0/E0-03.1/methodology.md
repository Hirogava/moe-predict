# E0-03.1 · Protocol and selection rule

[На русском](methodology.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Results](results.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

We kept the [E0-03 setup](../E0-03/methodology.md) and [pinned revisions](data/inputs/stand.json). Windows 11, RTX 3060 12 GiB, Core i5-11400F, 16 GiB RAM, OLMoE Q4_K_M, 1,024 MiB expert cache, two groups of 139 slots. Each run starts empty. After 32 unhinted warm-up calls, time 128 single-token calls through logits and final synchronization. Independent passes record a greedy continuation and next-layer expert IDs. At most one safe transfer per layer transition within a token.

| Code | Operation |
| --- | --- |
| A | Stock in-graph cache with zero CPU miss share |
| F | Host scheduling, guarded direct copies (C1 in E0-03) |
| G / H | GPU graph on demand / with prefetch (G0 / G1) |
| Q | Replay a precomputed expert and slot, still check conflicts and actual assignment |
| P | Compute the plan, serve every miss on demand |
| K | Fuse state snapshot, assignment and protection. Keep transfer separate |
| L | Wait for the snapshot, assign slots, then wait for the transfer |
| Y | GPU sends a 16-byte command. CPU waits and enqueues three asynchronous copies if permitted |

## Schedule and gates

1. **T2 first.** Eight reused P prompts, Q/H/F, two reverse-order rounds, 48 runs. Q uses future placements from a separate pass.
2. **T1, T3, T4.** Same eight prompts, fresh shared controls, G/P/H/K/L/F, 96 runs. **T5** adds 48 runs of Y/H/F with CUDA Graph capture disabled in all three paths. Compare within each series only.
3. Choose K or L by larger mean paired time reduction vs H, favor K on ties. Only add T6Y if Y beats both H and F. Record [selection](data/selection.json) before preparing new inputs. The unused T6Y rows in the [schedule](data/inputs/schedule.csv) describe that contingency.
4. **T6.** Twelve [held-out R prompts](data/inputs/prompts.jsonl), four balanced rounds of A/F/H/W. W is the selected variant. Each path occupies every position once per prompt. For W or H to replace F, require equal outputs, a positive lower bound for savings vs F, savings vs A and at most 5% p95 growth against each.

Use the median of run means per prompt and path. For p95 use rank ceil(0.95 × n) of each prompt’s pooled intervals. Average 100 × (1 − test/control) over prompts. Report p95 increases with the opposite sign. Paired bootstrap over whole prompts, 10,000 draws, NumPy seed 20261226 reset per series, descriptive 95% percentile intervals. Repeat after excluding entire blocks with Windows page faults as a sensitivity check.
