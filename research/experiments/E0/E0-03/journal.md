# E0-03 · Lab notes

[На русском](journal.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Methods](methodology.md) · [Results](results.md) · [Reproduce](reproduction/README.md)

Times are UTC+3. This is a condensed record of decisions and checks.

**24 December 2026, 23:58.** Fixed the protocol and built both schedulers. Kept the protected destination from E0-02. Used a separate S01 run to check outputs and timing markers, then prepared 12 [prompts](data/inputs/prompts.jsonl).

**25 December, 00:00.** Started the [main series](data/observations.csv). All 48 blocks were accepted on the first attempt. The host prefetch path beat both G1 and A in every block. The [round analysis](data/rounds.csv) was exploratory.

**00:09 to 00:11.** We recorded 95 Windows page faults in eight runs. Removing the six affected blocks retained 12 prompts and gave −1.776 ms for the primary contrast. The main analysis keeps those blocks. The process read counters did not increase during timing. In 60 separate [output checks](data/verify1.csv), hashes matched for 160 logit vectors and greedy choices per run within each prompt.

**Decision.** Keep C1. The next question is whether precalculated slots, fewer planning kernels or a different transfer mechanism can close the gap.
