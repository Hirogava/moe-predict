# E0-03.1 · Lab notes

[На русском](journal.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Methods](methodology.md) · [Results](results.md) · [Reproduce](reproduction/README.md)

25 December 2026, UTC+3. This public record summarizes the experimental log.

- **00:23 to 00:26.** Checked S01 before T2. Prepared routes and offline slot proposals separately. Accepted 48 measured runs. No change to the timing window.
- **00:26 to 00:30.** Completed 96 runs sharing fresh controls for T1, T3 and T4. Retained a plan-only run with 4,157 Windows page faults and no increase in process read counters.
- **00:30 to 00:35.** In T5 the controller tried to read a CSV before the writer closed it. Excluded T5-034 through T5-036 together. Added a bounded file-completion check after the timer. Repeated block 12 in the same order. Blocks 13 to 16 ran for the first time in the resumed process. See the [mapping](data/reruns.json) and [accepted order](data/order.json). Even dropping the replacement block gives +6.58% vs H and −12.87% vs F.
- **00:35:23.** Recorded [K as finalist](data/selection.json) before preparing the held-out prompts. Y did not beat F, so the contingent T6Y series was ineligible.
- **00:36 to 00:43.** Accepted 192 T6 runs. Removing six blocks with page faults retained all 12 prompts. K still took 9.57% longer than F, and F saved 8.15% vs A. [Round analysis](data/exploratory.csv) was exploratory.
- **00:44:48.** Finished full output checks on 48 held-out runs plus 13 earlier S01 runs. All 160 logit vectors and greedy choices matched within each group. [Validation hashes](data/validation.csv) are public. The original controller also checked the final logits of each of the 384 timed runs against its reference.

The tested host path remains the reference. The data do not establish that GPU scheduling must always be slower.
