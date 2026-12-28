# E0-04 · Lab notes

[На русском](journal.ru.md) · [Stage E0](../README.md) · [Overview](README.md) · [Methods](methodology.md) · [Results](results.md) · [Reproduce](reproduction/README.md)

25 December 2026, Moscow time. Times refer to the measurement machine.

| Time | Record |
| --- | --- |
| 01:04 | Fixed the host path after E0-03.1. Chose adjacent budgets that expose the capacity boundary. |
| 01:06 to 01:08 | F at 1,024 MiB matched the prior S01 route, slots, decisions, greedy tokens and logits. Completed 28 calibration runs and 16 probes. Froze the protocol before timed runs. |
| 01:09 to 01:16 | Accepted all 32 screen blocks. Fixed tuple unpacking in the order checker before writing the selection. |
| 01:17:27 | W = J at all budgets. Recorded selection before generating the six V continuations at 01:17:31. No replacements. |
| 01:18 to 01:26 | Accepted all 48 validation blocks. Background analysis of S during V may have added noise. Added descriptive loss decomposition and order checks after selection. |
| 01:28:31 | Completed 45 extra full-output checks. Corrected a field name in the supplemental robustness script. No measurement reruns or changes to gates. |

All 461,168 early transfers were consumed and ready at the pre-wait check. Instrumented paths reported zero extra GPU staging copies. Counters do not exclude waits elsewhere. Last logits matched the reference in every speed run. Across calibration and validation, 73 full comparisons matched for 160 steps of 50,304 logits and greedy outputs. Validation covered every prompt at 1,024 MiB and V01 at all remaining budgets.

Process read counts and bytes did not increase within measured windows. The screen and validation phases recorded 235 and 223 page faults respectively. The main analysis kept every block. The sensitivity analysis dropped S001/002/004/006/022 and V001/003/004/026/043/045. Minimum available RAM was 3.859 GiB. Peak working set was 4.446 GiB. The largest observed system-wide drop in free VRAM was 2,094 MiB.

[Calibration](data/calibration.csv) · [Output hashes](data/validation.csv) · [Screen audit](data/S_audit.json) · [Validation audit](data/V_audit.json)
