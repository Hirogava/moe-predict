# E0-02 · Lab notes

[На русском](journal.ru.md) · [Methods](methodology.md) · [Results](results.md) · [Reproduce](reproduction/README.md)

Condensed log, 24 December 2026, UTC+3. Windows 11, NVIDIA driver 621.14.

| Time | Record |
| --- | --- |
| 23:01 | Reviewed the synchronization that precedes cache lookup. Earlier readers finish before planning, but the current layer still needs protection. Preserved E0-01 separately. |
| 23:03 | Fixed the local protocol, [inputs and checksums](data/inputs/inputs.sha256). Verified the GGUF. Each prompt had two arm orders plus their reverses. Prompt order varied by round. |
| 23:04 | Rebuilt the MoE handler and runner using unchanged objects from E0-01. Kept the same CUDA dependency and idle reserve in F. |
| 23:05 to 23:06 | S01 passed route, slot, logit, greedy and diagnostic weight checks. D issued 1,831 early copies. E and F issued 1,732 each after 99 conflicts. Another 89 opportunities were already cached. Ran [separate diagnostics](data/diagnostics.csv). |
| 23:07 | All 12 prefixes (36 to 95 tokens) passed trace comparison with B and early EOS checks. Started main1 with 9.294 GiB RAM and 11,354 MiB VRAM free. Sampled GPU state every five seconds. |
| 23:10 to 23:15 | Replayed the guard on the first 12 blocks independently. All 19,253 accepted and 923 rejected decisions matched. Corrected a syntax error in the analysis script before its first use. Timed code stayed unchanged. |
| 23:16 | All 240 runs completed without exclusions or retries. Checked [configuration](data/configuration.json), per-step data, outputs and paired effects. |
| 23:19 | Completed [48 additional validation passes](data/verify1.csv). Excluded them from the timing analysis. |

The published source applies the combined changes to a pinned clean checkout. The original build reused compiled objects. Local logs and full output tensors stay outside this release.
