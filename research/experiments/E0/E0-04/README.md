# E0-04 · Look further ahead or fetch a second expert?

[На русском](README.ru.md) · [Stage E0](../README.md) · [Methods](methodology.md) · [Results](results.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

**Fetching up to two experts for the next layer cut mean paired step time by 7.79% versus fetching one.** On six held-out prompts, the reduction versus tuned stock in-graph lookup was **16.78%**. Both comparisons favored two candidates on every prompt at the primary 1,024 MiB budget.

![Held-out savings by cache budget](figures/validation.png)

In [E0-03.1](../E0-03.1/results.md) we kept the host scheduler. Here we kept its protected direct writes and varied two parameters. Looking two layers ahead gave each transfer more time but missed the first transition of each token. A second candidate at a one-layer horizon increased the share of misses covered from 29.71% to 52.75% at the same 152.55 MiB of weights per step.

**Scope.** Exact routing hints, OLMoE Q4_K_M, one RTX 3060, Windows, one sequence. The model fits in VRAM. A cap on the expert cache forces transfers. The timing excludes obtaining the hints. Live prediction and SSD reads remain open questions.

From this directory, `python reproduction/verify.py` checks 464 runs and 59,392 intervals with NumPy. [Research release](https://github.com/Hirogava/moe-predict/releases/tag/research-e0.4)
