# E0-03 · Who should schedule the next expert?

[На русском](README.ru.md) · [Stage E0](../README.md) · [Methods](methodology.md) · [Results](results.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

Moving scheduling into the GPU graph removed some host work. Would it also make prefetching faster? On our RTX 3060, **host scheduling saved 1.760 ms per decode step** over its own on-demand control. Inside the GPU graph, that saving was **−0.001 ms**.

![Five paths and prefetch savings by prompt](figures/comparison.png)

Both paths chose the same 76,420 early transfers. Both wrote directly to the destination slot, using the [guard tested in E0-02](../E0-02/methodology.md). The host path took 10.41% less time per step than the stock in-graph cache on these 12 prompts.

The GPU computed the experts in every path. We recorded the next layer’s routes in advance and imposed a 1,024 MiB cache on a model that fits the card. A live predictor would have to pay for inference and recover from wrong guesses.

Run `python reproduction/verify.py` with NumPy from this directory to check all 30,720 intervals and reconstruct the decisions without a GPU.
