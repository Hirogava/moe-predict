# E0-03.1 · Why did GPU scheduling fall behind?

[На русском](README.ru.md) · [Stage E0](../README.md) · [Methods](methodology.md) · [Results](results.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

In [E0-03](../E0-03/results.md), two schedulers chose the same slots but saved different amounts of time. We gave the GPU a lookup table containing the answer to the placement problem. On one diagnostic prompt this cut the median planning window from **49.152 to 3.072 µs**. Across eight timed prompts, step time barely changed.

We also tried kernel fusion, a later wait and a host dispatch queue. On 12 new prompts, the fused GPU path still took **10.26% more time** than host prefetch. Host prefetch cut time by **8.19%** vs the stock in-graph cache, winning on all 12.

![Held-out comparison on RTX 3060](figures/final.png)

The GPU computed the experts in every case. The next layer's routes were known. The 1,024 MiB cap forced transfers even though the model fits the card. These tests quantify transfer and scheduling behavior under replay. Live prediction remains unmeasured.

The [six tests](results.md) cover 384 accepted runs. With NumPy installed, run `python reproduction/verify.py` here to check 49,152 step intervals without a model or GPU.
