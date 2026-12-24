# E0-02 · Where should prefetched weights land?

[На русском](README.ru.md) · [Stage E0](../README.md) · [Methods](methodology.md) · [Results](results.md) · [Lab notes](journal.md) · [Reproduce](reproduction/README.md)

In [E0-01](../E0-01/results.md) the early copies finished on time, but the GPU still had to move the weights from a temporary buffer into the expert cache. What if the transfer from RAM could end exactly where the next layer will read?

We recorded the router's choices in advance. With the same advance slot selection and safety check, writing directly into the cache reduced decode step time by **15.03%** versus staging. Against the tuned in-graph llama.cpp control, the reduction was **8.09%**.

![Five paths and paired time savings for each prompt](figures/comparison.png)

This is a fixed replay on one RTX 3060. OLMoE Q4_K_M fits on the card. We capped the expert pool at 1,024 MiB to force transfers. A real predictor would have to earn back its own cost and handle wrong guesses safely.

**Check the result locally.** With NumPy installed, run `python reproduction/verify.py` from this directory. The [data](data) include the 30,720 step durations and the routes, slot assignments and prefetch decisions needed to replay the safety check offline.
