# E0-01 · Every early copy arrived on time. Did decoding get faster?

[На русском](README.ru.md) · [E0 series](../README.md) · [Methods](methodology.md) · [Results](results.md) · [Reproduce](reproduction/README.md)

**No clear speedup.** With an exact hint one layer ahead, mean paired step time fell by 0.62% relative to the same host-managed cache without prefetch. The descriptive 95% interval runs from −0.32% to +1.52%. Steps took 6.95% longer than with stock in-graph caching.

![Step times and time reduction per prompt](figures/decode.png)

Windows · RTX 3060 12 GiB · OLMoE Q4_K_M · 1,024 MiB expert pool · one sequence · fixed continuation

The model fits on this GPU. We imposed a smaller expert budget to study transfers from RAM. This experiment uses recorded routing hints. It makes no claim about learned prediction, SSD offloading or free generation.

- [Primary series](data/cold) with empty initial slots, 192 runs
- [Supplementary series](data/prefilled) with automatic filling, 192 runs
- [Prompts and schedule](data/inputs) · [Research harness](reproduction/src) · [Numerical verification](reproduction/verify.py)

Both series share the same 12 prompts and 12 full-GPU reference runs. See the [method changes](methodology.md) before pooling or comparing data.
