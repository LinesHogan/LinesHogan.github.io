---
layout: post
date: 2026-12-04 20:00:00+0800
inline: true
related_posts: false
---

Released **[pLLM v0.6.0 (Programmable LLM)](https://github.com/LinesHogan/pLLM/releases/tag/v0.6.0)**—featuring register-coloring-like memory management (`O(2N) → O(N+1)` state VRAM, cutting 4B In-Place TTT `bs=4` state pool from **5.65 → 2.86 GiB** and scaling to **bs=8 @ 234.38 tok/s**—**4.28×** official throughput and **8×–10×** batch size with zero workload edits) and Triton-based native sparse IO; official **Concertina** inference (**1.3×** throughput via CUDA Graphs & fused Triton kernels, with [@myboker](https://github.com/myboker)); **rFFT**-based video byte-stream preprocessing; the standalone pure-PyTorch **[`pllm_trainkit`](https://github.com/LinesHogan/pLLM/tree/main/pllm_trainkit)** & [TTT co-design guide](/blog/2026/pllm-12-hitchhikers-guide-to-ttt-codesign/); plus hardened multi-GPU TP and KV offload. Explore the updated [project hub](/pllm/) and [17 bilingual essays & debugging stories](/pllm/#blog).
