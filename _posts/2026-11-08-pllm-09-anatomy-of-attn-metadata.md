---
layout: post
title: "Continuous Batching 下的行坐标还原：实测 vLLM `attn_metadata` 与图内零同步反解"
title_en: "Reconstructing Token Coordinates Under Continuous Batching: Probing vLLM's `attn_metadata` and Sync-Free In-Graph Inversion"
date: 2026-11-08 12:21:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "示范如何用 5 步最小混批探针与单请求 MSE 对账测清 attn_metadata 的真实语义；从 CSR 行偏移出发推导图内零同步 searchsorted 坐标还原、边界夹紧抽页与 slot_mapping = -1 读写控制，并划分与上游三整数路由的职责边界（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "Under continuous batching, the engine flattens all active requests into one 1D tensor [N_pad, H] (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 9
pllm_code: "#09"
pllm_badge_zh: "极客拆解 · 批次解包与元数据"
pllm_badge_en: "Deep Dive · Unpacking Jagged Batches"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="Continuous Batching 下的行坐标还原：实测 vLLM `attn_metadata` 与图内零同步反解" data-title-en="Reconstructing Token Coordinates Under Continuous Batching: Probing vLLM's `attn_metadata` and Sync-Free In-Graph Inversion" data-desc-zh="示范如何用 5 步最小混批探针与单请求 MSE 对账测清 attn_metadata 的真实语义；从 CSR 行偏移出发推导图内零同步 searchsorted 坐标还原、边界夹紧抽页与 slot_mapping = -1 读写控制，并划分与上游三整数路由的职责边界（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="Under continuous batching, the engine flattens all active requests into one 1D tensor [N_pad, H] (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-11-08" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 在 `continuous batching` 下，引擎把所有活跃请求压成一维张量 `[N_pad, H]`。进入模型层后，每一行都丢失了请求 ID 与序列位置。若在层内调 `.item()` 或 `.tolist()` 找坐标，D2H 同步会直接打断 CUDA Graph 捕获。把 `query_start_loc` 当作 CSR 偏移数组，`searchsorted` 加右边界夹紧即可在 GPU 内零同步反解 `(req_idx, token_pos)`。尾部空行由 `slot_mapping = -1` 统一屏蔽。至于提示词完结与抢占重算，GPU 元数据本就不存这些信息，应留在降级前的 CPU 侧用三个整数解决。

</div>

> **系统与架构专栏（9/14 · 极客拆解 · 批次解包与元数据）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/09-anatomy-of-attn-metadata.md)

在静态填充脚本里，激活张量是规整的三维数组 `[Batch Size, seq_len, hidden_size]`。第 0 维是请求，第 1 维是序列位置，坐标一目了然。

进入生产级 vLLM 引擎后，这种规整结构不复存在。在 `continuous batching` 与 `chunked prefill` 下，按最长提示词做矩形填充会浪费大量带宽。引擎改在每步为各请求切出变长片段，首尾拼成一维张量 `[N_pad, hidden_size]`。开启 `FULL` CUDA Graph 后，张量末尾还会补入空行，以对齐预捕获的图档位。

![变长请求切片首尾拼接为一维紧凑 token 张量并在尾部附加 CUDA Graph 补齐行](/assets/img/pllm/blog/assets/09-attn-meta-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

线性投影与 RMSNorm 按行独立计算，丢掉二维坐标并不影响它们。但稀疏 KV 选择、自适应跳层、按请求更新状态等算子都依赖上下文。进入模型层后，每一行 token 都处于“坐标失忆”状态。它不知道自己属于哪条请求，不知道处在序列第几位，也不知道自己是不是补齐空行。

层内唯一携带切分信息的结构体是 `attn_metadata`。你不能调 `.item()` 或 `.tolist()` 去问 CPU。D2H（Device-to-Host）同步会直接打断 CUDA Graph 捕获，并迫使 `torch.compile` 断图。你也不能靠读注释去猜字段含义，因为不同后端的补齐规则各不相同。

整个工程问题由此收束为一个核心命题：**如何仅凭静态偏移数组，在 GPU 内零同步地把一维行号反解为 `(req_idx, token_pos, is_valid)`？**

下面分三步展开。先用五步最小探针看清运行时到底给了什么；再在 GPU 上完成零同步反解与缓存控制；最后划清 GPU 元数据与 CPU 调度的边界。

---

## 一、运行时到底给了什么：五步最小探针实测

`attn_metadata` 横跨 FlashAttention、FlashInfer 与 MLA 多个后端，且缺乏公开契约文档。通读数万行后端源码既低效，又容易漏掉运行期补齐逻辑。更直接的做法是在 `prepare_attn` 入口挂一个十余行的探针，用最短步数跑完所有状态转移。

我们将单步预算压到 `max_num_batched_tokens = 64`，强制触发 `chunked prefill`。同时开启 `FULL` CUDA Graph，并发提交三条互补的请求：

- **`Req 0`**：5 个提示词 token，并行采样 `n = 2`（拆为子序列 `0_0` 与 `1_0`）。
- **`Req 1`**：2 个提示词 token 的短请求。
- **`Req 2`**：150 个提示词 token 的长请求（64 词预算下分三步预填充：`52 + 61 + 37`）。

仅用 5 步，探针就覆盖了 prefill、多样本拆分、chunked prefill、decode 与尾部补齐：

| Step | Graph Mode | Batch 内请求顺序     | `scheduled`     | `computed`       | `query_start_loc`   | `seq_lens`       | `logits_indices` | `is_prefilling` |
| ---- | ---------- | -------------------- | --------------- | ---------------- | ------------------- | ---------------- | ---------------- | --------------- |
| `1`  | `NONE`     | `[1, 0_0, 1_0, 2]`   | `[2, 5, 5, 52]` | `[0, 0, 0, 0]`   | `[0, 2, 7, 12, 64]` | `[2, 5, 5, 52]`  | `[1, 6, 11, 63]` | `[T, T, T, T]`  |
| `2`  | `NONE`     | `[0_0, 1_0, 1, 2]`   | `[1, 1, 1, 61]` | `[5, 5, 2, 52]`  | `[0, 1, 2, 3, 64]`  | `[6, 6, 3, 113]` | `[0, 1, 2, 63]`  | `[F, F, F, T]`  |
| `3`  | `NONE`     | `[0_0, 1_0, 1, 2]`   | `[1, 1, 1, 37]` | `[6, 6, 3, 113]` | `[0, 1, 2, 3, 40]`  | `[7, 7, 4, 150]` | `[0, 1, 2, 39]`  | `[F, F, F, T]`  |
| `4`  | `FULL`     | `[0_0, 1_0, 1, 2]`   | `[1, 1, 1, 1]`  | `[7, 7, 4, 150]` | `[0, 1, 2, 3, 4]`   | `[8, 8, 5, 151]` | `[0, 1, 2, 3]`   | `[F, F, F, F]`  |
| `5`  | `FULL`     | `[0_0, 1_0, 1, pad]` | `[1, 1, 1]`     | `[8, 8, 5]`      | `[0, 1, 2, 3, 3]`   | `[9, 9, 6, 0]`   | `[0, 1, 2]`      | `[F, F, F]`     |

看懂这张表的关键在于定位：**`attn_metadata` 不是请求生命周期表，而是底层 CUDA 注意力内核的启动参数包**。它的每个字段都只服务于内核网格切分与静态图分桶。由此可以提炼出三条跨阶段不变量：

- **`seq_lens` 恒等于 `computed + scheduled`**。第 1 步到第 2 步之间，`sort_batch_req_ids` 按当步长度升序重排请求。步长为 `1` 的 decode 排在前面，多 token 的 prefill 排在末尾。各后端的阶段计数器都服务于自身内核分发，不可通用。例如 `FlashInferMetadata` 把长度为 `1` 的末块 prefill 也计入 `num_decodes`。`FlashAttentionMetadata` 的 `num_decode_reqs` 与 `num_prefill_tokens` 则长期为 `0`。唯独 `seq_lens` 跨阶段、跨后端一致，始终等于当步结束后的有效 KV 长度。
- **`FULL` CUDA Graph 用零长度区间和 `-1` 占位**。第 5 步中 `Req 2` 退出，只剩 3 条真实 decode 请求。为对齐容量为 4 的图档位，张量末尾补入 1 个空行。`query_start_loc` 在末尾重复写 `3`（`[0, 1, 2, 3, 3]`），用空区间 `[3, 3)` 表示虚拟槽。同时 `seq_lens` 补 `0`，`slot_mapping` 填 `-1`。注意 `num_actual_tokens` 此时记录的是补齐后的档位高度 `4`，而非真实 token 数 `3`。
- **`logits_indices` 只标投影行，不代表提示词结束**。第 1、2 步中 `Req 2` 尚未算完 150 个提示词。但分块末行 `Row 63` 仍会进入 `logits_indices` 做 `lm_head` 投影，采样后再丢弃。直到第 3 步 `seq_lens` 达到 `150`，末行 `Row 39` 才产出首个生成 token。在 `TP = 2` 下复测可见，各张量并行 rank 收到的 `InputBatch` 与 `attn_metadata` 逐字节相同，仅本地 KV 头数减半。

![第 2 步混合分块预填充与第 5 步 FULL CUDA Graph 补齐档位下的行区间与 query_start_loc 边界](/assets/img/pllm/blog/assets/09-attn-meta-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

写完任何行提取逻辑后，都可以用单请求 MSE 对账验收。先以 `Batch Size = 1` 贪心模式逐条单跑，记录第 0 层 decode 隐藏状态作为真值。再把多条请求混跑，逐拍比对提取行与单流真值的 MSE。只要分块或补齐边界错位 1 行，MSE 就会立刻暴露。

---

## 二、零同步反解：如何仅靠静态数组在 GPU 内还原二维坐标

摸清布局后，层内实现必须满足两条硬约束。第一，全程禁止 `.cpu()`、`.tolist()` 或 `.item()`，避免主机同步。第二，所有索引运算必须安全兼容尾部的补齐空行。下面依次拆解坐标反解、页表读取与缓存控制三个原语。

### 2.1 用 CSR 偏移和并行二分反解 `(req_idx, token_pos)`

无循环反解 `(req_idx, token_pos)` 的突破口在于 `query_start_loc`。看第 2 步的 `[0, 1, 2, 3, 64]`，它与 CSR 稀疏矩阵的 `row_ptr` 完全同构。请求 `i` 占据扁平张量里的半开区间 `[query_start_loc[i], query_start_loc[i + 1])`。

因此，对右端点数组 `query_start_loc[1:]` 做一次 `torch.searchsorted(..., right=True)` 即可。该操作查找首个严格大于 `row` 的边界下标，每线程只需 $$O(\log B)$$ 步就能定位所属请求槽位。

遇到 `FULL` CUDA Graph 尾部补齐时，需要防越界兜底。第 5 步的 `query_start_loc[1:]` 是 `[1, 2, 3, 3]`，末尾存在零长度区间。补齐行 `row = 3` 对所有右端点都满足 `3 >= 3`，二分查找会返回越界下标 `4`。在后面接上 `.clamp(max=len(seq_lens) - 1)`，即可无分支地将其折叠进第 `3` 号虚拟槽。

拿到请求槽位 `requests` 后，结合 `seq_lens` 不变量（等于步末 token 的逻辑位置加 1），一次向量加减就能算出每行的 `positions`：

```python
rows = torch.arange(query_count, device=pages.device)
# 1. O(log B) 并行反解每行所属请求槽位；clamp 兜住静态图尾部的零长度补齐行
requests = torch.searchsorted(query_start_loc[1:], rows, right=True).clamp(
    max=len(seq_lens) - 1
)
# 2. 由步末有效长度与区间右端点直接推出每行的逻辑序列位置
positions = seq_lens[requests] - query_start_loc[requests + 1] + rows
```

用第 2 步的 `Req 2` 验算：它占据 `Row 3..63`，`seq_lens = 113`，`query_start_loc[4] = 64`。代入公式，`Row 3` 得 `113 - 64 + 3 = 52`，`Row 63` 得 `113 - 64 + 63 = 112`。这恰为该分块真实的逻辑偏移 `52..112`。

在 DeepSeek V2/V3 的 MLA 后端上有一点差异。`MLACommonMetadata` 把 `decode` 和 `prefill` 拆成了两个子结构。设备端拼接 `seq_lens` 时，若 `prefill.chunked_context` 非空，就把分块差分长度加上 `context_lens`。这样才能把前序分块的已缓存 token 数算进去。

![在带零长度补齐槽的 query_start_loc 右边界上执行并行 searchsorted 与 clamp 反解坐标](/assets/img/pllm/blog/assets/09-attn-meta-fig3.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.2 页表稀疏读取：先夹紧地址，再掩码清零

算出 `requests` 和 `positions` 后，稀疏注意力按历史位置 `chosen` 查询二维页表 `block_table`，再收集对应的 Key/Value。

在固定形状的静态图里，未命中槽位和补齐行通常填着 `-1`。开启滑窗驱逐的层还可能产生越过物理页界的下标。拿原始 `chosen` 直接索引页表，会立刻触发 GPU 越界内存错误。无分支的安全写法是把地址合法性与数值掩码拆开：先夹紧下标完成收集，再把无效通道清零。

```python
valid = (chosen >= 0) & (chosen <= positions[:, None])
safe = torch.where(valid, chosen.clamp(0, block_table.shape[1] * 16 - 1), 0).long()
blocks = torch.where(valid, block_table[requests[:, None], safe // 16], 0).long()
keys = key_cache[blocks, safe % 16].masked_fill(~valid[..., None, None], 0.0)
```

### 2.3 复用上游哨兵：零自定义 CUDA 控制缓存读写

除了反解坐标和读页表，自适应路由与层间探测还需按行控制 KV Cache 的写入与可见范围。直接复用上游 C++ 内核的哨兵约定，就能免去跨模型家族维护定制 CUDA 内核的负担：

- **用 `slot_mapping = -1` 屏蔽指定行的缓存写入**。vLLM 缓存写入内核遇到负数槽位会自动跳过落盘。在自适应跳层（如 CALM 早退）中，跳过第 16 层主干的行仍需补写该层 KV Cache，供后续 token 读取。但同 batch 里未跳层的活跃行已经写过缓存了。此时把未跳层行的 `slot_mapping` 设为 `-1`。再将 `self_attn.attn.forward` 临时包成只调 `do_kv_cache_update` 的五行函数。这样就能直接复用原生 `QKV + QK-norm + RoPE` 投影代码。若把活跃行紧缩进 2 的幂次 CUDA Graph 分桶，空闲行除设 `slot_mapping = -1` 外，还需将 `seq_lens` 设为 `1` 而非 `0`。否则注意力归一化会出现 `0 / 0` 导致 `NaN`。
- **用 `seqused_k = seq_lens - 1` 做只读注意力探测**。想在中间层试算探测性注意力，同时保持物理 KV Cache 未改动，可以把可见长度设为 `(metadata.seq_lens - 1).clamp_min(0)`。内核只读取严格早于当前 token 的历史缓存。随后调用上游 `merge_attn_states`，将当前未入库 token 的对角线得分在线归并。全程不改写物理页中的任何字节。

---

## 三、抽象边界：GPU 元数据到哪里为止，CPU 调度从哪里接管

既然 CSR 二分和元数据哨兵在 GPU 上如此干净，是否所有需要请求身份的机制都该放在层内解析 `attn_metadata`？不是的。看看 `InputBatch` 降级为 `attn_metadata` 时丢掉了什么，边界就清楚了。

作为单步内核参数包，`attn_metadata` 只回答一个问题：**这一行在当前步里处于什么位置**。它既不保存原始提示词总长 `prompt`，也不记录请求是否经历过 KV 驱逐。

仅凭 GPU 端的 `attn_metadata`，算子无法分辨两件事。第一，它分不清 `logits_indices` 里的行是 chunked prefill 的中间分块尾（`Row 63`），还是真正的提示词终点（`Row 39`）。第二，它分不清当前的 prefill 切片是首次输入，还是显存不足触发抢占后的重算回放。

因此，第 0 层激活捕获、旁路流预取、每请求状态路由与抢占过滤，都应该向上游退一步。退回主机侧 `GPUModelRunner.prepare_attn`，在 `InputBatch` 降级之前直接读取调度状态。那里保留着三个决定单步调度的整数：当步调度词数 `scheduled`、提示词总长 `prompt` 与历史已算词数 `computed`。

给每条请求维护单调递增的水位线 `frontier`，遍历 `0 <= k < scheduled` 并令 `offset = computed + k`。一段约 30 行的无 GIL Rust 整数循环（单步约 `122 µs`），就能确定性地判定所有跨步生命周期事件：

- **提示词完结行**：`offset == prompt - 1` 只在真实提示词末尾（`Req 2` 的 `offset = 149`）触发一次，不受中间分块尾干扰。
- **最新 decode 生成行**：`offset >= prompt` 且 `k == scheduled - 1` 锁定当步新生成的 token 行，供跨步状态更新消费。
- **抢占重算过滤**：KV 驱逐触发从 `0` 重算（如回放 `0..63`）时，`offset < frontier`（`0..63 < 113`）直接标为回放。有状态模型因此不会重复更新。

![上游 CPU 基于 scheduled、prompt、computed 三整数与单调水位线 frontier 的序列生命周期判定](/assets/img/pllm/blog/assets/09-attn-meta-fig4.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

至此，pLLM 运行时的两层边界已经划清。**跨步生命周期与状态路由留在上游 CPU，靠三个标量整数隔离各注意力后端的字段差异。层内自定义注意力与稀疏缓存访问留在下游 GPU，靠 CSR `searchsorted` 与元数据哨兵守住 CUDA Graph 的零同步执行。** 入口处通过 `num_draft_tokens == 0` 显式断言关闭多草稿词投机解码，以守住单槽位采样约定。把跨步语义交还 CPU、把单步寻址留在 GPU，两边都能保持最小复杂度。

---

### 代码坐标

上述机制在 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) 中的对应位置：

- **五步 `attn_metadata` 探针与单流 MSE 对账脚本**：`tools/probe_attention_metadata.py`
- **图内 CSR `searchsorted` 反解与页表安全收集**：`pllm/execution/attention.py`

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Under `continuous batching`, the engine flattens all active requests into one 1D tensor `[N_pad, H]`. Inside a model layer, every token row loses its request ID and sequence position. Calling `.item()` or `.tolist()` to recover them triggers a D2H sync and breaks CUDA Graph capture. Treating `query_start_loc` as a CSR offset array, `torch.searchsorted` plus right-boundary clamping inverts every row back to `(req_idx, token_pos)` purely on GPU, while `slot_mapping = -1` masks trailing padding. Cross-step semantics like prompt completion and preemption replay do not exist in GPU metadata; leave them to three CPU integers `(scheduled, prompt, computed)` before lowering.

</div>

> **Systems & Architecture (9/14 · Deep Dive · Unpacking Jagged Batches)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/09-anatomy-of-attn-metadata.md)

In statically padded scripts, activations have a regular 3D shape `[Batch Size, seq_len, hidden_size]`. Axis 0 indexes the request, axis 1 indexes the token position, and every coordinate is explicit.

Inside a production vLLM engine, that regularity disappears. Under `continuous batching` and `chunked prefill`, padding every request to the longest prompt wastes memory bandwidth and compute. Instead, the scheduler assigns each active request a variable slice per step and packs them end to end into a flat 1D tensor `[N_pad, hidden_size]`. When `FULL` CUDA Graph capture is active, extra padding rows trail at the end to match a captured graph bucket.

![Ragged per-request token slices packed end to end into a 1D token strip with trailing CUDA Graph padding](/assets/img/pllm/blog/assets/09-attn-meta-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Linear projections and RMSNorm run row-independently, so losing 2D coordinates does not affect them. Context-aware custom operators—sparse KV selection, adaptive layer skipping, or per-request state updates—hit an immediate wall. Inside a model layer, every token row has coordinate amnesia: it does not know which request it belongs to, where it sits in the sequence, or whether it is a real token or CUDA Graph padding.

The only struct inside a layer that carries batch boundaries is `attn_metadata`. You cannot call `.item()` or `.tolist()` to ask Python on the CPU, because D2H (Device-to-Host) synchronization aborts CUDA Graph capture and forces `torch.compile` graph breaks. Nor can you guess field semantics from comments, since FlashAttention, FlashInfer, and MLA diverge on padding and counters.

The entire engineering problem boils down to one clean abstraction: **how do we invert a flattened 1D token stream back into `(req_idx, token_pos, is_valid)` purely on GPU, using only static offset arrays?**

We break this down in three steps: measure what the engine actually hands us with a 5-step minimal probe, invert 1D rows back into 2D coordinates and cache controls without a single D2H sync, and draw the exact boundary between GPU metadata and CPU scheduling.

---

## 1. What the Engine Actually Hands Us: A Five-Step Minimal Probe

`attn_metadata` spans multiple attention backends with minimal public contracts. Reading tens of thousands of lines of static backend code is slow and easily misses runtime padding rules. A direct alternative is attaching a 15-line runtime probe at `prepare_attn` and driving every state transition in as few steps as possible.

We cap the per-step budget at `max_num_batched_tokens = 64` to force `chunked prefill`, enable `FULL` CUDA Graphs, and submit three complementary requests concurrently:

- **`Req 0`**: 5 prompt tokens with parallel sampling `n = 2` (forked into sub-requests `0_0` and `1_0`).
- **`Req 1`**: a short 2-token prompt.
- **`Req 2`**: a 150-token prompt (split across three chunked-prefill steps of `52 + 61 + 37` tokens under the 64-token budget).

In just 5 steps, the probe captures prefill, multi-sample fan-out, chunked prefill, decode transitions, and `FULL` CUDA Graph tail padding:

| Step | Graph Mode | Batch Order          | `scheduled`     | `computed`       | `query_start_loc`   | `seq_lens`       | `logits_indices` | `is_prefilling` |
| ---- | ---------- | -------------------- | --------------- | ---------------- | ------------------- | ---------------- | ---------------- | --------------- |
| `1`  | `NONE`     | `[1, 0_0, 1_0, 2]`   | `[2, 5, 5, 52]` | `[0, 0, 0, 0]`   | `[0, 2, 7, 12, 64]` | `[2, 5, 5, 52]`  | `[1, 6, 11, 63]` | `[T, T, T, T]`  |
| `2`  | `NONE`     | `[0_0, 1_0, 1, 2]`   | `[1, 1, 1, 61]` | `[5, 5, 2, 52]`  | `[0, 1, 2, 3, 64]`  | `[6, 6, 3, 113]` | `[0, 1, 2, 63]`  | `[F, F, F, T]`  |
| `3`  | `NONE`     | `[0_0, 1_0, 1, 2]`   | `[1, 1, 1, 37]` | `[6, 6, 3, 113]` | `[0, 1, 2, 3, 40]`  | `[7, 7, 4, 150]` | `[0, 1, 2, 39]`  | `[F, F, F, T]`  |
| `4`  | `FULL`     | `[0_0, 1_0, 1, 2]`   | `[1, 1, 1, 1]`  | `[7, 7, 4, 150]` | `[0, 1, 2, 3, 4]`   | `[8, 8, 5, 151]` | `[0, 1, 2, 3]`   | `[F, F, F, F]`  |
| `5`  | `FULL`     | `[0_0, 1_0, 1, pad]` | `[1, 1, 1]`     | `[8, 8, 5]`      | `[0, 1, 2, 3, 3]`   | `[9, 9, 6, 0]`   | `[0, 1, 2]`      | `[F, F, F]`     |

Reading this table starts with one mental shift: **`attn_metadata` is not a request-lifecycle record, but a kernel launch packet for GPU grids and static graph buckets**. Every field exists to partition CUDA blocks or align bucket sizes. Three cross-phase invariants fall out immediately:

- **`seq_lens` always equals `computed + scheduled`**. Between Steps 1 and 2, `sort_batch_req_ids` reorders active requests ascending by query length so 1-token decode rows sit ahead of multi-token prefill chunks. Backend phase counters serve local kernel dispatch and cannot be trusted across backends: `FlashInferMetadata` counts a 1-token final prefill chunk under `num_decodes`, while `FlashAttentionMetadata` leaves `num_decode_reqs` and `num_prefill_tokens` at `0`. Only `seq_lens` stays consistent everywhere, always equal to the post-step valid KV length.
- **`FULL` CUDA Graph padding uses zero-length intervals and `-1` sentinels**. On Step 5, `Req 2` has exited, leaving 3 real decode tokens. To fit the 4-row graph bucket, one padding row is appended: `query_start_loc` repeats `3` at the end (`[0, 1, 2, 3, 3]`, encoding an empty interval `[3, 3)` for virtual slot 3), `seq_lens` appends `0`, and `slot_mapping` writes `-1`. Notably, `num_actual_tokens` reports the padded bucket height `4`, not the 3 real tokens.
- **`logits_indices` marks `lm_head` projection rows, not prompt completion**. On Steps 1 and 2, `Req 2`'s 150-token prompt is still incomplete, yet its chunk tail (`Row 63`) still appears in `logits_indices` and is discarded after sampling. Only `Row 39` on Step 3 (`seq_lens = 150`) produces the first generated token. Re-running under `TP = 2` confirms every tensor-parallel rank receives byte-identical `InputBatch` and `attn_metadata` tensors, halving only local KV heads.

![Step 2 mixed chunked prefill versus Step 5 FULL CUDA Graph padded bucket layout and query_start_loc offsets](/assets/img/pllm/blog/assets/09-attn-meta-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Any row-extraction logic built on these invariants can be verified via single-request MSE parity. Run each prompt alone at `Batch Size = 1` (greedy) to record unambiguous Layer-0 decode hidden states, then run the mixed batch and compare extracted rows against the single-stream baseline. Even a 1-row shift across a chunk or padding boundary surfaces immediately in the MSE.

---

## 2. Sync-Free In-Graph Inversion: Recovering 2D Coordinates Purely on GPU

With the runtime layout measured, in-layer operators face two hard constraints from `torch.compile` and CUDA Graphs: zero `.cpu()`, `.tolist()`, or `.item()` calls, and complete safety on trailing padding rows. We decompose the GPU path into coordinate inversion, paged sparse gather, and sentinel-based cache control.

### 2.1 Inverting `(req_idx, token_pos)` via CSR Offsets and Parallel Binary Search

Mapping flat row `row` back to `(req_idx, token_pos)` without loops relies on the structure of `query_start_loc`. On Step 2, `[0, 1, 2, 3, 64]` is isomorphic to the `row_ptr` array of a Compressed Sparse Row (CSR) matrix: request `i` owns the half-open interval `[query_start_loc[i], query_start_loc[i + 1])`.

Running `torch.searchsorted(query_start_loc[1:], rows, right=True)` against the right endpoints finds the first boundary strictly greater than `row`. Each GPU thread resolves its owning request slot in $$O(\log B)$$ parallel steps.

Under `FULL` CUDA Graph padding, trailing zero-length intervals require a boundary clamp. On Step 5, `query_start_loc[1:]` is `[1, 2, 3, 3]`, so padding row `row = 3` satisfies `3 >= 3` against every endpoint and returns out-of-range index `4`. Chaining `.clamp(max=len(seq_lens) - 1)` folds trailing padding rows onto virtual slot `3` without branching.

Once `requests` is known, the `seq_lens` invariant (post-step valid length equals final logical position plus 1) recovers every row's sequence position in one vectorized subtraction:

```python
rows = torch.arange(query_count, device=pages.device)
# 1. Invert CSR offsets in O(log B) parallel work; clamp absorbs trailing 0-length graph padding
requests = torch.searchsorted(query_start_loc[1:], rows, right=True).clamp(
    max=len(seq_lens) - 1
)
# 2. Recover logical sequence position directly from post-step seq_lens without host sync
positions = seq_lens[requests] - query_start_loc[requests + 1] + rows
```

Checking `Req 2` on Step 2 (`Rows 3..63`, `seq_lens = 113`, `query_start_loc[4] = 64`) gives `113 - 64 + 3 = 52` for `Row 3` and `113 - 64 + 63 = 112` for `Row 63`, matching the true logical slice `52..112`.

One backend note applies to DeepSeek V2/V3 MLA: `MLACommonMetadata` splits `decode` and `prefill` into separate sub-structs. When stitching a unified `seq_lens` on device, add `prefill.chunked_context.context_lens` onto the chunk diff whenever prior cached chunks exist.

![On-GPU CSR parallel searchsorted and boundary clamp coordinate reconstruction across padded slots](/assets/img/pllm/blog/assets/09-attn-meta-fig3.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.2 Paged Sparse Gather: Clamp Addresses First, Mask Values Second

With `requests` and `positions` on device, sparse attention looks up selected historical indices `chosen` in the 2D page table `block_table` and gathers the corresponding Key/Value vectors.

Inside fixed-shape static graphs, unselected slots and padding rows carry `-1` sentinels, while sliding-window eviction layers can hold out-of-range indices. Indexing `block_table` directly triggers device-side out-of-bounds faults. The branchless fix decouples address safety from value masking: clamp indices into legal bounds before gathering, then zero out invalid lanes afterward.

```python
valid = (chosen >= 0) & (chosen <= positions[:, None])
safe = torch.where(valid, chosen.clamp(0, block_table.shape[1] * 16 - 1), 0).long()
blocks = torch.where(valid, block_table[requests[:, None], safe // 16], 0).long()
keys = key_cache[blocks, safe % 16].masked_fill(~valid[..., None, None], 0.0)
```

### 2.3 Reusing Upstream Sentinels: Cache Control Without Custom CUDA

Beyond coordinate lookup, adaptive routing and mid-network probing need per-row control over KV cache writes and visible spans. Reusing upstream C++ sentinel contracts avoids maintaining custom CUDA kernels across model families:

- **Suppressing per-row cache writes via `slot_mapping = -1`**. vLLM's cache-write kernels skip any row with a negative physical slot. In adaptive-depth skipping (such as CALM early exit), rows that skip Layer 16 still need Layer-16 K/V cached for future tokens, while non-skipped rows have already written theirs. Masking non-skipped rows' `slot_mapping` to `-1` and binding a 5-line `do_kv_cache_update` wrapper onto `self_attn.attn.forward` reuses native `QKV + QK-norm + RoPE` code across 15+ model families. When compacting active rows into power-of-two CUDA Graph buckets, unused lanes must also set `seq_lens = 1` rather than `0` so softmax normalization never hits `0 / 0` (`NaN`).
- **Read-only attention probing via `seqused_k = seq_lens - 1`**. To evaluate exploratory attention mid-network without mutating physical KV pages, set visible cache length to `(metadata.seq_lens - 1).clamp_min(0)`. The kernel reads strictly prior cached tokens, and upstream `merge_attn_states` folds in the uncached current token's diagonal score online without modifying a single byte of physical cache.

---

## 3. The Abstraction Boundary: Where GPU Metadata Stops and CPU Scheduling Begins

If CSR binary search and metadata sentinels work this cleanly on GPU, should every stateful runtime feature parse `attn_metadata` inside model layers? No. Checking what `InputBatch` drops when lowering into `attn_metadata` draws the exact boundary.

As a single-step launch packet, `attn_metadata` answers only one question: **where does this row sit in the current step?** It stores neither the original prompt length (`prompt`) nor historical KV eviction watermarks.

From GPU metadata alone, a layer cannot tell two things apart. First, it cannot distinguish a chunked-prefill tail in `logits_indices` (`Row 63`) from true prompt completion (`Row 39`). Second, it cannot distinguish fresh prefill tokens from a preemption replay recomputing evicted history from scratch.

Therefore, Layer-0 activation capture, side-stream prefetching, per-request state routing, and preemption filtering belong one frame upstream on the CPU—inside `GPUModelRunner.prepare_attn`, right before `InputBatch` lowers into `attn_metadata`. There, three scalar integers govern every request: `scheduled`, `prompt`, and `computed`.

Pairing those three integers with a monotonic per-request progress watermark `frontier`, iterate `0 <= k < scheduled` with `offset = computed + k`. A ~30-line GIL-free Rust integer loop (`~122 µs` per step) resolves every cross-step lifecycle event deterministically:

- **Prompt completion**: `offset == prompt - 1` fires once at the true final prompt token (`offset = 149` on `Req 2`), ignoring intermediate chunk tails.
- **Latest decode token**: `offset >= prompt` and `k == scheduled - 1` isolates the newest generated token for per-step state updates.
- **Preemption replay filtering**: When KV eviction restarts prefill from `0` (replaying `0..63`), `offset < frontier` (`0..63 < 113`) flags those rows as recomputed history so stateful layers never double-apply updates.

![Upstream CPU lifecycle labeling from scheduled, prompt, and computed integers with monotonic frontier watermark](/assets/img/pllm/blog/assets/09-attn-meta-fig4.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

This gives the pLLM runtime a clean two-layer split. **Cross-step lifecycle and state routing stay upstream on three CPU integers, isolating backend metadata differences. Intra-layer custom attention and sparse cache access stay on GPU with CSR `searchsorted` and metadata sentinels, preserving sync-free CUDA Graph execution.** Entry-point validation asserts `num_draft_tokens == 0` to uphold the single-sample-slot invariant. Keeping cross-step semantics on the CPU and single-step addressing on the GPU keeps both paths minimal.

---

### Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **5-step `attn_metadata` runtime probe and `bs=1` MSE parity script**: `tools/probe_attention_metadata.py`
- **On-GPU CSR `searchsorted` coordinate inversion and safe paged KV gather**: `pllm/execution/attention.py`

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
