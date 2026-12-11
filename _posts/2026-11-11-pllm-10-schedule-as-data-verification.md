---
layout: post
title: "`h - h.mean(dim=0)` 一行错都不报，却会让多租户推理串味：把 continuous batching 调度变成可测数据"
title_en: "`h - h.mean(dim=0)` Throws Zero Errors While Leaking Prompts Across Tenants: Turning Continuous Batching Schedules into Testable Data"
date: 2026-11-11 12:20:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "用零字节 meta 追踪拦截隐式同步，将 continuous batching 压缩为静态整数三元组（Schedule-as-Data）；配合分块/抢占不变性、百万加盐蜕变测试与单行 return None 抢占注入，两秒内在笔记本 CPU 上抓出跨租户泄密（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "Single-sequence unit tests assume hidden states belong to one isolated request, missing cross-request reductions, chunk-boundary drift, and KV preemption corruption on ragged continuous... (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 10
pllm_code: "#10"
pllm_badge_zh: "极客拆解 · 多租户核验"
pllm_badge_en: "Deep Dive · Multi-Tenant Verification"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="`h - h.mean(dim=0)` 一行错都不报，却会让多租户推理串味：把 continuous batching 调度变成可测数据" data-title-en="`h - h.mean(dim=0)` Throws Zero Errors While Leaking Prompts Across Tenants: Turning Continuous Batching Schedules into Testable Data" data-desc-zh="用零字节 meta 追踪拦截隐式同步，将 continuous batching 压缩为静态整数三元组（Schedule-as-Data）；配合分块/抢占不变性、百万加盐蜕变测试与单行 return None 抢占注入，两秒内在笔记本 CPU 上抓出跨租户泄密（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="Single-sequence unit tests assume hidden states belong to one isolated request, missing cross-request reductions, chunk-boundary drift, and KV preemption corruption on ragged continuous... (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-11-11" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 单请求单元测试默认隐藏状态只属于单个序列，查不出 `continuous batching` 拍平张量上的跨请求归约、分块偏移和 KV 抢占污染。像 `h - h.mean(dim=0, keepdim=True)` 这样的代码，能零报错通过类型检查和 `CUDA Graph` 录制。可一旦同 batch 混跑，它就会把甲租户的提示词混进乙租户的生成流。与其上多卡节点靠随机压测碰运气，不如先用零字节 `meta` 符号追踪拦截隐式同步，再把调度本身抽成测试输入（`Schedule-as-Data`）。用预填充分块、同 batch 陪跑诱饵和强制 KV 驱逐驱动确定性蜕变不变量，就能在不依赖人工标准答案的前提下做两秒 CPU 核验。任何自定义有状态算子上线前，都必须在固定形状加盐扰动、任意分块边界与单行 `return None` 抢占重放下保持目标切片不变，以此划清系统安全与模型效果的边界。

</div>

> **系统与架构专栏（10/14 · 极客拆解 · 多租户核验）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/10-schedule-as-data-verification.md)

假设你让助手或 Coding Agent 写一个最简单的激活探针：在 Transformer 第 8 层对隐藏状态 `h` 做一次中心化处理。它十有八九会随手交出这一行代码：

```python
centered = h - h.mean(dim=0, keepdim=True)
```

拿这行代码去跑严格模式的类型检查，零报错。喂一条提示词跑单请求单测，输出正常。放进 GPU 推理引擎做 `CUDA Graph` 预热录制，同样一路绿灯。

遗憾的是，一旦推上多租户并发环境，泄漏就会在零异常的情况下发生。在 `continuous batching` 引擎里，传进模型层的 `h` 不是单条请求的三维序列。它把当前步所有在场词元首尾相接，拍平成 `[total_tokens, H]` 二维张量。假设第 `0..49` 行是甲公司刚发来的 50 个保密合同提示词，第 `50` 行是乙用户正在逐字解码的第 1 个闲聊词。那句 `h.mean(dim=0)` 本想沿通道做归一化，却误把 `dim=-1` 写成了 `dim=0`。沿着第 0 维一求平均，甲公司的 50 个词就按 `50 / 51` 的权重灌进了乙用户的隐藏状态。全程不抛一行报错，多租户隔离边界却已当场失效。

![拍平的 51xH 张量上 dim=0 跨行归约将甲租户 50 词混入乙租户第 50 行，而 dim=-1 保持单行通道内隔离](/assets/img/pllm/blog/assets/10-schedule-as-data-verification-fig0.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

在 Coding Agent 几分钟就能写出一套自定义算子的今天，**写代码的成本降下来了，“敢不敢把它装进多租户生产引擎”的核验成本成了真瓶颈。** 如果每次改两行代码都得申请多卡节点、加载几十 GiB 权重跑并发压测，日常迭代根本转不起来。要把核验门禁压缩到“普通笔记本 CPU 上两秒跑完”，就得按代数与运行时性质分层拦截故障。

---

## 一、上卡前先拦第一道：为什么纯静态 AST 走不通，而零字节 `meta` 追踪能抓出隐式同步？

想在接触 GPU 之前用毫秒级时间筛掉违规算子，最直觉的思路是模仿 Linux 内核的 eBPF 校验器。扫描 Python 抽象语法树（AST），静态禁用一切跨行算子和主机同步调用。但在 PyTorch 上千个动态算子面前，纯静态语法审查走不通。合法的逐行矩阵乘与违例的跨行归约在语法树上结构相同，脱离张量维度与设备元数据做一刀切禁用，只会制造大量误报。

更可靠的静态前置防线，是直接运行 PyTorch 原生的零字节 **`device="meta"` 符号追踪**。它不分配一字节真实显存，只用带形状与类型元数据的符号张量把用户函数完整跑通一遍。除了当场拦截维度错配和 `dtype` 冲突，它还能零误报地抓出破坏 `CUDA Graph` 录制的隐式主从同步（`D2H`）。只要代码里藏着 `if (h > 0).any():`、`x.item()` 或 `assert not torch.isnan(h).any()`，就会在符号节点上求取数据相关的布尔值。PyTorch 随即抛出 `GuardOnDataDependentSymNode` 异常。不必上显卡，阻塞异步流水线的同步点就能悉数拦下。

---

## 二、`meta` 追踪漏掉的形状合法代码怎么测：把执行调度本身变成静态输入数据

零字节 `meta` 追踪能拦住维度错误和隐式 `D2H` 同步，却抓不住开头的 `h - h.mean(dim=0, keepdim=True)`。因为它的输出形状、数据类型与所在设备，都和合法的 `h - h.mean(dim=-1, keepdim=True)` 完全一致，全程也没有触发主机布尔分支。要在不依赖 GPU、不加载权重的前提下测出并发交错漏洞，核心只有一步。**把 `continuous batching` 调度本身剥离成静态测试输入（`Schedule-as-Data`）。**

单测里并不需要再去写一套沉重的“模拟 `vLLM` 调度器”。底层行标注器与有状态执行器每一拍真正消费的调度信息，只是一组 `(req_id, scheduled, computed)` 整数三元组。三个字段分别记录请求 ID、本步计划处理词数和历史已算词数。直接在 Python 里写三行静态列表，就能编出覆盖分块预填充、预填充与解码混跑、以及 KV 驱逐重算的交错剧本，直接喂给微型合成 CPU 模型执行：

```python
schedule = [
    [("req_b", 3, 0), ("req_a", 2, 0)],  # Step 1: 两请求分块预填充拼成 [5, H]
    [("req_b", 1, 3), ("req_a", 3, 2)],  # Step 2: req_b 转解码 (1 行) + req_a 预填充尾块 (3 行)
    [("req_a", 5, 0)],                   # Step 3: 模拟 KV 驱逐后 computed 归零，从头重放 5 词
]
```

看这三步剧本如何驱动执行器：第 1 步把 `req_b` 的前 3 个提示词与 `req_a` 的前 2 个提示词拼成 `[5, H]` 拍平张量。第 2 步让进入解码期的 `req_b`（1 行）与算完剩余提示词的 `req_a`（3 行）挤进同一个 `[4, H]` batch。第 3 步把 `req_a` 的 `computed` 游标重置回 `0`，强制重放全部 5 个历史词元，专用来暴露抢占重算时的状态回滚与幂等缺陷。

![三步静态整数三元组依次驱动分块预填充、解码与尾块同 batch 混跑、以及 KV 驱逐归零重放](/assets/img/pllm/blog/assets/10-schedule-as-data-verification-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 三、没有人工标准答案怎么判对错：三条蜕变不变量与固定形状加盐探针

有了两秒跑完的合成 CPU 执行器和静态调度剧本，紧接着就会撞上断言难题。面对用户临时编写的任意有状态算子，测试框架手里并没有人工算好的“黄金输出张量”。它怎么自动判定算子算得对不对、有没有串味？

我们可以借用编译器测试与安全验证里的**蜕变测试（Metamorphic Testing）**——检验等价调度变换下的输出不变性。这样就能把正确性收束为三条确定性不变量：

1. **分块不变性（Chunk Invariance）**：同一请求 `req_a` 处理同一串提示词，一步 `[("req_a", 5, 0)]` 整段算完，或拆成 `2 + 3` 分步算完，结果必须等价。两者的输出切片与持久状态均须相等，以此抓出跨分块漏存尾部状态或错算偏移的漏洞。
2. **抢占重放不变性（Preemption Invariance）**：请求中途遭遇模拟 KV 驱逐（`computed` 归零重放历史词元）再继续解码，最终产出须等于无驱逐的基准运行。它专抓保留状态模式下重复更新历史词元，或重置模式下漏回滚中间状态的漏洞。
3. **跨租户无干扰性（Non-Interference）**：只要 `req_a` 自身的输入与历史状态未改动，同 batch 陪跑的 `req_b` 怎么变，`req_a` 在各挂载点的输出切片都须保持不变。

### 3.1 为什么“单跑对比混跑”还不够：固定 `[51, H]` 形状下的百万加盐定位

检验第 3 条无干扰性时，最直觉的写法是拿“`req_a` 单独跑（`[1, H]`）”对比“`req_b` 与 `req_a` 混跑（`[51, H]`）”。但这种变形状对比有两个盲区。第一，如果问题代码包在 `if h.shape[0] > 4:` 这类按总行数分流的分支里，或者矩阵乘在不同 `Batch Size` 下走了不同累加顺序，形状变化本身就会干扰归因。第二，当 12 层模型在末端出现偏差时，首尾对比分不清究竟是哪个用户钩子跨行归约，还是上游框架把行切片路由错了。

要排除形状干扰并定位到具体函数，只需固定两轮运行的形状为 `[51, H]`、保持行序不变。在此基础上，对陪跑请求做一次**百万加盐扰动（Million-Salt Perturbation）**。第 1 轮基准运行中，行 `0..49` 的陪跑诱饵 `req_b` 与第 `50` 行的目标 `req_a` 均取 `salt = 0`。第 2 轮加盐运行中，`req_a` 的输入保持不变，仅给陪跑行 `req_b` 叠加 `+10⁶` 的常数偏移。

两轮运行的张量维度与算子分派路径完全一致，合法的逐行算子在第 `50` 行上的输出差值恰为 `0`。一旦 `req_a` 的输出偏移超过 `1e-6`，就从代数上证实存在跨请求耦合。核验器同时在每个挂载点的**入口处**与**出口处**比对 `req_a` 切片。入口差值为 `0` 而出口漂移，说明跨行泄漏就发生在该用户函数内部；入口处即已漂移，则直接归因于上游行路由异常。

![固定 51xH 张量形状的百万加盐探针通过比对挂载点入口与出口切片锁定算子内部泄漏](/assets/img/pllm/blog/assets/10-schedule-as-data-verification-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.2 18 行独立复现脚本：在 CPU 上当场抓出跨租户串味

把固定形状 `[51, H]` 与 `+10⁶` 加盐写成下面 18 行独立 PyTorch 脚本，无需 GPU，在终端一眼就能算出泄漏量级。`h - h.mean(dim=0, keepdim=True)` 会把 `50` 行盐值按 `(50 / 51) × 10⁶ ≈ 9.80 × 10⁵` 灌进第 `50` 行。而沿通道维归约的 `dim=-1` 写法，入口与出口的差值均恰为 `0.0`：

```python
import torch

bad_op = lambda h: h - h.mean(dim=0, keepdim=True)
safe_op = lambda h: h - h.mean(dim=-1, keepdim=True)

def probe_salt(op, n_decoy=50, hidden=16, salt=1e6):
    torch.manual_seed(0)
    req_b, req_a = torch.randn(n_decoy, hidden), torch.randn(1, hidden)
    h_run1 = torch.cat([req_b, req_a], dim=0)         # [51, 16], salt = 0
    h_run2 = torch.cat([req_b + salt, req_a], dim=0)  # [51, 16], req_a 未改动
    entry_delta = (h_run1[n_decoy:] - h_run2[n_decoy:]).abs().max().item()
    exit_delta = (op(h_run1)[n_decoy:] - op(h_run2)[n_decoy:]).abs().max().item()
    return entry_delta, exit_delta

print("bad_op  (entry, exit):", probe_salt(bad_op))   # (0.0, 980392.1875)
print("safe_op (entry, exit):", probe_salt(safe_op))  # (0.0, 0.0)
```

---

## 四、上真卡前的两处盲区：为什么同步调试漏抓显式 `synchronize()`，以及怎样用一行 `return None` 测准 KV 抢占？

通过笔记本 CPU 上的两秒蜕变测试后，算子的代数隔离性与调度不变性已经落定。但在最终推上真 GPU 跑端到端烟雾核验（`check_on_gpu`）时，真实的 CUDA 流与物理 KV 块分配器上还有两处容易踩坑的盲区：

1. **官方 `torch.cuda.set_sync_debug_mode("error")` 抓不住显式 `synchronize()` 调用**。开启 PyTorch 同步调试开关后，隐式的 `.item()` 与 `.cpu()` 拷贝确实会立刻抛错。但我们在排查吞吐抖动时发现，它对显式调用的 **`event.synchronize()` 和 `stream.synchronize()` 完全不报警**。哪怕主机线程停在原地阻塞等 GPU，调试模式也保持静默。要守住异步流水线零主机阻塞的底线，核验器除开启调试模式外，还必须对同步原语做显式拦截审计。
2. **测真卡在线 KV 抢占不必靠调小显存赌随机 OOM，向块分配器注入一次 `return None` 即可确定性触发**。过去想在真卡上验证 KV 满载驱逐后的状态回滚，往往要反复微调 `--gpu-memory-utilization` 并发压测撞时机，既耗时又难复现。拆开 `vLLM` 调度器的分配契约就会发现，抢占分支的触发条件仅仅是某一步 `allocate_slots` 返回 `None`：

```python
orig_alloc = kv_cache_manager.allocate_slots
injected = False

def fault_inject_alloc(request, num_new_tokens, *args, **kwargs):
    nonlocal injected
    if not injected and request.request_id == target_id and request.num_output_tokens == 4:
        injected = True
        return None  # 强制触发一次原厂 KV 驱逐、物理块释放与下一拍 computed=0 重放
    return orig_alloc(request, num_new_tokens, *args, **kwargs)
```

只用这几行包装，就能在目标请求刚生成满 4 个解码词那一拍精准注入分配失败。线上原厂调度器随之完整走完驱逐请求、释放物理 KV 块、下一拍从 `computed = 0` 重新预填充的生产路径，每次运行都可确定性复现。

---

把零字节 `meta` 同步拦截、`Schedule-as-Data` 剧本、百万加盐测试和单行 `return None` 抢占注入串在一起，整套门禁就能在两秒内跑完。过去需要多卡集群压测才能碰运气撞出来的并发隐患，如今每次改完代码就能确定性拦截。在我们的日常开发流里，Coding Agent 写出的每一版自定义有状态算子，都必须先在 CPU 上过完这道不变量检查，才有资格碰真 GPU。

最后也坦白这套核验器的边界：它扮演的是车间门口那把**通止规（Go/No-Go Gauge）**。两秒内，它能卡住跨请求串味、KV 抢占算错状态和阻塞 CUDA 流水线这三类系统事故。至于你的新数学究竟是让模型更聪明了，还是在更低延迟地胡说八道，它给不出判断——算法本身的成色，终归还得靠下游评测集说话。

---

### 代码坐标

上述四层核验工具链内置于 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) 的诊断与测试接口中：

- **零字节符号追踪与执行路径静态诊断**：`pllm.explain()`
- **CPU `Schedule-as-Data` 蜕变不变量与百万加盐无干扰核验**：`pllm.testing.check()`
- **真卡异步同步原语审计与单次 `return None` KV 抢占注入核验**：`pllm.testing.check_on_gpu()`

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Single-sequence unit tests assume hidden states belong to one isolated request, missing cross-request reductions, chunk-boundary drift, and KV preemption corruption on ragged `continuous batching` tensors. A one-liner like `h - h.mean(dim=0, keepdim=True)` passes static type checks and `CUDA Graph` capture cleanly, yet silently blends Tenant A's prompt into Tenant B's decode stream. Rather than gambling on flaky multi-GPU stress tests, pair zero-byte `meta` symbolic tracing with `Schedule-as-Data`, treating chunk splits, co-batched decoys, and forced KV evictions as first-class test inputs. Driving deterministic metamorphic invariants on CPU turns serving correctness into a two-second gate with no golden outputs required. Before any custom stateful operator touches production traffic, its target slice must stay invariant across fixed-shape salt probes, arbitrary chunk splits, and 1-line `return None` preemption replay—cleanly separating systems safety from model quality.

</div>

> **Systems & Architecture (10/14 · Deep Dive · Multi-Tenant Verification)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/10-schedule-as-data-verification.md)

Ask an assistant or a coding agent to write a quick activation-centering hook at Layer 8 of a Transformer. Nine times out of ten, it will hand back this one-liner:

```python
centered = h - h.mean(dim=0, keepdim=True)
```

Run strict static type checking over it: zero errors. Run a single-prompt functional unit test: clean output. Warm up and capture `CUDA Graphs` inside a GPU serving engine: passes without a warning.

Yet the moment multi-tenant traffic hits production, prompts begin leaking across users with zero exceptions raised. Inside a `continuous batching` engine, `h` entering a model layer is not a single request's 3D sequence tensor. It is a flattened 2D `[total_tokens, H]` ragged tensor packing every active request's tokens end to end. Suppose rows `0..49` hold 50 tokens of Company A's confidential legal contract, while row `50` holds 1 chat decode token for User B. Calling `h.mean(dim=0)` (instead of per-token channel reduction along `dim=-1`) averages straight across row boundaries, blending Company A's 50 tokens into User B's hidden state at a `50 / 51` weight. Not a single error fires, yet multi-tenant isolation is broken on the spot.

![On a flattened 51xH continuous batching tensor, dim=0 reduction bleeds 50 Tenant A rows into Tenant B row 50, whereas dim=-1 stays isolated within each row](/assets/img/pllm/blog/assets/10-schedule-as-data-verification-fig0.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

When coding agents can draft a custom stateful operator in minutes, **writing code is no longer the bottleneck—verifying whether it is safe to load into a multi-tenant server is.** Reserving a multi-GPU node and loading tens of GiB of weights to stress-test every two-line edit kills iteration speed. Compressing that gate down to two seconds on a laptop CPU means intercepting bugs in layers by their algebraic and runtime structure.

---

## 1. Filtering Before Touching a GPU: Why Static AST Bans Fail Where Zero-Byte `meta` Tracing Succeeds

To reject unsafe code in milliseconds without a GPU, a tempting first try is mimicking the Linux kernel's eBPF verifier. Walk the Python AST and ban cross-row operators or host-sync calls statically. Across PyTorch's thousand-operator surface, however, pure syntax inspection falls apart. Legitimate per-row projections and illegal cross-row reductions share identical AST shapes once stripped of tensor dimensions and device metadata, so blanket syntax bans only bury authors under false positives.

A sharper first filter is PyTorch's native zero-byte **`device="meta"` symbolic tracing**. It allocates zero bytes of HBM, running the user function end to end on shape-and-dtype-only symbolic shells. Alongside catching shape mismatches and `dtype` conflicts immediately, it traps hidden GPU-to-CPU synchronizations (`D2H`) that break `CUDA Graph` capture with zero false positives. Any stray `if (h > 0).any():`, `x.item()`, or `assert not torch.isnan(h).any()` evaluates a data-dependent boolean on a symbolic node and immediately trips `GuardOnDataDependentSymNode`—blocking async pipeline stalls before touching a GPU.

---

## 2. Catching Shape-Preserving Bugs: Why Treat the Execution Schedule Itself as Test Data?

Zero-byte `meta` tracing blocks shape mismatches and implicit `D2H` branches, yet it lets `h - h.mean(dim=0, keepdim=True)` right through. Its output shape, `dtype`, and device match valid `h - h.mean(dim=-1, keepdim=True)` identically, with zero host boolean guards triggered. Catching cross-request reductions and stateful lifecycle bugs on CPU without multi-GiB weights comes down to one modeling move: **treat the `continuous batching` schedule itself as plain static test data (`Schedule-as-Data`).**

Offline tests need no heavy mock `vLLM` scheduler. On every step, the production row labeler and stateful executor consume only a list of `(req_id, scheduled, computed)` integer triples—recording request ID, tokens scheduled in the current batch, and historical tokens already processed. Three lines of static Python tuples are enough to script interleaved chunked prefill, mixed decode-plus-prefill batching, and KV eviction replay against a tiny synthetic CPU model:

```python
schedule = [
    [("req_b", 3, 0), ("req_a", 2, 0)],  # Step 1: mixed chunked prefill packed as [5, H]
    [("req_b", 1, 3), ("req_a", 3, 2)],  # Step 2: req_b decode (1 row) + req_a prefill tail (3 rows)
    [("req_a", 5, 0)],                   # Step 3: KV eviction resets computed=0 and replays all 5 tokens
]
```

Walk through what those three lines drive. Step 1 packs `req_b`'s first 3 prompt tokens ahead of `req_a`'s first 2 prompt tokens into a `[5, H]` ragged tensor. Step 2 co-batches `req_b`'s first decode token (`1` row) alongside `req_a`'s remaining prompt chunk (`3` rows) in a `[4, H]` batch. Step 3 resets `req_a`'s `computed` cursor back to `0` and replays all `5` tokens from scratch, exposing rollback and replay idempotence bugs in any custom state.

![Three static integer-triple steps driving chunked prefill, mixed decode plus tail, and KV eviction replay](/assets/img/pllm/blog/assets/10-schedule-as-data-verification-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 3. Asserting Correctness Without Golden Outputs: Three Metamorphic Invariants and Fixed-Shape Salt Probes

Running scripted schedules on a miniature CPU engine takes milliseconds, but it raises an immediate oracle problem. For an arbitrary user-written operator, there is no hand-computed "golden output tensor" on file. How does the verifier tell automatically whether an output is right or leaking?

Borrowing **Metamorphic Testing** from compiler fuzzing and security non-interference proofs—asserting output invariance across equivalent schedules—reduces serving correctness to three domain-agnostic invariants:

1. **Chunk Invariance**: Processing `req_a`'s 5-token prompt in a single `[("req_a", 5, 0)]` step versus splitting it into `2 + 3` chunks must yield equal output slices and final persistent state. This catches dropped chunk tails and miscounted position offsets.
2. **Preemption Invariance**: Forcing `req_a` through mid-generation KV eviction (`computed` reset to `0` to replay historical tokens) before resuming decode must match an uninterrupted baseline run. This catches double-updated replay tokens under state-preserving modes and missed rollbacks under reset modes.
3. **Cross-Tenant Non-Interference**: As long as `req_a`'s own tokens and history stay unchanged, varying co-batched neighbor `req_b` must leave `req_a`'s output slice unchanged at every hook point.

### 3.1 Why Solo-vs.-Batched Comparison Is Not Enough: Pinpointing Leaks with Fixed `[51, H]` Salt

The obvious way to test Non-Interference is comparing "`req_a` solo (`[1, H]`)" against "`req_b` and `req_a` co-batched (`[51, H]`)". Changing batch dimensions across the two runs, however, leaves two blind spots. First, branches like `if h.shape[0] > 4:` (or batch-size-dependent GEMM tile reductions) change execution paths whenever row counts change. Second, when a 12-layer model drifts at the final logits, an end-to-end diff cannot tell _which_ user hook leaked across rows—or whether the framework misrouted row slices upstream.

Holding the ragged batch shape fixed at `[51, H]` with identical row layout removes shape drift and isolates the culprit via a **Million-Salt Perturbation**. Run 1 sets `salt = 0` on both decoy `req_b` (rows `0..49`) and target `req_a` (row `50`). Run 2 adds `+10⁶` to decoy `req_b` while leaving `req_a`'s input untouched.

Because shapes and operator dispatch paths stay identical across both runs, any valid row-isolated operator produces an exact `0` diff on row `50`. Any shift above `1e-6` proves cross-request coupling algebraically. Comparing `req_a`'s slice at both **hook entry** and **hook exit** then pinpoints ownership in one pass: zero diff on entry paired with drift on exit convicts the user operator itself, while drift already present on entry flags an upstream row-routing bug.

![Fixed 51xH million-salt probe comparing req_a slices at hook entry versus hook exit to isolate internal operator leaks](/assets/img/pllm/blog/assets/10-schedule-as-data-verification-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.2 18-Line Standalone Reproduction: Catching the Cross-Tenant Leak on CPU

Turning that fixed-shape `[51, H]` salt probe into 18 lines of standalone PyTorch makes the leak concrete on any laptop CPU. `h - h.mean(dim=0, keepdim=True)` bleeds the 50 salted decoy rows into row `50` by `(50 / 51) × 10⁶ ≈ 9.80 × 10⁵`, whereas channel-wise `dim=-1` centering holds both entry and exit diffs at `0.0`:

```python
import torch

bad_op = lambda h: h - h.mean(dim=0, keepdim=True)
safe_op = lambda h: h - h.mean(dim=-1, keepdim=True)

def probe_salt(op, n_decoy=50, hidden=16, salt=1e6):
    torch.manual_seed(0)
    req_b, req_a = torch.randn(n_decoy, hidden), torch.randn(1, hidden)
    h_run1 = torch.cat([req_b, req_a], dim=0)         # [51, 16], salt = 0
    h_run2 = torch.cat([req_b + salt, req_a], dim=0)  # [51, 16], req_a untouched
    entry_delta = (h_run1[n_decoy:] - h_run2[n_decoy:]).abs().max().item()
    exit_delta = (op(h_run1)[n_decoy:] - op(h_run2)[n_decoy:]).abs().max().item()
    return entry_delta, exit_delta

print("bad_op  (entry, exit):", probe_salt(bad_op))   # (0.0, 980392.1875)
print("safe_op (entry, exit):", probe_salt(safe_op))  # (0.0, 0.0)
```

---

## 4. Two Live-GPU Blind Spots: Why Sync Debug Mode Misses Explicit `synchronize()`, and 1-Line `return None` Preemption Injection

Clearing two-second CPU metamorphic checks proves algebraic isolation and schedule invariance. Before shipping to a live GPU engine (`check_on_gpu`), however, two runtime hazards only appear on real CUDA streams and physical KV block allocators:

1. **PyTorch's `torch.cuda.set_sync_debug_mode("error")` misses explicit `synchronize()` calls.** Enabling sync debug mode reliably traps implicit host transfers such as `.item()` and `.cpu()`. While diagnosing throughput stalls, however, we found it stays completely silent on explicit **`event.synchronize()` and `stream.synchronize()` calls**. Even while the host thread blocks waiting on the GPU, debug mode says nothing. Guarding a zero-stall async pipeline requires pairing PyTorch's sync debug flag with explicit audits over synchronization primitives.
2. **Test live KV preemption deterministically by injecting one `return None` into `allocate_slots`, rather than gambling on OOM stress tests.** Provoking live KV eviction by tuning `--gpu-memory-utilization` and firing concurrent traffic is slow and flaky. Checking `vLLM`'s scheduler contract shows that preemption triggers whenever block allocation returns `None` on a step:

```python
orig_alloc = kv_cache_manager.allocate_slots
injected = False

def fault_inject_alloc(request, num_new_tokens, *args, **kwargs):
    nonlocal injected
    if not injected and request.request_id == target_id and request.num_output_tokens == 4:
        injected = True
        return None  # deterministically triggers upstream KV eviction, block release & computed=0 replay
    return orig_alloc(request, num_new_tokens, *args, **kwargs)
```

Those few wrapper lines inject one allocation failure right after the target request's fourth decode token. The upstream production scheduler then walks through eviction, physical KV block release, and `computed = 0` prefill recomputation deterministically on every run.

---

Pairing zero-byte `meta` sync interception, `Schedule-as-Data` triples, fixed-shape million-salt probes, and 1-line `return None` preemption injection turns multi-tenant concurrency hazards into a deterministic two-second gate after every edit. In our daily workflow, every custom stateful operator drafted by a coding agent must clear this CPU invariance gate before touching a GPU.

One candid boundary on what this verifier does _not_ cover: it acts as a machine-shop **go/no-go gauge**. In two seconds, it catches cross-tenant prompt leaks, corrupted state across KV preemption, and async CUDA pipeline stalls. It has zero opinion on whether your new math makes the model smarter or just helps it talk nonsense at lower latency—for that half of the job, you still need an evaluation suite.

---

### Codebase Map

The four-layer verification toolchain described above ships in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) through three public entry points:

- **Zero-byte symbolic tracing and static execution-path diagnostics**: `pllm.explain()`
- **CPU `Schedule-as-Data` metamorphic invariants and million-salt non-interference checks**: `pllm.testing.check()`
- **Live-GPU synchronization primitive audits and 1-line `return None` KV preemption injection**: `pllm.testing.check_on_gpu()`

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
