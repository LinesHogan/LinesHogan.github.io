---
layout: post
title: "把编译器的寄存器染色搬进 GPU 显存池：打穿 FX Graph、O(2N) → O(N+1) 与 Triton 原生稀疏 IO"
title_en: "Bringing Compiler Register Coloring to GPU VRAM Pools: Opening Up FX Graphs, O(2N) → O(N+1), and Triton-Native Sparse IO"
date: 2026-12-04 23:17:00 +0800
description: "用 torch.fx 在启动期看清字段存活区间与写范围后，GPU 状态池可退化为编译器寄存器图着色（4B In-Place TTT 状态池从 5.65 GiB 减半至 2.86 GiB，同预算可并发 bs=8 @ 234.38 tok/s），稀疏大表则自动落进冻结 CUDA Graph 内的两级 Triton 稀疏池（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "VRAM walls in stateful serving engines are often not a hardware shortage (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 13
pllm_code: "#13"
pllm_badge_zh: "极客拆解 · 染色与稀疏 IO"
pllm_badge_en: "Deep Dive · Register Coloring & Sparse IO"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="把编译器的寄存器染色搬进 GPU 显存池：打穿 FX Graph、O(2N) → O(N+1) 与 Triton 原生稀疏 IO" data-title-en="Bringing Compiler Register Coloring to GPU VRAM Pools: Opening Up FX Graphs, O(2N) → O(N+1), and Triton-Native Sparse IO" data-desc-zh="用 torch.fx 在启动期看清字段存活区间与写范围后，GPU 状态池可退化为编译器寄存器图着色（4B In-Place TTT 状态池从 5.65 GiB 减半至 2.86 GiB，同预算可并发 bs=8 @ 234.38 tok/s），稀疏大表则自动落进冻结 CUDA Graph 内的两级 Triton 稀疏池（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="VRAM walls in stateful serving engines are often not a hardware shortage (Systems &amp; Architecture · Bilingual EN / 中文)">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 有状态推理引擎撞上显存墙，很多时候不是显卡容量不够，而是运行时把用户代码当黑盒，只能按最坏情况预留冗余显存。只要在启动期用 `torch.fx` 看清每个状态字段的存活区间和写范围，显存分配就会退化成编译器里成熟的问题——寄存器图着色。旧页不再被读取时，双缓冲影子页可以去掉；每步只改少数几行时，整表拷贝也可以省掉。

</div>

> **系统与架构专栏（13/14 · 极客拆解 · 染色与稀疏 IO）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/13-register-coloring-and-sparse-io.md)

把一个原本按 `bs = 1` 编写的测试时训练（TTT）算法接入连续批处理引擎、跑出 3 倍吞吐后，一个自然的想法是继续放大 `batch_size`，让吞吐跟着涨上去。

然而很遗憾，把 4B In-Place TTT 推到 4096 或 16384 上下文压并发时，第一堵墙并不是算力，而是状态池里多出来的一倍影子页。

下面是在单张 24 GiB RTX 4090 上按实际显存比例画出的三行对比：

![单张 24 GiB RTX 4090 显存剖面：4 条活跃请求加 4 条影子页占 5.65 GiB，拿掉影子后同样 5.65 GiB 可跑 8 条并发](/assets/img/pllm/blog/assets/13-regcolor-fig0.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

沿着图里的 `+5.65G` 黄色虚线往下看，显存去向很清楚：

- **第一行（默认 CoW，`bs = 4`）**：4B 底座权重占 8.0 GiB。4 条并发请求 `R0..R3` 的活跃 FP32 快权重只占蓝色的 `2.83 GiB`。但默认写时拷贝（CoW）会给每条请求额外保留一份红色影子页 `R0'..R3'`，状态池因此翻倍到 `5.65 GiB`。
- **第二行（单页原地复用，`bs = 4`）**：去掉这 4 份影子页后，右侧空出 `2.8G` 显存，状态池降到 `2.86 GiB`（减少 49.4%）。
- **第三行（把省出的显存还给并发，`bs = 8`）**：在同样的 `5.65 GiB` 预算内，原本只能放 4 条活跃请求加 4 份影子页，现在可以放下 `R0..R7` 共 8 条活跃请求。吞吐升至 **`234.38 tok/s`**，是官方单流基线的 **4.28 倍**。

在这个过程中，算法作者不需要修改任何数学代码。问题是，原本为什么必须多留那一倍影子页？这得从运行时看到的接口说起。

---

## 一、为什么黑盒会带来 $$O(2N)$$ 显存开销

看一段有状态推理里常见的步进函数。它包含两种常见模式：一种是分块快权重（多数 decode 步不改大矩阵 `W`，只往暂存缓冲 `tail` 末尾追加 1 行），另一种是每步只更新少数几行的稀疏记忆表 `tbl`：

```python
def step(W: torch.Tensor, tail: torch.Tensor, pending: torch.Tensor,
         tbl: torch.Tensor, x: torch.Tensor, idx: torch.Tensor):
    row = tbl.index_select(0, idx)
    out = x @ W + row

    new_row = (row + 0.1 * x).tanh()
    new_tbl = tbl.index_put((idx,), new_row)

    new_tail = tail.clone()
    new_tail[pending : pending + 1] = x
    return out, (W, new_tail, pending + 1, new_tbl)
```

把这段纯函数交给多租户推理引擎，引擎为什么不敢原地修改？对比上下两幅图，差距一目了然：

![黑盒步进函数迫使保守 CoW 拷贝全部字段，而 FX 透视能看清每个字段真实写入范围](/assets/img/pllm/blog/assets/13-regcolor-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

看上半部的 **A（黑盒视角）**：运行时站在 `step()` 外部，看不到函数内部究竟修改了哪些字段。与此同时，KV Cache 满载时随时可能触发抢占，旁路流或快照也可能仍持有旧版本引用。因此引擎只能按最坏情况保底，为 `W`、`tail` 和 `tbl` 全部预留一份红色影子页，每步固定付出 $$2N$$ 显存。

再看下半部的 **B（FX 视角）**：三个字段的实际写范围差异很大。`W` 这一步只读不写，需要 0 次拷贝。`tail` 只在末尾 `len` 处追加 1 格。16,384 行的 `tbl` 只修改了其中 2 行。

问题不在 CoW 本身太保守，而在运行时缺乏关于写入范围的静态信息。那么，引擎怎样才能在启动期、不真正分配 GPU 显存的前提下，把函数内部的数据流看清楚？这就是 `torch.fx.Graph` 要做的事。

---

## 二、把 Python 展开成管道图：两步看懂 `torch.fx.Graph`

`torch.fx.Graph` 的思路很直接。它在 CPU 上构造不占显存的 `FakeTensor`（只含形状和类型元数据，不含真实数据），把 `step()` 空跑一遍，记下算子之间的数据流向。

普通 PyTorch Hook 只能观测模块边界的输入和输出。`make_fx` 则会在追踪时展开 Python 循环与封装，生成一张扁平的静态单赋值（SSA）计算图。每个节点只定义一次，明确记录输入来源（`args`）和下游消费者（`users`）。

### 2.1 干净代码：逐行建图与自动分类

下面这段动图展示第一趟追踪。右侧画布初始为空，左侧高亮逐行扫过 Python 代码时，`0 B` 的 `FakeTensor` 按执行顺序建出节点，并在结束时给三个字段分别定性：

![FakeTensor 零字节追踪干净代码：逐行生成 SSA 节点并分别判定 W 零拷贝、tail 尾追加、tbl 稀疏索引](/assets/img/pllm/blog/assets/13-fx-1-trace.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

沿着每个输入节点走到 `output`，三条静态事实直接浮现：

- **`W: 0-COPY ✓`**：`%W` 有一条绿色弧线绕过 `x @ W` 直接连向 `output`，说明 `W` 本步未被修改，直接共享旧页。
- **`tail: APPEND ✓`**：`%tail` 只经过前缀尾追加（`PREFIX_APPEND`），已提交的前缀 `[0 : len]` 未被触碰。
- **`tbl: SPARSE ✓`**：`%tbl` 全程只经过单轴 `index_select` 和 `index_put`。满足条目数 $$\ge 8$$、体积 $$\ge 64\text{ KiB}$$、单步写比例 $$\le 25\%$$ 后，它会自动进入原生稀疏池。

### 2.2 规则被打破时：只回退对应字段

干净代码容易处理，但真实项目里用户随时可能多写一行代码。假如现在在 `step()` 中间加上一行全表求和 `+ s = tbl.sum()`，验证器会怎么反应？看下面这段动图：

![加入全表求和 s = tbl.sum 后，右侧分出红色 aten.sum 节点，仅 tbl 回退为 CoW，W 与 tail 保持不变](/assets/img/pllm/blog/assets/13-fx-2-failclosed.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

右侧立刻从 `%tbl` 侧面分出红色的 `aten.sum!`。因为全表求和需要读取整张表，稀疏索引前提不再成立。看底部三个判定：**只有最右侧的 `tbl` 回退到保守的 `tbl: CoW ✕`，左侧的 `W: 0-COPY ✓` 和 `tail: APPEND ✓` 保持不变**。只要某个字段出现稠密读算子（`mm`、`view`、`sum`、`reshape`）或写入条目数没有静态上界，验证器只回退这一个字段，绝不拿正确性去赌优化。

现在引擎已经看清了每个字段怎么写。接下来要回答的核心问题是：**拿到这些静态事实后，运行时具体怎么把状态池显存从 $$O(2N)$$ 砍到 $$O(N+1)$$，同时保证中止回滚与快照读取不出事故？**

---

## 三、把寄存器图着色搬进状态池

编译原理里有一个延续四十年的基本结论（Chaitin, 1981）：程序里有几百个变量，并不需要几百个物理寄存器。画出干涉图后，只有存活区间重叠的变量才必须分占不同槽位；前一个值读完即死，后一个值就能复用同一个槽位。

把状态池从 $$O(2N)$$ 压到 $$O(N+1)$$，剪掉的正是“新旧版本默认同时存活”这条多余的干涉边。把它搬进多租户推理引擎，我们拆成三个具体问题逐一解决。

### 3.1 去掉影子页，固定显存池如何让并发翻倍

先看最直接的显存账。假设显存池固定只有 4 个物理槽（`Slot 0..3`）。默认 CoW 下，`R0` 和 `R1` 的当前页占着 `Slot 0, 1`，它们的红色影子页 `R0'` 和 `R1'` 占满 `Slot 2, 3`，右侧准入队列里的 `R2` 和 `R3` 只能处于 `BLOCKED (OOM)`。

对于 In-Place TTT 这类满足四个条件的负载——请求私有、无历史滞后读（`history == 0`）、无旁路流、且 KV 抢占策略为 `reset`——旧版 `v0` 在前向读完后就不再被使用。开启 `ExecutionOptions(allow_in_place_overwrite=True)` 后，看这 4 个槽位发生了什么：

![4 槽固定显存池中，CoW 阻塞 R2 和 R3，启用原地复用后旧槽直接承接 v1，空出的 2 槽立即接纳 R2 和 R3](/assets/img/pllm/blog/assets/13-color-1-batch.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

红色影子页取消，新版 `v1` 直接覆写回 `Slot 0, 1`。腾出来的 `Slot 2, 3` 立即接纳 `R2` 和 `R3`，同样 4 个槽跑出 `bs = 4`。

### 3.2 原地追加写了一半触发 `abort`，怎么不污染旧数据

批大小翻倍了，但原地写立刻引出一个安全问题：像 `tail` 这样在非跨块步原地往末尾追加的字段，如果写了一半中途 `abort`，脏数据不会留在页里吗？

看单张 `tail` 页上的引用计数和 `committed len` 指针。右上角显示 `ref = 1 (SOLE)`，表示除发布表和当前写者外没有外部引用。下面这段动图连续演示“成功提交”与“中途 abort”两步：

![ref=1 独占 tail 页演示：写入 t3 并 COMMIT 后 len 从 3 移到 4；下一步写入 t4 触发 ABORT，len 停在 4 且未提交尾部对读者不可见](/assets/img/pllm/blog/assets/13-color-2-abort.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

第一步写入 `t3` 后 `COMMIT ✓`，指针从 `3` 移到 `4`。第二步写入 `t4` 时触发 `ABORT ✕`，红色指针停在 `committed len = 4` 不动，`[4..7]` 被虚线遮罩隔开。未提交的 `t4` 落在读者视野之外，不需要额外拷贝回滚。

### 3.3 半路有外部快照钉住这页，怎么办

`ref = 1` 时直接往后追加是安全的。但如果这一步刚要写，外部突然来了一个快照读者（或者前缀共享读者）持有了这一页，还能继续原地写吗？

不能。运行时在每次写前检查 Rust 页账本里的引用计数。看下面这段动图：

![外部 Snapshot Reader 钉住 Page A 使 ref 升为 2，Sole-Owner 守卫自动分叉私有 Page B 写入 t4，保持 Page A 不变](/assets/img/pllm/blog/assets/13-color-3-fork.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

紫色的 `Snapshot Reader` 钉住 `Page A` 后，引用计数跳到 `ref = 2 (SHARED)`。写者再尝试追加 `t4` 时，守卫检测到 `ref > 1`，自动分叉出一条私有 `Page B (ref = 1)` 落盘 `t4 ✓`。`Page A` 保持原样，快照读者读到的数据不受影响。

这里补一句关于大矩阵 `W_fast` 跨块覆写（$$2N \to N$$）的权衡。因为这类大字段去掉了影子页，正常解码和 `reset` KV 抢占的输出与 CoW 100% 逐词一致，但极少见的步中 CUDA 异常无法靠影子页原地回滚。pLLM 对此采用**失败闭环毒化（Poison-on-Abort）**：只标记并回收出错的那一条请求，不波及同批次里的其他健康请求。

下面是单张 24 GiB RTX 4090 上的实测结果（vLLM 0.32.0，开启 CUDA Graph，4B In-Place TTT，prompt 4096，256 greedy tokens，2026-12-04）：

| 配置                       | 批大小       | 状态池显存               | 吞吐（tok/s） | 相对官方 `bs=1` |
| -------------------------- | ------------ | ------------------------ | ------------- | --------------- |
| 官方 Hugging Face（单流）  | `bs = 1`     | —                        | `54.79`       | `1.00×`         |
| pLLM v0.6.0 单请求（FP32） | `bs = 1`     | —                        | `79.45`       | `1.45×`         |
| pLLM v0.6.0 默认 CoW       | `bs = 4`     | `5.65 GiB`               | `185.11`      | `3.38×`         |
| pLLM v0.6.0 原地覆写       | `bs = 4`     | **`2.86 GiB`（−49.4%）** | `178.00`      | `3.25×`         |
| pLLM v0.6.0 原地覆写       | `bs = 6`     | **`4.26 GiB`**           | `206.65`      | `3.77×`         |
| pLLM v0.6.0 原地覆写       | **`bs = 8`** | **`5.65 GiB`**           | **`234.38`**  | **`4.28×`**     |

同一轮复测中，`Qwen2.5-7B-Instruct` 128 并发在线训练（ESamp，原版基线 `6,034 tok/s`）保持在 `5,882 tok/s`（`97.5%`，纯训练）与 `5,811 tok/s`（`96.4%`，训练加采样引导）。

到这里，整张一起更新的稠密快权重（`W_fast`）和末尾追加缓冲（`tail`）都解决了。但回到第一节那段代码，还有第三个字段没落地——16,384 行的稀疏记忆表 `tbl`。它每步只改 2 行，如果按整张做 CoW 依然有几百倍写放大，而且还得跑在冻结的 CUDA Graph 里。这就引出了第四节。

---

## 四、Triton 原生稀疏 IO：跑进冻结 CUDA Graph 的两级稀疏池

不能在推理循环里直接用动态哈希表或 `cudaMalloc`，原因很简单：冻结的 CUDA Graph 要求所有基地址和启动网格保持静态，且图内不允许任何主机同步或动态分配。

我们的做法是把稀疏表拆成两层固定基址张量，配合步前预租和图外异步回收。我们同样分“正常提交”和“边界保护”两小步来看。

### 4.1 正常一步：图内散射、共享保护与 `16B` 异步回收

左侧一级表 `entry_map` 每格只存 8 字节 `int64` 物理号，未写槽位统一指向 `#0`。右侧二级表 `entries[eid]` 存实际载荷，跨槽位可以直接共享同一个物理号（图中 `S0[1]` 和 `S1[1]` 共指紫色的 `#14`）。

步前主机按上限提前租好 `#31`（给 `S1`）和 `#32`（给 `S2`）。看冻结图内和步尾怎么配合完成这一步：

![Step 1 正常稀疏写：Triton scatter 将新载荷写入 #31 并改写 S1 指针，保护共享 #14、跳过 S2 哨兵 -1，步尾经 16B D2H 回收 #29 与 #32](/assets/img/pllm/blog/assets/13-sparse-1-step.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

1. **图内固定网格散射**：Triton `scatter` 内核把新载荷写入 `#31`，把 `S1[2]` 的指针从 `#29` 改到 `#31`。共享的 `#14` 保持不动；`S2` 读到哨兵 `idx = -1` 后跳过写入，`#32` 保持闲置。
2. **步尾 `16B` 异步回收**：步尾不搬运 MB 级载荷，只通过 `16B D2H + Event` 把被替换的 `#29` 和未使用的 `#32` 传给底部的 CPU Rust `SlotLedger`。CUDA Event 就绪后，FIFO 非阻塞把 `#29` 和 `#32` 并排归还到 `free pool`。

### 4.2 两个容易踩坑的边界：同槽重复写与步中 `abort`

正常一步跑通后，静态图稀疏池真正容易出 bug 的是两个边界情况：

- **同一槽位在单步内被写两次**：如果 `S1[2]` 在一步里连续从 `#31 → #35 → #38`，只记录“步前旧号 `#31`”就会把中间的 `#35` 永久泄漏。
- **步中 `abort`**：如果写入完成后这一步没有提交，指针和预租槽位怎么收拾？

看下面这段动图把这两种情况连续跑一遍：

![Step 2 边界演示：S1 连续写入两次 #31->#35->#38 且两者均记入 displaced_eids 避免泄漏，随后 ABORT 将 S1 恢复为 #31 并回收 #35 与 #38](/assets/img/pllm/blog/assets/13-sparse-2-edge.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

前半段里，`write #1` 记录 `#31`，`write #2` 把中间的 `#35` 追加进 `displaced_eids`，形成 `[#31, #35]`，不会漏掉任何槽位。后半段触发 `ABORT ✕` 后，左侧 `S1[2]` 立即恢复指向已提交的蓝色 `#31 (RESTORED ✓)`，本次失败步占用的 `#35` 和 `#38` 并排退回 `free pool`。

用户不需要手写这套稀疏池。只要字段在第二节的 FX 检查里拿到 `INDEXED_SPARSE`，编译器会自动把它降落到这里。

讲完 FX 检查、寄存器染色和稀疏池三层机制，最后还剩一个实际使用问题：面对自己的算法代码，怎么知道每个字段到底触发了哪一层优化，或者为什么触发了回退？

---

## 五、边界与可解释性

静态分析有明确的适用边界。代码里包含依赖 GPU 张量值的 Python `if` 分支时，FX 会退回保守路径。负载需要 `publish_lag > 0` 多版本重叠、旁路流或跨轮共享（`ROUTE`）时，规划器会自动关闭单页覆写。

想确认自己的算法实际命中哪一层，可以在笔记本 CPU 上运行 `pllm.explain(workload, cfg)`。它会列出每个字段落进自动稀疏、单页覆写还是保守回退，以及触发回退的具体算子或条件。

把寄存器染色搬进 GPU 显存池并没有引入新硬件，只是让编译期原本就能确定的生命周期信息，不再在运行时被黑盒挡在外面。

---

### 代码坐标

本文机制在 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM)（`v0.6.0`）中的对应位置：

- **FX 写契约与自动稀疏策略**：`pllm/execution/cross_step.py`、`pllm/execution/storage_policy.py`、`pllm/contracts/write_contract.py`
- **单页原地覆写规划与 Rust 页账本**：`pllm/execution/ptts/page_bundle_planning.py`、`pllm/execution/ptts/page_bundle.py`、`pllm/execution/preemption.py`、`rust/pllm_core/src/page_ledger.rs`
- **Triton 原生稀疏内核与异步条目池**：`pllm/kernels/sparse_entry.py`、`pllm/execution/ptts/sparse_entry_pool.py`
- **实测数据**：`doc/reference/measurements.toml`、`doc/examples/08_inplace_ttt.ipynb`

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** VRAM walls in stateful serving engines are often not a hardware shortage. They happen when the runtime treats user code as an opaque black box and reserves worst-case shadow memory for every request. Once startup `torch.fx` tracing exposes each state field's live range and write footprint, GPU memory allocation reduces to a familiar compiler problem: register graph coloring. Dead pages no longer need double-buffered shadows, and sparse tables that touch two rows per step no longer pay for full-tensor copies.

</div>

> **Systems & Architecture (13/14 · Deep Dive · Register Coloring & Sparse IO)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/13-register-coloring-and-sparse-io.md)

After wiring a single-stream (`bs = 1`) Test-Time Training algorithm into a continuous-batching engine and seeing throughput triple, the next step seems straightforward: keep increasing `batch_size` and let throughput scale with it.

Unfortunately, once you run 4B In-Place TTT at 4,096- or 16,384-token contexts on a single GPU, the first bottleneck is not compute. It is the extra set of shadow pages sitting in the state pool.

Below is the to-scale HBM breakdown on a single 24 GiB RTX 4090 across three configurations:

![24 GiB RTX 4090 VRAM breakdown: 4 live plus 4 CoW shadow requests take 5.65 GiB, dropping shadows cuts bs=4 to 2.86 GiB and fits bs=8 in the same 5.65 GiB](/assets/img/pllm/blog/assets/13-regcolor-fig0.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Follow the vertical `+5.65G` dashed line down the three rows:

- **Row 1 (Default CoW, `bs = 4`)**: The 4B base weights use 8.0 GiB. The live FP32 fast weights for 4 concurrent requests (`R0..R3`, blue) use `2.83 GiB`. Default Copy-on-Write keeps an additional red shadow page (`R0'..R3'`) for each request, doubling the state pool to `5.65 GiB`.
- **Row 2 (In-Place Reuse, `bs = 4`)**: Removing those 4 shadow pages frees `2.8G` on the right and brings the state pool down to `2.86 GiB` (49.4% less).
- **Row 3 (Reclaiming that budget for concurrency, `bs = 8`)**: Within the same `5.65 GiB` budget that previously held 4 live requests plus 4 shadow pages, the pool now holds 8 active requests (`R0..R7`). Throughput reaches **`234.38 tok/s`**, or **4.28×** the official single-stream baseline.

The algorithm author does not change any model math to get this. The question is why the engine had to reserve that extra copy of memory in the first place. Answering that starts with what the runtime sees at the boundary of `step()`.

---

## 1. Why an Opaque Step Function Costs $$O(2N)$$ Memory

Consider a common stateful step function. It combines two patterns: chunked fast weights (ordinary decode steps leave the large matrix `W` untouched and append one row to a buffer `tail`), and a sparse memory table (`tbl`) where each step updates only a few rows:

```python
def step(W: torch.Tensor, tail: torch.Tensor, pending: torch.Tensor,
         tbl: torch.Tensor, x: torch.Tensor, idx: torch.Tensor):
    row = tbl.index_select(0, idx)
    out = x @ W + row

    new_row = (row + 0.1 * x).tanh()
    new_tbl = tbl.index_put((idx,), new_row)

    new_tail = tail.clone()
    new_tail[pending : pending + 1] = x
    return out, (W, new_tail, pending + 1, new_tbl)
```

When a multi-tenant serving engine receives this pure function, why does it avoid writing in place? Comparing the two panels below shows the gap:

![Opaque step function forces full 2N CoW clones of every field versus X-rayed FX contract revealing exact per-field write footprints](/assets/img/pllm/blog/assets/13-regcolor-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

In **Panel A (Opaque Runtime)**, the engine sits outside `step()` and cannot see which fields actually mutate. At the same time, KV cache pressure can preempt a request at any step, and a side stream or snapshot may still read an earlier version. To stay safe, the engine assumes the worst case and reserves a full red shadow page for `W`, `tail`, and `tbl`, paying $$2N$$ memory on every step.

In **Panel B (FX View)**, the real write footprints are very different. `W` is read-only (0 copies). `tail` appends `+1` slice at `len`. The 16,384-row `tbl` modifies only 2 rows.

The issue is not that CoW is overly cautious. The issue is that the runtime lacks static information about what changes inside `step()`. How can the engine inspect that dataflow at startup without allocating real GPU memory? That is what `torch.fx.Graph` does.

---

## 2. Flattening Python into a Dataflow Graph: Two Steps Through `torch.fx.Graph`

`torch.fx.Graph` works in a direct way. At startup, it constructs zero-byte `FakeTensor` objects on CPU (shape and dtype metadata only, no GPU allocation), executes `step()` once, and records every operator and data edge.

Standard PyTorch hooks observe only module boundaries. `make_fx` unrolls Python loops and helper wrappers into a flat Static Single Assignment (SSA) graph. Each node is defined once and records both its inputs (`args`) and its downstream consumers (`users`).

### 2.1 Clean code: building the graph and classifying fields

The short animation below shows the first pass. The right panel starts empty; as the highlight steps down the Python code on the left, `FakeTensor` builds SSA nodes in execution order and assigns each field an independent classification:

![FakeTensor tracing clean code: builds SSA nodes line by line and classifies W as 0-copy, tail as append, and tbl as sparse](/assets/img/pllm/blog/assets/13-fx-1-trace.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Walking each input's downstream `users` to `output` yields three static facts:

- **`W: 0-COPY ✓`**: A green edge bypasses `x @ W` and connects `%W` directly to `output`, proving `W` is unchanged and can share its existing page.
- **`tail: APPEND ✓`**: `%tail` only appends past `len` (`PREFIX_APPEND`), leaving the committed prefix `[0 : len]` untouched.
- **`tbl: SPARSE ✓`**: `%tbl` is accessed only through single-axis `index_select` and `index_put`. When entry count $$\ge 8$$, payload $$\ge 64\text{ KiB}$$, and write ratio $$\le 25\%$$, it promotes automatically to the native sparse pool.

### 2.2 When a rule breaks: falling back on one field only

Clean code is easy to verify, but real code changes all the time. Suppose someone inserts a single whole-table sum `+ s = tbl.sum()` into `step()`. Watch how the verifier responds:

![Adding s = tbl.sum attaches red aten.sum to tbl and falls back to CoW on tbl only while W and tail stay intact](/assets/img/pllm/blog/assets/13-fx-2-failclosed.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

A red `aten.sum!` node immediately branches off `%tbl`. Because summing the full table breaks the sparse-index contract, **only `tbl` falls back to conservative `tbl: CoW ✕`, while `W: 0-COPY ✓` and `tail: APPEND ✓` stay intact**. Whenever any field hits a dense read (`mm`, `view`, `sum`, `reshape`) or an unbounded write count, fallback is isolated to that field alone.

The engine now knows exactly how every field is written. The next question is how the runtime turns those facts into half the state-pool VRAM—going from $$O(2N)$$ to $$O(N+1)$$—without breaking abort safety or concurrent snapshots.

---

## 3. Register Graph Coloring in the State Pool

Compilers settled the underlying allocation rule forty years ago (Chaitin, 1981): hundreds of variables do not require hundreds of physical registers. In an interference graph, two variables need separate slots only when their live ranges overlap. Once the old value is no longer read, the new value can reuse its slot.

Compressing a state pool from $$O(2N)$$ to $$O(N+1)$$ removes the unnecessary interference edge that assumes old and new versions stay live together. Moving this into a multi-tenant serving engine breaks down into three concrete questions.

### 3.1 How dropping shadow pages doubles batch size

Start with the memory budget. Picture a fixed 4-slot pool (`Slot 0..3`). Under default CoW, `R0` and `R1` occupy `Slot 0, 1`, while their red shadow pages `R0'` and `R1'` fill `Slot 2, 3`, leaving `R2` and `R3` stuck in `BLOCKED (OOM)`.

For workloads like In-Place TTT that satisfy four static conditions—request-local state, `history == 0`, no side streams, and `reset` KV preemption—`v0` is dead once the forward pass reads it. With `ExecutionOptions(allow_in_place_overwrite=True)`, watch what happens to those 4 slots:

![In a 4-slot pool, CoW blocks R2 and R3; enabling in-place reuse folds v1 onto Slots 0 and 1 and admits R2 and R3 into Slots 2 and 3](/assets/img/pllm/blog/assets/13-color-1-batch.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

The shadow pages disappear, `v1` overwrites `Slot 0, 1` in place, and the freed `Slot 2, 3` immediately admit `R2` and `R3`—doubling concurrency from `bs = 2` to `bs = 4` in the same 4 slots.

### 3.2 What happens if an in-place append aborts mid-step

Reusing a slot raises an immediate safety question: for an append buffer like `tail`, what happens if an in-place write aborts halfway through?

Look at a single `tail` page carrying the green `ref = 1 (SOLE)` badge (no external reader holds a reference). The short animation below runs a commit followed by an abort:

![Sole-owner ref=1 tail page: writing t3 and committing moves len from 3 to 4; writing t4 and aborting freezes len at 4 and keeps the tail invisible](/assets/img/pllm/blog/assets/13-color-2-abort.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

First, `t3` writes at `[3]` and `COMMIT ✓` advances `committed len` from `3` to `4`. Next, `t4` writes at `[4]` and hits `ABORT ✕`: the red pointer stays at `committed len = 4` and `[4..7]` is masked off. Uncommitted data stays invisible to readers with no copy rollback.

### 3.3 What happens if an external snapshot pins the page

Writing in place is safe while `ref = 1`. What if an external snapshot reader (or prefix-shared request) pins the page right before the write?

Before every write, the runtime checks the page's reference count in the Rust ledger:

![External Snapshot Reader pins Page A raising ref to 2; the sole-owner guard automatically forks private Page B for t4 while keeping Page A intact](/assets/img/pllm/blog/assets/13-color-3-fork.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

When the purple `Snapshot Reader` pins `Page A`, the reference count switches to `ref = 2 (SHARED)`. When the writer tries to append `t4`, the guard detects `ref > 1` and forks a private `Page B (ref = 1)` for `t4 ✓`. `Page A` stays intact for the snapshot reader.

One trade-off applies to full-matrix cross-chunk overwrites (`W_fast`, $$2N \to N$$). Without a shadow copy, normal decoding and `reset` KV preemption stay 100% token-identical to CoW, but a rare mid-step CUDA fault cannot roll back in place. pLLM handles that with **poison-on-abort**: it marks and reclaims only the failed request without affecting healthy requests in the same batch.

Measured on a single 24 GiB RTX 4090 (vLLM 0.32.0, CUDA graphs ON, 4B In-Place TTT, prompt 4096, 256 greedy tokens, 2026-12-04):

| Configuration                         | Batch Size   | State Pool VRAM         | Throughput (tok/s) | vs. Official `bs=1` |
| ------------------------------------- | ------------ | ----------------------- | ------------------ | ------------------- |
| Official Hugging Face (single stream) | `bs = 1`     | —                       | `54.79`            | `1.00×`             |
| pLLM v0.6.0 single-request (FP32)     | `bs = 1`     | —                       | `79.45`            | `1.45×`             |
| pLLM v0.6.0 default CoW               | `bs = 4`     | `5.65 GiB`              | `185.11`           | `3.38×`             |
| pLLM v0.6.0 in-place overwrite        | `bs = 4`     | **`2.86 GiB` (−49.4%)** | `178.00`           | `3.25×`             |
| pLLM v0.6.0 in-place overwrite        | `bs = 6`     | **`4.26 GiB`**          | `206.65`           | `3.77×`             |
| pLLM v0.6.0 in-place overwrite        | **`bs = 8`** | **`5.65 GiB`**          | **`234.38`**       | **`4.28×`**         |

In the same run, `Qwen2.5-7B-Instruct` at 128 concurrent online-training streams (ESamp, native baseline `6,034 tok/s`) holds `5,882 tok/s` (`97.5%`, train-only) and `5,811 tok/s` (`96.4%`, train plus guided sampling).

That covers dense fast weights (`W_fast`) and append buffers (`tail`). Returning to the step function from Section 1, one field remains: the 16,384-row sparse memory table `tbl`, which updates only 2 rows per step and still has to run inside a frozen CUDA Graph. That leads directly to Section 4.

---

## 4. Triton-Native Sparse IO: A Two-Level Pool Inside a Frozen CUDA Graph

You cannot put a dynamic hash table or `cudaMalloc` inside the decode loop because a frozen CUDA Graph requires static base addresses, static launch grids, and zero host synchronization or dynamic allocation inside the graph.

Instead, pLLM splits the sparse table into two fixed-base tensors paired with pre-step leasing and off-graph async reclamation. Again, we look at the normal path and the edge cases separately.

### 4.1 The normal step: static scatter, shared entries, and `16B` reclamation

The L1 `entry_map` stores 8-byte `int64` entry IDs, with unwritten cells pointing to `#0`. The L2 `entries[eid]` slab holds actual payloads, allowing multiple slots to share one physical entry (`S0[1]` and `S1[1]` both point to purple `#14`).

Before the step starts, the host pre-leases `#31` (for `S1`) and `#32` (for `S2`). Watch the graph step and commit complete together:

![Step 1 normal sparse write: Triton scatter writes #31 and swings S1 pointer while keeping shared #14 intact, skipping S2 sentinel -1, and reclaiming #29 and #32 via 16B D2H](/assets/img/pllm/blog/assets/13-sparse-1-step.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

1. **Static-grid scatter inside the graph**: The Triton `scatter` kernel writes the new payload into `#31` and swings `S1[2]` from `#29` to `#31`. Shared `#14` stays untouched; `S2` skips cleanly on sentinel `idx = -1`, leaving `#32` unused.
2. **`16B` async reclamation at commit**: No payload crosses PCIe. Only the `16B D2H + Event` channel copies displaced `#29` and unused lease `#32` to the CPU Rust `SlotLedger`. When the CUDA Event completes, the non-blocking FIFO returns `#29` and `#32` side by side to `free pool`.

### 4.2 Two real edge cases: duplicate writes and mid-step aborts

Once the happy path works, two edge cases are where static-graph sparse pools usually break:

- **Writing the same slot twice in one step**: If `S1[2]` updates `#31 → #35 → #38` within a single step, logging only the pre-step `#31` would leak `#35` permanently.
- **Aborting before commit**: If the step fails after writing, old pointers must be restored and unused leases returned.

The animation below walks through both cases back to back:

![Step 2 edge cases: duplicate write #31->#35->#38 logs both #31 and #35 to avoid leaks, then ABORT restores #31 and returns #35 and #38 to free pool](/assets/img/pllm/blog/assets/13-sparse-2-edge.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

In the first half, `write #1` logs `#31` and `write #2` appends intermediate `#35` into `displaced_eids` (`[#31, #35]`), leaking nothing. In the second half, `ABORT ✕` restores `S1[2]` back to committed blue `#31 (RESTORED ✓)`, and both private leases `#35` and `#38` return side by side to `free pool`.

Users never hand-write this pool. Any field classified as `INDEXED_SPARSE` in Section 2 lowers to it automatically.

With FX inspection, register coloring, and sparse IO all in place, one practical question remains: when you bring your own algorithm, how do you verify which tier each field actually landed on?

---

## 5. Boundaries and Inspectability

Static analysis has clear limits. Python `if` branches that depend on GPU tensor values fall back to the conservative path. Workloads that need `publish_lag > 0` multi-version overlap, side streams, or cross-turn shared `ROUTE` state automatically disable single-page overwrite.

To check your own workload before touching a GPU, run `pllm.explain(workload, cfg)` on a laptop CPU. It reports whether each field landed on auto-sparse, single-page overwrite, or conservative CoW, along with the exact operator or constraint behind any fallback.

Bringing register coloring to GPU state pools does not rely on new hardware. It simply stops a blind runtime boundary from discarding lifetime facts that were already known at startup.

---

### Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`v0.6.0`):

- **FX write contract & auto-sparse policy**: `pllm/execution/cross_step.py`, `pllm/execution/storage_policy.py`, `pllm/contracts/write_contract.py`
- **Single-page overwrite planner & Rust page ledger**: `pllm/execution/ptts/page_bundle_planning.py`, `pllm/execution/ptts/page_bundle.py`, `pllm/execution/preemption.py`, `rust/pllm_core/src/page_ledger.rs`
- **Triton native sparse kernels & async entry pool**: `pllm/kernels/sparse_entry.py`, `pllm/execution/ptts/sparse_entry_pool.py`
- **Benchmarks**: `doc/reference/measurements.toml`, `doc/examples/08_inplace_ttt.ipynb`

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
