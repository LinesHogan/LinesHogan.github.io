---
layout: post
title: "把编译器的寄存器染色搬进 GPU 显存池：打穿 FX Graph、O(2N) → O(N+1) 与 Triton 原生稀疏 IO"
title_en: "Bringing Compiler Register Coloring to GPU VRAM Pools: Opening Up FX Graphs, O(2N) → O(N+1), and Triton-Native Sparse IO"
date: 2026-12-04 23:17:00 +0800
last_modified_at: 2026-12-08 17:26:00 +0800
description: "用 torch.fx 在启动期看清字段存活区间与写范围后，GPU 状态池可退化为编译器寄存器图着色（4B In-Place TTT 状态池从 5.65 GiB 减半至 2.86 GiB，同预算可并发 bs=8 @ 234.38 tok/s），稀疏大表则自动落进冻结 CUDA Graph 内的两级 Triton 稀疏池（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "When a multi-tenant serving engine hosts stateful models, guarding against mid-step preemption and concurrent readers naturally calls for Copy-on-Write (CoW), keeping a shadow page per... (Systems & Architecture · Bilingual EN / 中文)"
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

<div class="zine-dispatch" data-title-zh="把编译器的寄存器染色搬进 GPU 显存池：打穿 FX Graph、O(2N) → O(N+1) 与 Triton 原生稀疏 IO" data-title-en="Bringing Compiler Register Coloring to GPU VRAM Pools: Opening Up FX Graphs, O(2N) → O(N+1), and Triton-Native Sparse IO" data-desc-zh="用 torch.fx 在启动期看清字段存活区间与写范围后，GPU 状态池可退化为编译器寄存器图着色（4B In-Place TTT 状态池从 5.65 GiB 减半至 2.86 GiB，同预算可并发 bs=8 @ 234.38 tok/s），稀疏大表则自动落进冻结 CUDA Graph 内的两级 Triton 稀疏池（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="When a multi-tenant serving engine hosts stateful models, guarding against mid-step preemption and concurrent readers naturally calls for Copy-on-Write (CoW), keeping a shadow page per... (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-12-04" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 多租户推理引擎在托管有状态模型时，为应对步中抢占回滚与并发读取，常规做法是采用写时拷贝（CoW）为每条活跃请求保留一份影子页；但如果把用户的时变步进函数当作黑盒一律执行整页备份，单卡并发容量会直接折半。只要在启动期利用 PyTorch 的 `FakeTensor` 与 `torch.fx` 打穿这层函数抽象、追踪出各状态张量真实的读写范围与生命周期，GPU 状态管理就可以归约为两个经典的系统方法：连续缓冲区通过编译器的寄存器染色省去双倍影子页，稀疏大表则通过静态两级指针池在冻结的 CUDA Graph 内完成增量更新。

</div>

> **系统与架构专栏（13/14 · 极客拆解 · 染色与稀疏 IO）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/13-register-coloring-and-sparse-io.md)

在常规大模型推理中，模型权重是只读共享的：一个 4B 模型占用约 8 GiB 显存，数百条并发请求共享同一份权重，只有 KV Cache 随序列增长。

而近年来兴起的推理期自适应算法打破了这一前提——例如**测试时训练（Test-Time Training，TTT）**、在线记忆表，以及随上下文演化的每请求快权重（**Fast Weights**）。在这类负载中，每条活跃请求都持有一份独立的可变参数，并在解码过程中持续更新。

为了通过 continuous batching 并发服务这类请求，我们在 pLLM 中设计了公共**状态池**来托管活跃请求的私有参数。在多租户运行时中，不能直接放任用户代码原地改写显存：一方面，解码步可能因 KV Cache 耗尽被中途抢占中止，半途覆写会破坏该请求的历史状态；另一方面，会话快照、前缀分支或后台异步流可能仍在读取上一步的旧版本。出于事务安全需求，状态池默认采用**写时拷贝（Copy-on-Write，CoW）**：保留旧物理页不变，每步先在新分配的影子页上写出新状态，待整步提交后再切换版本指针。

在单张 24 GiB RTX 4090 上运行 4B In-Place TTT（4096 上下文）时，扣除 `8.0 GiB` 底座权重与 `10.35 GiB` KV Cache 后，留给状态池的预算为 `5.65 GiB`。单条请求的 FP32 快权重约占 `0.7 GiB`，在 CoW 机制下每条请求需同时占用一份活跃页与一份影子页（约 `1.4 GiB`），并发度在 `bs = 4` 时便触及显存上限。

这笔双倍显存开销初看像是保障并发安全的必然代价；但结合 In-Place TTT 的更新性质具体推演，就会发现整页 CoW 在此其实并不必要：

- 每条请求的快权重完全私有，不存在跨请求共享；
- 在攒够分块之前的普通解码步中，快权重矩阵仅被读取、并未写入；
- 即便在分块边界执行梯度更新（`W_new = W - lr * grad`），算子读完旧版 `W` 后便不再有任何跨步逻辑或旁路流访问该旧版本，且 KV 抢占本身采用重算策略。

因此，为这类负载常备整套影子页属于过度保护。在 `bs = 4` 下默认 CoW 需占用满额 `5.65 GiB` 状态池（吞吐 `185.11 tok/s`）；省去冗余影子页后，`bs = 4` 的状态池显存降至 `2.86 GiB`（减少 49.4%）；将腾出的显存空间全部用于提升并发后，同样的 `5.65 GiB` 预算可容纳 `bs = 8` 条活跃请求，吞吐提升至 **`234.38 tok/s`（官方单流基线的 4.28 倍）**。

![单张 24 GiB RTX 4090 显存剖面：CoW 模式下 4 条活跃请求加 4 条影子页占满 5.65 GiB，去掉冗余影子后同样 5.65 GiB 可跑 8 条并发](/assets/img/pllm/blog/assets/13-regcolor-fig0.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 一、黑盒抽象的代价与打穿抽象层

将上述观察一般化可以看到，双倍显存开销并非来自安全性本身，而是源于**运行时与用户自定义时变函数之间的黑盒边界**。

我们用一个涵盖三类典型可变状态的例子来说明这个问题：分块更新的稠密矩阵 `W`、每步在当前有效长度 `tail_len`（图中记作 `len`）末尾追加一行的缓冲区 `tail`，以及总长 16,384 行但每步仅按索引读写 2 行的稀疏记忆表 `tbl`：

```python
def step(W: torch.Tensor, tail: torch.Tensor, tail_len: torch.Tensor,
         tbl: torch.Tensor, x: torch.Tensor, idx: torch.Tensor):
    row = tbl.index_select(0, idx)
    out = x @ W + row

    new_row = (row + 0.1 * x).tanh()
    new_tbl = tbl.index_put((idx,), new_row)

    new_tail = tail.clone()
    new_tail[tail_len : tail_len + 1] = x
    return out, (W, new_tail, tail_len + 1, new_tbl)
```

如果运行时将 `step()` 视为不透明黑盒，在函数外部就无法获知各张量的真实读写边界——既无法识别 `W` 在当前步并未写入，也无从判断 `tail` 只写了末尾空位、`tbl` 只改动了 16,384 行中的 2 行。在不掌握时变算子数据流性质的前提下，运行时只能按最坏情况对 `W`、`tail`、`tbl` 全部执行整页 CoW，每步付出 $$2N$$ 显存。反之，一旦打穿这层抽象、看清各字段实际的读写结构，运行时无需用户手写 `add_()` 等原地操作，就能自动将三类状态分别路由至零拷贝复用、尾部原地追加与稀疏增量更新，使显存占用收敛回 $$O(N + \Delta)$$。

![黑盒步进函数迫使保守 CoW 拷贝全部字段，打穿抽象后可按各字段真实读写范围分别处理](/assets/img/pllm/blog/assets/13-regcolor-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

那么，如果想打穿用户自定义的时变函数这层抽象，该怎么办呢？好在我们不用自己造轮子，可以直接利用 PyTorch 的 `FakeTensor` 配合 `torch.fx` 来追踪函数内部的数据流。

---

## 二、利用 `FakeTensor` 与 `torch.fx` 追踪状态数据流

PyTorch 常规的 `register_forward_hook` 只能挂载在 `nn.Module` 边界上，无法捕获上述代码中 `x @ W`、`tbl.index_put` 以及切片赋值这类裸张量运算。要完整记录函数内的底层算子调用，可以在启动期通过 `__torch_dispatch__` 机制将 `FakeTensor` 传入 `make_fx` 完成符号追踪：

1. **`FakeTensor` 元数据符号传播**：`FakeTensor` 仅携带 `shape`、`dtype`、`device` 等张量元数据而不分配物理存储，在 CPU 上执行一遍 `step()` 即可通过算子形状推导记录完整的算子调用链。
2. **静态单赋值（SSA）计算图**：Python 代码常复用同一变量名表示更新前后的值（如 `x = x + 1; x = x * 2`）；`make_fx` 生成的 `torch.fx.Graph` 采用 SSA 形式，为每次运算输出分配唯一节点名且仅赋值一次（`x1 = x0 + 1; x2 = x1 * 2`），从而可以直接在图上静态判定每个状态输入与返回值之间的数据流关系。

### 2.1 三类状态字段的静态分流

对上述 `step()` 执行一次 `FakeTensor` 追踪后，无需任何人工注解，计算图即可根据各输入张量到输出节点的算子路径独立完成分类：

- **`W`（只读零拷贝）**：输入节点 `%W` 仅作为 `x @ W` 的右操作数被读取，随后原节点直接作为输出返回，未经过任何写算子，判定为当前步零拷贝复用。
- **`tail`（前缀不变尾追加）**：尽管源码为保持纯函数语义调用了 `tail.clone()` 后再切片写入，但 SSA 图清晰表明写入范围仅落在偏移量 `len` 之后，已提交前缀 `[0 : len]` 未被修改，判定为尾部追加模式。
- **`tbl`（单轴稀疏读写）**：输入 `%tbl` 全程仅流经单轴 `index_select` 与 `index_put`，未参与任何全表稠密运算，且单步写入行数有静态上限，判定为可稀疏化状态。

![FakeTensor 追踪生成 SSA 计算图并独立判定 W 零拷贝、tail 尾追加与 tbl 稀疏读写](/assets/img/pllm/blog/assets/13-fx-1-trace.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.2 区分可稀疏化与不可稀疏化实现

FX Graph 的数据流分析很强大，能够精确区分可稀疏化的实现与不可稀疏化的实现，并在不满足条件时按字段独立回退。我们举个例子：假如在 `step()` 中增加一行全表求和 `s = tbl.sum()`，计算图中 `%tbl` 节点会新增一条流向 `aten.sum` 的边。由于全局归约需要读取整张表的所有行，原本单轴稀疏访问的前提不再成立，验证器便将 `tbl` 单独回退至保守 CoW；与此同时，同一函数内的 `W` 与 `tail` 数据流未受影响，依然保持零拷贝与尾部追加路径。同理，任何字段一旦触及 `mm`、`view/reshape` 等全张量稠密算子或写入行数无静态上限，都只会触发该字段自身的保守回退。

![加入 s = tbl.sum 后计算图识别出全表归约算子，仅将 tbl 独立回退至 CoW](/assets/img/pllm/blog/assets/13-fx-2-failclosed.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 三、落地连续内存优化：生命周期分析与寄存器染色

接下来我们考虑如何落地从计算图中发现的优化线索。先处理驻留在连续内存上的稠密矩阵 `W` 与追加缓冲 `tail`，第四节再讨论按索引随机读写的稀疏表 `tbl`。

对于分块 TTT 中的矩阵 `W`，普通解码步虽然只读不写，但每到分块边界仍会执行梯度更新改写整张矩阵；只要更新步仍需借助影子页周转，固定容量的状态池就依然要按 $$2N$$ 为每条请求预留空间。能否省去这份影子页，实质上是张量版本的**生命周期分析（Liveness Analysis）**问题，我们可以借鉴编译器中的**寄存器染色（Register Graph Coloring）**算法来解决：

- **存活区间（Live Range）**：某个数据版本从写入时刻到最后一次被读取时刻的生命跨度。
- **干涉图（Interference Graph）**：若两个版本的存活区间存在时间重叠，则在两者之间连一条冲突边；有边相连的版本必须分配不同的物理槽位，无边相连的版本即可复用同一物理槽位。

### 3.1 存活区间判定与槽位复用

当工作负载存在跨步滞后读取或后台异步流仍在消费旧版本 `v0` 时，主干算子写出新版本 `v1` 的时段与 `v0` 的读取时段发生重叠，干涉图中存在冲突边，运行时必须保留 2 个物理槽位。反之，在 In-Place TTT 这类状态私有、无异步慢读者且抢占策略为重算的负载中，前向与梯度算子读完 `v0` 后，`v0` 的生命周期即告结束，随后生成的 `v1` 与 `v0` 存活区间不相交，可直接写回同一物理槽位。

![存活区间对比：版本生命周期重叠时需占用双物理槽，旧版本先结束生命周期时新版本直接复用原物理槽](/assets/img/pllm/blog/assets/13-color-0-liverange.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

在容量固定的状态池中，槽位复用能直接转化为 batching 并发度。以总容量为 4 个物理槽的状态池为例，CoW 模式下 2 条活跃请求连同各自的影子页即占满全部 4 槽，后续到达的请求只能因显存不足排队等待；通过寄存器染色将 `v1` 原地折叠回原槽位后，腾出的 2 个物理槽可立即接纳新请求，在不增加显存的前提下将并发度从 `bs = 2` 提升至 `bs = 4`。

![4 槽固定状态池中省去影子槽后并发容量从 bs=2 提升至 bs=4](/assets/img/pllm/blog/assets/13-color-1-batch.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

省去影子页后，还需正面解决开篇提到的步中异常回滚与并发快照问题；下面针对追加缓冲 `tail` 与整块覆写矩阵 `W` 分别说明。

### 3.2 追加缓冲 `tail`：省去 `.clone()`、偏移量回滚与共享自动分叉

在第一节的示例代码中，用户为保持纯函数风格编写了 `new_tail = tail.clone(); new_tail[tail_len : tail_len + 1] = x`。当 FX Graph 识别出尾部追加模式且页管理器确认当前物理页为单请求独占（引用计数 `ref = 1`）时，编译后的执行路径会直接省去那次 `.clone()`，将新元素原地写入当前页 `committed_len` 之后的空闲区域。

对于尾部追加缓冲区，步中中止（`abort`）无需拷贝整页即可回滚，只需维护已提交长度元数据 `committed_len`：正常跑完一步提交时将 `committed_len` 从 `3` 推进至 `4`；若下一步写入第 `4` 格后发生中途报错或抢占中止，运行时保持 `committed_len = 4` 不变。由于下游算子严格按 `[0 : committed_len]` 切片读取，偏移量之后的未提交字节对读取端不可见，下一步重试时直接覆盖即可。

![独占追加页在提交时推进 committed_len，中途 abort 时保持 committed_len 不变实现零拷贝回滚](/assets/img/pllm/blog/assets/13-color-2-abort.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

当该物理页存在外部共享引用时（例如刚创建了会话快照或多轮对话前缀分支，使 `ref > 1`），原地追加会破坏共享视图；此时引用计数守卫会拦截原地写入，自动分配一张私有新页写入新元素，保留原物理页供快照安全读取。

![引用计数升至 2 时守卫拦截原地写入并自动分叉出私有新页](/assets/img/pllm/blog/assets/13-color-3-fork.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.3 整块矩阵 `W`：单页覆写与 `Poison-on-Abort`

对于分块边界上整张改写的矩阵 `W`，由于不存在 `committed_len` 这类偏移边界，显式开启单页覆写（`ExecutionOptions(allow_in_place_overwrite=True)`）后会直接在原物理页上覆盖旧权重。常规 KV 抢占直接走重算路径；唯一需要单独处理的边界是步中发生算子或硬件异常——由于没有影子页可供回退半成品矩阵，pLLM 采用 **`Poison-on-Abort`** 策略，仅将该异常请求的槽位标记为失效并隔离回收，同一 batch 内其余请求正常继续执行。

单张 24 GiB RTX 4090 上的实测结果如下（vLLM 0.32.0，开启 CUDA Graph，4B In-Place TTT，prompt 4096，256 greedy tokens，2026-12-04）：

| 配置                       | Batch Size   | 状态池显存               | 吞吐（tok/s） | 相对官方 `bs=1` |
| -------------------------- | ------------ | ------------------------ | ------------- | --------------- |
| 官方 Hugging Face（单流）  | `bs = 1`     | —                        | `54.79`       | `1.00×`         |
| pLLM v0.6.0 单请求（FP32） | `bs = 1`     | —                        | `79.45`       | `1.45×`         |
| pLLM v0.6.0 默认 CoW       | `bs = 4`     | `5.65 GiB`               | `185.11`      | `3.38×`         |
| pLLM v0.6.0 原地覆写       | `bs = 4`     | **`2.86 GiB`（−49.4%）** | `178.00`      | `3.25×`         |
| pLLM v0.6.0 原地覆写       | `bs = 6`     | **`4.26 GiB`**           | `206.65`      | `3.77×`         |
| pLLM v0.6.0 原地覆写       | **`bs = 8`** | **`5.65 GiB`**           | **`234.38`**  | **`4.28×`**     |

连续内存上的 `W` 与 `tail` 落地之后，接下来处理计算图中识别出的第三类线索：总长上万行、每步仅按索引更新少数几行的稀疏记忆表 `tbl`。

---

## 四、在冻结的 CUDA Graph 中更新稀疏表：Triton 原生稀疏 IO

单看“每步只改 2 行”这一需求，在纯 CPU 或 Eager PyTorch 脚本里用字典或动态分配新行很容易实现；难点在于生产级推理引擎为消除逐算子 kernel launch 的主机调度开销，普遍在解码阶段启用 **CUDA Graph**。

CUDA Graph 在预热捕获阶段会将整步解码的 kernel 序列、所有输入输出张量的虚拟基地址以及固定的 batch launch grid 一并固化；进入重放（replay）阶段后必须满足两条硬性约束：

1. **张量虚拟基地址固定**：重放期间不能调用 `cudaMalloc` 动态申请新显存，否则新地址无法被已固化的图实例寻址；
2. **图内零主机同步**：重放途中 GPU 不能停下等待 CPU 查找空闲槽位或做主机同步。

### 4.1 静态两级指针池的设计推导

在这两条约束下审视常见方案：若采用整表 CoW，基地址虽然固定，但每步改动 2 行却要拷贝上万行，显存带宽放大数百倍；若只为改动的 2 行动态调用 `cudaMalloc`，带宽虽省，却因指针地址改变直接破坏冻结的 CUDA Graph。借鉴操作系统虚拟内存页表的间接寻址结构即可同时满足两项约束——在启动期一次性分配两块**基地址固定**的持久化张量：一级索引表 `entry_map` 仅存储 8 字节整数条目 ID，二级数据池 `slab` 存储实际行数据。更新某一行时，两块大张量的基地址均不改变，仅将新行数据写入二级池的空闲条目，再将一级表对应位置的整数 ID 指向新条目即可（当表体积不小于 `64 KiB` 且单步更新行数不超过总行数 25% 时，编译器自动启用该存储策略）。

![整表 CoW 放大带宽、动态 malloc 破坏 CUDA Graph 固定地址，静态两级池通过固定基址与整数 ID 间接寻址兼顾两者](/assets/img/pllm/blog/assets/13-sparse-0-why.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 4.2 单步执行流程与 `CUDA Event` 异步回收

由于 CUDA Graph 的 batch launch grid 固定，单步重放前后的主机与设备协同分为两步：

- **图重放前（固定 batch 槽预借与图内散射）**：主机侧按单步最大写入行数的静态上限，从 FIFO 空闲队列为 batch 内各请求槽预借备用条目 ID。进入图重放后，Triton `scatter` 内核将新行数据写入预借条目并原子更新一级索引表中的条目 ID，未改动的跨请求共享行（如前缀分支共享的历史记忆行）保持原指向不变；当前步无需写入的请求传入哨兵索引 `idx = -1`，由内核掩码直接跳过。
- **图重放后（`16B D2H` 与 `CUDA Event` 信号量回收）**：重放结束时，数 MB 的行数据留在显存池内不动，仅将被替换下来的旧条目 ID 与未使用的预借 ID（两个 8 字节整数，共 `16B`）经异步 `D2H`（Device-to-Host）拷回主机并记录对应的 `CUDA Event`。当该 `CUDA Event` 信号量完成回收时，主机侧 Rust 管理器将这些条目 ID 归还至 FIFO 空闲池，全程不阻塞 GPU 执行流。

![单步稀疏写流程：图内 Triton scatter 更新二级池与一级索引并跳过 -1 哨兵，步尾经 16B D2H 与 CUDA Event 异步回收条目 ID](/assets/img/pllm/blog/assets/13-sparse-1-step.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 4.3 同一步重复写入与步中 `abort` 回滚

长时间在线运行还需闭环处理两类边界情形：

- **同一步对同一逻辑行连续写入多次**：若 `step()` 内对同一位置连续执行两次 `index_put`（例如条目 ID 依次经历 `#31 → #35 → #38`），仅记录步前初始 ID `#31` 会导致中间分配的 `#35` 永久泄漏。因此每次写入都会将当前被替换的 ID 顺次追加至替换日志 `displaced_eids`（记录 `[#31, #35]`），确保中间条目同样进入回收队列。
- **步中异常中止（`abort`）**：若图执行在提交前中止，主机侧管理器直接放弃本次索引提交，将该逻辑行恢复为步前备份的已提交 ID `#31`，并将本步新预借的 `#35` 与 `#38` 一并归还空闲池。

![同槽连续写入将全部被替换 ID 记入日志防止泄漏，步中 abort 时恢复原已提交 ID 并回收全部新借条目](/assets/img/pllm/blog/assets/13-sparse-2-edge.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

上述两级表寻址与异步回收完全由编译层在后台生成——凡是在第二节 FX 静态分析中判定为可稀疏化的张量，模型代码直接编写原生 PyTorch 的 `index_select / index_put` 即可自动降级到该稀疏池执行。

---

## 五、静态分析边界与 `pllm.explain` 检查

静态数据流分析有明确的适用边界：若 `step()` 中包含依赖 GPU 张量运行时数值的 Python `if` 分支，`torch.fx` 在启动期无法静态确定分支走向，会自动回退至保守 CoW；若工作负载配置本身要求保留历史版本供滞后读取，或多条并发请求共享同一份跨轮可变会话状态，规划器也会保留影子页以确保语义正确。

无需启动 GPU 实例，在本地 CPU 上调用 `pllm.explain(workload, cfg)` 即可查看每个状态字段最终命中的存储策略（自动稀疏池、单页原地覆写或保守 CoW），若发生回退也会直接列出触发回退的具体算子或配置项。

归根结底，CoW 本身并非多余设计——在黑盒边界之外，它是保障多租户事务安全的必要手段。真正的优化空间来自打穿这层黑盒抽象：用 `torch.fx` 看清时变算法自身的数据流与生命周期规律，寄存器染色与两级页表就能顺理成章地省去原本为“未知行为”多付的那一半显存。

---

### 代码坐标

本文机制在 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM)（`v0.6.0`）中的对应位置：

- **FX 写契约与自动稀疏策略**：`pllm/execution/cross_step.py`、`pllm/execution/storage_policy.py`、`pllm/contracts/write_contract.py`
- **单页原地覆写规划与 Rust 页管理**：`pllm/execution/ptts/page_bundle_planning.py`、`pllm/execution/ptts/page_bundle.py`、`pllm/execution/preemption.py`、`rust/pllm_core/src/page_ledger.rs`
- **Triton 原生稀疏内核与异步条目池**：`pllm/kernels/sparse_entry.py`、`pllm/execution/ptts/sparse_entry_pool.py`
- **实测数据**：`doc/reference/measurements.toml`、`doc/examples/08_inplace_ttt.ipynb`

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** When a multi-tenant serving engine hosts stateful models, guarding against mid-step preemption and concurrent readers naturally calls for Copy-on-Write (CoW), keeping a shadow page per active request; yet applying whole-page CoW blindly across an opaque Python step function cuts single-GPU batch concurrency in half. By piercing that black-box abstraction at startup with PyTorch's `FakeTensor` and `torch.fx` to extract each state tensor's actual write footprint and lifetime, GPU state management reduces to two classic systems techniques: compiler register coloring to drop double-buffered shadow pages on contiguous buffers, and a static two-level pointer pool to execute incremental sparse updates inside frozen CUDA Graphs.

</div>

> **Systems & Architecture (13/14 · Deep Dive · Register Coloring & Sparse IO)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/13-register-coloring-and-sparse-io.md)

In standard LLM serving, model weights are read-only and shared: a 4B model occupies roughly 8 GiB of VRAM, hundreds of concurrent requests read that same copy, and only the KV cache grows with sequence length.

Inference-time adaptation algorithms break that assumption—including **Test-Time Training (TTT)**, online episodic memory tables, and per-request **fast weights** that evolve with incoming context. In these workloads, every active request holds its own mutable parameters and updates them continuously during decoding.

To serve these requests concurrently under continuous batching, pLLM manages per-request mutable parameters inside a shared **state pool**. In a multi-tenant runtime, user code cannot simply overwrite GPU buffers in place: a decode step can abort or get preempted mid-way when KV cache fills up (corrupting historical state if partially overwritten), and session snapshots, shared prefixes, or background streams may still reference the previous step's version. For transactional safety, the state pool defaults to **Copy-on-Write (CoW)**: keep the prior physical page untouched, write the new step into a freshly allocated shadow page, and switch the version pointer upon commit.

Running 4B In-Place TTT (4,096 context) on a single 24 GiB RTX 4090 leaves `5.65 GiB` for the state pool after reserving `8.0 GiB` for base weights and `10.35 GiB` for KV cache. Each request's active FP32 fast weights take roughly `0.7 GiB`; reserving an equal CoW shadow page doubles the per-request footprint to `1.4 GiB`, capping concurrency at `bs = 4`.

At first glance, doubling state memory looks like an inherent cost of safe concurrency. Tracing In-Place TTT's actual update semantics, however, shows that whole-page CoW is unnecessary here:

- Fast weights are strictly private to each request, never shared across requests;
- On ordinary decode steps between chunk boundaries, the fast-weight matrix is read-only and never modified;
- Even at chunk boundaries where a gradient step updates `W` (`W_new = W - lr * grad`), once the operator finishes reading the old weights, no lagged step or background stream ever accesses that old version again, and KV eviction recomputes from scratch anyway.

Keeping full shadow pages on standby every step therefore over-insures against conflicts that never arise. Under default CoW at `bs = 4`, `2.83 GiB` of active state plus `2.82 GiB` of shadow pages fill the entire `5.65 GiB` budget (`185.11 tok/s`); eliminating redundant shadow pages drops `bs = 4` state memory to `2.86 GiB` (−49.4%), and reinvesting that freed budget fits `bs = 8` active requests within the same `5.65 GiB` ceiling, raising throughput to **`234.38 tok/s` (4.28× official single-stream)**.

![24 GiB RTX 4090 VRAM breakdown: under CoW bs=4, 4 active plus 4 shadow pages fill 5.65 GiB; removing redundant shadows cuts bs=4 to 2.86 GiB and fits 8 active requests in the same 5.65 GiB](/assets/img/pllm/blog/assets/13-regcolor-fig0.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 1. The Cost of Black-Box Abstraction vs. Piercing the Layer

Generalizing that observation shows that the `2×` memory overhead comes not from safety itself, but from the **opaque boundary between the runtime and the user's time-varying step function**.

Consider a representative example combining three common mutable state patterns: a chunk-updated dense matrix `W`, an append buffer `tail` adding one row per step at valid offset `tail_len` (labeled `len` in diagrams), and a 16,384-row sparse memory table `tbl` updating 2 indexed rows per step:

```python
def step(W: torch.Tensor, tail: torch.Tensor, tail_len: torch.Tensor,
         tbl: torch.Tensor, x: torch.Tensor, idx: torch.Tensor):
    row = tbl.index_select(0, idx)
    out = x @ W + row

    new_row = (row + 0.1 * x).tanh()
    new_tbl = tbl.index_put((idx,), new_row)

    new_tail = tail.clone()
    new_tail[tail_len : tail_len + 1] = x
    return out, (W, new_tail, tail_len + 1, new_tbl)
```

When the runtime treats `step()` as a black box, it has no visibility into per-tensor read/write boundaries—unable to tell that `W` was never written on this step, that `tail` only wrote past `len`, or that `tbl` modified 2 rows rather than all 16,384. Without dataflow visibility, the only sound policy is worst-case whole-page CoW across all three tensors ($$2N$$ memory). Once we pierce that abstraction layer and expose each field's true write footprint, the runtime can route the three tensors automatically to zero-copy reuse, in-place tail append, and sparse incremental updates ($$O(N + \Delta)$$) without asking model authors to write manual in-place mutations like `add_()`.

![Opaque step function forces full 2N CoW clones of all fields, whereas piercing the abstraction routes each field by its exact write footprint](/assets/img/pllm/blog/assets/13-regcolor-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

How do we pierce a user-defined time-varying function cleanly? We do not need to build a custom compiler from scratch—we can pair PyTorch's `FakeTensor` with `torch.fx` to trace the dataflow inside `step()`.

---

## 2. Tracing State Dataflow with `FakeTensor` and `torch.fx`

Standard `register_forward_hook` callbacks only observe `nn.Module` boundaries and miss bare tensor operations such as `x @ W`, `tbl.index_put`, and slice assignments. To capture every primitive tensor operator, startup dispatches `FakeTensor` inputs through `make_fx` via `__torch_dispatch__`:

1. **Symbolic metadata propagation (`FakeTensor`)**: `FakeTensor` carries tensor metadata (`shape`, `dtype`, `device`) without physical storage, running `step()` symbolically on CPU to record the full operator chain via shape inference.
2. **Static Single Assignment (`SSA`) graph**: Everyday Python reuses variable names across mutations (`x = x + 1; x = x * 2`); `make_fx` emits a `torch.fx.Graph` in SSA form where every intermediate result receives a unique node name assigned once (`x1 = x0 + 1; x2 = x1 * 2`), allowing static analysis of how each state input flows to the outputs.

### 2.1 Automatic classification across three state patterns

Tracing `step()` once classifies all three state fields directly from their operator paths without user annotations:

- **`W` (read-only zero-copy)**: Input `%W` is read by `x @ W` and returned directly as an output node without passing through any mutating op, qualifying for zero-copy reuse.
- **`tail` (prefix-preserving append)**: Although the source calls `tail.clone()` before slice-assigning to stay functional, the SSA graph shows writes confined past offset `len` while `[0 : len]` remains untouched, qualifying as tail append.
- **`tbl` (single-axis sparse IO)**: Input `%tbl` flows solely through single-axis `index_select` and bounded `index_put` without touching dense whole-table ops, qualifying for sparse storage.

![FakeTensor symbolic trace building the SSA graph and classifying W as 0-copy, tail as append, and tbl as sparse](/assets/img/pllm/blog/assets/13-fx-1-trace.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.2 Distinguishing sparse-eligible vs. non-sparse implementations

FX Graph analysis cleanly distinguishes sparse-eligible implementations from non-sparse ones and falls back per field when constraints are violated. For example, adding a whole-table reduction `s = tbl.sum()` inside `step()` attaches an `aten.sum` node reading every row of `%tbl`, invalidating the single-axis sparse contract; the verifier downgrades `tbl` alone to conservative CoW while preserving zero-copy on `W` and tail-append on `tail`. Likewise, any whole-tensor dense op (`mm`, `view/reshape`) or unbounded write triggers fallback on that single field without affecting sibling state tensors.

![Adding s = tbl.sum attaches aten.sum to tbl and falls back to CoW on tbl alone while keeping W and tail optimized](/assets/img/pllm/blog/assets/13-fx-2-failclosed.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 3. Materializing Contiguous-Memory Optimizations: Liveness Analysis and Register Coloring

Next, consider how to materialize the optimization cues extracted from the FX graph in the VRAM pool—starting with contiguous buffers (`W` and `tail`) here, followed by indexed sparse tables (`tbl`) in Section 4.

In chunked TTT, even though ordinary decode steps leave `W` read-only, periodic chunk-boundary steps still run a gradient update that rewrites the entire matrix; as long as those update steps require a shadow page, a fixed-capacity state pool must still reserve $$2N$$ memory per active request. Eliminating that shadow reservation is fundamentally a tensor **liveness analysis** problem, which we solve by borrowing **register graph coloring** from compilers:

- **Live range**: the execution interval from when a tensor version is written until its final read completes.
- **Interference graph**: draw an edge between two versions whose live ranges overlap; interfering versions require separate physical slots, whereas non-overlapping versions reuse the same physical slot.

### 3.1 Live-range interference and physical slot reuse

When a workload retains lagged readers or background streams that continue reading `v0` while the main step writes `v1`, the two live ranges overlap, creating an interference edge that requires 2 physical slots. Conversely, in workloads like In-Place TTT—private per-request state, no asynchronous lagged readers, and recompute-on-preemption—`v0`'s live range ends as soon as the forward/gradient op finishes reading it, so `v1` has a disjoint live range and writes directly back into the same physical slot.

![Liveness comparison: overlapping version lifetimes require two physical slots, whereas disjoint lifetimes reuse the same physical slot](/assets/img/pllm/blog/assets/13-color-0-liverange.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Inside a fixed-capacity pool, slot reuse translates directly into batch concurrency. In a 4-slot pool, CoW consumes all 4 slots on just 2 active requests and their shadow pages, blocking additional requests; folding `v1` back onto the existing physical slots frees 2 slots immediately, doubling batch size from `bs = 2` to `bs = 4` in the same VRAM footprint.

![Reclaiming shadow slots in a fixed 4-slot pool doubles concurrency from bs=2 to bs=4](/assets/img/pllm/blog/assets/13-color-1-batch.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

With shadow pages removed, mid-step aborts and external snapshots are handled differently for append buffers (`tail`) versus full-matrix overwrites (`W`).

### 3.2 Append buffer `tail`: `.clone()` elision, offset rollback, and shared-page forking

In Section 1's functional code (`new_tail = tail.clone(); new_tail[tail_len : tail_len + 1] = x`), once FX identifies tail-append semantics and the page ledger confirms sole ownership (`ref = 1`), the compiled execution path elides `.clone()` and writes the new slice directly past `committed_len` on the existing page.

Rolling back an aborted append requires zero page copies because visibility is governed solely by the `committed_len` offset: a successful step advances `committed_len` from `3` to `4`, whereas a mid-step abort after writing index `4` leaves `committed_len = 4` unchanged. Downstream readers slice `[0 : committed_len]`, leaving uncommitted tail bytes unread until overwritten on retry.

![Sole-owner append page advances committed_len on commit and leaves committed_len unchanged on abort for zero-copy rollback](/assets/img/pllm/blog/assets/13-color-2-abort.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

When external references share the physical page (for instance, a session snapshot or branched conversation prefix raises `ref > 1`), in-place append would mutate shared state; the reference-count guard intercepts the write and forks a private page for the new element while preserving the shared page intact.

![When reference count rises above 1, the sole-owner guard forks a private page automatically](/assets/img/pllm/blog/assets/13-color-3-fork.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.3 Full matrix `W`: single-page overwrite and `Poison-on-Abort`

Full-matrix updates on `W` have no append offset boundary; enabling single-page overwrite (`ExecutionOptions(allow_in_place_overwrite=True)`) overwrites the matrix directly on its physical page. Standard KV preemption already recomputes from scratch; the remaining edge case is a mid-step operator or hardware fault—where absence of a shadow page prevents restoring partially overwritten weights. Here pLLM applies **`Poison-on-Abort`**, marking only the faulted request's slot invalid and reclaiming it in isolation without disturbing healthy requests in the batch.

Measured on a single 24 GiB RTX 4090 (vLLM 0.32.0, CUDA graphs ON, 4B In-Place TTT, prompt 4096, 256 greedy tokens, 2026-12-04):

| Configuration                         | Batch Size   | State Pool VRAM         | Throughput (tok/s) | vs. Official `bs=1` |
| ------------------------------------- | ------------ | ----------------------- | ------------------ | ------------------- |
| Official Hugging Face (single stream) | `bs = 1`     | —                       | `54.79`            | `1.00×`             |
| pLLM v0.6.0 single-request (FP32)     | `bs = 1`     | —                       | `79.45`            | `1.45×`             |
| pLLM v0.6.0 default CoW               | `bs = 4`     | `5.65 GiB`              | `185.11`           | `3.38×`             |
| pLLM v0.6.0 in-place overwrite        | `bs = 4`     | **`2.86 GiB` (−49.4%)** | `178.00`           | `3.25×`             |
| pLLM v0.6.0 in-place overwrite        | `bs = 6`     | **`4.26 GiB`**          | `206.65`           | `3.77×`             |
| pLLM v0.6.0 in-place overwrite        | **`bs = 8`** | **`5.65 GiB`**          | **`234.38`**       | **`4.28×`**         |

With contiguous buffers settled, we turn to the third pattern identified in the FX graph: the 16,384-row sparse table `tbl` updating a handful of indexed rows per step.

---

## 4. Updating Sparse Tables Inside Frozen CUDA Graphs: Triton-Native Sparse IO

Updating 2 rows of a table is trivial in eager scripts using dictionaries or dynamic allocations; the systems challenge comes from running inside **CUDA Graphs**, which production serving engines enable to eliminate per-kernel CPU launch overhead during decoding.

During warmup capture, a CUDA Graph freezes the entire kernel sequence alongside every tensor's virtual base address and fixed batch launch grid, imposing two replay invariants:

1. **Fixed virtual base addresses**: kernels cannot call `cudaMalloc` during replay because newly allocated addresses are absent from the captured graph;
2. **Zero in-graph host synchronization**: the GPU cannot pause mid-replay to query a CPU allocator for free row slots.

### 4.1 Deriving the static two-level pointer pool

Evaluating candidate designs against those two invariants narrows the solution immediately: whole-table CoW preserves fixed addresses at the cost of copying thousands of untouched rows (hundreds-fold bandwidth amplification), while dynamic `cudaMalloc` touches only 2 rows at the cost of changing virtual addresses and invalidating the captured CUDA Graph. Borrowing virtual-memory page-table indirection satisfies both constraints simultaneously: startup allocates two persistent tensors with **fixed base addresses**—an L1 `entry_map` storing 8-byte integer entry IDs and an L2 `slab` storing row payloads. Updating a row writes the new payload into a pre-leased L2 slot and updates one integer ID in `entry_map`, leaving both base addresses untouched (enabled automatically when a sparse table is at least `64 KiB` and updates at most 25% of its rows per step).

![Whole-table CoW amplifies bandwidth and dynamic cudaMalloc breaks fixed CUDA Graph addresses, whereas a static two-level pointer pool satisfies both](/assets/img/pllm/blog/assets/13-sparse-0-why.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 4.2 Single-step execution and `CUDA Event` asynchronous reclamation

Because the CUDA Graph launch grid is fixed across the batch, host-device coordination splits cleanly around graph replay:

- **Pre-replay leasing & in-graph scatter**: Before replay, the host pre-leases spare entry IDs per batch slot from a FIFO free queue up to the static per-step write bound. Inside the captured graph, a Triton `scatter` kernel writes new row payloads into the leased L2 entries and updates the corresponding L1 IDs, leaving shared unmodified rows (such as prefix-branched history entries) untouched; batch slots with no write on the current step pass sentinel `idx = -1` and are masked out in-kernel.
- **Post-replay `16B D2H` & `CUDA Event` reclamation**: After replay, multi-megabyte row payloads remain stationary in VRAM; only the displaced old IDs and unused pre-leased IDs (`16B` for two 8-byte integers) copy back asynchronously via `D2H` alongside a recorded `CUDA Event`. Once that `CUDA Event` semaphore completes and reclaims, the host Rust manager returns those IDs to the FIFO free pool without stalling the GPU stream.

![Single-step sparse write: in-graph Triton scatter updates L2 entries and L1 IDs while skipping -1 sentinels, followed by 16B D2H and CUDA Event async reclamation](/assets/img/pllm/blog/assets/13-sparse-1-step.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 4.3 Duplicate same-step writes and mid-step `abort` rollback

Sustained online serving must also close two lifecycle edge cases:

- **Multiple writes to the same logical row within one step**: If `step()` invokes `index_put` twice on the same index (`#31 → #35 → #38`), logging only the pre-step ID `#31` would leak intermediate entry `#35`. Recording every displaced ID sequentially into `displaced_eids` (`[#31, #35]`) ensures intermediate entries are reclaimed alongside the initial entry.
- **Mid-step `abort`**: If execution aborts prior to commit, the host manager discards the uncommitted L1 map update, restores the pre-step committed ID `#31`, and returns all newly leased entries (`#35`, `#38`) directly to the free pool.

![Logging all displaced IDs across duplicate same-step writes prevents leaks, while mid-step abort restores the prior committed ID and reclaims newly leased slots](/assets/img/pllm/blog/assets/13-sparse-2-edge.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

All two-level indirection and reclamation code is lowered automatically—any state tensor classified as sparse in Section 2 executes standard PyTorch `index_select / index_put` calls against this pool without source changes.

---

## 5. Static Analysis Boundaries and Checking with `pllm.explain`

Static dataflow tracing has explicit boundaries: Python `if` branches conditioned on runtime GPU tensor values cannot be resolved at startup and fall back safely to conservative CoW; likewise, workloads configured with lagged version retention or cross-request shared mutable state retain shadow pages to preserve correctness.

Running `pllm.explain(workload, cfg)` on a local CPU prints the resolved storage policy for every state tensor (auto-sparse pool, single-page in-place overwrite, or conservative CoW) and pinpoints the exact operator or configuration constraint responsible for any fallback.

Copy-on-Write itself was never a flawed design—outside an opaque function boundary, it remains the necessary default for multi-tenant safety. Piercing that boundary at startup with `torch.fx` exposes the time-varying algorithm's own dataflow and liveness invariants, letting compiler register coloring and two-level page tables reclaim the half of state memory previously spent insuring against the unknown.

---

### Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`v0.6.0`):

- **FX write contract & auto-sparse policy**: `pllm/execution/cross_step.py`, `pllm/execution/storage_policy.py`, `pllm/contracts/write_contract.py`
- **Single-page overwrite planner & Rust page ledger**: `pllm/execution/ptts/page_bundle_planning.py`, `pllm/execution/ptts/page_bundle.py`, `pllm/execution/preemption.py`, `rust/pllm_core/src/page_ledger.rs`
- **Triton native sparse kernels & async entry pool**: `pllm/kernels/sparse_entry.py`, `pllm/execution/ptts/sparse_entry_pool.py`
- **Benchmarks**: `doc/reference/measurements.toml`, `doc/examples/08_inplace_ttt.ipynb`

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
