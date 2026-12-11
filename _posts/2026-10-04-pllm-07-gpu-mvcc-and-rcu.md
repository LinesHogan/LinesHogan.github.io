---
layout: post
title: "在 GPU 显存中实现无锁 MVCC 与异步 RCU：固定基址字段池、写时重定向与事件宽限期回收"
title_en: "Lock-Free MVCC and Asynchronous RCU in GPU Memory: Fixed-Base Field Pools, Redirect-on-Write, and Event Grace-Period Reclamation"
date: 2026-10-04 12:23:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "拆解显存多版本状态层的核心机制：融合写时重定向省掉 AdamW 预拷贝并削减 30% 动量显存、用无锁代次表消除 ABA 悬空槽、靠 ready/reuse 两级非阻塞 wait_event 与 abort() 栅栏实现零冗余页回收、跨进程 CUDA IPC 远端凭证隔离、以及集合交集划定 KV 抢占回滚边界（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "Companion post #11 distilled stateful inference workloads into PTTS's three abstract primitives; turning that abstraction into a production GPU runtime is a concurrency engineering problem (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 7
pllm_code: "#07"
pllm_badge_zh: "极客拆解 · 显存并发状态"
pllm_badge_en: "Deep Dive · GPU MVCC & RCU"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="在 GPU 显存中实现无锁 MVCC 与异步 RCU：固定基址字段池、写时重定向与事件宽限期回收" data-title-en="Lock-Free MVCC and Asynchronous RCU in GPU Memory: Fixed-Base Field Pools, Redirect-on-Write, and Event Grace-Period Reclamation" data-desc-zh="拆解显存多版本状态层的核心机制：融合写时重定向省掉 AdamW 预拷贝并削减 30% 动量显存、用无锁代次表消除 ABA 悬空槽、靠 ready/reuse 两级非阻塞 wait_event 与 abort() 栅栏实现零冗余页回收、跨进程 CUDA IPC 远端凭证隔离、以及集合交集划定 KV 抢占回滚边界（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="Companion post #11 distilled stateful inference workloads into PTTS's three abstract primitives; turning that abstraction into a production GPU runtime is a concurrency engineering problem (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-10-04" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 上篇 [#11](/blog/2026/pllm-11-ptts-beyond-paged-attention/) 将多种有状态推理算法收敛为 PTTS 的三项原语，而决定它能否落地的核心在于 GPU 并发实现。在 `continuous batching` 中沿用原地覆写（`param.add_()`），会把历史快照、活跃读取与在途写入折叠到同一物理地址。若改为在主机侧加锁或调用 `event.synchronize()`，又会把异步 GPU 流水线拉回串行。将 MVCC 与 RCU 迁入固定基址字段池——用写时重定向发布版本根，配合无锁代次账本与两级 `CUDA Event` 回收——可在零主机同步、零冗余页下隔离并发读写。在 `Qwen2.5-7B`、128 并发秩 4 在线更新下，状态池仅占 `110 MiB` 显存，吞吐维持基线的 `97.4%`。

</div>

> **系统与架构专栏（7/14 · 极客拆解 · 显存并发状态）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/07-gpu-mvcc-and-rcu.md)

在上篇 [#11](/blog/2026/pllm-11-ptts-beyond-paged-attention/) 中，我们将激活探针、在线引导与测试时适应收敛到了 PTTS 的三项抽象原语。把这套抽象真正落进 `continuous batching` 的 GPU 运行时——不触发主机同步、不破坏冻结的 CUDA Graph、也不在抢占重算时破坏状态一致性——才是底层并发工程的起点。

在单请求研究脚本里，在线更新参数并不是并发问题。把可变张量塞进字典 `states[req_id]`，每步算完梯度直接调 `param.add_(delta)` 原地覆写，请求结束删掉条目即可。

一旦把这种写法放进生产级 `continuous batching` 引擎，原地覆写会同时打破四条运行时不变量：

1. **CUDA Graph 基址固化**：静态图在捕获阶段就把算子访问的虚拟基址写死了。字典里按请求动态分配的张量，根本进不了已捕获的解码图。
2. **主旁双流读撕裂**：为避免反向求导与 `AdamW` 阻塞下一步解码，训练通常放在旁路流（`side` stream）上与主干前向流（`main` stream）并发执行。两流共用同一物理槽位原地改写，主流就会读到写了一半的权重；若加互斥锁，双流又会退回串行。
3. **流式请求热更新漂移**：活跃请求正在通过 SSE 流式输出时，外部热更新若原地覆写共享引导向量，生成分布会在句中突然跳变。
4. **KV 抢占重算失真**：显存满载时，调度器可能在第 50 步驱逐某条请求的 KV Cache，稍后从第 0 个词重新预填充。原地更新早已抹掉了第 0 步的初始权重，拿第 50 步的权重重算第 0 步的 K/V，上下文轨迹就会偏离驱逐前的状态。

如果把这四个故障当成独立问题分别打补丁——静态缓冲给图捕获、乒乓双缓冲给双流、阻塞队列给热更新、单独克隆给抢占——各子系统的生命周期很快就会互相打架。

往底层看，它们其实是同一个矛盾：**异步执行时间线的任意时刻，不同读取端需要看到同一逻辑状态在不同时间点的快照**。原地修改抹去了时间维度，把历史基线、当前已提交版与在途写入压缩到了同一物理地址。

CPU 系统软件早就有成熟解法：数据库的**多版本并发控制（MVCC）**与操作系统内核的 **RCU（Read-Copy-Update）**。版本一旦发布便不可修改；写入端申请新槽写出新值，再原子切换版本根；旧槽等所有并发读取端退出**宽限期（Grace Period）**后再回收。把 MVCC 与 RCU 搬上基址冻结、多流异步交错且支持跨进程共享显存的 GPU，需要逐一解决五个具体工程问题。

---

## 一、固定基址字段池：写时重定向与选择性历史钉住

如上篇 [#11](/blog/2026/pllm-11-ptts-beyond-paged-attention/) 所述，PTTS 在启动期按字段分配基地址恒定的连续张量 `pool[capacity, *field_shape]`。第 0 维的索引 `slot_id` 就是一页完整字段槽位，一个状态版本根（`VersionRoot`）在物理上仅是一组整数槽号元组。

### 1.1 字段级零拷贝共享与写时重定向（Redirect-on-Write）

选定整字段粒度后，最直觉的 MVCC 写法是写时拷贝（CoW）：先把旧槽数据完整拷进新槽，再在新槽上原地运行优化器。但这套做法每次更新都要多付一次整页 HBM 读写往返。

把版本根按字段拆开后，两类拷贝都可以省掉。第一，当步未改写的字段（如只更新 `weight` 时的 `bias`）在新版本根中直接沿用原 `slot_id`，只递增持有计数，实现零拷贝共享。第二，对于 `AdamW` 这类全量覆写参数与动量的算子，融合分页 `AdamW` 内核直接从路由表指定的源槽 `sources[#0]` 读入寄存器，算完一步更新后直接写出到新槽 `dest[#3]`。这就是**写时重定向（Redirect-on-Write）**：彻底省去更新前的整页预拷贝，仅局部改写少数行的算子才显式声明预拷贝。

![固定基址字段池在版本演进时对未改写 bias 零拷贝共享，并通过分页 AdamW 将源槽 0 更新后直接重定向写入目标槽 3](/assets/img/pllm/blog/assets/07-mvcc-cow.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 1.2 选择性历史钉住：削减 30% 优化器动量显存

接下来马上会遇到显存膨胀问题。一份由 `AdamW` 驱动的可变参数包含 4 个字段：参数 `weight`、步数 `step`、一阶动量 `exp_avg` 与二阶动量 `exp_avg_sq`。如果对这 4 个字段一视同仁地保留多步历史快照，优化器动量会迅速吃掉大量显存。

观察各读取端的真实访问模式，存在明确的不对称。主干前向流只读 `weight`，KV 抢占回滚也只需要恢复初始版本 `v0` 的 `weight`。没有任何外部读取端需要回看历史步的优化器动量；动量字段只由旁路训练流自己以零滞后（`lag = 0`）紧接最新版迭代。

槽位账本因此为每个字段维护布尔掩码 `pinned`。历史快照钉住凭证（Pin）只保留参数字段，三个优化器字段在更新后立即释放旧槽。无论跨步滞后窗口开多大，`AdamW` 的三个辅助字段在每条请求谱系上始终封顶为 **2 槽**（1 读 + 1 写），状态池总显存随之下降约 **30%**。

![选择性历史钉住对参数字段保留完整滞后窗口版本，将未钉住的优化器动量字段限制在最多 2 个物理槽](/assets/img/pllm/blog/assets/07-mvcc-pin-mask.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 二、控制面与数据面分离：无锁代次账本与 ABA 校验

物理池布局定下来之后，下一个瓶颈出在主机侧记账。小模型解码一步往往只有几毫秒；如果用 Python 对象和线程互斥锁维护几百个槽位的引用计数，CPU 调度开销很快会拖慢整批吞吐。

运行时为此严格切分**控制面与数据面**。Python 层只持有底层的 GPU 资源句柄（字段池张量与 `torch.cuda.Event` 对象池）。所有槽位所有权与生命周期元数据，全部收归单线程无锁的 Rust 平坦数组账本。绑定类型禁止跨线程共享以省去全部互斥锁，批量数组扫描期间同时释放 Python GIL：

```rust
pub(crate) struct Pool {
    pub width: usize,
    pub capacities: Vec<usize>,
    offsets: Vec<usize>,
    holders: Vec<i64>,            // 逻辑持有计数（历史钉住 + 最新版本根 + 在途写入）
    generations: Vec<i64>,        // 分配代次：每次 holders 归零回收时自增 1
    fences: Vec<(i64, Vec<bool>)> // 硬件宽限期栅栏：(未完成 Event ID, 保护槽位位图)
}
```

仅靠 `holders` 引用计数还不够，账本里额外维护了一组 `generations`（分配代次）数组，专门在池层拦截 **ABA 悬空槽别名缺陷**。假设上层某处代码因生命周期漏洞，在槽位释放后仍捏着过期句柄 `PageSlot(slot=3, gen=12)`。在此期间，3 号物理槽的 `holders` 归零并被重新分配给了活跃租户请求 B。

如果没有代次校验，旧句柄再次索引 `slot=3` 不会触发任何越界报错，而是静默读写请求 B 的私有权重。引入代次后，每当 `holders` 归零就执行 `generations[index] += 1`。所有张量视图入口强制断言 `holders >= 1 && generations == gen`，过期句柄一解引用便立刻快速失败（fail-fast），阻断跨租户污染。

回收阶段还配合了惰性收据清理策略。只要空闲槽位充足，已完成的释放收据就留在队列里，不必每步轮询事件状态；仅当空闲容量吃紧时才集中清扫。在 128 并发实测中，单步 `prepare_transition` 约耗时 **`181 µs`**，`publish` 约 **`82 µs`**，`release` 约 **`58 µs`**。

---

## 三、异步 GPU 上的 RCU 宽限期：两级非阻塞回收与边界栅栏

在纯 CPU 内存里，逻辑持有计数 `holders == 0` 意味着槽位可以立刻覆写。但在异步执行的 GPU 上，主机把 `holders` 减到 `0`，只代表 CPU 已经把内核排进了 CUDA Stream 队列；设备端内核此刻很可能还在读写这块物理槽。如果在每次复用前调用 `event.synchronize()` 阻塞主机，CPU 算子发射流水线就会反复停顿。

### 3.1 两级非阻塞分配（`ready` 与 `reuse`）

为了在不阻塞 CPU 的前提下保住跨流内存安全，分配器在扫描 `holders == 0` 的逻辑空闲槽时，对照未完成事件的 `fences` 位图执行**两级非阻塞分发**：

- **第一优先级（`ready` 槽）**：`holders == 0` 且不在任何未完成 `CUDA Event` 的 `fences` 位图中。设备端过往访问已经彻底结束，分配器直接返回槽号，CPU 与 GPU 流都无需等待。
- **第二优先级（`reuse` 槽）**：`holders == 0`，但仍挂在旧流的未完成事件（如 `Event #42`）位图上。分配器同样立即返回槽号，不在主机侧同步，同时附带依赖 `waits = [Event #42]`。写入流发射新内核前，只在设备端插入 `writer_stream.wait_event(event_42)`。

这一交接机制确立了一条紧致的容量性质：**状态池显存预算无需为 GPU 队列中尚未跑完的在途内核预留任何冗余页**。槽位在逻辑释放当拍即可重分，跨流先后顺序完全由 GPU 硬件队列内的事件栅栏兜底。

![两级非阻塞回收优先直发已空闲的 ready 槽，对在途退场的 reuse 槽通过设备端 wait_event 排序以实现主机零阻塞](/assets/img/pllm/blog/assets/07-rcu-grace.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.2 中途 `abort` 栅栏与跨进程 `CUDA IPC` 回收

零冗余复用要在所有异常与跨进程边界下成立，前提是每条碰过物理槽的异步路径，在交还逻辑引用前都必须闭合对应的宽限期栅栏。

第一处常见漏洞是**中途取消写入（`abort`）**。某步状态更新可能因算子异常或条件未命中而中途作废。此时 `abort(token)` 仍须与 `publish(token)` 一样，在 `token.stream` 上记录 `CUDA Event` 并登记到 `fences`。两者唯一区别是 `abort` 会将元数据标为 `aborted = True`，不对外发布新版本根。原因很直接：主机决定中止的前一微秒，旁路流上可能已有写入内核进入硬件队列。不加事件栅栏就放回空闲池，下一条领到该槽的请求就会与还没跑完的作废内核撞车。同理，每条新绑定的 CUDA Stream 都要对底层池张量调一次 `tensor.record_stream(stream)`，避免引擎异步销毁时 PyTorch 缓存分配器提前收回显存。

第二处边界是**跨进程 `CUDA IPC` 零拷贝借用**。在多进程特征与视频摄取流水线里，上游进程常通过 `CudaIpcStorage` 把只读钉住页零拷贝导出给推理子进程。这时本地流上的 `CUDA Event` 完成，并不代表远端操作系统进程已经读完。因此，带有跨进程借用记录的 `release_pin` 会把收据挂入 `pending_releases`，必须同时收齐本地事件与所有远端进程流同步后的管道 `ACK` 才放行槽位。一旦远端进程崩溃断连未能回传 `ACK`，账本将永久隔离涉事物理槽并报错停机，绝不强行覆写仍被外部映射的显存。

---

## 四、双流滞后流水线（`publish_lag`）与无死锁容量上界

物理槽位做到无阻塞回收后，还需要在双流调度上拆掉主旁流之间的串行等待，并算出精确的无死锁容量上界。

在线训练的损失函数要等第 $$n$$ 步末尾采样出新词（`token.commit`）才能在旁路流启动；而同一时刻，主干推理流已经踏入第 $$n+1$$ 步的前向计算。如果强行要求零滞后可见（`publish_lag = 0`），即第 $$n+1$$ 步前向必须读到第 $$n$$ 步刚训完的参数，主流就只能干等旁路流跑完反向传播与优化器，双流重新退化为串行。

放开一步可见性滞后（默认 `publish_lag = 1`），两条硬件流就能彻底解耦。第 $$n+1$$ 步主流无锁读取步边界已就绪的 `v1`，第 $$n+2$$ 步再读取旁路流刚发布的 `v2`。与此同时，旁路训练流始终按 `(latest, 0)` 零滞后读取自己产出的最新版（`v1 → v2 → v3`），连续迭代而不丢任何一步梯度。

![publish_lag=1 双流时间线：主流连续无等待推进前向读取，旁路流在采样后并发链式更新参数](/assets/img/pllm/blog/assets/07-mvcc-dual-stream.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

在满并发持续运行下，保证状态池永不死锁或耗尽的物理槽容量由以下精确上界给出：

$$\text{每请求参数字段槽位数} = (1 + H + W) \times N_{\text{max\_seqs}}$$

式子里的三项各司其职：

- **`1`**：当前前向步正在钉住读取的版本。
- **`H`**：滞后窗口保留的历史版本数，等于 `publish_lag`。因为这 `H` 份保留版中最新的一份恰为当前最新发布根，发布根无需再额外加 `1`；退场请求留下的滞后槽，也能与刚入场尚无历史的新请求直接共享配额。
- **`W`**（取值 `0` 或 `1`）：旁路流正在后台写入的私有槽。

还有一类共享 `InstanceState`，既允许请求准入时钉住快照，又支持后台随时 `import_state` 热更新。最坏情况下，场上每条在途请求各持有不同历史快照，总容量上界恰为 $$1 + H + 1 + N_{\text{max\_seqs}}$$。

---

## 五、KV 抢占因果边界与整字段池的适用边界

当显存吃紧时，调度器可能在第 50 步驱逐某条请求的 KV Cache，稍后从第 0 个词重算预填充。此时状态管理器必须静态判定：该请求的可变状态是保留现有进度（`keep`），还是回滚到准入初始版 `v0`（`reset`）？

### 5.1 基于集合交集的抢占回滚判定（`keep` 与 `reset`）

这一策略由状态绑定点集合与计算图改写集合之间的交集静态决定：

```python
applied = {b.resource for b in (*spec.overlay_bindings, *spec.activation_bindings)}
custom = any(not rewrite.patch for rewrite in sites)
return "reset" if (applied & _rewritten(graph)) or custom or probe.custom_attention or adaptive else "keep"
```

判定准则只看一条因果边界：**该状态是否会改变主干模型的 K/V 缓存**。

- **不改变主干层 K/V（`keep`）**：例如仅旁路读取隐藏层、在末尾引导采样分布的在线蒸馏。重算前 50 个词得到的主干 K/V 与驱逐前保持一致，已训练 50 步的旁路权重无需丢弃，只需用词位置水位线（frontier）跳过重算区间，避免重复训练。
- **在线改写且作用于主干层（`reset`）**：若 `applied & _rewritten(graph)` 非空，第 10 步的 K/V 由当时的 `v10` 算出，拿 `v50` 重算会改变历史轨迹。运行时在请求准入时钉住初始版本 `v0`，抢占发生时将版本根重置回 `v0` 随序列重演。
- **作用于模型内部但运行期未改写（属于 `applied` 但不属于 `_rewritten` → `keep`）**：例如准入前经 `StateImport` 导入、生成期间不再修改的静态适配器。两集合交集为空，策略仍判定为 `keep`，省去无谓回滚。

### 5.2 精度规则、实测吞吐与整字段池的边界

在数值稳定性上，运行时默认将跨块递推累加器与优化器更新参数提升为 `float32`。在 32k 词长、64 词分块的跨块递推基准中，`float32` 相对误差为 $$3.7 \times 10^{-4}$$，而 `bfloat16` 达到 $$1.4 \times 10^{-1}$$，相差近三个数量级。

在 `Qwen2.5-7B`、128 并发下运行秩 4 的每请求在线 `AdamW` 更新，采用 `publish_lag = 1`（384 个参数槽与 256 个动量槽）。整座状态池仅占 **`110 MiB`** 显存，端到端解码吞吐维持无状态基线的 **`97.4%`**。

不过，启动期静态预留整字段池也有清晰的物理边界。当单请求状态放大到 4B 模型的 6 层全秩 `[2560, 9728]` 快权重时，4 并发预留 8 份版本根就要占去 **`5.6 GiB`**。面对上万行的稀疏记忆表，每步只改 2 行也会带来整字段写放大。此外，若外部 `import_state` 热更新速率持续超过慢请求排空快照的速率，状态池会主动抛出非阻塞 `WindowBackpressure` 异常，而非强行覆写。

针对前两项大状态瓶颈，后续 `v0.6.0` 编译层引入了两条专门化降级路径。其一面向 `reset` 抢占下的请求私有稠密块更新（如 4B In-Place TTT）。开启 `ExecutionOptions(allow_in_place_overwrite=True)` 后，运行时以 `Poison-on-Abort` 替代影子页回滚，将槽位预留从 $$2N$$ 压至 $$N$$。实测 `bs = 4` 的状态池显存从 `5.65 GiB` 降至 `2.86 GiB`，同等 `5.65 GiB` 预算可支持 `bs = 8` 达到 `234.38 tok/s`。其二面向单轴稀疏行更新，自动降级为 GPU 原生静态两级指针池 `SparseEntryPool`，从根源消除整字段写放大。

---

## 代码坐标

上述机制在 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) 中的对应实现位置：

- **Rust 无锁代次槽位账本与版本页管理**：`rust/pllm_core/src/slot_ledger.rs`、`rust/pllm_core/src/page_ledger.rs`
- **固定基址字段池、写时重定向与 `CUDA Event` / `CUDA IPC` 异步过渡**：`pllm/execution/ptts/page_bundle.py`、`pllm/execution/ptts/page_bundle_planning.py`
- **KV 抢占 `keep` / `reset` 因果边界判定**：`pllm/execution/preemption.py`
- **`v0.6.0` 静态两级稀疏条目池与单页覆写扩展**：`pllm/execution/ptts/sparse_entry_pool.py`、`pllm/kernels/sparse_entry.py`

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Companion post [#11](/blog/2026/pllm-11-ptts-beyond-paged-attention/) distilled stateful inference workloads into PTTS's three abstract primitives; turning that abstraction into a production GPU runtime is a concurrency engineering problem. Carrying in-place mutations (`param.add_()`) into continuous batching collapses historical snapshots, active reads, and in-flight writes onto one physical address, whereas host mutexes or `event.synchronize()` serialize asynchronous GPU streams. Bringing database MVCC and kernel RCU into fixed-base field pools—publishing immutable version roots via fused Redirect-on-Write, backed by a lock-free generation ledger and two-tier `CUDA Event` grace-period reclamation—isolates concurrent readers with zero host synchronization and zero extra slack pages. On `Qwen2.5-7B` at 128-way concurrency, rank-4 online updates consume `110 MiB` of state-pool VRAM while sustaining `97.4%` of stateless throughput.

</div>

> **Systems & Architecture (7/14 · Deep Dive · GPU MVCC & RCU)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/07-gpu-mvcc-and-rcu.md)

In companion post [#11](/blog/2026/pllm-11-ptts-beyond-paged-attention/), we distilled activation probes, live steering, and test-time adaptation into PTTS's three orthogonal primitives. Turning that abstraction into a real GPU runtime under continuous batching—without host synchronization, without breaking frozen CUDA Graphs, and without corrupting state across KV preemption—is where the concurrency engineering begins.

In a single-request research script, online parameter updates are not a concurrency problem. You keep mutable tensors in `states[req_id]`, run `param.add_(delta)` in place after each step, and delete the entry when decoding ends.

Move that pattern into a production continuous batching engine, and in-place mutation breaks four runtime invariants at once:

1. **Frozen CUDA Graph virtual base addresses**: CUDA Graph warmup freezes the raw virtual addresses accessed by captured kernels. Dynamically allocated per-request dictionary tensors cannot enter captured decode loops.
2. **Main/side CUDA Stream torn reads**: Overlapping backward passes and `AdamW` updates with the next decode step requires running training on a `side` stream concurrently with the `main` forward stream. Mutating a shared slot in place exposes half-written weights to the forward kernel; adding a mutex serializes both streams.
3. **Mid-stream hot-reload drift**: If an operator overwrites a shared steering vector in place while an SSE request is mid-response, the output distribution shifts abruptly mid-sentence.
4. **Corrupted KV preemption replays**: Under KV pressure, the scheduler may evict a request at step 50 and later re-prefill it from token 0. In-place updates have already overwritten step 0's initial weights, so recomputing token 0 under step-50 weights diverges from the pre-eviction trajectory.

Patching these four failures separately—static buffers for graphs, ping-pong buffers for dual streams, blocking queues for hot reloads, and backup clones for preemption—yields coupled ad-hoc state machines that conflict under load.

Beneath the surface, all four stem from one root conflict: **at any instant along an asynchronous timeline, concurrent readers need distinct point-in-time snapshots of the same logical state**. In-place mutation erases the time dimension, collapsing historical baselines, committed reads, and in-flight writes onto one physical address.

CPU systems software solved this decades ago with database **Multi-Version Concurrency Control (MVCC)** and OS kernel **RCU (Read-Copy-Update)**. Published versions are immutable; writers allocate fresh slots and atomically swing a version root; retired slots wait out a **Grace Period** until all concurrent readers finish. Porting MVCC and RCU onto an asynchronous GPU with frozen CUDA Graphs and cross-process IPC requires solving five concrete engineering problems.

---

## 1. Fixed-Base Field Pools: Redirect-on-Write and Selective Historical Pinning

As introduced in [#11](/blog/2026/pllm-11-ptts-beyond-paged-attention/), PTTS allocates one persistent contiguous tensor `pool[capacity, *field_shape]` per state field at startup, keeping virtual base addresses constant for CUDA Graphs. Each axis-0 index `slot_id` is one whole-field page, and a **`VersionRoot`** is physically just a tuple of integer slot IDs across fields.

### 1.1 Zero-copy field sharing and fused Redirect-on-Write

With whole-field slots in place, the naive MVCC update is Copy-on-Write (CoW): copy the old slot into a fresh slot, then mutate the fresh slot in place. That pays an extra full-page HBM read/write round-trip on every single update.

Factoring version roots per field removes redundant copies in two ways. First, untouched fields (such as `bias` during a `weight`-only update) keep their existing `slot_id` in the new `VersionRoot` and increment their holder count, sharing storage zero-copy. Second, for full-tensor writers like `AdamW`, a fused paged `AdamW` kernel loads old weights and moments directly from `sources[#0]` into registers and writes updated values straight to leased `dest[#3]`. This **Redirect-on-Write** eliminates the pre-copy HBM round-trip; only partial-row writers opt into explicit pre-copy.

![Fixed-base field pools sharing untouched bias zero-copy while paged AdamW redirects updates from source slot 0 straight to destination slot 3](/assets/img/pllm/blog/assets/07-mvcc-cow.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 1.2 Selective historical pinning: cutting 30% of optimizer momentum VRAM

Memory pressure appears immediately if every field retains multi-step history uniformly. One `AdamW`-trained parameter carries four fields: `weight`, `step`, `exp_avg`, and `exp_avg_sq`. Pinning all four across the lag window wastes substantial VRAM on optimizer state.

Inspecting actual readers reveals a sharp asymmetry. Main-stream forward inference only reads `weight`, and KV preemption rollback only restores initial version `v0`'s `weight`. No external reader ever inspects historical optimizer moments; the side-stream trainer consumes them strictly at zero lag (`lag = 0`) from the latest version.

The ledger therefore tracks a per-field boolean mask `pinned`. Historical snapshot pins retain only parameter fields, releasing old optimizer slots immediately after each update. Regardless of how wide the cross-step lag window grows, all three `AdamW` auxiliary fields stay capped at **2 slots** per request lineage (1 read + 1 write), cutting state-pool VRAM by roughly **30%**.

![Selective historical pinning retains parameter versions across the lag window while capping unpinned optimizer momentum fields at 2 physical slots](/assets/img/pllm/blog/assets/07-mvcc-pin-mask.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 2. Control/Data Plane Split: Lock-Free Generation Ledger and ABA Detection

With physical pools fixed, host-side bookkeeping becomes the next bottleneck. Small-model decode steps finish in a few milliseconds; tracking hundreds of slot reference counts through Python objects and thread mutexes quickly caps batch throughput.

The runtime therefore enforces a strict **control-plane / data-plane split**. Python holds only heavyweight GPU handles (field pool tensors and a `torch.cuda.Event` pool). All ownership and lifecycle metadata live in a single-threaded, lock-free Rust flat-array ledger—marked unsendable across threads to eliminate mutexes altogether while releasing Python's GIL during batch scans:

```rust
pub(crate) struct Pool {
    pub width: usize,
    pub capacities: Vec<usize>,
    offsets: Vec<usize>,
    holders: Vec<i64>,            // Logical refcount (historical pins + latest root + active write)
    generations: Vec<i64>,        // Allocation generation: increments whenever holders drops to 0
    fences: Vec<(i64, Vec<bool>)> // Hardware grace periods: (uncompleted Event ID, guarded slot bitmap)
}
```

Reference counts alone are not enough. The ledger maintains a parallel `generations` array to catch **ABA stale-slot aliasing** at the pool boundary. Suppose a lifetime bug leaves upper-layer code holding an expired handle `PageSlot(slot=3, gen=12)` after release; meanwhile slot `3` reaches `holders == 0` and gets reassigned to active tenant request B.

Without generation tags, dereferencing `slot=3` succeeds without any bounds error, silently reading or corrupting request B's private weights. By incrementing `generations[index] += 1` whenever `holders` drops to zero and asserting `holders >= 1 && generations == gen` at every tensor-view entry, stale handles fail fast before touching another tenant's data.

Paired with lazy receipt sweeping—leaving completed release receipts queued instead of polling events every step, and sweeping only when free slots run low—128-way concurrent bookkeeping takes **`181 µs`** for `prepare_transition`, **`82 µs`** for `publish`, and **`58 µs`** for `release`.

---

## 3. RCU Grace Periods on Asynchronous GPUs: Two-Tier Reclamation and Boundary Fences

In CPU memory, `holders == 0` means the slot can be overwritten immediately. On an asynchronous GPU, dropping `holders` to `0` on the host only means the CPU finished enqueuing stream commands; device kernels may still be touching that physical slot. Calling `event.synchronize()` on the host before every reuse stalls the CPU launch pipeline.

### 3.1 Two-tier non-blocking allocation (`ready` vs. `reuse`)

To reclaim slots safely without stalling the host, the allocator scans logically free slots (`holders == 0`) against active `fences` bitmaps in **two non-blocking tiers**:

- **Tier 1 (`ready` slots)**: `holders == 0` and absent from every uncompleted `CUDA Event` bitmap in `fences`. Prior GPU kernels have finished; the allocator returns the slot immediately with zero CPU or GPU wait.
- **Tier 2 (`reuse` slots)**: `holders == 0`, but still guarded by an uncompleted `CUDA Event` (such as `Event #42` on an earlier stream). The allocator still returns the slot immediately without host blocking, attaching `waits = [Event #42]`. The writer stream simply enqueues a device-side `writer_stream.wait_event(event_42)` ahead of its write kernel.

This handoff yields a tight capacity invariant: **the state-pool budget reserves zero extra slack pages for in-flight GPU kernels**. Slots become reallocatable the instant logical ownership ends, while hardware event fences enforce cross-stream ordering on device.

![Two-tier non-blocking reclamation handing out idle ready slots directly and ordering in-flight reuse slots via device-side wait_event with zero host synchronization](/assets/img/pllm/blog/assets/07-rcu-grace.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.2 Mid-step `abort` fences and cross-process `CUDA IPC` reclamation

Zero-slack reuse stays sound across failure and process boundaries only if every asynchronous path closes its hardware grace-period fence before releasing logical ownership.

The first subtle hazard is **mid-step `abort(token)`**. A state transition may abort due to an operator error or a false runtime predicate. Even then, `abort(token)` must record a `CUDA Event` on `token.stream` and register it in `fences`, differing from `publish(token)` solely in setting `aborted = True` so the new version root stays unpublished. Microseconds before the host aborts, write kernels may already sit in `token.stream`'s hardware queue; returning the slot unfenced would race still-running aborted writes against the next tenant. Likewise, every newly bound CUDA Stream invokes `tensor.record_stream(stream)` on backing pool tensors so asynchronous teardown never lets PyTorch's caching allocator free HBM prematurely.

The second boundary is **cross-process `CUDA IPC` zero-copy borrowing**. In multi-process ingestion pipelines, an upstream process exports read-only pinned pages over `CudaIpcStorage` to an inference worker. Local stream completion gives no guarantee that the remote OS process has finished reading. `release_pin` therefore parks the receipt in `pending_releases` until both the local `CUDA Event` and stream-synchronized pipe `ACK`s from all remote borrowers arrive. If a remote peer crashes or disconnects without returning an `ACK`, the ledger permanently quarantines those slots and fail-stops rather than overwriting live IPC-mapped HBM.

---

## 4. Dual-Stream Lagged Pipelining (`publish_lag`) and Deadlock-Free Capacity Bounds

With non-blocking reclamation solved, pipeline scheduling must decouple main-stream decoding from side-stream updates and establish an exact deadlock-free capacity bound.

Online loss computation on the side stream cannot start until step $$n$$ commits its sampled token (`token.commit`), right as the main stream enters step $$n+1$$'s forward pass. Enforcing zero visibility lag (`publish_lag = 0`) forces step $$n+1$$ forward to wait for step $$n$$'s backward and optimizer kernels, serializing both streams.

Allowing a one-step visibility lag (default `publish_lag = 1`) decouples both streams lock-free. Step $$n+1$$ forward reads `v1` committed at the step boundary, and step $$n+2$$ forward reads `v2`. Meanwhile, the side-stream trainer reads `(latest, 0)` to chain `v1 → v2 → v3` back-to-back without dropping a single gradient step.

![Dual-stream publish_lag=1 timeline running main-stream forward steps back-to-back while overlapping side-stream chained parameter updates](/assets/img/pllm/blog/assets/07-mvcc-dual-stream.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

At peak concurrency, the exact physical slot budget guaranteeing zero deadlocks or exhaustion is:

$$\text{Per-request parameter slots} = (1 + H + W) \times N_{\text{max\_seqs}}$$

Each term maps to one lifecycle role:

- **`1`**: The version pinned by the active forward step.
- **`H`**: The lagged retention window (`H = publish_lag`). Because the newest slot among these `H` versions is already the latest published root, the published root needs no extra `+1`; retiring requests also share lag quota with newly admitted requests that have no prior history yet.
- **`W`** (`0` or `1`): The private in-flight write slot on the side stream.

For live-updatable shared `InstanceState` pinned at request admission, the worst case has every active request holding a distinct historical `import_state` snapshot, bounding total slots at $$1 + H + 1 + N_{\text{max\_seqs}}$$.

---

## 5. Causal KV Preemption Boundaries and Scaling Limits

When KV pressure forces the scheduler to evict a request at step 50 and later re-prefill from token 0, the state manager must decide statically whether to preserve evolved parameters (`keep`) or rewind to admission snapshot `v0` (`reset`).

### 5.1 Preemption rollback resolution via set intersection (`keep` vs. `reset`)

Five lines of static set intersection between model-applied state bindings and graph-rewritten resources define the exact rule:

```python
applied = {b.resource for b in (*spec.overlay_bindings, *spec.activation_bindings)}
custom = any(not rewrite.patch for rewrite in sites)
return "reset" if (applied & _rewritten(graph)) or custom or probe.custom_attention or adaptive else "keep"
```

The criterion tracks one causal boundary: **whether the state alters trunk K/V activations**.

- **Never alters trunk K/V (`keep`)**: Workloads like side-stream online distillation read hidden states and steer only final logits. Re-prefilling the first 50 tokens reproduces the exact same trunk K/V activations, so 50 steps of learned weights remain valid while a token-position frontier filters replayed tokens to avoid duplicate training.
- **Mutated online and applied inside trunk layers (`applied & _rewritten(graph)` non-empty → `reset`)**: Token 10's K/V activations were computed under `v10`; replaying tokens 0..50 under `v50` would shift historical K/V. The runtime pins `v0` at admission and rewinds the version root to `v0` upon eviction so state re-evolves deterministically.
- **In-model static imported state (`in applied`, `not in _rewritten` → `keep`)**: An adapter imported via `StateImport` before admission and never rewritten during decoding yields an empty intersection, resolving to `keep` without unnecessary rollback.

### 5.2 Precision rules, measured throughput, and boundaries of whole-field pools

For numerical stability across long contexts, cross-chunk recurrence accumulators and optimizer-updated parameters promote automatically to `float32`. On a 32k-token, 64-token-chunk recurrence benchmark, `float32` holds relative error at $$3.7 \times 10^{-4}$$ versus $$1.4 \times 10^{-1}$$ in `bfloat16`—nearly three orders of magnitude lower drift.

On `Qwen2.5-7B` at 128-way concurrency running rank-4 per-request online `AdamW` updates (`publish_lag = 1`: 384 parameter slots and 256 optimizer slots), the entire state pool takes **`110 MiB`** of VRAM and sustains **`97.4%`** of stateless baseline throughput.

Upfront whole-field reservation still has clear physical limits. Hosting 6-layer full-rank `[2560, 9728]` fast weights per request on a 4B model consumes **`5.6 GiB`** across 4 concurrent requests (8 version roots). Updating 2 rows of a multi-thousand-row memory table triggers whole-field write amplification. External `import_state` updates outpacing slow-client snapshot drain raise non-blocking `WindowBackpressure` rather than overwriting pinned history.

In `v0.6.0`, the compiler addresses the first two scaling limits with specialized lowering paths. Request-private dense chunk updates under `reset` preemption (such as 4B In-Place TTT) can opt into `ExecutionOptions(allow_in_place_overwrite=True)` with `Poison-on-Abort` to halve reservations from $$2N$$ to $$N$$ slots: `bs = 4` state memory drops from `5.65 GiB` to `2.86 GiB`, fitting `bs = 8` at `234.38 tok/s` within `5.65 GiB`. Single-axis sparse row updates lower automatically to a GPU-native static two-level `SparseEntryPool`, eliminating whole-field write amplification at the source.

---

## Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Lock-free Rust generation slot ledger & versioned page tracking**: `rust/pllm_core/src/slot_ledger.rs`, `rust/pllm_core/src/page_ledger.rs`
- **Fixed-base field pools, Redirect-on-Write & async `CUDA Event` / `CUDA IPC` transitions**: `pllm/execution/ptts/page_bundle.py`, `pllm/execution/ptts/page_bundle_planning.py`
- **Causal KV preemption `keep` / `reset` resolution**: `pllm/execution/preemption.py`
- **`v0.6.0` static two-level sparse entry pool & single-page overwrite extensions**: `pllm/execution/ptts/sparse_entry_pool.py`, `pllm/kernels/sparse_entry.py`

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
