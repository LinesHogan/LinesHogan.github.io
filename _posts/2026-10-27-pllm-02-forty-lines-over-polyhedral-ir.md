---
layout: post
title: "复盘一次过度设计：删掉 45 万行多面体编译器，换成 40 行最长路"
title_en: "Deleting 450,000 Lines of Polyhedral C for 40 Lines of Longest-Path: An Over-Engineering Postmortem"
date: 2026-10-27 12:28:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "复盘引进 45.7 万行 ISL 多面体库却只用来算 lag >= 1 的弯路；展示如何将跨步时间线折叠为 8 刻度一致依赖图，以及如何用剖析器定位双卡 All-Reduce 优先级抢占与可分页内存假异步（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "General polyhedral compilation and integer linear programming—such as 457,770 lines of ISL—are built for multi-dimensional loop nests with coupled affine subscripts (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: design-architecture
pllm_order: 2
pllm_code: "#02"
pllm_badge_zh: "工程复盘"
pllm_badge_en: "Postmortem"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="复盘一次过度设计：删掉 45 万行多面体编译器，换成 40 行最长路" data-title-en="Deleting 450,000 Lines of Polyhedral C for 40 Lines of Longest-Path: An Over-Engineering Postmortem" data-desc-zh="复盘引进 45.7 万行 ISL 多面体库却只用来算 lag &gt;= 1 的弯路；展示如何将跨步时间线折叠为 8 刻度一致依赖图，以及如何用剖析器定位双卡 All-Reduce 优先级抢占与可分页内存假异步（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="General polyhedral compilation and integer linear programming—such as 457,770 lines of ISL—are built for multi-dimensional loop nests with coupled affine subscripts (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-10-27" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 多面体编译与整数线性规划（如 45.7 万行 C 代码的 ISL）是为下标相互耦合的高维嵌套循环设计的。在自回归大模型推理中，步首预取、词表引导与旁路更新之间的跨步依赖却不随步数 $$t$$ 变化。强上通用多面体中端，只会换来高维格点爆炸与晦涩报错。只要把第 $$t$$ 步内的 8 个有序阶段锚点 $$a \in \{0,\dots,7\}$$ 映射为全局刻度 $$T = 8t + a$$，不等式两侧的步数 $$t$$ 便会自行抵消。无限展开的跨步循环随之折叠成十余个节点的有限差分约束图，用 40 行最长路松弛即可微秒级算出合法窗口并定位死锁。把算子内融合交给 `torch.compile`、高维循环留给多面体、一维编排交给差分约束，省下的心力才能花在显存带宽、多卡同步障与锁页 DMA 这些真瓶颈上。

</div>

> **系统与架构专栏（2/14 · 工程复盘）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/02-forty-lines-over-polyhedral-ir.md)

写底层基础软件的人，心里多少都有点“编译器情结”。只要手头的活涉及循环迭代、跨步数据依赖，外加两条 `CUDA Stream` 的并行编排，脑子里就容易浮现出多面体模型（Polyhedral Model）和整数线性规划。仿佛不先立一套工整的中间表示（IR），直接写几十行图算法就显得不够庄重。

这事不用拿别人举例，我们自己在开发推理引擎扩展层时就结结实实走过一回弯路。

当时的工程需求很具体，我们要往 `continuous batching` 推理引擎里挂载有状态算法。步首跨 PCIe 预取主机内存里的查找表（`prefetch`），模型前向（`execute`）跑完后用轻量网络修正词表分布（`steer`）。采样提交后，再在旁路流上跑反向传播与 `AdamW` 更新快权重（`adamw`）。运行时必须自动回答三个调度问题：**每个任务在单步内的哪个时机启动？走主计算流还是旁路流？写出的新状态隔几步对读者可见？**

一看见“循环步”加“跨步依赖”，我们顺理成章搬出了多面体编译领域的基石库 **ISL（Integer Set Library，LLVM Polly 的核心求解器）**。1,530 个文件、457,770 行 C 代码连同高精度整数库一起进了仓库。外面还用 Rust 搭了一整套自定义区域中间表示（Region IR），配齐了仿射依赖分析与分块搜索。

现在回头看，当时的心态跟有些县城机修厂贷款买一台航空级五轴联动加工中心差不多。厂里每天接的都是切角铁、车平法兰的寻常活计，压根碰不上五轴联动。但大机器往车间正中间一摆，自己看着踏实，同行来串门时也显得技术底蕴深厚。

---

## 一、给 45 万行 C 代码对账：线上的真实提速是谁赚回来的？

重型中端搭好之后，我们对生产路径上的每一处实测提速做了一次逐模块盘点。我们想核对这四十五万行 C 代码到底赚回了多少吞吐，拉出来的账单却多少带点黑色幽默。

第一处真正跑出三到六倍提速的地方，是分块状态递推（如 In-Place TTT 与线性注意力变体 GatedDelta）。把形如 $$S_t = \mathcal{L}_t(S_{t-1}) + B_t$$ 的逐词递推，改写成 $$\mathcal{O}(\log L)$$ 树状前缀扫描（Hillis-Steele）即可。改写后，单头 $$64 \times 64$$ 状态转移耗时从 `1.44 ms` 降到了 `0.22 ms`。可掀开识别这项优化的源码一看，干活的只是一个基于 PyTorch `make_fx` 的轻量代数模式匹配器。它剥离与状态无关的系数子图，检查状态递推是否落在**标量乘法、对角掩码、左乘矩阵、右乘矩阵**这四种满足结合律的线性作用内。**调用 ISL 的代码是零行**，只是最外层套了件自定义 IR 的外套。

第二处真调了 ISL 的地方，是检查旁路流上的在线训练能不能跟下一步的模型前向重叠运行。打开调用现场一看，代码把跨步滞后整数 `lag` 拼成一段多面体集合字符串，传进 C 求解器去验证 `0 <= b < t` 是否成立。说白了，我们唤醒四十五万行的整数线性规划引擎，算了一道口算题：**整数 `lag` 是不是大于等于 `1`。**

至于那些真把多面体网格展开用满的模块，一遇上多序列并发就撞上了高维格点的组合爆炸。1 条序列求解花 `146 ms`，2 条涨到 `293 ms`，到 4 条序列直接报超出求解配额（`ISL quota exceeded`）。作为对照，不搞多面体展开、直接在模型前向里做矩阵更新，总共只要 **`19.6 ms`**。

---

## 二、为什么杀鸡用不上牛刀：把无限步循环折进 8 个锚点的有限图

盘点完账单，自然要问一句：为什么在传统循环编译器里屡试不爽的多面体模型，搬进大模型推理引擎会水土不服？

根源在于调度对象的几何维度不同。多面体工具真正擅长对付的，是图像卷积或分块矩阵乘那种三四层嵌套、读写下标形如 `A[i + j, j - 1]` 相互耦合的高维整数格点。可在现代 PyTorch 推理栈里，单个任务内部的算子融合，自带的 `torch.compile`（Inductor）已经比手写中端做得周全得多。留给外层运行时去编排的并不是高维网格，而是**每个生成步内部按顺序排列的 $$M = 8$$ 个一维阶段锚点**。前四个是 `0: request.prepare`、`1: model.execute`、`2: state.publish`、`3: sampler.pre_draw`。后四个是 `4: sampler.complete`、`5: token.commit`、`6: request.finish` 与 `7: next.prepare`。

### 2.1 先代 $$t = 0$$ 和 $$t = 1$$ 手算两步：步数变量 $$t$$ 是怎么自己消掉的？

既然每一步都由这 8 个固定锚点组成，我们不妨把所有生成步首尾相接，铺在一条全局刻度尺上。第 $$t$$ 步的第 $$a$$ 号锚点（$$a \in \{0, \dots, 7\}$$），对应的全局刻度就是 $$T = 8t + a$$。这样第 `0` 步占据刻度 `0..7`，第 `1` 步占据 `8..15`，第 `2` 步占据 `16..23`。

拿线上最典型的跨步读写组合手算两步试试。旁路优化器任务 $$u$$（`adamw`）必须等采样词元在 `5: token.commit` 落定后才能启动（$$a_u = 5$$），且至少需要 $$d = 2$$ 个刻度才能把新快权重发布就绪。主流前向任务 $$v$$（`execute`）则固定在每步的 `1: model.execute`（$$a_v = 1$$）读取这份快权重。假设设定跨步滞后 `lag` 为 $$k = 1$$，也就是第 $$t$$ 步前向读取第 $$t - 1$$ 步写出的权重：

- 从 $$t = 0$$ 到 $$t = 1$$：第 `0` 步写任务 $$u$$ 在刻度 $$T_u = 8 \times 0 + 5 = 5$$。第 `1` 步读任务 $$v$$ 在刻度 $$T_v = 8 \times 1 + 1 = 9$$。两者相距 $$9 - 5 = 4 \ge 2$$，满足最小间隔。
- 再往后推一步，从 $$t = 1$$ 到 $$t = 2$$：写任务移到 $$8 \times 1 + 5 = 13$$，读任务移到 $$8 \times 2 + 1 = 17$$。两者相距 $$17 - 13 = 4$$，间隔保持不变。

为什么每往后推一步，两边同时加上的 `8` 都会抵消？把一般情况写出来：第 $$t$$ 步锚点 $$a_v$$ 上的读任务 $$v$$，读取第 $$t - k$$ 步锚点 $$a_u$$ 上的写任务 $$u$$ 产出的状态（`lag = k`，最小刻度间隔为 $$d$$）：

$$(8t + a_v) - \big(8(t - k) + a_u\big) \ge d$$

把括号展开看一眼——诶，前面的 $$+8t$$ 和后面的 $$-8t$$ 正好一正一负直接消掉了。整理后剩下的不等式里，根本没有步数变量 $$t$$：

$$a_v - a_u \ge d - 8k$$

把刚才的数字代回这个折叠式核对。当 $$d = 2, k = 1$$ 时，右边权重为 $$d - 8k = 2 - 8 = -6$$，只需 $$a_v - a_u \ge -6$$（$$1 - 5 = -4 \ge -6$$，成立）。反过来，如果误把 `lag` 设成同一步内可见（$$k = 0$$），右边权重变成 $$2 - 0 = +2$$，要求 $$a_v \ge 5 + 2 = 7$$，与固定在锚点 `1` 的前向计算直接冲突。

![单步 8 锚点一维时间轴与跨步一致依赖折叠示意](/assets/img/pllm/blog/assets/02-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.2 落到 40 行最长路代码：怎么一次算出合法窗口并揪出死锁？

消去步数 $$t$$ 之后，单个依赖不等式已经变成了只含单步锚点 $$a_u, a_v$$ 的常数差约束。接下来，我们还需要同时求出单步内十来个任务各自的合法锚点区间 $$[a_u^{\min}, a_u^{\max})$$，并在配置有误时给出明确报错。

这正是 1967 年 Karp、Miller 和 Winograd 分析清楚的**一致依赖（Uniform Dependence）**性质。当循环跨步距离全是与迭代步无关的常数时，无限展开的跨步循环会直接折叠成一张有限有向图：每个任务只占一个节点，边权为 $$w = d - 8k$$。每个任务根据输入就绪时机与结果生效截止点，自带初始半开区间 $$[\text{lo}_u, \text{hi}_u + 1)$$。每条边 $$a_v - a_u \ge w$$ 同时给出两条松弛规则。正向推迟下界：$$\text{lo}_v \leftarrow \max(\text{lo}_v, \text{lo}_u + w)$$。反向收紧上界：$$\text{hi}_u \leftarrow \min(\text{hi}_u, \text{hi}_v - w)$$。整套算法就是图论里基础的 Bellman-Ford 差分约束最长路松弛，在 pLLM 的调度器里用 40 行左右的 Rust 代码即可写完：

```rust
fn propagate(bounds: &[(u32, u32)], edges: &[(usize, usize, i64)]) -> Result<Vec<(u32, u32)>, String> {
    let mut lo: Vec<_> = bounds.iter().map(|b| i64::from(b.0)).collect();
    let mut hi: Vec<_> = bounds.iter().map(|b| i64::from(b.1) - 1).collect();
    for pass in 0..=bounds.len() {
        let mut changed = false;
        for &(u, v, weight) in edges {
            if lo[u] + weight > lo[v] { lo[v] = lo[u] + weight; changed = true; }
            if hi[v] - weight < hi[u] { hi[u] = hi[v] - weight; changed = true; }
        }
        if lo.iter().zip(&hi).any(|(a, b)| a > b) {
            return Err("a task reads a value that exists only after its phase ends".into());
        }
        if !changed {
            return Ok(lo.iter().zip(&hi).map(|(&a, &b)| (a as u32, b as u32 + 1)).collect());
        }
        if pass == bounds.len() {
            return Err("placement constraints contain a contradictory cycle".into());
        }
    }
    unreachable!()
}
```

以前面的四个单步任务为例。初始声明 `prefetch` 在 `[0, 3)`、`execute` 固定在 `[1, 2)`、`steer` 在 `[0, 4)`、`adamw` 在 `[4, 8)`。第一轮正向松弛把 `steer` 的起点推到 `execute` 之后的 `2`，把 `adamw` 的起点推到 `5`。第二轮反向松弛再把 `prefetch` 的截止点收紧到 `execute` 之前的 `1`。加上 `lag = 1` 的跨步边权 `-6` 不再挤压 `execute`，两轮松弛即收敛到紧凑执行窗口 `[0, 1)`、`[1, 2)`、`[2, 4)` 与旁路 `[5, 8)`。

![40 行最长路松弛在 8 个阶段锚点上收敛调度区间与旁路流重叠](/assets/img/pllm/blog/assets/02-wavefront.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

比起动辄报一句晦涩 `empty set` 的通用整数规划求解器，这段代码的两个错误出口直接对应可操作的工程诊断：

- **`lo > hi`（区间被挤空）**：说明某个任务试图在截止阶段之前读取尚未诞生的值。例如把依赖提交后结果的 `adamw` 设成 `lag = 0` 喂给同一步的 `execute`，报错会直接提示调整阶段声明或增大滞后步数。
- **松弛满 $$\vert V\vert $$ 轮仍未收敛**：说明有向图里存在总边权 $$\sum (d_i - 8k_i) > 0$$ 的正权环。这对应跨步状态互相等待的死锁，报错会直接提示调大环路上的 `publish_lag`。

删掉那 45.7 万行 C 代码后，无论线上并发多少条请求序列，这张有限图的节点数始终保持不变。单次规划耗时也从百毫秒级回落到了微秒级。

---

## 三、清掉编译器黑盒之后：为什么两条 CUDA Stream 并行反而跑慢了？

40 行差分约束解决了逻辑时序问题，算出了旁路流任务在哪些阶段**允许**与主流重叠执行。但把重型编译器包袱清出场外、打开 Nsight Systems 盯微秒级硬件轨迹后，我们很快撞上了另一层物理现实。**白板上画两条并行的 `CUDA Stream` 箭头不花钱，但在物理芯片上，多流并发只有在两边消耗互补硬件资源时才省时间。** 一旦同时争抢同一块饱和资源，并行往往会退化成负和博弈。

每当合法的双流调度在实测中没跑出预期加速，顺着三处物理争抢点排查就能抓到真凶：**显存总线饱和度、多卡集合通信同步障、以及主机内存页属性**。

![单卡显存带宽冲突与多卡流优先级错峰的双流硬件时序对比](/assets/img/pllm/blog/assets/02-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.1 提早启动旁路流反而掉速：采样器正把显存带宽吃满

在 `0.5B` 模型上跑在线训练时，剖析器显示步末有约 `70 µs` 的旁路更新露在主流计算外头。既然数据依赖早已就绪，最自然的优化念头就是撤掉采样前的等待栅栏，让旁路训练提前跑起来。改完再测，时间线上露在外面的尾巴确实从 `70 µs` 缩到了 `8 µs`，但端到端吞吐反而掉了近 `2%`。

放大那一刻的硬件计数器，原因立刻清楚了。主流采样器当时正在全速横扫近 `80 MB` 的词表 logits 张量，GDDR/HBM 显存带宽已经处于满载状态。此时提前放出来的旁路拷贝与 `AdamW` 内核同样属于访存密集型算子。它们一头撞进采样器的带宽高峰里争抢总线，结果两边同时被拉长，得不偿失。

### 3.2 多卡 TP 吞吐掉到 87%：用流优先级让开 All-Reduce 同步障

单卡上调整好栅栏跑顺之后，我们切到了多卡张量并行（TP > 1）。每张卡各自持有轻量请求状态副本独立更新，并不增加额外跨卡通信。可旁路训练一开启，总吞吐还是跌到了原生 TP 的 **`87%`**。

拉大跨卡时间线就能看到问题。多卡 TP 每算完一层 Transformer，都要进一次紧凑的 `Custom All-Reduce` 同步障。只要任意一张卡上的旁路反向内核抢占了流处理器（SM），把这张卡进入集合通信的时刻拖慢几十微秒，其余所有卡都必须在同步障前空转等这一个慢节点。解法很直接：在 Worker 初始化时用 `torch.cuda.Stream(priority=-1)` 把主干 TP 流设为高优先级，旁路训练流保持默认优先级 `0` 并错开发布窗口。这样旁路更新就会优先填进本卡等待 NVLink/PCIe 链路的空隙里。改完这几行配置，集合通信重叠冲突直接归零，多卡吞吐回升到了原生 TP 的 **`97.6%`**。

### 3.3 写了 `non_blocking=True` 仍在阻塞：可分页内存的假异步拷贝

排除了 GPU 侧的总线与同步障争抢后，双流重叠还有最后一处容易漏掉的主机侧隐患。CPU 发射队列一旦被阻塞，再精细的 GPU 流编排也会断流。在健康的异步解码循环里，CPU 领先 GPU 半步准备下一轮路由索引，约 `700 µs` 的 CPU 准备工作藏在几毫秒的 GPU 前向背后。只要热路径里混进一次主机与设备的阻塞同步，CPU 就得等 GPU 排空当前队列才开始干活。早期版本拔掉最后一次残留同步时，`0.5B` CUDA Graph 吞吐直接从 `11k tok/s` 升到了 `19k tok/s`。

最隐蔽的同步往往并没有显式调用 `.item()` 或 `synchronize()`。如果对普通 CPU 张量直接调用 `.to("cuda", non_blocking=True)`，底层仍会退回同步阻塞拷贝。因为普通主机内存是可分页的（Pageable），操作系统随时可能将该页换出，CUDA 驱动无法直接交给硬件 DMA 引擎后台读取。只有预先分配 `pin_memory()` 锁页环形缓冲，配合 `cuda.Event` 与非阻塞的 `event.query()` 轮转复用槽位，才能拿到实测 `6 µs` 的真异步上传。

---

## 四、调度方案对比与 20 行独立复现脚本

把替换前后的编译复杂度、多序列扩展性与报错能力放在一起对比，两套方案的工程边界一目了然：

| 对比维度           | 通用多面体中端（ISL + Region IR）                  | 一致依赖最长路松弛（`propagate`）                                           |
| ------------------ | -------------------------------------------------- | --------------------------------------------------------------------------- |
| 核心代码体量       | `457,770` 行 C + 自定义 Rust IR                    | **`40` 行 Rust**（零外部求解器依赖）                                        |
| 4 序列并发规划耗时 | `146 ms`（1 序列）→ `ISL quota exceeded`（4 序列） | **`< 10 µs`**（图规模与并发序列数无关）                                     |
| 冲突报错可读性     | 整数规划无解（`empty set`）                        | 区分**阶段顺序反置**（`lo > hi`）与**跨步死锁环**（提示调大 `publish_lag`） |
| 适用问题边界       | 多维耦合仿射下标循环（如分块卷积 / stencil）       | 跨步滞后为常数的一维阶段流水线                                              |

下面这段 20 行独立 Python 脚本不依赖任何第三方库。直接粘贴到终端，即可验证 `T = 8t + a` 一致依赖折叠、4 任务区间收敛（`lag = 1`）以及同一步读写冲突诊断（`lag = 0`）：

```python
def propagate(bounds, deps):
    lo, hi = [a for a, _ in bounds], [b - 1 for _, b in bounds]
    edges = [(u, v, d - 8 * k) for u, v, d, k in deps]
    for step in range(len(bounds) + 1):
        changed = False
        for u, v, w in edges:
            if lo[u] + w > lo[v]: lo[v], changed = lo[u] + w, True
            if hi[v] - w < hi[u]: hi[u], changed = hi[v] - w, True
        if any(a > b for a, b in zip(lo, hi)):
            return "error: task reads a value that exists only after its phase ends"
        if not changed:
            return [(a, b + 1) for a, b in zip(lo, hi)]
        if step == len(bounds):
            return "error: placement constraints contain a contradictory cycle"

bounds = [(0, 3), (1, 2), (0, 4), (4, 8)]  # prefetch, execute, steer, adamw
deps = lambda lag: [(0, 1, 1, 0), (1, 2, 1, 0), (2, 3, 3, 0), (3, 1, 2, lag)]
print("lag=1 windows:", propagate(bounds, deps(lag=1)))
print("lag=0 check:  ", propagate(bounds, deps(lag=0)))
```

把四十五万行代码删成四十行实在没什么可吹嘘的——毕竟那台用不上的“五轴机床”当初就是我们自己费劲搬进车间的。工程圈子里常有一种隐形激励，觉得搭宏大的编译中端比调一行流优先级更有技术面子，但硬件只按最终落到总线上的指令时序结账。先把边界切干净：单算子内部融合交给 `torch.compile`，一维阶段编排交给 40 行差分约束，省下的心力留给硬件剖析器去盯带宽和同步障。真要是哪天业务里冒出了跨步距离随 $$t$$ 变化的高维非一致网格递推，这 40 行小算法肯定兜不住；到那天再去把多面体重武器请回来也不迟。

---

### 代码坐标

本篇涉及的调度与运行时机制位于开源仓库 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM)：

- **单步 8 锚点一致依赖差分约束求解（`propagate`）**：Rust 调度规划层，零 ISL 依赖，负责计算 `[lo, hi)` 合法阶段区间与跨步 `publish_lag` 环路诊断。
- **四类结合律状态递推识别与并行前缀扫描**：基于 PyTorch `make_fx` 的代数线性作用匹配器，覆盖标量乘法、对角掩码、左乘矩阵与右乘矩阵。
- **多流硬件并发控制**：多卡 TP 高优主流（`priority=-1`）/ 旁路流（`priority=0`）隔离与 `pin_memory()` + `cuda.Event` 异步上传环形缓冲。

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** General polyhedral compilation and integer linear programming—such as 457,770 lines of ISL—are built for multi-dimensional loop nests with coupled affine subscripts. Outer step scheduling in an autoregressive LLM engine, by contrast, coordinates tasks whose cross-step dependencies never change with token step $$t$$. Mapping step $$t$$ and intra-step phase anchor $$a \in \{0,\dots,7\}$$ onto global tick $$T = 8t + a$$ cancels $$t$$ out of every uniform lag inequality. That folds an unbounded token loop into a tiny 8-anchor difference-constraint graph solvable in microseconds by 40 lines of longest-path relaxation, complete with direct phase-conflict and deadlock diagnostics. Drawing that domain boundary cleanly—`torch.compile` inside tasks, polyhedral solvers for coupled multi-dimensional grids, and 40 lines for 1D step placement—frees engineering effort for the physical bottlenecks that actually govern multi-stream decode: VRAM bandwidth saturation, multi-GPU All-Reduce barriers, and pinned DMA staging rings.

</div>

> **Systems & Architecture (2/14 · Postmortem)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/02-forty-lines-over-polyhedral-ir.md)

Systems engineers have a soft spot for compiler machinery. Hand us an iterative loop with cross-step state dependencies and two CUDA streams to coordinate, and our minds drift straight toward polyhedral models and integer linear programming. It feels almost improper to solve a scheduling problem with a few dozen lines of graph code without first designing a formal intermediate representation (IR).

No strawman is needed here; we built that monument ourselves.

The engineering problem on the table was concrete. We needed to attach stateful inference algorithms to a `continuous batching` engine: prefetching lookup rows across PCIe at step start (`prefetch`), running the model forward pass (`execute`), steering vocabulary logits before sampling (`steer`), and running backward passes plus `AdamW` on a side stream after token commit (`adamw`). The runtime had to answer three scheduling questions automatically: **when inside the step may each task start, does it run on the main stream or the side stream, and how many steps later do its state writes become visible?**

Seeing "loop iterations" and "loop-carried dependencies," we reached for the bedrock of polyhedral compilation: the **Integer Set Library (ISL, the solver behind LLVM Polly)**. Into the repo went 1,530 files and 457,770 lines of C code alongside big-integer arithmetic. Around it, we wrapped a custom Rust Region IR complete with affine dependence analysis and tile search.

In hindsight, the psychology matched a county machine shop taking out a loan for an aerospace five-axis CNC milling center. Day to day, the shop turns flat flanges and cuts angle iron that never touch the extra axes. Yet parking the giant machine in the middle of the floor reassures the owners and impresses visiting peers.

---

## 1. Auditing 457,000 Lines of C: Where Did Production Speedups Actually Come From?

Once the heavy middle-end was running, we audited every measurable speedup on our production path module by module. We wanted to see how much throughput those 457,000 lines of C were earning back. The ledger came back with dry comedy.

First, on chunkwise recurrent workloads such as In-Place TTT and linear-attention variant GatedDelta, rewriting sequential $$S_t = \mathcal{L}_t(S_{t-1}) + B_t$$ loops into $$\mathcal{O}(\log L)$$ Hillis-Steele parallel prefix scans delivered genuine three-to-six-fold wins, cutting single-head $$64 \times 64$$ state transitions from `1.44 ms` to `0.22 ms`. Inspecting the code that recognized that rewrite, however, turned up a lightweight PyTorch `make_fx` algebraic matcher. It strips state-independent coefficient subgraphs and checks whether the transition falls into one of four associative linear actions (**scalar multiply, diagonal mask, left matmul, right matmul**). **Lines of ISL called: zero.** It merely wore the custom Region IR coat on the outside.

Second, cross-step visibility analysis—checking whether side-stream optimizer writes could overlap the next step's forward pass—did invoke ISL. Opening the call site revealed that it formatted the integer step lag into a polyhedral set string and asked the C solver whether `0 <= b < t` held. Put plainly, we were waking up 457,000 lines of ILP solver machinery to check mental arithmetic: **whether an integer `lag` was at least `1`.**

Meanwhile, the modules that genuinely exercised polyhedral grid expansion hit combinatorial explosion as soon as concurrency grew past toy sizes. Planning took `146 ms` for 1 sequence, `293 ms` for 2, and died with `ISL quota exceeded` at 4. Executing the matrix update directly inside the forward pass took **`19.6 ms`** total.

---

## 2. Why Polyhedral Machinery Misfires Here: Folding an Unbounded Loop onto 8 Anchors

Auditing that ledger raises an immediate question: why did a loop model proven across decades of optimizing compilers misfire inside an LLM serving runtime?

The mismatch comes down to geometry. Polyhedral tools shine on three- or four-level nested loops whose array subscripts couple dimensions together, such as `A[i + j, j - 1]` in image stencils or tiled GEMMs. In a modern PyTorch serving stack, intra-task operator fusion is already handled far more thoroughly by `torch.compile` (Inductor) than by a hand-rolled middle-end. What remains for the outer step runtime is not a high-dimensional integer lattice, but **a one-dimensional sequence of $$M = 8$$ ordered phase anchors inside each decode step**: `0: request.prepare`, `1: model.execute`, `2: state.publish`, `3: sampler.pre_draw`, `4: sampler.complete`, `5: token.commit`, `6: request.finish`, and `7: next.prepare`.

### 2.1 Plugging In $$t = 0$$ and $$t = 1$$ by Hand: How Does Step Index $$t$$ Cancel Out?

Because every decode step walks through those same 8 ordered anchors, we can lay consecutive steps end to end along a single global tick ruler. Anchor $$a \in \{0, \dots, 7\}$$ of step $$t$$ sits at global tick $$T = 8t + a$$. Step `0` occupies ticks `0..7`, step `1` occupies `8..15`, and step `2` occupies `16..23`.

Check two concrete steps by hand on our main cross-step pair. Side-stream optimizer task $$u$$ (`adamw`) cannot start until the sampled token commits at `5: token.commit` ($$a_u = 5$$), and requires at least $$d = 2$$ ticks to publish its updated fast weights. Main-stream forward task $$v$$ (`execute`) reads those fast weights at `1: model.execute` ($$a_v = 1$$). Suppose we set `lag` to $$k = 1$$, so step $$t$$ reads fast weights written in step $$t - 1$$:

- From $$t = 0$$ to $$t = 1$$: writer $$u$$ in step `0` runs at global tick $$T_u = 8 \times 0 + 5 = 5$$, while reader $$v$$ in step `1` runs at $$T_v = 8 \times 1 + 1 = 9$$. Their separation is $$9 - 5 = 4 \ge 2$$, clearing the 2-tick requirement.
- Advance one step to $$t = 1 \to t = 2$$: writer $$u$$ shifts to $$8 \times 1 + 5 = 13$$, and reader $$v$$ shifts to $$8 \times 2 + 1 = 17$$. Their separation is $$17 - 13 = 4$$—unchanged.

Why does the `+8` added to both ticks vanish every time we advance a step? Write out the general constraint for reader $$v$$ at step $$t$$, anchor $$a_v$$ consuming state written by task $$u$$ at step $$t - k$$, anchor $$a_u$$ (`lag = k`, minimum tick separation $$d$$):

$$(8t + a_v) - \big(8(t - k) + a_u\big) \ge d$$

Expand the parentheses and look at the `t` terms—wait a second: $$+8t$$ and $$-8t$$ cancel right out. The simplified inequality does not mention step index $$t$$ at all:

$$a_v - a_u \ge d - 8k$$

Plug our numbers back into this folded inequality. For $$d = 2$$ and $$k = 1$$, the right-hand weight is $$d - 8k = 2 - 8 = -6$$, requiring only $$a_v - a_u \ge -6$$ ($$1 - 5 = -4 \ge -6$$, satisfied). Now set `lag` to $$k = 0$$, trying to read the current step's post-commit update inside the same step's forward pass. The weight becomes $$2 - 0 = +2$$, demanding $$a_v \ge 5 + 2 = 7$$, which collides directly with `execute` pinned at anchor `1`.

![1D 8-anchor step timeline and uniform-dependence folding across consecutive decode steps](/assets/img/pllm/blog/assets/02-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.2 Down to 40 Lines of Longest-Path: Tightening Windows and Catching Deadlocks

Eliminating $$t$$ turns each dependency into a constant-offset difference constraint between two intra-step anchors. Next, we need to solve the valid placement window $$[a_u^{\min}, a_u^{\max})$$ of every task simultaneously and report actionable diagnostics whenever constraints conflict.

Karp, Miller, and Winograd showed in 1967 that loops with **uniform dependencies** (constant step distances independent of $$t$$) fold directly into a finite directed graph: one node per task, with edge weights $$w = d - 8k$$. Each task starts with an initial half-open phase window $$[\text{lo}_u, \text{hi}_u + 1)$$ dictated by when its inputs exist and when its effects must finish. Every edge $$a_v - a_u \ge w$$ enforces two relaxation rules: a forward push on earliest start ($$\text{lo}_v \leftarrow \max(\text{lo}_v, \text{lo}_u + w)$$) and a backward pull on latest deadline ($$\text{hi}_u \leftarrow \min(\text{hi}_u, \text{hi}_v - w)$$). Solving all windows reduces to ~40 lines of standard Bellman-Ford longest-path relaxation in Rust:

```rust
fn propagate(bounds: &[(u32, u32)], edges: &[(usize, usize, i64)]) -> Result<Vec<(u32, u32)>, String> {
    let mut lo: Vec<_> = bounds.iter().map(|b| i64::from(b.0)).collect();
    let mut hi: Vec<_> = bounds.iter().map(|b| i64::from(b.1) - 1).collect();
    for pass in 0..=bounds.len() {
        let mut changed = false;
        for &(u, v, weight) in edges {
            if lo[u] + weight > lo[v] { lo[v] = lo[u] + weight; changed = true; }
            if hi[v] - weight < hi[u] { hi[u] = hi[v] - weight; changed = true; }
        }
        if lo.iter().zip(&hi).any(|(a, b)| a > b) {
            return Err("a task reads a value that exists only after its phase ends".into());
        }
        if !changed {
            return Ok(lo.iter().zip(&hi).map(|(&a, &b)| (a as u32, b as u32 + 1)).collect());
        }
        if pass == bounds.len() {
            return Err("placement constraints contain a contradictory cycle".into());
        }
    }
    unreachable!()
}
```

Tracing our four-task decode step shows how quickly those bounds settle. We start from declared bounds: `prefetch` in `[0, 3)`, `execute` at `[1, 2)`, `steer` in `[0, 4)`, and `adamw` in `[4, 8)`. Pass 1 pushes `steer` right to `2` (after `execute`) and `adamw` right to `5` (after `commit`). Pass 2 pulls `prefetch`'s deadline left to `1` (before `execute`), while the `lag = 1` edge of weight `-6` leaves `execute` undisturbed. Two passes converge to `[0, 1)`, `[1, 2)`, `[2, 4)`, and side-stream `[5, 8)`.

![Bellman-Ford window relaxation tightening four task intervals across 8 step anchors into a converged wavefront schedule](/assets/img/pllm/blog/assets/02-wavefront.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Unlike a generic integer linear solver that fails with an opaque `empty set`, both error branches map straight to concrete fixes:

- **`lo > hi` (empty window)**: A task's earliest valid start was pushed past its latest allowed phase. For instance, feeding a post-commit `adamw` update with `lag = 0` into `execute` at anchor `1` triggers this immediately, pinpointing which phase declaration or lag must change.
- **Still changing on pass $$\vert V\vert $$**: The graph contains a positive-weight cycle ($$\sum (d_i - 8k_i) > 0$$). That identifies a circular cross-step dependency that needs a larger `publish_lag`.

Because the folded graph has one node per task regardless of how many sequences run concurrently in a batch, deleting all 457,770 lines of C dropped planning latency from hundreds of milliseconds down to microseconds.

---

## 3. After Clearing Out the Middle-End: Why Did Two CUDA Streams Run Slower on Silicon?

Forty lines of difference constraints solved logical legality, telling us _when_ a side-stream task is allowed to overlap the main stream. Once the compiler monument was out of the way and we opened Nsight Systems to inspect microsecond GPU timelines, we ran into a harder physical rule. **Drawing two parallel `CUDA Stream` arrows on a whiteboard is free, whereas on silicon, multi-stream concurrency only saves wall-clock time when the two streams consume complementary hardware resources.** When both streams fight over the same saturated unit, overlap turns negative-sum.

Whenever a legally overlapped side stream fails to deliver expected speedups, checking three physical contention points isolates the bottleneck: **VRAM bus saturation, multi-GPU collective barriers, and host memory pageability**.

![Multi-stream GPU timeline contrasting single-GPU VRAM bus collision against multi-GPU stream-priority overlap](/assets/img/pllm/blog/assets/02-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.1 Launching the Side Stream Earlier Dropped Throughput: VRAM Bus Saturation

On a `0.5B` online-training run, profiler traces showed roughly `70 µs` of side-stream weight update poking out past the end of the main stream. Since its inputs were ready earlier, the obvious move was removing the pre-sampler fence so the side stream could launch sooner. On the Nsight timeline, the exposed tail shrank from `70 µs` down to `8 µs`—yet end-to-end throughput dropped by nearly `2%`.

Hardware counters during that window explained why. At that exact moment, the main-stream sampler was sweeping an `80 MB` vocabulary logits buffer at peak GDDR/HBM memory bandwidth. Releasing memory-bound side-stream copy and `AdamW` kernels into an already-saturated memory bus simply stretched both streams out.

### 3.2 Multi-GPU TP Dropped to 87%: Stream Priorities Around All-Reduce Barriers

Even after pacing single-GPU fences cleanly, scaling to multi-GPU Tensor Parallelism (`TP > 1`) caused throughput with side-stream updates enabled to sag to **`87%`** of native TP. Each rank replicates the small per-request fast weights locally, so updates add zero extra cross-GPU communication—yet the slowdown persisted.

Zooming into cross-rank traces revealed straggler amplification. Under TP, every Transformer layer ends with a tight `Custom All-Reduce` barrier across all GPUs. Whenever a side-stream backward kernel stole streaming multiprocessors (SMs) on _one_ GPU and delayed its arrival at the collective by tens of microseconds, every other GPU sat idle at the barrier waiting for that single rank. The fix took a few lines: initialize the main TP stream at high priority (`torch.cuda.Stream(priority=-1)`), leave the side stream at default priority `0`, and stagger publication. Side-stream updates now ride local NVLink/PCIe wait gaps without delaying collective entry, lifting multi-GPU throughput from `87%` back to **`97.6%`**.

### 3.3 Why `non_blocking=True` Still Blocked: Pageable Memory vs. Pinned Rings

Clearing out GPU-side bus and barrier contention leaves one last host-side trap: if the CPU stalls while enqueuing work, GPU multi-stream overlap starves anyway. In a healthy async decode loop, ~`700 µs` of CPU routing table preparation hides behind a multi-millisecond GPU forward pass. A single blocking host-device sync drains the queue and exposes that full `700 µs` bubble—removing our last stray sync lifted early `0.5B` CUDA Graph throughput from `11k` to `19k tok/s`.

The sneakiest sync does not even write `.item()` or `synchronize()`. Calling `.to("cuda", non_blocking=True)` on an ordinary CPU tensor still blocks the host thread. Because standard OS memory is pageable and can be swapped out at any moment, the CUDA driver cannot hand it directly to background hardware DMA and falls back to a synchronous copy under the hood. Genuine `6 µs` asynchronous H2D uploads require pre-allocated `pin_memory()` ring buffers recycled via `cuda.Event` markers and non-blocking `event.query()` checks.

---

## 4. Comparison Summary and 20-Line Reproduction Script

Putting compile-time footprint, batch scaling, and failure diagnostics side by side clarifies the exact boundary between general polyhedral compilation and uniform-dependence relaxation:

| Dimension                      | Polyhedral Middle-End (ISL + Region IR)                             | Uniform-Dependence Relaxation (`propagate`)                                                       |
| ------------------------------ | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Solver footprint               | `457,770` lines of C + custom Rust IR                               | **`40` lines of Rust** (zero external solver)                                                     |
| Planning latency (4 sequences) | `146 ms` (1 seq) → `ISL quota exceeded` (4 seqs)                    | **`< 10 µs`** (graph size independent of batch size)                                              |
| Conflict diagnostics           | Opaque ILP `empty set`                                              | Separates **phase-order inversion** (`lo > hi`) from **positive lag cycles** (`publish_lag` hint) |
| Right problem domain           | Multi-dimensional coupled affine loop nests (stencils, tiled GEMMs) | 1D phase pipelines with constant cross-step lags                                                  |

Paste these 20 standalone lines of Python into a terminal (zero third-party packages required) to reproduce Section 2's $$T = 8t + a$$ folding, four-task window convergence at `lag = 1`, and same-step phase-conflict detection at `lag = 0`:

```python
def propagate(bounds, deps):
    lo, hi = [a for a, _ in bounds], [b - 1 for _, b in bounds]
    edges = [(u, v, d - 8 * k) for u, v, d, k in deps]
    for step in range(len(bounds) + 1):
        changed = False
        for u, v, w in edges:
            if lo[u] + w > lo[v]: lo[v], changed = lo[u] + w, True
            if hi[v] - w < hi[u]: hi[u], changed = hi[v] - w, True
        if any(a > b for a, b in zip(lo, hi)):
            return "error: task reads a value that exists only after its phase ends"
        if not changed:
            return [(a, b + 1) for a, b in zip(lo, hi)]
        if step == len(bounds):
            return "error: placement constraints contain a contradictory cycle"

bounds = [(0, 3), (1, 2), (0, 4), (4, 8)]  # prefetch, execute, steer, adamw
deps = lambda lag: [(0, 1, 1, 0), (1, 2, 1, 0), (2, 3, 3, 0), (3, 1, 2, lag)]
print("lag=1 windows:", propagate(bounds, deps(lag=1)))
print("lag=0 check:  ", propagate(bounds, deps(lag=0)))
```

Replacing 450,000 lines of C with 40 lines of Rust is nothing to boast about when we hauled the five-axis CNC mill onto the shop floor ourselves. Systems culture often subtly rewards building grand compiler middle-ends over tuning a single line of stream priority, even though silicon only settles accounts against the final bus timeline. Keeping architectural boundaries modest—`torch.compile` fuses operators inside a task, 40 lines of difference constraints place tasks across eight phase anchors, and hardware profilers arbitrate physical contention—cuts maintenance weight by four orders of magnitude. Should a genuinely non-uniform, multi-dimensional recurrence ever show up where $$t$$ no longer cancels out, bringing the heavy polyhedral machinery back is always an import away.

---

### Codebase Map

The scheduling and multi-stream runtime mechanisms discussed in this post live in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **8-anchor uniform-dependence difference-constraint solver (`propagate`)**: Rust step-planning core with zero ISL dependency, computing `[lo, hi)` phase windows and reporting phase-order inversions vs. `publish_lag` cycles.
- **Four-action associative recurrence matcher & parallel prefix scan**: PyTorch `make_fx` algebraic linear-action recognizer covering scalar multiply, diagonal mask, left matmul, and right matmul.
- **Multi-stream hardware arbitration**: Multi-GPU TP high-priority main stream (`priority=-1`) vs. side stream (`priority=0`) isolation and `pin_memory()` + `cuda.Event` asynchronous upload ring buffers.

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
