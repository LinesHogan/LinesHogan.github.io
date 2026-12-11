---
layout: post
title: "少读 98% 的历史反而慢 5 倍，换上 DeepSeek 又罢工：从显存布局重看自定义注意力"
title_en: "Why Reading 98% Less History Ran 5x Slower—and Broke on DeepSeek: Rethinking Custom Attention from Memory Layouts"
date: 2026-11-04 12:22:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "示范如何用一页纸 Roofline 除法锁定 7:1 GQA 头部打包失效与父子类分发陷阱，再顺着维度复杂度用矩阵乘法结合律推导出零解压的 DeepSeek MLA 潜空间流式注意力（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "Custom attention breaks in production engines whenever it assumes unfolded [B, H, L, D] Key/Value tensors in VRAM (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 8
pllm_code: "#08"
pllm_badge_zh: "极客拆解 · 跨代际注意力"
pllm_badge_en: "Deep Dive · Attention Layouts"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="少读 98% 的历史反而慢 5 倍，换上 DeepSeek 又罢工：从显存布局重看自定义注意力" data-title-en="Why Reading 98% Less History Ran 5x Slower—and Broke on DeepSeek: Rethinking Custom Attention from Memory Layouts" data-desc-zh="示范如何用一页纸 Roofline 除法锁定 7:1 GQA 头部打包失效与父子类分发陷阱，再顺着维度复杂度用矩阵乘法结合律推导出零解压的 DeepSeek MLA 潜空间流式注意力（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="Custom attention breaks in production engines whenever it assumes unfolded [B, H, L, D] Key/Value tensors in VRAM (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-11-04" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 自定义注意力如果假设显存里存着 `[B, H, L, D]` 键值张量，进入生产引擎就会接连踩坑。在 GQA 模型上，裸调滑窗会拆散 7:1 的 KV 头打包，使单层慢出 5.5 倍。父类 `isinstance` 分组还会静默吞掉滑窗的页回收策略。切到 DeepSeek MLA 后，物理缓存里根本没有 `K` 和 `V`，按头解压会把解码带宽放大 64 倍。把底层存储藏进统一的注意力能力接口，两边就能一次解开。GQA 用精确变体 `match` 隔离页池，同时保住按 KV 头打包。MLA 靠矩阵结合律把升维吸收到长度 `1` 的查询与输出上，全程不物化 `K` 和 `V`。不过权重吸收会把注意力内积从 $$d$$ 拉宽到 $$d_c$$。因此它只适合带宽受限的解码期（$$Q \ll L$$），预填充期（$$Q = L$$）仍应走展开路径。

</div>

> **系统与架构专栏（8/14 · 极客拆解 · 跨代际注意力）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/08-attention-from-gqa-to-mla.md)

在单机研究脚本里写自定义注意力，大家最顺手的写法都很直接。想做局部滑窗或块级稀疏 `topk`，伸手就去切片 `[B, H, L, D]` 的 `K` 和 `V`。或者更省事，直接给算子传一个 `window_size`。

可这套习惯搬进跑着 `continuous batching` 的生产引擎后，很快就会撞上两件反直觉的事。

第一件发生在常规的 Qwen 或 Llama 模型上。传进滑动窗口，让算子只读最近 4 个词（少读 98.4% 的历史），单层解码非但没变快，反而比读完 256 个词**慢了 5.5 倍**。更离谱的是，把一部分层改成滑窗后，运行期连一页物理显存都没回收。

第二件发生在把模型切换成 DeepSeek V2 或 V3 时。自定义注意力直接罢工，因为分页缓存里压根没有 `Key` 和 `Value` 这两张表。

分开看，前一件像算子库和框架的怪癖，后一件像新架构的兼容缺口。但顺着显存物理布局把账排开，它们指向同一个根因。**自定义注意力一旦预设“物理展开的多头键值张量”，遇上线程块打包或压缩缓存，抽象就会立刻失灵。**

---

## 一、为什么少读 98% 的历史，单层解码反而慢了 5.5 倍？

### 1.1 先看直觉，再算带宽账：7 个 Query 头共享 1 个 KV 头

要搞清滑窗为什么反而变慢，先看一个朴素的事实。在分组查询注意力（GQA）里，多个 Query 头共用同一个 KV 头。比如我们用来排查的小尺寸 GQA 模型，每层有 **14 个 Query 头**，却只有 **2 个 KV 头**。也就是说，每 **7 个 Query 头共享 1 个 KV 头**。

这对 GPU 访存意味着什么？如果算子把这 7 个 Query 头打包进同一个线程块（`CTA`），它只需从 HBM 读 **1 次** KV，就能复用 7 遍。反过来，如果把 7 个 Query 头拆成 7 个独立线程块，同一份 KV 历史就会被重复搬运 **7 遍**。显存效率直接掉到原来的 1/7。

带着这个直觉，来看我们的实测数据。为了不被大模型几十毫秒的线性层掩盖细节，我们挑了一台高倍率“显微镜”。这是一台单步总耗时约 3 ms 的小尺寸 GQA 模型：14 Q 头 / 2 KV 头，头维 `64`，`bf16`。测试时取 `batch = 128`，历史长度 `L = 256`。把这个单层解码形状在 GPU 上重放 1,000 次，结果让人意外：

- 调用 FlashAttention-2（FA2）读满全部 `256` 个历史词：耗时 **`16.6 µs`**；
- 同一个函数传进 `window_size=(3, 0)`，只读最近 `4` 个词：耗时涨到 **`91.5 µs`**。

别急着去翻几千行 CUDA 模板源码。先在纸背上算一下**硬件带宽下限（Roofline）**，看看基准那 `16.6 µs` 处在什么水平。

单步解码每条请求只送入 `Q = 1` 个新词，算力大量闲置，耗时主要取决于 HBM 搬运量。在最优情况下，每个历史位置的 `K` 和 `V` 只需从 HBM 读进片上 SRAM **1 次**：

$$\text{最小有效搬运量} = 128 \times 256 \times 2\text{ (KV 头)} \times 2\text{ (K, V)} \times 64\text{ (头维)} \times 2\text{ B} = 16\text{ MiB}$$

测试卡的有效显存带宽约 `1,000 GB/s`。两数相除，物理时间下限恰为 **`16.0 µs`**。

这一道除法已经把真相暴露了一大半。读满 256 词实测 `16.6 µs`，几乎贴着 `16.0 µs` 的物理地板跑。这说明全量路径**必然**按 KV 头打包了线程块，7 个 Query 头共用了同一次 HBM 读取。

反过来，只读 4 个词却退化到 `91.5 µs`，慢了 **5.5 倍**，正好和 **7:1 的头共享比例**在同一量级。打开剖析器核对内核网格（Grid），猜想当场坐实。开启 `window_size` 后，FA2 退出了按 **2 个 KV 头**打包的网格。它回退成了按 **14 个 Query 头**独立派发。同一页 KV 被 7 个线程块重复拉取，缩短窗口省下的带宽全赔进了重复访存和边界分支里。

![GQA 解码网格派发与延迟对比：按 KV 头打包一次读取耗时 16.6 微秒，退化为按 Query 头派发重复读取 7 次耗时 91.5 微秒](/assets/img/pllm/blog/assets/08-gqa-grid-packing.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

根因一清楚，修复方向就很直接。把滑窗 GQA 解码切到支持 `window_left`、且依然按 KV 头打包的内核（如 FlashInfer）即可。

接入带 CUDA Graph 的引擎时，还要留意一个小约束。FlashInfer 是两阶段有状态管线。重放静态图前，CPU 侧必须先跑一步 `plan`，把调度表写进地址固定的工作区缓冲（约 `394 MiB`）。直接裸调无状态接口会破坏静态图地址约束。复用宿主常驻的规划构建器并喂入原页表后，4 词滑窗耗时立刻降回 **`18.0 µs`**，整机吞吐恢复到全量路径的 97% 以上。

### 1.2 算子快回来之后，为什么滑窗层还是没回收一页显存？

延迟拉回 `18.0 µs`，只兑现了滑动窗口一半的收益。在长上下文 `continuous batching` 里，把部分层设为“提示词前缀 + 最近滑窗”还有另一半目的。那就是回收滑出窗口的旧物理页，腾出显存塞进更大的并发 `batch`。

然而我们把第 `0` 层留作全量注意力，把后续若干层改成滑窗注意力后，运行期竟然一页物理显存都没回收。

顺着引擎启动时的 KV 缓存分组函数往下查，十来行 Python 代码就露出了一个经典的继承陷阱。框架把“前缀加滑窗配置”写成了“全量注意力配置”的子类。分组器决定哪些层共用页表时，写了类似 `isinstance(layer_spec, leader_type)` 的判断：

- 第 `0` 层是全量注意力基类，分组器拿它的类型去逐个询问后续层；
- 滑窗配置继承自全量基类，`isinstance(window_spec, FullSpec)` 恒为 `True`；
- 于是所有滑窗层全被静默并进了不淘汰任何历史页的全量缓存组。

![父类 isinstance 分组陷阱与精确变体匹配：子类滑窗配置被基类判断吞并导致零回收，精确变体匹配拆分独立页池](/assets/img/pllm/blog/assets/08-isinstance-dispatch.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

从类型建模看，“保留全量历史”和“滑出窗口即淘汰”是互斥的生命周期策略，不该写成父子继承。正规解法是把缓存策略建模成标签联合类型（ADT）。用精确变体 `match` 或 `type(a) is type(b)`，替代宽松的 `isinstance` 链。

如果不改上游引擎源码，也有干净的接入方式。在派生子类上收紧相等判断，并在提交层配置字典前，把更严格的滑窗子类排到基类前面。滑窗组先建立起独立页池，滑出窗口的中间页就能按预期退回空闲池。

---

## 二、当显存里根本没有 Key 和 Value：怎么在压缩潜空间里直接算注意力？

### 2.1 先算一笔显存账：256 MiB 与 4 MiB 的 64 倍差距

第一节的网格打包与页回收，都建立在一个前提上：物理分页显存里确实按头存着 `K` 和 `V`。一旦把模型换成采用多头潜在注意力（MLA）的 DeepSeek V2 或 V3，这个前提就不存在了。

拿一组典型的 DeepSeek 维度算一下单 token 显存，就能明白 MLA 为什么要改布局。设头数 $$H = 128$$，每头维 $$d_{\text{nope}} = d_v = 128$$，`bf16`（2 B）。如果按传统方式展开存下所有头的 `K` 和 `V`，单层每生成 1 个词就要占掉：

$$2 \times 128\text{ (头)} \times 128\text{ (维)} \times 2\text{ B} = 64\text{ KiB}$$

为了砍掉长上下文的显存账单，MLA 不再按头存 `K` 和 `V`。全部 128 个头在每个历史位置，**只共享一条** 512 维的压缩潜变量 $$c_{KV}$$（$$d_c = 512$$）。另外再配一条全头共享的 64 维旋转位置键 $$k_{\text{rope}}$$（$$d_r = 64$$）。这样每个词在 HBM 里只占 $$(512 + 64) \times 2\text{ B} = 1{,}152\text{ B}$$（约 `1.1 KiB`）。体积缩成了原来的 **1/57**。

![标准 GQA 与 DeepSeek MLA 的单词物理缓存布局对比：显式按头存储的 K/V 与全头共享的 512 维潜变量](/assets/img/pllm/blog/assets/08-cache-layout-gqa-mla.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

那计算注意力时需要的 128 个头的 `K` 和 `V` 在哪？它们只存在于逻辑定义里。每个头 $$h$$ 配有两张 `512 × 128` 的升维矩阵 $$W_{UK}^{(h)}$$ 和 $$W_{UV}^{(h)}$$。把 $$c_{KV}$$ 乘上去，就能还原出该头的键和值：

$$K_h^{\text{nope}} = c_{KV} W_{UK}^{(h)}, \qquad V_h = c_{KV} W_{UV}^{(h)}$$

（位置相关性另算：每头 64 维的位置查询 $$q_h^{\text{pe}}$$ 直接和共享的 $$k_{\text{rope}}$$ 做内积相加。）

现在把这笔账放到真实解码场景里看看。设单条请求（`B = 1`），历史长度 `L = 4,096`：

- 压缩缓存 $$c_{KV}$$（`[1, 4096, 512]`）只占 **`4.0 MiB`**，加 `k_rope` 共 `4.5 MiB`；
- 按公式解压 128 个头的 `K` 和 `V`（两块 `[1, 128, 4096, 128]`），显存暴涨到 **`256.0 MiB`**。

这就是整整 **64 倍**的显存差距。而且单层单步还要平白多做约 **`68.7 G`** 次乘加（$$2 \times 4096 \times 128 \times 512 \times 128$$）。MLA 费尽心思省下的带宽，在这一步解压里全贴了回去。

### 2.2 把括号往左挪一步：一对括号怎么省下 64 倍带宽？

既然解码期解压 `K` 和 `V` 必亏，能不能**根本不生成 `K` 和 `V`**？直接拿着 `4.0 MiB` 的压缩缓存，算出精确的多头注意力？

不需要任何近似，只需要一条中学就学过的性质：**矩阵乘法满足结合律，$$(A \times B) \times C = A \times (B \times C)$$。** 算出的结果完全相同，但中间矩阵有多大，取决于括号套在“长度 1”还是“长度 4096”那一头。

先看**第一步：注意力打分（Scoring）**。单步解码时，当前查询只有 **`1` 个词**。第 $$h$$ 个头的查询 $$q_h^{\text{nope}}$$ 形状是 `[1, 128]`。它要和历史键 $$K_h^{\text{nope}} = c_{KV} W_{UK}^{(h)}$$ 做转置内积：

$$S_h^{\text{nope}} = q_h^{\text{nope}} \big(c_{KV} W_{UK}^{(h)}\big)^\top = q_h^{\text{nope}} \Big(\big(W_{UK}^{(h)}\big)^\top c_{KV}^\top\Big)$$

把这三个矩阵在单请求、`L = 4096` 下的具体形状排成一排：

$$[1,\; 128] \;\times\; \Big([128,\; 512] \;\times\; [512,\; 4096]\Big)$$

盯着这三个并排的形状看一眼——**关键就在最左边那个 `1` 上。** 如果先算右边括号的 `[128, 512] × [512, 4096]`，每个头都得扫一遍 `4096` 长度的历史轴。128 个头扫完，就铺出了 `128 MiB` 的键表。

现在把括号往左挪一步，套到长度为 **`1`** 的查询上：

$$S_h^{\text{nope}} = \underbrace{\Big(q_h^{\text{nope}} \big(W_{UK}^{(h)}\big)^\top\Big)}_{\tilde{q}_h:\;[1,\;512]} c_{KV}^\top$$

左边括号先算 `[1, 128] × [128, 512] -> [1, 512]`。这只是一次针对长度 `1` 向量的极小投影，把 128 维查询变成了 512 维的“吸收态查询” $$\tilde{q}_h$$。接着把 128 个头的 $$\tilde{q}_h$$ 叠成 `[B, H, 512]`，就能直接和**同一份** `4.0 MiB` 缓存 $$c_{KV}^\top$$ 做点积出分。那张 `128 MiB` 的 `K` 表自始至终没有存在过。

再看**第二步：加权求和（Aggregation）**。加上位置分数并做完 Softmax 后，第 $$h$$ 个头拿到权重 $$\alpha_h$$（形状 `[1, 4096]`）。接下来它要和 $$V_h = c_{KV} W_{UV}^{(h)}$$ 相乘：

$$O_h = \alpha_h \big(c_{KV} W_{UV}^{(h)}\big)$$

同样把三个形状排出来：`[1, 4096] × ([4096, 512] × [512, 128])`。右边括号又踩进了长度 `4096` 的历史轴，会物化 `128 MiB` 的 `V` 表。再把括号往左挪一步：

$$O_h = \underbrace{\big(\alpha_h c_{KV}\big)}_{u_h:\;[1,\;512]} W_{UV}^{(h)}$$

先算左边括号的 `[1, 4096] × [4096, 512] -> [1, 512]`。也就是在 512 维潜空间里，直接把所有历史词加权平均成**1 条**摘要向量 $$u_h$$。等历史归并完毕，出口再乘一次 $$W_{UV}^{(h)}$$（`[1, 512] -> [1, 128]`）还原回每头输出维度。

入口和出口这两次括号左移，就是 DeepSeek-V2 推理用的**权重吸收（Weight Absorption）**。它把跟历史长度绑定的 $$O(L \cdot H)$$ 解压，变成了入口和出口两次固定跟当前步绑定的 $$O(1 \cdot H)$$ 投影。HBM 历史读取量从 `256.0 MiB` 降回 `4.0 MiB`（算上出口短向量约 `4.1 MiB`）。

![MLA 潜空间权重吸收对比动画：朴素顺序物化 256 MiB 多头键值张量，结合律改写后仅流式扫描 4.0 MiB 共享潜变量](/assets/img/pllm/blog/assets/08-mla-absorption.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.3 非连续分页怎么流式归并：十五行 PyTorch 潜空间注意力

算清了结合律，落地到分页缓存还有两个工程约束。一是 $$L$$ 个历史槽位打散在非连续的物理页（或稀疏 `topk` 页槽）里。二是上下文拉长到几万词时，不能一次性铺出整张 `[B, H, L]` 分数表。

把入口/出口吸收与 FlashAttention 同款的**在线分块 `logaddexp` 归并**拼在一起即可。每次从页表只取 `tile = 128` 个压缩槽位 `c_tile` 和 `r_tile`。在片上滚动更新对数配分 `lse` 与 512 维累加器 `acc`，扫完所有块后再统一做一次出口投影：

```python
def paged_latent_attention(q_nope, q_pe, latent_pages, rope_pages, w_uk, w_uv, scale, tile=128):
    # 1. 入口吸收: [B, H, 128] x [H, 512, 128] -> [B, H, 512]，仅在长度 1 的查询上投影一次
    q_abs = torch.einsum("bhd,hcd->bhc", q_nope.float(), w_uk.float())
    acc = torch.zeros_like(q_abs)
    lse = q_abs.new_full(q_abs.shape[:2], -float("inf"))

    # 2. 分块流式扫描压缩潜变量页（或稀疏 topk 槽位），全程零 K/V 物化
    for c_tile, r_tile, valid_mask in iter_compressed_tiles(latent_pages, rope_pages, tile):
        scores = (torch.einsum("bhc,bkc->bhk", q_abs, c_tile)
                  + torch.einsum("bhr,bkr->bhk", q_pe.float(), r_tile)) * scale
        scores = scores.masked_fill(~valid_mask, -float("inf"))
        tile_lse = torch.logsumexp(scores, dim=-1)
        merged = torch.logaddexp(lse, tile_lse)
        finite = torch.where(merged.isneginf(), 0.0, merged)
        weights = (scores - tile_lse[..., None]).exp().masked_fill(~valid_mask, 0.0)
        acc = (acc * (lse - finite).exp()[..., None]
               + torch.einsum("bhk,bkc->bhc", weights, c_tile) * (tile_lse - finite).exp()[..., None])
        lse = merged

    # 3. 出口吸收: [B, H, 512] x [H, 512, 128] -> [B, H, 128]，归并完毕后投影回输出维度
    return torch.einsum("bhc,hcd->bhd", acc, w_uv.float()).to(q_nope.dtype), lse
```

---

## 三、什么时候权重吸收反而不划算：算力分界线、统一抽象与 20 行复现脚本

括号一挪就砍掉 64 倍带宽，自然会问：**既然这么省，为什么不在预填充（Prefill）也用吸收路径，彻底删掉展开路径？**

先看直观代价。展开路径是在头维 $$d = 128$$ 上做注意力内积与加权求和；吸收路径把查询投影进潜空间后，是在更宽的 $$d_c = 512$$ 上算注意力。也就是说，**每一对“查询 × 历史词”的交互计算量变宽了 4 倍**。

- **解码期（$$Q = 1, L = 4096$$）**：只需对 1 个查询做投影，就能省掉 4,096 个历史词的解压，划算得多；
- **预填充期（$$Q = L = 4096$$）**：查询和历史一样长，把 $$Q \times L$$ 主循环拉宽 4 倍会亏穿算力。不如先展开成 $$d = 128$$，再调标准 FlashAttention。

把查询长度 $$Q$$ 与历史长度 $$L$$ 下的乘加次数（MACs）写出来（设 $$d_{\text{nope}} = d_v = d$$）：

- **展开路径**（升维 $$L$$ 个历史词，再在宽度 $$d$$ 上算注意力）：
  $$\text{MACs}_{\text{unfold}} = 2 H L d_c d + 2 H Q L d = 2 H d L (d_c + Q)$$
- **吸收路径**（吸收 $$Q$$ 个查询与输出，再在宽度 $$d_c$$ 上算注意力）：
  $$\text{MACs}_{\text{absorb}} = 2 H Q d_c d + 2 H Q L d_c = 2 H d_c Q (d + L)$$

令吸收路径更省（$$\text{MACs}_{\text{absorb}} < \text{MACs}_{\text{unfold}}$$），两边同除以 $$2 H d d_c Q L$$。复杂的头数和乘积项全部约掉，只剩一条简洁的倒数不等式：

$$\frac{1}{Q} - \frac{1}{L} > \frac{1}{d} - \frac{1}{d_c}$$

代入 DeepSeek 的 $$d = 128, d_c = 512$$，右侧常数恰为 $$\frac{3}{512} \approx \frac{1}{170.7}$$。各推理阶段的路线选择一目了然：

![不同查询长度 Q 下权重吸收路径相对展开路径的算力比值分界曲线](/assets/img/pllm/blog/assets/08-mla-crossover.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

| 推理阶段与典型形状        | 查询长 $$Q$$ | 历史长 $$L$$ | 展开路径 MACs | 权重吸收 MACs | 算力比（吸收/展开）       | 瓶颈与最优路线                                          |
| ------------------------- | ------------ | ------------ | ------------- | ------------- | ------------------------- | ------------------------------------------------------- |
| 自回归单步解码            | `1`          | `4,096`      | `68.85 G`     | **`0.55 G`**  | **`0.008×`（省 124 倍）** | 带宽受限，权重吸收（省 64× HBM）                        |
| 投机解码验证树            | `32`         | `4,096`      | `73.01 G`     | **`17.72 G`** | **`0.24×`（省 4.1 倍）**  | 带宽/算力过渡，权重吸收仍占优                           |
| 算力平衡临界点            | `164`        | `4,096`      | `90.73 G`     | `90.80 G`     | `1.00×`                   | 两条路径理论乘加次数持平（$$L \to \infty$$ 渐近 `171`） |
| 极端单槽位稀疏 `topk`     | `1`          | `1`          | **`16.81 M`** | `16.91 M`     | `1.006×`                  | $$L = 1$$ 时固定吸收略亏，$$L \ge 2$$ 即反超            |
| 长提示词预填充（Prefill） | `4,096`      | `4,096`      | **`618.5 G`** | `2,267.7 G`   | `3.67×`（趋近 `4×`）      | 算力受限，展开为 `d=128` 调标准 FA                      |

回看整条排查链路，不管是 GQA 的 7:1 打包与页池隔离，还是 MLA 在展开预填充与吸收解码间的切换，底层都在围着物理显存布局转。

自定义注意力的接口准则也就清楚了：**不要向算法作者暴露物理键值数组，而应提供与存储格式解耦的注意力能力句柄。** 当上层代码只写 `out, lse = kv.attend(q, window=64)` 时，同一套探针就能跨架构复用。在 Qwen / Llama 上走 GQA 打包内核，在 DeepSeek 上切入分块潜空间吸收。两边都能录进 CUDA Graph。

下面这 20 行独立 PyTorch 脚本可直接运行。它验证了展开物化与分块潜空间吸收的数值等价性（`float32` 最大误差约 $$2 \times 10^{-7}$$）：

```python
import math, torch

torch.manual_seed(42)
B, H, L, dc, d, dr, tile = 1, 128, 512, 512, 128, 64, 128
q_nope, q_pe = torch.randn(B, H, d), torch.randn(B, H, dr)
c_kv, k_rope = torch.randn(B, L, dc), torch.randn(B, L, dr)
w_uk, w_uv = torch.randn(H, dc, d) / dc**0.5, torch.randn(H, dc, d) / dc**0.5
scale = 1.0 / math.sqrt(d + dr)

k_nope, v_full = torch.einsum("blc,hcd->bhld", c_kv, w_uk), torch.einsum("blc,hcd->bhld", c_kv, w_uv)
ref_scores = (torch.einsum("bhd,bhld->bhl", q_nope, k_nope) + torch.einsum("bhr,blr->bhl", q_pe, k_rope)) * scale
ref_out = torch.einsum("bhl,bhld->bhd", ref_scores.softmax(dim=-1), v_full)

q_abs = torch.einsum("bhd,hcd->bhc", q_nope, w_uk)
acc, lse = torch.zeros_like(q_abs), torch.full((B, H), -float("inf"))
for s in range(0, L, tile):
    c_t, r_t = c_kv[:, s : s + tile], k_rope[:, s : s + tile]
    sc = (torch.einsum("bhc,bkc->bhk", q_abs, c_t) + torch.einsum("bhr,bkr->bhk", q_pe, r_t)) * scale
    t_lse = torch.logsumexp(sc, dim=-1)
    m = torch.logaddexp(lse, t_lse)
    acc = acc * (lse - m).exp()[..., None] + torch.einsum("bhk,bkc->bhc", (sc - t_lse[..., None]).exp(), c_t) * (t_lse - m).exp()[..., None]
    lse = m
abs_out = torch.einsum("bhc,hcd->bhd", acc, w_uv)
print("max abs err:", (ref_out - abs_out).abs().max().item())
```

---

### 代码坐标

完整实现位于 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM)：

- **注意力能力句柄**：`@pllm.custom_attention` 与 `pllm.PagedKV`。`kv.attend(q, window=...)` 同时支持 GQA 与 MLA 缓存。
- **GQA 滑窗规划**：复用 `FlashInferMetadataBuilder` 持久化 CUDA Graph 工作区缓冲。
- **GQA 页池隔离**：用严格相等派生类与 `sink_first` 排序，避免 `FullAttentionSpec` 吞并 `RSWASpec`，确保旧页退回 `null_block`。
- **MLA 分块潜空间吸收**：`paged_latent_attention`。包含入口 $$W_{UK}^\top$$ 吸收、分页在线 `logaddexp` 归并与出口 $$W_{UV}$$ 还原。

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Custom attention breaks in production engines whenever it assumes unfolded `[B, H, L, D]` `Key`/`Value` tensors in VRAM. On GQA models, naive sliding-window calls break 7:1 KV-head packing and run 5.5× slower; permissive base-class `isinstance` checks also swallow sliding-window page eviction. On DeepSeek MLA models, `K` and `V` tables do not exist in paged cache at all, and decompressing them inflates decode HBM traffic by 64×. Hiding physical storage behind a unified attention capability fixes both sides. GQA keeps KV-head-packed grids and isolates evicting pools via exact variant `match`. MLA uses matrix associativity to absorb per-head projections into the length-`1` query and output, so `K` and `V` never materialize. Because absorption widens dot products from $$d$$ to $$d_c$$, it wins during bandwidth-bound decode ($$Q \ll L$$), while compute-bound prefill ($$Q = L$$) still belongs on the unfolded path.

</div>

> **Systems & Architecture (8/14 · Deep Dive · Attention Layouts)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/08-attention-from-gqa-to-mla.md)

Prototyping custom attention in a standalone script feels effortless. Need a local window or block-sparse `topk` filter? Slice the `[B, H, L, D]` `K` and `V` tensors, or pass a `window_size` argument to the kernel.

Bring that habit into a `continuous batching` serving engine, and two counter-intuitive failures show up back to back.

The first hits standard Qwen or Llama models. Pass a sliding window so the kernel reads only the 4 most recent tokens (98.4% less history), and single-layer decode runs **5.5× slower** than reading all 256 tokens. Worse, configuring a subset of layers as sliding-window reclaims **zero** physical pages at runtime.

The second hits when you switch to DeepSeek V2 or V3. Custom attention stops working altogether because neither `Key` nor `Value` tables physically exist in the paged cache.

Viewed separately, one looks like a kernel quirk and the other like a missing model integration. Traced from physical HBM layout, both share one root cause: **coupling custom attention to unfolded per-head `K`/`V` tensors breaks as soon as the engine packs GQA heads into shared thread blocks or compresses history into a shared latent vector.**

---

## 1. Why Did Reading 98% Less History Make Single-Layer Decode 5.5× Slower?

### 1.1 Intuition First, Then the Bandwidth Math: 7 Query Heads Share 1 KV Head

Start with the plain intuition of Grouped-Query Attention (GQA). Multiple Query heads share a single KV head. In the compact GQA model we used for profiling, each layer has **14 Query heads** but only **2 KV heads**—every **7 Query heads share 1 KV head**.

What does that mean for GPU memory? If the kernel packs those 7 Query heads into one thread block (`CTA`), it loads the shared KV cache from HBM into on-chip SRAM **once** and reuses it 7 times. If it splits those 7 Query heads across 7 separate thread blocks, the GPU loads the exact same KV pages **7 times**, dropping memory efficiency to 1/7th.

With that intuition in mind, look at the benchmark. Dense linear layers on a 7B or 70B model take tens of milliseconds and easily hide a 70 µs attention slowdown. So we picked a high-magnification microscope: a compact GQA model whose full step takes ~3 ms (14 Q heads / 2 KV heads, head dim `64`, `bf16`, `batch = 128`, history `L = 256`). Replaying that single-layer decode shape 1,000 times gave an upside-down pair of numbers:

- FlashAttention-2 (FA2) reading all `256` history tokens: **`16.6 µs`**;
- The same FA2 call with `window_size=(3, 0)` reading only `4` tokens: **`91.5 µs`**.

Before opening thousands of lines of CUDA templates, spend thirty seconds checking the **hardware bandwidth floor (Roofline)** on that `16.6 µs` baseline.

Single-token decode feeds `Q = 1` query token per request. Compute sits mostly idle, so latency is pure HBM byte traffic. In the optimal case, each historical `K` and `V` page is read from HBM into SRAM **once**:

$$\text{Minimum HBM Traffic} = 128 \times 256 \times 2\text{ (KV heads)} \times 2\text{ (K, V)} \times 64\text{ (dim)} \times 2\text{ B} = 16\text{ MiB}$$

Dividing `16 MiB` by the GPU's `~1,000 GB/s` effective bandwidth puts the physical floor at **`16.0 µs`**.

That one division solves most of the mystery. Running 256-token attention in `16.6 µs`—right on the `16.0 µs` floor—proves the baseline kernel **must** be packing all 7 Query heads per KV head into one CTA.

Conversely, regressing to `91.5 µs` (**5.5× slower**) sits right in the ballpark of the **7:1 head-sharing ratio**. The profiler confirmed it immediately. Enabling `window_size` dropped FA2 out of its **2-KV-head packed grid** into a **14-Query-head unpacked grid**. Seven independent CTAs re-fetched the exact same KV pages, wiping out the bandwidth saved by the shorter window.

![GQA decode grid dispatch and latency comparison: 2-KV-head CTA packing runs in 16.6 microseconds with 1x HBM load, whereas 14-Q-head window fallback reloads 7x and takes 91.5 microseconds](/assets/img/pllm/blog/assets/08-gqa-grid-packing.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Once the cause is clear, the fix is direct. Route windowed GQA decode to a kernel that preserves KV-head packing when `window_left` is set, such as FlashInfer.

Inside a CUDA-Graph serving engine, there is one systems detail to respect. FlashInfer uses a stateful two-phase pipeline: before graph replay, a CPU `plan` step writes tile schedules into fixed-address workspace buffers (`~394 MiB` shared across layers). Calling stateless wrappers breaks those static addresses. Reusing the host engine's persistent workspace builder with the native block table brings 4-token windowed decode back down to **`18.0 µs`**, recovering over 97% of full throughput.

### 1.2 Once the Kernel Is Fast Again, Why Did Sliding-Window Layers Reclaim Zero Pages?

Getting back to `18.0 µs` only delivers half the value of sliding windows. In long-context `continuous batching`, configuring selected layers as "prompt prefix + recent sliding window" is also meant to recycle evicted middle pages back to the free pool for larger concurrent `batch` sizes.

Yet when we kept Layer 0 on full attention and set upper layers to sliding-window attention, the engine reclaimed **zero** physical pages at runtime.

Tracing the engine's startup KV-cache grouper exposed a classic OOP inheritance trap in ten lines of Python. The framework subclassed its sliding-window cache spec from its full-attention base spec. When grouping layers that could share a page table, it checked `isinstance(layer_spec, leader_type)`:

- Layer 0 used the full-attention base class, so the grouper tested every later layer against it;
- Because the sliding-window spec inherited from `FullSpec`, `isinstance(window_spec, FullSpec)` always returned `True`;
- Every sliding-window layer was silently merged into the non-evicting full-attention cache pool.

![Base-class isinstance grouping trap versus exact variant matching: subclassed window specs get swallowed into a non-evicting pool under isinstance, whereas exact variant matching splits a dedicated evicting pool](/assets/img/pllm/blog/assets/08-isinstance-dispatch.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

"Retain all history" and "evict pages outside the window" are mutually exclusive lifecycle policies, not Liskov-substitutable subtypes. The clean fix is modeling cache specs as a tagged union (ADT) and dispatching via exact variant `match` (or `type(a) is type(b)`).

When working with an unmodified upstream grouper, there is still a clean path. Tighten equality on a thin subclass and sort sliding-window specs ahead of full-attention specs before registration. The sliding-window group claims its own evicting pool first, and evicted middle pages return to the free list as expected.

---

## 2. When `Key` and `Value` Do Not Exist in VRAM: Computing Attention Directly in Latent Space

### 2.1 First Check the Memory Bill: 256 MiB vs. 4 MiB (64× Difference)

Section 1 still relied on one physical assumption: explicit `K` and `V` vectors actually live in paged VRAM. Switch to DeepSeek V2 or V3 with Multi-head Latent Attention (MLA), and that assumption disappears.

A quick per-token calculation explains why MLA redesigned the cache. With $$H = 128$$ heads, $$d_{\text{nope}} = d_v = 128$$, and `bf16` (`2 B`), storing per-head `K` and `V` costs:

$$2 \times 128\text{ (heads)} \times 128\text{ (dim)} \times 2\text{ B} = 64\text{ KiB per token per layer}$$

To shrink long-context memory, MLA stops storing per-head `K` and `V`. All 128 heads **share a single** 512-dim compressed latent vector $$c_{KV}$$ ($$d_c = 512$$) at each token, plus one shared 64-dim RoPE key $$k_{\text{rope}}$$ ($$d_r = 64$$). Physical storage drops to $$(512 + 64) \times 2\text{ B} = 1{,}152\text{ B}$$ (`~1.1 KiB`) per token—**1/57** the unfolded size.

![Per-token physical cache layout comparing explicit per-head GQA K and V slices against DeepSeek MLA shared 512-d latent vector plus 64-d RoPE key](/assets/img/pllm/blog/assets/08-cache-layout-gqa-mla.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Where do the 128 per-head `K` and `V` tensors live? Only as logical definitions. Each head $$h$$ multiplies the shared $$c_{KV}$$ by its own `512 × 128` up-projection matrices $$W_{UK}^{(h)}$$ and $$W_{UV}^{(h)}$$:

$$K_h^{\text{nope}} = c_{KV} W_{UK}^{(h)}, \qquad V_h = c_{KV} W_{UV}^{(h)}$$

_(Positional scores are computed separately by dotting each head's 64-dim positional query $$q_h^{\text{pe}}$$ against the shared $$k_{\text{rope}}$$.)\_

Now check the real decode memory bill for a single request (`B = 1`) at history length `L = 4,096`:

- The compressed cache $$c_{KV}$$ (`[1, 4096, 512]`) occupies just **`4.0 MiB`** (`4.5 MiB` with `k_rope`);
- Decompressing 128 heads of `K` and `V` (two `[1, 128, 4096, 128]` tensors) balloons VRAM to **`256.0 MiB`**.

That is a **64×** blow-up. It also burns roughly **`68.7 G`** extra multiply-adds ($$2 \times 4096 \times 128 \times 512 \times 128$$) per layer just to generate one token, handing back every byte of bandwidth MLA was built to save.

### 2.2 Shifting the Parentheses Left: How One Pair of Parentheses Saves 64× HBM

If decompressing `K` and `V` at decode time is a losing trade, can we compute exact multi-head attention directly over the `4.0 MiB` compressed cache—**without ever materializing `K` or `V`**?

No approximation is needed. All it takes is high-school matrix associativity: **$$(A \times B) \times C = A \times (B \times C)$$.** Both orders give the exact same answer, but the intermediate size depends completely on whether the parentheses wrap the length-`1` side or the length-`4096` side.

Start with **Stage 1: Scoring**. At decode time, the current query has length **`1`**. Head $$h$$ holds a query $$q_h^{\text{nope}}$$ of shape `[1, 128]` and dots it against $$K_h^{\text{nope}} = c_{KV} W_{UK}^{(h)}$$:

$$S_h^{\text{nope}} = q_h^{\text{nope}} \big(c_{KV} W_{UK}^{(h)}\big)^\top = q_h^{\text{nope}} \Big(\big(W_{UK}^{(h)}\big)^\top c_{KV}^\top\Big)$$

Line up the three concrete shapes for `B = 1`, `L = 4096`:

$$[1,\; 128] \;\times\; \Big([128,\; 512] \;\times\; [512,\; 4096]\Big)$$

Look closely at that **`1`** on the far left. Evaluating the right pair first (`[128, 512] × [512, 4096]`) sweeps along all `4096` history tokens for every one of the 128 heads, materializing `128 MiB` of `K`.

Now shift the parentheses one step left onto the length-**`1`** query:

$$S_h^{\text{nope}} = \underbrace{\Big(q_h^{\text{nope}} \big(W_{UK}^{(h)}\big)^\top\Big)}_{\tilde{q}_h:\;[1,\;512]} c_{KV}^\top$$

Now `[1, 128] × [128, 512] -> [1, 512]` runs first. Each head performs one tiny vector-matrix multiply on length `1`, turning its 128-dim query into a 512-dim "absorbed query" $$\tilde{q}_h$$. Stack all 128 heads into `[B, H, 512]` and dot them directly against the **single shared** `4.0 MiB` cache $$c_{KV}^\top$$. The `128 MiB` `K` table never exists.

Next is **Stage 2: Weighted Aggregation**. After adding positional scores and taking Softmax, head $$h$$ has attention weights $$\alpha_h$$ of shape `[1, 4096]` and multiplies them by $$V_h = c_{KV} W_{UV}^{(h)}$$:

$$O_h = \alpha_h \big(c_{KV} W_{UV}^{(h)}\big)$$

Line up the three shapes again: `[1, 4096] × ([4096, 512] × [512, 128])`. The right pair again sweeps the `4096` history axis and materializes `128 MiB` of `V`. Shift the parentheses left one more time:

$$O_h = \underbrace{\big(\alpha_h c_{KV}\big)}_{u_h:\;[1,\;512]} W_{UV}^{(h)}$$

Evaluating `[1, 4096] × [4096, 512] -> [1, 512]` first averages all history tokens directly in 512-dim latent space into **one** summary vector $$u_h$$. At the exit, multiply by $$W_{UV}^{(h)}$$ (`[1, 512] -> [1, 128]`) once to recover the head output.

Together, those two left shifts are DeepSeek-V2's **Weight Absorption**. They replace $$O(L \cdot H)$$ history decompression with two tiny $$O(1 \cdot H)$$ endpoint projections, cutting HBM history reads from `256.0 MiB` back down to `4.0 MiB` (`~4.1 MiB` total with query/output vectors).

![Animated comparison of MLA weight absorption: naive unpacking materializes 256.0 MiB of per-head K and V tensors, whereas reassociating projections onto the length-1 query streams directly over the 4.0 MiB shared latent cache](/assets/img/pllm/blog/assets/08-mla-absorption.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 2.3 Streaming Over Non-Contiguous Pages: 15-Line PyTorch Latent Attention

Moving that algebra into a paged engine adds two practical constraints. First, the $$L$$ slots of $$c_{KV}$$ are scattered across non-contiguous physical pages (or sparse `topk` indices). Second, at tens of thousands of tokens, we do not want to materialize a full `[B, H, L]` score matrix.

Pairing entry/exit absorption with FlashAttention-style **tiled online `logaddexp` rescaling** handles both. Stream `tile = 128` compressed slots `c_tile` and `r_tile` at a time, update each head's running log-partition `lse` and 512-dim accumulator `acc` on chip, and apply $$W_{UV}$$ once after the loop:

```python
def paged_latent_attention(q_nope, q_pe, latent_pages, rope_pages, w_uk, w_uv, scale, tile=128):
    # 1. Entry absorption: [B, H, 128] x [H, 512, 128] -> [B, H, 512], projected once at length 1
    q_abs = torch.einsum("bhd,hcd->bhc", q_nope.float(), w_uk.float())
    acc = torch.zeros_like(q_abs)
    lse = q_abs.new_full(q_abs.shape[:2], -float("inf"))

    # 2. Stream directly over compressed latent page tiles (or sparse topk slots), zero K/V materialization
    for c_tile, r_tile, valid_mask in iter_compressed_tiles(latent_pages, rope_pages, tile):
        scores = (torch.einsum("bhc,bkc->bhk", q_abs, c_tile)
                  + torch.einsum("bhr,bkr->bhk", q_pe.float(), r_tile)) * scale
        scores = scores.masked_fill(~valid_mask, -float("inf"))
        tile_lse = torch.logsumexp(scores, dim=-1)
        merged = torch.logaddexp(lse, tile_lse)
        finite = torch.where(merged.isneginf(), 0.0, merged)
        weights = (scores - tile_lse[..., None]).exp().masked_fill(~valid_mask, 0.0)
        acc = (acc * (lse - finite).exp()[..., None]
               + torch.einsum("bhk,bkc->bhc", weights, c_tile) * (tile_lse - finite).exp()[..., None])
        lse = merged

    # 3. Exit absorption: [B, H, 512] x [H, 512, 128] -> [B, H, 128], projected once after reduction
    return torch.einsum("bhc,hcd->bhd", acc, w_uv.float()).to(q_nope.dtype), lse
```

---

## 3. When Does Weight Absorption Lose? FLOP Crossover, Unified Capability, and 20-Line Reproduction

If one parenthesis shift cuts decode HBM reads by 64×, a natural question follows: **why not run weight absorption everywhere—including Prefill—and delete the unfolded path?**

Check the plain trade-off first. Unfolded attention computes dot products in head width $$d = 128$$. Absorbed attention computes them in latent width $$d_c = 512$$—**making every `(query, history)` interaction 4× wider**.

- **Decode ($$Q = 1, L = 4096$$)**: absorbing 1 query skips decompressing 4,096 history tokens. Huge win.
- **Prefill ($$Q = L = 4096$$)**: queries are just as long as history, so widening the $$Q \times L$$ attention loop by 4× burns far more FLOPs than decompressing `K` and `V` once and calling standard FlashAttention.

Write out non-positional multiply-adds (MACs) for query length $$Q$$ and history length $$L$$ ($$d_{\text{nope}} = d_v = d$$) to locate the exact crossover:

- **Unfolded path** (up-project $$L$$ tokens, then run $$Q \times L$$ attention in width $$d$$):
  $$\text{MACs}_{\text{unfold}} = 2 H L d_c d + 2 H Q L d = 2 H d L (d_c + Q)$$
- **Absorbed path** (absorb $$Q$$ queries/outputs, then run $$Q \times L$$ attention in width $$d_c$$):
  $$\text{MACs}_{\text{absorb}} = 2 H Q d_c d + 2 H Q L d_c = 2 H d_c Q (d + L)$$

Set $$\text{MACs}_{\text{absorb}} < \text{MACs}_{\text{unfold}}$$ and divide both sides by $$2 H d d_c Q L$$. Head count $$H$$ cancels out, leaving a clean reciprocal inequality:

$$\frac{1}{Q} - \frac{1}{L} > \frac{1}{d} - \frac{1}{d_c}$$

Plugging in DeepSeek's $$d = 128, d_c = 512$$ gives a right-hand side of $$\frac{3}{512} \approx \frac{1}{170.7}$$, separating every serving regime up front:

![FLOP ratio curve comparing weight-absorbed latent attention against unfolded attention across query lengths Q from 1 to 4096](/assets/img/pllm/blog/assets/08-mla-crossover.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

| Serving Regime            | Query $$Q$$ | History $$L$$ | Unfolded MACs | Absorbed MACs | FLOP Ratio (Absorb / Unfold) | Bottleneck & Optimal Path                                        |
| ------------------------- | ----------- | ------------- | ------------- | ------------- | ---------------------------- | ---------------------------------------------------------------- |
| Single-token decode       | `1`         | `4,096`       | `68.85 G`     | **`0.55 G`**  | **`0.008×` (124× fewer)**    | Bandwidth-bound; absorb (64× less HBM)                           |
| Speculative tree verify   | `32`        | `4,096`       | `73.01 G`     | **`17.72 G`** | **`0.24×` (4.1× fewer)**     | Transitional; weight absorption still wins                       |
| FLOP crossover point      | `164`       | `4,096`       | `90.73 G`     | `90.80 G`     | `1.00×`                      | Compute parity ($$L \to \infty$$ asymptote at `171`)             |
| Single-slot sparse `topk` | `1`         | `1`           | **`16.81 M`** | `16.91 M`     | `1.006×`                     | Fixed absorption slightly loses at $$L=1$$, wins for $$L \ge 2$$ |
| Long-prompt prefill       | `4,096`     | `4,096`       | **`618.5 G`** | `2,267.7 G`   | `3.67×` (approaches `4×`)    | Compute-bound; unfold to `d=128` FlashAttention                  |

Stepping back, every detail—GQA's 7:1 CTA packing, exact cache-pool variant matching, and MLA's prefill-vs-decode crossover—revolves around physical HBM layout.

That gives a clear design rule for custom attention: **never expose raw physical KV arrays to algorithm authors; expose a storage-agnostic attention capability.** When user code writes `out, lse = kv.attend(q, window=64)`, the same probe routes to KV-head-packed kernels on Qwen and Llama and switches to tiled latent absorption on DeepSeek V2 and V3—capturing cleanly into CUDA Graphs on both.

Run these 20 standalone lines of PyTorch to verify numerical equivalence (`~2e-7` max `float32` error) between unfolded `K/V` materialization and tiled latent absorption:

```python
import math, torch

torch.manual_seed(42)
B, H, L, dc, d, dr, tile = 1, 128, 512, 512, 128, 64, 128
q_nope, q_pe = torch.randn(B, H, d), torch.randn(B, H, dr)
c_kv, k_rope = torch.randn(B, L, dc), torch.randn(B, L, dr)
w_uk, w_uv = torch.randn(H, dc, d) / dc**0.5, torch.randn(H, dc, d) / dc**0.5
scale = 1.0 / math.sqrt(d + dr)

k_nope, v_full = torch.einsum("blc,hcd->bhld", c_kv, w_uk), torch.einsum("blc,hcd->bhld", c_kv, w_uv)
ref_scores = (torch.einsum("bhd,bhld->bhl", q_nope, k_nope) + torch.einsum("bhr,blr->bhl", q_pe, k_rope)) * scale
ref_out = torch.einsum("bhl,bhld->bhd", ref_scores.softmax(dim=-1), v_full)

q_abs = torch.einsum("bhd,hcd->bhc", q_nope, w_uk)
acc, lse = torch.zeros_like(q_abs), torch.full((B, H), -float("inf"))
for s in range(0, L, tile):
    c_t, r_t = c_kv[:, s : s + tile], k_rope[:, s : s + tile]
    sc = (torch.einsum("bhc,bkc->bhk", q_abs, c_t) + torch.einsum("bhr,bkr->bhk", q_pe, r_t)) * scale
    t_lse = torch.logsumexp(sc, dim=-1)
    m = torch.logaddexp(lse, t_lse)
    acc = acc * (lse - m).exp()[..., None] + torch.einsum("bhk,bkc->bhc", (sc - t_lse[..., None]).exp(), c_t) * (t_lse - m).exp()[..., None]
    lse = m
abs_out = torch.einsum("bhc,hcd->bhd", acc, w_uv)
print("max abs err:", (ref_out - abs_out).abs().max().item())
```

---

### Codebase Map

Full implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Storage-agnostic attention capability**: `@pllm.custom_attention` and `pllm.PagedKV`. `kv.attend(q, window=...)` spans both GQA paged KV caches and MLA compressed latent caches.
- **GQA windowed planning**: reuses the host's `FlashInferMetadataBuilder` persistent CUDA Graph workspace buffers.
- **GQA cache-pool isolation**: pairs strict subclass equality with `sink_first` ordering so `FullAttentionSpec` `isinstance` checks do not swallow `RSWASpec` eviction back to `null_block`.
- **MLA tiled latent absorption**: `paged_latent_attention` (entry $$W_{UK}^\top$$ absorption, paged online `logaddexp` reduction, and exit $$W_{UV}$$ projection).

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
