---
layout: post
title: "解码尾声的带宽账，与 5 行 IEEE 754 保序位变换"
title_en: "Bandwidth Accounting at the Decode Tail—and a 5-Line IEEE 754 Order-Preserving Bit Trick"
date: 2026-11-07 12:26:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "从 top-p 过滤后平均仅剩 4.83 个幸存词出发降维词表计算；对照 IEEE 754 位模式推导单条 uint64 整数比较实现“浮点降序 + 同分下标升序”，并提炼“锁种子逐词对账”与“盯 batch 最大耗时行”两把排障尺子（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "Autoregressive decoding ends in an HBM-bandwidth bottleneck over the vocabulary projection (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 4
pllm_code: "#04"
pllm_badge_zh: "极客拆解 · 尾声与位运算"
pllm_badge_en: "Deep Dive · Bit Tricks & Tail Bandwidth"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="解码尾声的带宽账，与 5 行 IEEE 754 保序位变换" data-title-en="Bandwidth Accounting at the Decode Tail—and a 5-Line IEEE 754 Order-Preserving Bit Trick" data-desc-zh="从 top-p 过滤后平均仅剩 4.83 个幸存词出发降维词表计算；对照 IEEE 754 位模式推导单条 uint64 整数比较实现“浮点降序 + 同分下标升序”，并提炼“锁种子逐词对账”与“盯 batch 最大耗时行”两把排障尺子（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="Autoregressive decoding ends in an HBM-bandwidth bottleneck over the vocabulary projection (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-11-07" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 自回归解码尾声卡在词表投影的显存带宽上。如果沿用全词表写法，在 152,064 列上做重打分或多趟排序，就会重读 1.1 GB 权重并反复扫描 78 MB 工作区。超过 99.99% 的带宽，其实都花在了已被 `top-p` / `min-p` 淘汰的候选列上。实测过滤后每行平均只剩 4.83 个幸存词。先单趟紧缩出幸存项，再按需稀疏读取权重做点积（仅约 35 KB），就能省掉整趟全词表访存。配合 5 行 IEEE 754 `float32` 到 `uint32` 的无分支保序变换，可以把“得分降序 + 下标升序”塞进单个 `uint64` 寄存器。新增的全词表显存往返由此压成零。单卡持有完整未分块量化 `lm_head` 且幸存集远小于词表时，这套归约稳定成立。配合按尾部上界分配的静态暂存区和单峰短路，还能消掉 `continuous batching` 下的长尾毛刺。若 `TP > 1` 切分词表维或采用块打包量化，则退回单趟拼接稠密乘加。

</div>

> **系统与架构专栏（4/14 · 极客拆解 · 尾声与位运算）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/04-sampler-tail-and-bit-hack.md)

往大模型解码循环末尾加一点自定义采样逻辑，数学式子其实只有一行。比如用在线训练的轻量预测器输出 $$g$$，去压低主干隐藏状态 $$h$$ 里的平庸候选词。在主模型做完 `top-k` / `top-p` / `min-p` 过滤后，我们只需对幸存候选按 $$(1 + \beta) s_i - \beta g_i$$ 重新打分，再抽样生成下一个词。

在单条请求的研究脚本里，顺手写出来的“定义式代码”很直白。先让 $$h$$ 和 $$g$$ 各自乘一次 `lm_head`，等过滤器把淘汰列填成 `-inf`，再调一行 `torch.where` 算出新得分：

```python
scores = torch.where(torch.isfinite(s), (1.0 + beta) * s - beta * pred, s)
```

把这几行代码原样接进 `continuous batching` 推理引擎，再打开性能剖析器，时间线却会给出一个反直觉的结果。前面二十多层 Transformer 都已经跑完了，最后这几行和词表打交道的收尾代码，花掉的 GPU 时间居然比执行一次 `lm_head` 本身还要长。

---

## 一、为什么几行重打分代码跑得比 `lm_head` 还慢？

先别急着动手改内核。把解码最后一步跨过 HBM 显存总线的数据体积算清楚，耗时倒挂的原因就一目了然。

以 7B 模型、`batch = 128` 条并发解码请求为例，词表大小 $$V = 152{,}064$$，隐藏层维度 $$H = 3{,}584$$。进入词表投影前，隐藏状态 `h`（`[128, 3584]`，`bfloat16`）体积不到 `0.92 MB`。投影阶段计算 `[128, 3584] × [3584, 152064]`，这点乘加总量对现代 GPU 的 Tensor Core 来说远不算瓶颈。耗时真正花在把 **`1.1 GB`** 的 `bfloat16` `lm_head` 权重从 HBM 搬进芯片上。出了 `lm_head` 之后，采样器转成 `float32` 的工作张量 `[128, 152064]` 也要占掉约 **`78 MB`** 显存。

![解码尾声两种重打分路径的 HBM 显存流量对比](/assets/img/pllm/blog/assets/04-decode-tail-funnel.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

对照这份字节账单，开头的定义式写法在带宽最拥挤的路段连交了两笔重税。第一笔，它为了引导向量 $$g$$，把 `1.1 GB` 的 `lm_head` 权重从头重读了一遍。第二笔，那行未融合的 `torch.where` 在即时执行模式下被拆成了 `isfinite`、类型转换、乘法、减法、选择等 7 个逐元素小内核。这 7 个内核在 `78 MB` 的全词表工作区上来回读写 7 趟，又多刷出约 `1.1 GB` 的显存流量。

问题建模到这里就很清楚了。在被显存带宽卡住的解码尾声，**优化目标不是削减算术指令，而是把新增的全词表 HBM 往返次数压成零**。凡是能搭着必经访存在寄存器里顺手算完的算术，几乎不增加额外耗时。

---

## 二、过滤之后还剩几个词？把全词表乘加倒过来算

既然承受不起第二遍读取 `1.1 GB` 权重，也承受不起在 15 万列上跑多趟扫描或基数排序，不妨换个方向提问。**经过 `top-p = 0.95`（温度 `0.8`）或 `min-p` 阈值过滤之后，那 `152,064` 列里到底还有几个词活着？**

与其凭经验猜测，不如直接在真实生成流里插个计数器。我们在 `652,000` 行实际解码输出上，统计了每行过滤后非 `-inf` 的候选词数量。分布呈现出明显的长尾形态：典型解码行的平均幸存词数只有 **`4.83`** 个，`99.997%` 的词表列已经被置为 `-inf`。即便算上 65 万行里最发散的一步，单行幸存词上限也停在 **`2,785`** 个，不足总词表的 `1.84%`。

![152,064 列词表经 top-p = 0.95 过滤后的幸存词数量比例](/assets/img/pllm/blog/assets/04-survivor-tail.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

看到 `4.83` 这个数字，计算顺序自然就该倒过来。绝大多数时候只有四五个候选词能活过阈值过滤。先拿 $$g$$ 去乘全部 `152,064` 列权重，再把 `99.997%` 的内积扔掉，纯属白烧带宽。

更省带宽的做法是先紧缩、再点积。等上游过滤器跑完，我们趁着单趟扫描过滤结果，把非 `-inf` 幸存词的得分与下标收集进一小块固定暂存区。随后只拿这四五个下标，去 `lm_head` 权重矩阵里按行稀疏读取。5 行 `bfloat16` 权重合计仅约 **`35 KB`**，相比 `1.1 GB` 缩减了三个数量级以上。接着在寄存器里跟 $$g$$ 做五次点积改写得分，并在同一个 Triton 内核里直接完成 Gumbel 随机抽样。

---

## 三、一条整数比较怎么同时排对浮点数和下标？

把“先紧缩幸存词、再稀疏点积”写成单趟 Triton 内核时，马上会撞上一个底层比较难题。

无论是在扫描过程中做寄存器与原子最大值归约，还是当某行幸存词偏多、需要调用 `tl.sort` 截断前 $$K$$ 名时，都得遵守确定性的复合决胜规则（tie-breaking）。规则很简单：**先按浮点得分 `logit`（`float32`）从大到小排；若两个词得分相等，再按词表下标 `token_id`（`uint32`）从小到大排。**

麻烦在于，GPU 寄存器与原子原语（如 Triton 的 `tl.maximum`、`tl.sort` 或底层整数 `atomicMax`）只接受**单个标量张量**。这里没法像 C++ `std::sort` 那样，传入比较两个字段的自定义 lambda。如果拆成多轮掩码分支分别比较得分和下标，寄存器占用与指令数都会翻倍。唯一出路是把 `(float32 logit, uint32 token_id)` 打包塞进同一个 `uint64` 无符号整数，让硬件用单条 `key_a > key_b` 整数指令同时决出胜负。

### 3.1 直接把 `float32` 比特当成 `uint32` 比大小，哪里会出问题？

要把 32 位浮点数塞进整数键的高 32 位，最直接的零开销尝试，就是按比特重解释（`bitcast`）成 `uint32`。这样硬转能不能保住原本的大小顺序？代几个具体数字写成十六进制，一试就清楚。

先试两个正浮点数 `+1.0f` 和 `+2.0f`。IEEE 754 `float32` 由三段比特拼成。最高位第 31 位是符号位 `S`（1 位），`[30:23]` 是偏置指数（8 位，偏置 `127`），`[22:0]` 是尾数（23 位）：

- `+1.0f`（$$S = 0$$，指数 `127`，尾数 `0`）的十六进制比特为 `0x3F800000`；
- `+2.0f`（$$S = 0$$，指数 `128`，尾数 `0`）的十六进制比特为 `0x40000000`。

按无符号整数比较，`0x3F800000 < 0x40000000`。**诶，正浮点数直接当成 `uint32` 比大小，顺序本来就是对的。** 这并不是巧合。IEEE 754 刻意把偏置指数放在尾数高位，初衷就是让非负浮点数从 `+0.0f`（`0x00000000`）到 `+inf`（`0x7F800000`）能直接复用整数比较器，按字典序递增。

问题出在负数上，而未归一化的词表 `logit` 恰恰大量落在负数区间。再拿 `-1.0f` 和 `-2.0f` 试一下。IEEE 754 浮点数不用整数的二进制补码，而是采用**“符号位 + 绝对值”（sign-magnitude）**表示。变负号只把第 31 位符号位 `S` 改成 `1`，低 31 位指数和尾数保持不变：

- `-1.0f` 的十六进制比特为 `0xBF800000`；
- `-2.0f` 的十六进制比特为 `0xC0000000`。

把这两个十六进制数直接当成 `uint32` 一比，两处顺序同时乱了套：

1. **负数整体跑到正数上面去了**：最高位 `S = 1`，导致 `-1.0f`（`0xBF800000`）的无符号值比 `+2.0f`（`0x40000000`）还要大。
2. **负数内部大小完全颠倒**：绝对值越大，低 31 位指数反而越大。结果更负的 `-2.0f`（`0xC0000000`）排在了 `-1.0f`（`0xBF800000`）前面。最负的 `-inf` 顶到了 `0xFF800000`，而 `-0.0f` 落在 `0x80000000`。

### 3.2 把拧着的实数轴掰直：5 行无分支保序位变换

看清 `-1.0f` 和 `-2.0f` 的两处颠倒，修复办法就顺着比特位自己冒出来了。我们要把非负数整体抬到 `uint32` 的上半区，同时把负数压回下半区，并把它的内部次序倒过来。

按符号位分两路处理，恰好各只需一次位运算：

1. **先归并正负零**：IEEE 754 里 `-0.0f`（`0x80000000`）与 `+0.0f`（`0x00000000`）数值相等，但比特不同。变换前先用 `logits = tl.where(logits == 0, 0.0, logits)` 统一成 `+0.0f`，防止同为零分的两个词分出先后。
2. **非负数（`S = 0`）翻最高位**：内部次序原本就是递增的，只需执行 `bits | 0x80000000` 把第 31 位设为 `1`。整段 `[+0.0f .. +inf]` 随之平移到上半区 `[0x80000000 .. 0xFF800000]`。其中 `+1.0f` 变为 `0xBF800000`，`+2.0f` 变为 `0xC0000000`。
3. **负数（`S = 1`）32 位全取反**：既要把最高位从 `1` 翻成 `0` 送进下半区，又要把低 31 位的绝对值完全倒序，一条按位取反 **`~bits`** 一步到位。代回刚才的负数核对：`-inf`（`0xFF800000`）变成 `0x007FFFFF`。`-2.0f`（`0xC0000000`）变成 `0x3FFFFFFF`，`-1.0f`（`0xBF800000`）变成 `0x407FFFFF`。若未提前归并 `-0.0f`，它也会落在紧挨 `+0.0f` 下方的 `0x7FFFFFFF`。

把变换后的十六进制排成一列核对：

```text
0x007FFFFF (-inf) < 0x3FFFFFFF (-2.0f) < 0x407FFFFF (-1.0f) < 0x80000000 (+0.0f) < 0xBF800000 (+1.0f) < 0xC0000000 (+2.0f) < 0xFF800000 (+inf)
```

整条实数轴从负无穷到正无穷，已经单调地铺在了 `[0x00000000 .. 0xFFFFFFFF]` 上。这条无分支公式 `sign ? ~bits : (bits | 0x80000000)` 在系统圈里大有来头。浮点数基数排序用它做预处理（Michael Herf 的 `FloatFlip` 和 NVIDIA CUB 的 `RadixSort`）。RocksDB 与 MySQL 构造按字节 `memcmp` 索引键（memcomparable key），背后也是同一条公式。

![IEEE 754 float32 符号指数尾数位翻转将负无穷至正无穷单调映射至 uint32 区间](/assets/img/pllm/blog/assets/04-ieee754-bitflip.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.3 拼进 `uint64` 复合键：一条整数指令完成同分决胜与掩码垫底

有了单调递增的 32 位 `ordered` 浮点键，只解决了第一优先级的得分降序。要让单条整数比较指令在得分相等时自动挑出更小的 `token_id`，还得补齐低 32 位与淘汰位编码。

做法很对称：把 `ordered` 左移 32 位放进 `uint64` 的高半区 `[63:32]`，低半区 `[31:0]` 填入 `0xFFFFFFFF - token_id`。这样“下标越小越优先”就翻转成了“无符号差值越大越优先”。至于已被上游过滤成 `-inf` 的非有限位置，直接置为全零键 `0`。哪怕最负的有限浮点数，变换后也大于 `0x007FFFFF`，全零键在无符号比较中永远自动垫底。

逆变换同样只需一行条件位运算。变换后最高位为 `1` 说明原数非负，异或 `0x80000000` 即可还原；最高位为 `0` 说明原数为负，按位取反 `~ordered` 就能还原。

![复合排序键 uint64 高低 32 位内存布局](/assets/img/pllm/blog/assets/04-uint64-key.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

整套复合键的编码与解码写成 Triton 内联函数，前后加起来只需 10 行无分支位运算：

```python
@triton.jit
def _keys(logits: tl.tensor, tokens: tl.tensor, finite: tl.tensor) -> tl.tensor:
    logits = tl.where(logits == 0, 0.0, logits)
    bits = logits.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    return tl.where(finite, (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - tokens.to(tl.uint32)), 0)

@triton.jit
def _decode(keys: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    ordered = (keys >> 32).to(tl.uint32)
    bits = tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ~ordered)
    return bits.to(tl.float32, bitcast=True), (0xFFFFFFFF - keys.to(tl.uint32)).to(tl.int32)
```

---

## 四、内核跑通之后：两处容易漏掉的线上陷阱

单趟紧缩与 `uint64` 复合键内核在基准测试里跑通，只算走完一半。放进 `continuous batching` 线上服务连续生成几十万步时，有两类隐蔽问题靠抽查文本或看平均耗时根本发现不了。

### 4.1 为什么连跑几千个词都一致，却在某一步突然整句分叉？

验证采样融合内核时，挑几条提示词看输出通不通顺，细微的舍入偏差几乎都会溜过去。可靠的核验方式是锁死随机种子，拿融合内核与全词表参考实现并排连跑几十万个 token。逐词比对，遇到第一个不一致的 token 立即停下来查现场。

首次对账时，前几千个输出词全部一致，跑到某一步却突然整句分道扬镳。把分叉那一行的候选分布拉出来比对，根因才浮出水面。融合内核在寄存器里全程用 `float32` 累加点积（入口偏置融合内核同理），而上游未量化的 `lm_head` 在写回显存时经历过一次 `bfloat16` 舍入。

绝大多数时候，这点 `1 ULP` 的尾数差不影响排序。但那一行恰好有一个边缘候选词，累积概率卡在 `top-p = 0.95` 的截断线上。少了一次 `bfloat16` 舍入，原本该被截掉的词留在了幸存池里。下游 Gumbel 抽样随之错开了一个随机数，整句输出就此改写。

定位到根因后，修复很直接：在寄存器点积末尾显式加上 `.to(bf16).to(fp32)` 对齐上游舍入台阶，并内联上游的 `gumbel_block_argmax` 抽样逻辑。重跑近 `300,000` 个 token 的逐词对账，不匹配数归零。

### 4.2 为什么把暂存区容量从 `256` 放大到 `4096` 反而更快？

第二节统计过，平均每行只有 `4.83` 个幸存词。按均值思维设参数，给每行分配静态容量 `K = 256` 的暂存区，看起来已经留出了五十倍余量。然而在真实语料压测下，剖析器每隔几十步就会冒出一个拉长整步耗时的毛刺。把 `K` 放大到 `4096`，实测反而比 `256` 更快。

把拖慢整个 `batch` 的那几行单独拎出来检查，暴露出两件只看均值看不到的现象：

- **`batch` 尾延迟耦合**：同一个 `batch` 的 128 行请求在一次内核网格里并发执行，整步完成时间等于 `max(row_0, ..., row_127)` 而非均值。哪怕 127 行都只有 5 个幸存词、几微秒跑完，只要撞上 1 行高熵分布超过 `256` 掉进多趟 `tl.sort` 慢路径，其余 127 个线程块就得干等。多花 `4 MiB` 暂存显存把 `K` 设到 `4096`（盖住经验上界 `2,785`），实质是用固定小缓冲买断多趟排序慢分支。
- **占 `0.12%` 的单峰未掩码行**：另一类触发慢分支的行恰恰相反，模型在那个位置极度笃定。第一名概率超过 `0.9999999`，单靠它一个词就跨过了 `top_p = 0.95`。上游过滤器走了提前返回的捷径，整行 `152,064` 列保持未改动的原始得分，一个 `-inf` 都没写。识破这条捷径后，我们在单趟扫描时顺手累加归一化指数和 `mass`。一旦发现整行无 `-inf` 且满足 `1.0 / mass >= top_p`，就直接对唯一峰值词做一次点积返回，这类毛刺随即消失。

用同样办法盯稳态显存水位，还顺手抓出过一个 PyTorch 算子注册陷阱。若用 `torch.library.wrap_triton` 包装变长批次内核并传入 `tuple[Tensor, ...]`，分发器会把张量元组当成编译期特化键缓存在全局表里。结果每步产生的临时张量都无法释放。改用 `@torch.library.custom_op` 接收 `list[Tensor]`，张量才会被视作普通运行期操作数正常回收。

---

## 五、适用边界与 20 行独立验证脚本

这套方案并非无条件适用。它的生效边界，由词表过滤分布与权重存储布局共同决定：

| 场景条件                                                                                      | 执行路径                                      | HBM `lm_head` 权重读取          | 原因与边界                                                                                     |
| --------------------------------------------------------------------------------------------- | --------------------------------------------- | ------------------------------- | ---------------------------------------------------------------------------------------------- |
| 单卡完整 `lm_head`（`TP = 1`，非块打包量化）且 `top-p` / `min-p` / `top-k` 过滤后 $$K \ll V$$ | **稀疏幸存行点积 + `uint64` 保序键融合内核**  | `1.1 GB + ~35 KB`（约 `1.00×`） | 线程块可按 `token_id` 直接寻址单行权重，7B 模型 128 并发在线训练加引导采样保持原生 `96%+` 吞吐 |
| 多卡词表维张量并行（`TP > 1`）、块交错打包量化权重，或无截断全词表采样（$$K \approx V$$）     | **批次维拼接稠密回退** `lm_head(cat([h, g]))` | `1.1 GB`（单趟合乘）            | 单卡线程块无法独立求取任意词表行点积，退回单次双倍行高矩阵乘，守住权重只读一遍的带宽底线       |

下面 20 行独立 Python 脚本无需 GPU，可直接在本地验证两件事。一是看 `-1.0f` 与 `-2.0f` 在原始 `uint32` 下如何反序；二是核对 5 行保序变换拼成 `uint64` 复合键后，在正负数、正负零、无穷大与同分决胜上的排序结果：

```python
import struct

f2u = lambda x: struct.unpack("<I", struct.pack("<f", 0.0 if x == 0.0 else x))[0]
u2f = lambda u: struct.unpack("<f", struct.pack("<I", u))[0]

def pack_key(logit: float, token_id: int, finite: bool = True) -> int:
    if not finite:
        return 0
    b = f2u(logit)
    ordered = (~b & 0xFFFFFFFF) if (b & 0x80000000) else (b | 0x80000000)
    return (ordered << 32) | (0xFFFFFFFF - token_id)

samples = [(-2.0, 9), (-1.0, 3), (-0.0, 8), (0.0, 2), (1.5, 42), (1.5, 7), (float("inf"), 1)]
print("raw uint32 (-2.0 > -1.0?):", hex(f2u(-2.0)), ">", hex(f2u(-1.0)), f2u(-2.0) > f2u(-1.0))

by_u64 = [s for s in sorted(samples, key=lambda s: pack_key(s[0], s[1]), reverse=True)]
by_ref = [s for s in sorted(samples, key=lambda s: (-s[0], s[1]))]
assert by_u64 == by_ref, f"mismatch: {by_u64} != {by_ref}"
print("uint64 composite order :", by_u64)
```

在解码尾声这类算力大量闲置、HBM 带宽决定耗时的阶段，顺手写下的全词表广播往往比主干算子本身更昂贵。先量清过滤后真正存活的数据规模，再用几行贴合硬件编码规范的位运算把复合比较塞回单个寄存器字长。很多看似必须扫全表的开销，原本就可以省去。

---

### 代码坐标

上述解码尾声带宽融合与 `uint64` 保序复合键实现位于开源项目 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM)：

- **采样引导与词表偏置装饰器入口**：`@pllm.guide_sampling`、`@pllm.add_logits`

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Autoregressive decoding ends in an HBM-bandwidth bottleneck over the vocabulary projection. Rescoring logits or running multi-pass radix sorts across all 152,064 columns re-streams 1.1 GB of weights and sweeps a 78 MB workspace repeatedly—spending over 99.99% of that traffic on candidates already killed by `top-p` / `min-p` filtering. Because filtered rows average just 4.83 surviving tokens, compacting survivors in one scan and gathering only their `lm_head` rows (~35 KB) eliminates full-vocabulary passes. Pairing that gather with a 5-line branchless IEEE 754 `float32`-to-`uint32` bijection packs `(logit_desc, token_id_asc)` into a single `uint64` register or atomic reduction with zero extra HBM round-trips. This holds whenever an unsharded, non-block-quantized `lm_head` sits on the local GPU and filtering keeps $$K \ll V$$—with `K = 4096` scratchpad sizing and single-winner short-circuiting to clear `continuous batching` tail spikes—while `TP > 1` or block-packed quantized weights fall back to a single batch-concatenated GEMM.

</div>

> **Systems & Architecture (4/14 · Deep Dive · Bit Tricks & Tail Bandwidth)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/04-sampler-tail-and-bit-hack.md)

Adding custom sampling guidance to the end of an LLM decode loop takes only one line of math. Suppose an online-trained predictor $$g$$ suppresses bland candidates in the trunk hidden state $$h$$. After `top-k` / `top-p` / `min-p` filtering trims the vocabulary, we rescore surviving candidates as $$(1 + \beta) s_i - \beta g_i$$ and draw the next token.

In a single-request research script, the "definition-style" PyTorch code writes itself. Project both $$h$$ and $$g$$ through `lm_head`, let the filter mask rejected columns to `-inf`, and call `torch.where`:

```python
scores = torch.where(torch.isfinite(s), (1.0 + beta) * s - beta * pred, s)
```

Drop those lines unchanged into a `continuous batching` serving engine, though, and the profiler trace flips expectations upside down. Twenty-plus Transformer layers have already finished, yet these last few vocabulary-level lines take more GPU time than `lm_head` itself.

---

## 1. Why Do Four Lines of Rescoring Run Slower Than `lm_head`?

Before touching any kernel code, count the bytes crossing the HBM bus at the end of a decode step. The slowdown becomes obvious immediately.

Take a 7B model serving `batch = 128` concurrent decode requests, with vocabulary size $$V = 152{,}064$$ and hidden width $$H = 3{,}584$$. Entering the vocabulary projection, hidden state `h` (`[128, 3584]`, `bfloat16`) takes less than `0.92 MB`. Computing `[128, 3584] × [3584, 152064]` barely exercises modern GPU Tensor Cores at `128` rows. Execution time is dominated by streaming **`1.1 GB`** of `bfloat16` `lm_head` weights out of HBM. Right after `lm_head`, the sampler's `float32` `[128, 152064]` workspace occupies another **`~78 MB`**.

![Decode-tail HBM traffic comparison between naive eager rescoring and fused survivor gather](/assets/img/pllm/blog/assets/04-decode-tail-funnel.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Measured against that byte budget, the naive snippet pays two heavy tolls on the most congested stretch of the step. First, it streams the `1.1 GB` `lm_head` weight matrix a second time just for $$g$$. Second, eager PyTorch breaks `torch.where` into 7 unfused elementwise kernels (`isfinite`, cast, multiply, subtract, select, and companions). Those 7 kernels read and write the `78 MB` workspace 7 times, burning another `~1.1 GB` of HBM traffic.

That sharpens the optimization goal cleanly. At the bandwidth-bound decode tail, **trimming arithmetic FLOPs buys almost nothing—the goal is driving extra full-vocabulary HBM round-trips to zero**. Any arithmetic folded into registers during a mandatory memory pass is effectively free.

---

## 2. How Many Tokens Actually Survive Filtering? Inverting the Pipeline

Once a second `1.1 GB` weight stream and multi-pass full-vocabulary scans are off the table, flip the question around. **After `top-p = 0.95` (at temperature `0.8`) or `min-p` thresholding masks the vocabulary, how many of those `152,064` columns are still alive?**

Rather than guessing, we instrumented a live generation stream and counted finite columns across `652,000` decode rows. The distribution is starkly heavy-tailed: a typical decode row leaves an average of just **`4.83`** surviving tokens, with `99.997%` of all `152,064` columns already set to `-inf`. Even the highest-entropy row across all `652,000` steps peaks at **`2,785`** survivors—less than `1.84%` of the vocabulary.

![To-scale surviving candidate share across 152,064 vocabulary columns after top-p = 0.95 filtering](/assets/img/pllm/blog/assets/04-survivor-tail.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Seeing `4.83` turns the execution order upside down. Only four or five candidates survive a typical decode step. Multiplying $$g$$ against all `152,064` columns just to throw away `99.997%` of the dot products is pure wasted bandwidth.

Inverting the pipeline eliminates that waste. Wait for upstream filtering to finish, then compact finite survivor scores and indices into a small fixed scratchpad during a single scan. Next, gather only those four or five rows from `lm_head`. Five rows of `bfloat16` weights total **`~35 KB`**—more than three orders of magnitude smaller than `1.1 GB`. Evaluate five dot products with $$g$$ in registers, and draw the Gumbel sample inside the same Triton kernel.

---

## 3. Packing Descending Floats and Ascending IDs into One Integer Comparison

Turning "compact survivors first, gather sparse rows second" into a single-pass Triton kernel immediately hits a low-level comparison constraint.

Whether the kernel tracks row maxima via register/atomic reductions or calls `tl.sort` to cap a high-entropy row at top-$$K$$, deterministic tie-breaking demands a two-field order. The rule is straightforward: **sort by `float32` `logit` descending first; when two tokens tie, break ties by `uint32` `token_id` ascending.**

The catch is that GPU register and atomic primitives (`tl.maximum`, `tl.sort`, integer `atomicMax`) accept only a **single scalar tensor**. There is no two-field comparator lambda like C++ `std::sort`. Splitting comparisons into multi-pass masks doubles register pressure and branch instructions. The cleanest escape hatch is packing `(float32 logit, uint32 token_id)` into one `uint64` unsigned integer, so hardware resolves both fields in a single `key_a > key_b` instruction.

### 3.1 What Breaks If We Reinterpret `float32` Bits Directly as `uint32`?

To place a 32-bit float into the upper half of an integer key, the simplest zero-cost attempt is reinterpreting its raw bits as `uint32` (`bitcast`). Does raw bitcasting preserve numerical order? Writing a few concrete numbers in hexadecimal answers the question immediately.

Start with `+1.0f` and `+2.0f`. An IEEE 754 `float32` packs three fields: a 1-bit sign `S` at bit 31, an 8-bit biased exponent (bias `127`) at bits `[30:23]`, and a 23-bit mantissa at bits `[22:0]`:

- `+1.0f` ($$S = 0$$, exponent `127`, mantissa `0`) has hex bits `0x3F800000`;
- `+2.0f` ($$S = 0$$, exponent `128`, mantissa `0`) has hex bits `0x40000000`.

Compared as unsigned integers, `0x3F800000 < 0x40000000`. **Wait: positive `float32` values already compare in the exact right order as `uint32`.** That is no accident. IEEE 754 placed the biased exponent above the mantissa specifically so non-negative floats from `+0.0f` (`0x00000000`) to `+inf` (`0x7F800000`) increase monotonically as unsigned integers.

The trouble starts with negative numbers—where unnormalized vocabulary logits routinely live. Test `-1.0f` and `-2.0f`. Because IEEE 754 uses **sign-magnitude** rather than two's complement, negating a float only sets bit 31 (`S = 1`) and leaves the lower 31 bits untouched:

- `-1.0f` has hex bits `0xBF800000`;
- `-2.0f` has hex bits `0xC0000000`.

Feed those two hex values to an unsigned `uint32` comparator, and two things break at once:

1. **Every negative float sits above every positive float**: because bit 31 is `1`, `-1.0f` (`0xBF800000`) compares larger than `+2.0f` (`0x40000000`).
2. **Negative floats compare backwards**: larger negative magnitude means a larger exponent in bits `[30:23]`. As a result, `-2.0f` (`0xC0000000`) looks _larger_ than `-1.0f` (`0xBF800000`), pushing `-inf` all the way up to `0xFF800000` while `-0.0f` sits at `0x80000000`.

### 3.2 Unfolding the Real Line: The 5-Line Branchless Bit Bijection

Once you see both inversions on `-1.0f` and `-2.0f`, the fix reads straight off the bits. We need to lift non-negative floats into the upper half of `uint32`, drop negative floats into the lower half, and reverse the negative magnitude bits.

Splitting on the sign bit handles both halves in one bitwise op each:

1. **Canonicalize signed zero first**: `-0.0f` (`0x80000000`) and `+0.0f` (`0x00000000`) are equal in value but differ in bits. Merge them up front with `logits = tl.where(logits == 0, 0.0, logits)` so tied zero scores never split.
2. **Non-negative floats (`S = 0`) — set bit 31**: their internal order is already ascending, so `bits | 0x80000000` shifts `[+0.0f .. +inf]` into `[0x80000000 .. 0xFF800000]`. Under this shift, `+1.0f` maps to `0xBF800000` and `+2.0f` maps to `0xC0000000`.
3. **Negative floats (`S = 1`) — invert all 32 bits**: a single bitwise NOT **`~bits`** flips bit 31 from `1` to `0` (dropping negatives into the lower half) while reversing the lower 31 bits at the same time. Checking our test values: `-inf` (`0xFF800000`) becomes `0x007FFFFF`, `-2.0f` (`0xC0000000`) becomes `0x3FFFFFFF`, and `-1.0f` (`0xBF800000`) becomes `0x407FFFFF`. An unmerged `-0.0f` would land at `0x7FFFFFFF`, right below `+0.0f`.

Line up the transformed hex outputs and verify:

```text
0x007FFFFF (-inf) < 0x3FFFFFFF (-2.0f) < 0x407FFFFF (-1.0f) < 0x80000000 (+0.0f) < 0xBF800000 (+1.0f) < 0xC0000000 (+2.0f) < 0xFF800000 (+inf)
```

The entire real line from `-inf` to `+inf` now maps monotonically onto `[0x00000000 .. 0xFFFFFFFF]`. This branchless formula—`sign ? ~bits : (bits | 0x80000000)`—has deep roots in systems engineering. It powers floating-point radix sort (Michael Herf's 2001 `FloatFlip` and NVIDIA CUB's `RadixSort`) as well as memcomparable index keys in RocksDB and MySQL.

![IEEE 754 float32 sign, exponent, and mantissa bit flip mapping negative infinity through positive infinity monotonically onto uint32](/assets/img/pllm/blog/assets/04-ieee754-bitflip.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

### 3.3 Packing the `uint64` Key: Resolving Tie-Breaks and Masked Slots in One Instruction

A monotonic 32-bit `ordered` float settles primary descending score order. Resolving ascending `token_id` ties and rejected `-inf` columns in the same instruction only takes the lower 32 bits of a `uint64`.

Shift `ordered` into bits `[63:32]`, and pack `0xFFFFFFFF - token_id` into bits `[31:0]`. That flips "smaller token ID wins" into "larger unsigned difference wins." Map non-finite `-inf` slots directly to `0`. Since even the most negative finite float maps above `0x007FFFFF`, `0` always sorts dead last.

Decoding is equally symmetric. Bit 31 of `ordered` is `1` if and only if the original float was non-negative (`ordered ^ 0x80000000` restores it), and `0` if negative (`~ordered` restores it).

![Composite uint64 sort key upper and lower 32-bit register layout](/assets/img/pllm/blog/assets/04-uint64-key.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Written as inline Triton helpers, encoding and decoding take 10 branchless lines total:

```python
@triton.jit
def _keys(logits: tl.tensor, tokens: tl.tensor, finite: tl.tensor) -> tl.tensor:
    logits = tl.where(logits == 0, 0.0, logits)
    bits = logits.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    return tl.where(finite, (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - tokens.to(tl.uint32)), 0)

@triton.jit
def _decode(keys: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    ordered = (keys >> 32).to(tl.uint32)
    bits = tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ~ordered)
    return bits.to(tl.float32, bitcast=True), (0xFFFFFFFF - keys.to(tl.uint32)).to(tl.int32)
```

---

## 4. After the Kernel Runs: Two Subtle Production Traps

Getting single-pass survivor compaction and `uint64` bit-key reductions running fast in a microbenchmark is only half the job. Across hundreds of thousands of `continuous batching` steps, two subtle issues hide completely from casual prompt checks and mean-latency averages.

### 4.1 Why Did Thousands of Identical Tokens Suddenly Diverge Mid-Sentence?

Checking a custom sampler kernel by reading a few generated paragraphs lets subtle numerical drift slip right past. Instead, lock the random seed and run the fused kernel side by side against the naive full-vocabulary reference across hundreds of thousands of tokens. Compare token by token, and stop on the first mismatch.

On our first parity run, several thousand tokens matched identically before an entire sentence suddenly branched off. Inspecting the candidate distribution on that diverging step explained why. Our fused kernel accumulated dot products in `float32` registers (as did the companion logit-bias kernel), whereas upstream's unquantized `lm_head` rounded its projection through `bfloat16` on the way to HBM.

Almost everywhere, that `1 ULP` difference is harmless. On that one step, however, a borderline candidate sat right on the `top-p = 0.95` cumulative probability cutoff. Skipping intermediate `bfloat16` rounding kept one extra token alive in the survivor pool, shifting the downstream Gumbel draw and rewriting every token that followed.

The fix is straightforward: add an explicit `.to(bf16).to(fp32)` at the end of the register dot product to match upstream's rounding staircase, and inline upstream's `gumbel_block_argmax` draw. Re-running parity across `300,000` generated tokens brought mismatches down to zero.

### 4.2 Why Did Growing the Scratchpad from `256` to `4096` Run Faster?

Section 2 measured an average of `4.83` survivors per row. Sizing the static per-row scratchpad `K` to `256` therefore looks fifty times larger than needed. Yet under realistic load, profiler traces showed periodic latency spikes every few dozen steps—and raising `K` to `4096` ran _faster_ than `256`.

Inspecting the specific rows behind those spikes uncovered two phenomena that `batch` averages hide:

- **Batch straggler coupling**: All 128 requests in a `batch` execute concurrently in one kernel launch, so step time equals `max(row_0, ..., row_127)` rather than the mean. Even when 127 rows finish 5 dot products in microseconds, a single high-entropy row exceeding `256` survivors drops into the multi-pass `tl.sort` overflow path while 127 thread blocks wait. Spending `4 MiB` of scratch memory to set `K = 4096` (above the empirical `2,785` ceiling) buys out the multi-pass overflow branch completely.
- **The `0.12%` unmasked single-winner rows**: Another group of slow-path rows was not uncertain at all—the model was overwhelmingly confident. Its top-1 token had probability above `0.9999999`, clearing `top_p = 0.95` on its own. Upstream's filter took an early-exit shortcut and returned all `152,064` raw logits unmodified without writing a single `-inf`. Accumulating the softmax denominator `mass` during the scan and short-circuiting directly to one argmax dot product whenever zero `-inf` appear and `1.0 / mass >= top_p` removed those spikes completely.

Monitoring steady-state memory watermarks the same way also caught a PyTorch dispatcher trap. Wrapping a variable-batch Triton kernel with `torch.library.wrap_triton` and passing `tuple[Tensor, ...]` causes the dispatcher to cache the tensor tuple as a compile-time specialization key, pinning temporary tensors on every step. Registering `@torch.library.custom_op` with `list[Tensor]` treats them as normal runtime operands instead.

---

## 5. Applicability Boundaries and 20-Line Verification Script

Whether sparse survivor gather applies depends jointly on the post-filter candidate distribution and how `lm_head` weights are laid out in memory:

| Regime                                                                                                                                | Execution Path                                                             | HBM `lm_head` Weight Traffic | Boundary & Reason                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Local unsharded `lm_head` (`TP = 1`, non-block-quantized) with `top-p` / `min-p` / `top-k` filtering ($$K \ll V$$)                    | **Fused survivor compaction + `uint64` bit-key + sparse row dot products** | `1.1 GB + ~35 KB` (`~1.00×`) | Thread blocks address individual `token_id` weight rows directly; sustains `96%+` of baseline throughput on 7B 128-way online training + guided sampling |
| Vocabulary-sharded tensor parallelism (`TP > 1`), block-packed quantized weights, or unfiltered full-vocab sampling ($$K \approx V$$) | **Batch-concatenated dense fallback** `lm_head(cat([h, g]))`               | `1.1 GB` (single pass)       | Local thread blocks cannot evaluate arbitrary vocabulary rows independently; concatenating `[h; g]` streams the `1.1 GB` matrix once                     |

Run these 20 standalone Python lines (no GPU required) to verify both halves of the trick. You can watch `-1.0f` vs `-2.0f` invert under raw `uint32` bitcasting, then check that the 5-line bit bijection packed into `uint64` matches reference `(-logit, token_id)` ordering across negatives, signed zeros, ties, and infinities:

```python
import struct

f2u = lambda x: struct.unpack("<I", struct.pack("<f", 0.0 if x == 0.0 else x))[0]
u2f = lambda u: struct.unpack("<f", struct.pack("<I", u))[0]

def pack_key(logit: float, token_id: int, finite: bool = True) -> int:
    if not finite:
        return 0
    b = f2u(logit)
    ordered = (~b & 0xFFFFFFFF) if (b & 0x80000000) else (b | 0x80000000)
    return (ordered << 32) | (0xFFFFFFFF - token_id)

samples = [(-2.0, 9), (-1.0, 3), (-0.0, 8), (0.0, 2), (1.5, 42), (1.5, 7), (float("inf"), 1)]
print("raw uint32 (-2.0 > -1.0?):", hex(f2u(-2.0)), ">", hex(f2u(-1.0)), f2u(-2.0) > f2u(-1.0))

by_u64 = [s for s in sorted(samples, key=lambda s: pack_key(s[0], s[1]), reverse=True)]
by_ref = [s for s in sorted(samples, key=lambda s: (-s[0], s[1]))]
assert by_u64 == by_ref, f"mismatch: {by_u64} != {by_ref}"
print("uint64 composite order :", by_u64)
```

At the bandwidth-bound decode tail, casual full-vocabulary broadcasts often cost more than the trunk projection itself. Measure how few candidates survive thresholding, then lean on the bit-level structure of IEEE 754 to pack multi-field comparisons into a single machine word. Most full-table passes never needed to touch HBM in the first place.

---

### Codebase Map

The decode-tail bandwidth fusion and `uint64` order-preserving key implementation live in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Guided sampling and vocabulary logit-bias decorator entry points**: `@pllm.guide_sampling`, `@pllm.add_logits`

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
