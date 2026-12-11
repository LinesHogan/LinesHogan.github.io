---
layout: post
title: "图是死的，表是活的：怎么在冻结的 CUDA Graph 里偷渡动态指针？"
title_en: "Dead Graphs, Live Tables: Smuggling Dynamic Pointers and Autograd Inside Frozen CUDA Graphs"
date: 2026-08-31 12:24:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "借用无绑定描述符表（Bindless Descriptor Table）与空位吸收槽建模静态图动态寻址，展示如何把外部搬家张量的裸指针当成 int64 填表并在 Triton 内还原，以及从流捕获视角隔离预热写入、跨流 GC 与纯函数编译器克隆冲突（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "Serving engines capture decode steps into static CUDA Graphs to eliminate CPU launch overhead, freezing every kernel's tensor shapes and entry base addresses at capture time (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 6
pllm_code: "#06"
pllm_badge_zh: "极客拆解 · 静态图寻址"
pllm_badge_en: "Deep Dive · Frozen Graphs"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="图是死的，表是活的：怎么在冻结的 CUDA Graph 里偷渡动态指针？" data-title-en="Dead Graphs, Live Tables: Smuggling Dynamic Pointers and Autograd Inside Frozen CUDA Graphs" data-desc-zh="借用无绑定描述符表（Bindless Descriptor Table）与空位吸收槽建模静态图动态寻址，展示如何把外部搬家张量的裸指针当成 int64 填表并在 Triton 内还原，以及从流捕获视角隔离预热写入、跨流 GC 与纯函数编译器克隆冲突（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="Serving engines capture decode steps into static CUDA Graphs to eliminate CPU launch overhead, freezing every kernel's tensor shapes and entry base addresses at capture time (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-08-31" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 推理引擎用静态 CUDA Graph 省掉 CPU 发射开销，代价是捕获时锁死张量形状与入口基地址。可在 `continuous batching` 下做逐请求在线训练时，活跃 `Batch Size`、请求行位置和上游张量地址每步都在变。直接把张量绑进静态图，要么触发频繁重录，要么读到悬空指针。借用图形 API 的无绑定描述符表思路，可以把静态算子与动态内存彻底拆开。我们用固定槽号表消化行洗牌，用不对称的只读 `Padding Sink` 列在单张满容量图里吸收空行。至于动态搬家的外部张量，设备指针在硬件上本就是普通的 `int64` 整数。每步把裸地址写进固定缓冲，再让 Triton 在寄存器里还原解引用即可。只要损失在 `dim=0` 上保持行独立，并隔离预热写入、跨流 `gc` 与防御性克隆，单张图就能零重录、零 `D2H` 同步跑通在线训练。

</div>

> **系统与架构专栏（6/14 · 极客拆解 · 静态图寻址）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/06-cuda-graph-pointer-smuggling.md)

在单请求脚本里写一段在线学习循环并不难。每解码生成一个词，就拿首尾层隐藏状态算一次损失，再反向求导，用 `AdamW` 更新该请求私有的轻量权重。可一旦把它搬进并发推理引擎，撞上的第一道性能墙往往不在 GPU，而在 CPU。

逐字解码时，每条请求每步只处理 1 个词。GPU 跑完一个轻量算子只需几微秒。可 CPU 每发射一次算子，都要穿过 Python 解释器、PyTorch 分发器和 CUDA 驱动。在 0.5B 模型上关掉静态图后，光 CPU 发射间隙就会让吞吐直接掉一半。在线训练加上反向求导和动量更新，单步要连续发射五六十个小算子。要消掉这笔主机侧发射开销，就必须像主干模型那样把它录进静态 CUDA Graph。

![即时执行 CPU 发射间隙与静态 CUDA Graph 单次提交回放时序对比](/assets/img/pllm/blog/assets/06-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

可两边把约束摆到台面上，冲突就正面撞上了。CUDA Graph 要求算子看到的**张量形状保持不变、入口基地址（`data_ptr`）保持不变，且全程零 `D2H` 同步等待**。外层的 `continuous batching` 调度器却恰恰每步都在变。在场的活跃 `Batch Size` 在变，哪条请求排在当前 `batch` 的第几行也在变。甚至上游模块（如采样器）递过来的输入张量，隔几步就会释放旧显存块，换到新的显存地址。

---

## 一、图是死的，表是活的：请求每步都在换位置，静态图怎么找对状态？

“指令流必须固定，操作对象却每步都在挪动”并不是新问题。操作系统虚拟内存页表，以及图形 API 的**无绑定描述符表（`Bindless Descriptor Table`）**，早就给过成熟解法。着色器代码编译后不再改动，只绑定一张基地址不变的整数描述符表。每帧绘制前，CPU 把本帧要读的资源槽位和地址填进表里，GPU 顺着表做一次间接寻址。

把同一套结构搬进 PyTorch 与 Triton，动态训练图的数据布局就收束成一句话：**图是死的，表是活的。**

引擎启动时，我们按最大并发容量一次性分配两块基地址保持不变的显存。一块是分页物理槽池 `pool[capacity, *field_shape]`，用来存放各参数字段与优化器状态。另一块是约 `20 KB` 的固定基地址 `int64` 路由表 `TableLayout`。每步回放前，CPU 在锁页内存里填好这张整数表，再异步拷贝上卡，耗时约 `6 µs`。

有了这张表，第一层动态性——**请求在 `batch` 内的行位置每步洗牌**——立刻就能消解。假设第 $$t$$ 步第 0 行排的是请求 A。到了第 $$t+1$$ 步，前序请求结束，第 0 行换成了请求 C。图内内核不绑定任何具体请求的私有张量，只绑定 `pool` 基地址与 `TableLayout` 基地址。执行时，内核先从表的 `rows` 段读出当前行的源槽号 `src` 与目标写槽号 `dst`。接着从 `pool[src]` 读参数，算完再写回 `pool[dst]`。外层调度器每步怎么重排请求顺序，改动的都只是表里的几个 `int64` 槽号。

---

## 二、当前 batch 不满最大容量时：怎么靠一列空位吸收槽省掉多档位重录？

槽号间接寻址解决了满编时的行洗牌问题，**但线上流量很少刚好卡在最大容量上。** 假设容量上限设为 $$R = 128$$ 行、$$S = 128$$ 个请求状态。低谷期某一步只来了 30 条活跃请求，剩下的 98 行空位怎么塞进静态图？

无状态前向推理的常见做法，是按 `Batch Size` 分档录制十几张不同尺寸的 CUDA Graph。但在线训练包含反向求导，每张图都会在私有显存池里常驻一份反向激活缓冲。一旦按 `(行数, 状态数)` 组合分档录图，多份私有激活池叠加起来，很快就会挤占本该留给 KV Cache 的显存。

想只录**唯一一张满容量（$$R = 128$$）静态图**，填进去的 98 行空位就必须守住三条底线。前向读取不能因无效槽号算出 `NaN`，反向求导不能把空行梯度混进真实参数，优化器更新也不能覆写 `pool` 里的有效槽位。为此，我们在 `TableLayout` 的读写列数上做了一次不对称切分。源槽表 `sources` 开 `S + 1` 列（`0..S`），目标写槽表 `destinations` 只开 `S` 列（`0..S-1`）。多出来的第 `S` 列，专门留作只读的**空位吸收槽（`Padding Sink`）**：

- **读取段**：空行 `rows[30..127]` 的状态号统一填 `S`，`sources[..., S]` 固定填 `-1`。读取内核遇到负槽号后按掩码返回 `0.0`，从源头避开越界与 `NaN`。
- **求导段**：每行损失乘上 `active_mask`（空行对应 `0.0`），确保空行不对真实状态产生梯度。
- **写入段**：`destinations` 表根本没有第 `S` 列。写回内核只遍历 `0..S-1` 列，空行结果直接丢弃，零显存落盘。

![固定形状路由表与读写列数不对称的空位吸收槽架构](/assets/img/pllm/blog/assets/06-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

这样一来，无论本步进场 1 条还是 128 条请求，静态图跑的都是同一套固定形状运算。这套“在表与槽位上消解分支”的思路，也顺带解决了按运行期数值触发的局部更新。即便算法要求只在损失大于阈值时才更新参数，CPU 也无需调 `.tolist()` 触发 `D2H` 同步。CPU 只需先为在场请求都预分配好新槽位 `dst`。图内内核如果发现某行未命中更新条件，直接把旧槽位 `pool[src]` 拷进 `pool[dst]` 即可。

---

## 三、上游张量隔几步就换显存地址：怎么把裸指针装进 int64 表里带进死图？

状态池 `pool` 和路由表 `TableLayout` 由我们自己分配，可以在整个服务周期内锁住基地址。**但宿主引擎上游递过来的外部张量（如采样器刚产出的反馈张量），生命周期不归我们管。** 每当上游随并发波动调整 `Batch Size`，PyTorch 缓存分配器就可能释放旧显存块（如 `0x7f881200`）。紧接着，它会在新地址（如 `0x7f889a00`）重新分配一块显存。

初看这像个死结。如果捕获时把外部 `Tensor` 直接作为算子参数传进图里，旧地址 `0x7f881200` 就会被写死进指令流。下一步回放时，内核就会读到已经释放的悬空地址。可如果不把外部张量传进图里，图内算子又怎么读到上游数据？

剥开 PyTorch 的 `Tensor` 包装往下看一眼硬件表示，破局点就在眼前。**诶，在 64 位统一虚拟寻址（UVA）的现代 GPU 上，设备指针（`T*`）物理上不就是一个普通的 `int64` 整数吗？**

CUDA Graph 只限制内核入口参数的缓冲基地址不能变。至于这个固定缓冲里存的 `int64` 整数每步换成什么值，图并不关心。既然如此，外部张量根本不必作为图参数传入。每步回放前，CPU 调一次 `external_tensor.data_ptr()`，取出它本步的 64 位裸地址。随后把裸地址与二维步长 `(stride0, stride1)` 当成三个普通 `int64`，写入固定路由表（如 `0xAAAA0000`）的 `descriptor[0..2]`。图内内核每次解引用时，自然就跟着跳到了新分配的活跃显存块上。

![直接绑定外部张量参数在显存重分配后产生悬空读取，而固定地址 int64 表间接寻址随每步更新切换到新显存块](/assets/img/pllm/blog/assets/06-pointer-swing.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

落到 Triton 内核里，从恒定地址 `descriptor` 读出 `int64`，在寄存器还原为指针 `T*` 并按行收集数据，只需 10 行代码：

![从固定基地址路由表读取 int64 描述符并在 Triton 寄存器中还原二维设备指针](/assets/img/pllm/blog/assets/06-fig3.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

```python
@triton.jit
def _gather_rows(descriptor, rows, output, width: tl.constexpr):
    row = tl.program_id(0) // tl.cdiv(width, 256)
    col = (tl.program_id(0) % tl.cdiv(width, 256)) * 256 + tl.arange(0, 256)
    # 捕获期只绑定恒定的 descriptor 基地址；运行期将读出的 int64 转回类型指针解引用
    address = tl.load(descriptor).to(tl.pointer_type(output.dtype.element_ty))
    stride0 = tl.load(descriptor + 1)
    stride1 = tl.load(descriptor + 2)
    index = tl.load(rows + row)
    value = tl.load(address + index * stride0 + col * stride1, col < width, 0)
    tl.store(output + row * width + col, value, col < width)
```

一行 `.to(tl.pointer_type(...))`，就把静态图的捕获生命周期与上游张量的动态分配生命周期彻底拆开了。

---

## 四、录制器到底录下了什么：为什么预热、跨流 GC 和 `torch.compile` 会轮流踩坑？

靠一张 `int64` 路由表消解三层动态寻址后，真正在线上跑有状态 CUDA Graph，还是会遇到几类怪问题。比如线上权重被莫名改乱、偶发捕获报错，或者套上编译器融合后延迟反而升高。

这些问题不必当成零散口诀去死记，它们都能从同一个底层机制直接推出来。**CUDA Graph 录制器不理解 Python 的数学意图，只记录捕获期间落到当前流的显存写入与分配器事件。** **与此同时，原地改写状态池的执行方式，又与追求纯函数无副作用的图编译器直接冲突。**

顺着这两条机制往下推，三类常见现场的原因与解法就一目了然了：

1. **预热和捕获执行的是真指令，原地写算子不屏蔽就会污染线上状态。**  
   调 `torch.cuda.graph` 录图前，通常要先在私有流上跑 3 轮 warmup，让 cuBLAS 和 Triton 完成惰性工作区分配。如果图末尾挂着原地改写状态池的分页 `AdamW`，3 轮预热加 1 轮捕获就会拿未初始化的临时缓冲把真实参数连覆写 4 次。解法直接对应上面的机制：预热与捕获前先调 `destinations.fill_(-1)` 屏蔽所有目标写槽。这样 4 轮操作对状态池就退化成了纯只读，录完回放时再填回真实目标槽号即可。
2. **分配器事件也会被录进流里，后台跨流 `gc` 析构会直接打断捕获。**  
   线上偶发 `operation not permitted when stream is capturing` 时，大家常先查有没有误调 `.item()`。真正容易漏掉的，其实是后台的 Python 循环垃圾回收器（`gc`）。捕获中途分配 Python 包装对象时，一旦触达计数阈值，`gc` 就可能当场析构一个死张量。如果这个张量几步前在**另一条 CUDA Stream** 上用过，它的 C++ 析构函数就会向分配器发出跨流释放通知。这个事件一插进当前捕获流，录图就会立刻报错中止，所以捕获窗口外围必须用 `gc.disable()` 护住。顺带一提，在图内使用设备端条件 `IF` 节点时也有类似的池生命周期坑。PyTorch C++ 底层进出条件作用域会把图显存池引用计数加两次，但 `CUDAGraph.reset()` 只减一次。遇到图池显存泄漏时核对引用计数，就能定位到需要手动补一次池作用域释放。
3. **原地状态池遇上 `@torch.compile` 时，要看 Profiler 总耗时而不能只数内核数。**  
   把训练步录进静态图后，很容易想到再套一层 `@torch.compile` 把碎算子融合成大内核。实测套上之后，旁路流每步发射的内核数确实从 `59` 个降到了 `25` 个。但单步 GPU 总耗时反而从约 **`180 µs` 退化到了近 `260 µs`**。打开 Profiler 一看，编译器在 `AdamW` 前塞进了一个耗时近 `40 µs` 的 `clone_paged_adamw_slice` 内核。原因是 `AOTAutograd` 的函数式化（Functionalization）要求图内算子满足纯函数无副作用语义。它看到内核往常驻大池子的切片里原地写数据，便先把切片克隆出一份副本，算完再拷回去。CUDA Graph 已经省掉了 CPU 发射开销，此时盲目叠加纯函数编译，反而白付了一笔显存带宽。

---

## 五、单图零重录的收益与适用边界

这套固定 `int64` 描述符表机制，目前支撑着 **[pLLM](https://github.com/LinesHogan/pLLM)** 的全部逐请求在线训练静态图。在 7B 模型、128 并发下，CPU 每步异步更新 `20 KB` 路由表约耗时 `6 µs`。GPU 回放包含前向损失、反向求导与分页 `AdamW` 的完整训练图约耗时 `600 µs`，全程零重录、零 `D2H` 同步。

工程上没有白吃的午餐。用不对称 `Padding Sink` 与 `int64` 指针表换取“单图零重录”，需要明确守住两条边界：

1. **低并发时段的满编矩阵乘开销**：活跃请求低于容量上限 $$R$$ 时，空行虽不触发显存写回，但仍会陪跑前向与反向矩阵乘。部署时应按实际峰值并发配置 $$R$$，不要无谓放大单图容量。
2. **损失函数在 `dim=0` 上的行独立性约束**：有效行与 `Padding Sink` 空行同处一个 `batch` 张量，损失与归一化算子必须在 `dim=0` 上保持独立。一旦混入未掩码修正的跨行求均值，空位行的 `0.0` 就会直接改变正常请求的梯度尺度。

---

### 代码坐标

对应的静态图描述符表与跨步指针间接寻址实现位于 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM)：

- **固定基地址路由表与不对称空位吸收槽（`TableLayout` / `Padding Sink`）**：状态池路由与单图捕获运行时
- **外部动态张量 `int64` 描述符间接收集内核**：Triton `_gather_rows` 与分页 `AdamW` 图执行路径

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Serving engines capture decode steps into static CUDA Graphs to eliminate CPU launch overhead, freezing every kernel's tensor shapes and entry base addresses at capture time. Under `continuous batching`, however, per-request online training faces changing active `Batch Size`s, shuffling request rows, and upstream buffers that reallocate at new HBM addresses. Binding tensors directly either triggers frequent recaptures or bakes dangling pointers into the graph. Borrowing **Bindless Descriptor Tables** from graphics APIs decouples static ops from live memory targets: fixed slot tables absorb row shuffling, and an asymmetric read-only `Padding Sink` column absorbs partial batches inside a single full-capacity graph. For moving upstream tensors, GPU device pointers are physically plain `int64` integers—writing them into a fixed buffer each step lets Triton cast them back in registers. As long as losses stay independent along `dim=0` and stream side effects (warmup stores, cross-stream `gc` frees, defensive clones) are isolated, one static graph runs dynamic online training with zero recaptures and zero `D2H` sync.

</div>

> **Systems & Architecture (6/14 · Deep Dive · Frozen Graphs)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/06-cuda-graph-pointer-smuggling.md)

Getting an online learning loop working in a single-request script is straightforward. On each generated token, compute a loss from hidden states, run `autograd` backward, and step per-request `AdamW` weights. Moving that loop into a concurrent serving engine hits an immediate wall—and that first wall is not on the GPU, but on the CPU.

During autoregressive decode, each request processes 1 token per step. A small GPU kernel finishes in a few microseconds. Launching it from Python, however, walks through the interpreter, the PyTorch dispatcher, and the CUDA driver. Disabling CUDA Graphs on a 0.5B model cuts throughput in half from CPU launch gaps alone. Add backward gradients and optimizer updates, and one step launches fifty to sixty small kernels. To erase that host-side launch overhead, online training must live inside a static CUDA Graph just like the trunk model.

![Eager CPU kernel launch gaps versus static CUDA Graph single-launch replay](/assets/img/pllm/blog/assets/06-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Put both sets of constraints side by side, and they collide head-on. CUDA Graphs require **constant tensor shapes, constant kernel entry base pointers (`data_ptr`), and zero `D2H` synchronization**. Yet the outer `continuous batching` scheduler changes every step. Active `Batch Size` changes, request row positions shuffle, and upstream tensors (such as sampler feedback buffers) periodically free old blocks and reallocate at new HBM addresses.

---

## 1. Dead Graphs, Live Tables: When Requests Shuffle Rows Every Step, How Does a Frozen Graph Find Their State?

"Fixed instruction stream, moving memory targets" is not a new problem. OS virtual memory page tables and **Bindless Descriptor Tables** in Vulkan and DirectX 12 solved it long ago. Compiled shader code never changes because it binds a single fixed-address integer table. Before each frame, the CPU writes active resource slots and addresses into that table, and the GPU dereferences them indirectly.

Carry that pattern into PyTorch and Triton, and the runtime data layout reduces to six words: **dead graphs, live tables.**

At engine startup, we allocate two buffers whose base addresses never change. One is a paged physical state pool `pool[capacity, *field_shape]` holding parameter and optimizer pages. The other is a `~20 KB` fixed-address `int64` routing table `TableLayout`. Before each replay, the CPU populates this table in pinned host memory and copies it asynchronously to HBM in `~6 µs`.

With `TableLayout` in place, the first layer of dynamism—**requests shuffling row positions every step**—dissolves immediately. Suppose Request A sits at row 0 on step $$t$$. On step $$t + 1$$, an earlier request finishes and Request C moves into row 0. Graph kernels never bind per-request tensors; they bind only the `pool` base pointer and the `TableLayout` base pointer. At runtime, kernels read `src` and `dst` slot IDs from the table's `rows` segment, load from `pool[src]`, and store back to `pool[dst]`. Reshuffling requests across steps merely updates a handful of `int64` integers in the table.

---

## 2. When a Partial Batch Arrives Below Capacity: How Does One Padding Sink Column Avoid Multi-Bucket Recapture?

Slot indirection handles row shuffling at full capacity, **yet production traffic rarely sits pinned at max capacity.** Suppose capacity is configured for $$R = 128$$ rows and $$S = 128$$ request states. On an off-peak step, only 30 active requests arrive—what happens to the remaining 98 empty rows?

Stateless forward decode typically pre-records a dozen CUDA Graphs bucketed by `Batch Size`. Online training includes backward passes, however, and each captured graph holds a private memory pool for intermediate autograd activations. Recording dozens of `(rows, states)` bucket graphs multiplies those private pools and starves the KV cache.

To capture **one single full-capacity ($$R = 128$$) graph**, the 98 padded rows must satisfy three invariants at once. Forward loads must not produce `NaN`s from invalid slots, backward passes must contribute zero gradients to live states, and optimizer writes must not overwrite valid pages in `pool`. We enforce all three with an asymmetric column split in `TableLayout`. The read table `sources` has `S + 1` columns (`0..S`), while the write table `destinations` has only `S` columns (`0..S-1`). That extra column `S` serves as a read-only **Padding Sink**:

- **Read stage**: Padded rows `rows[30..127]` all map to state ID `S`, where `sources[..., S]` is fixed to `-1`. Load kernels mask negative slots to `0.0`, preventing out-of-bounds reads and `NaN`s.
- **Gradient stage**: Multiplying per-row loss by `active_mask` (`0.0` on padded rows) zeroes out gradient contributions to live states.
- **Write stage**: `destinations` has no column `S`. Store kernels iterate only over `0..S-1` and drop padded results with zero HBM writes.

![Fixed-shape TableLayout and asymmetric Padding Sink with S+1 read columns and S write columns](/assets/img/pllm/blog/assets/06-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Whether 1 request or 128 requests arrive, the frozen graph runs the same fixed tensor shapes. That same principle—resolving branches inside tables and slots—also handles data-dependent conditional updates. Even if an algorithm updates weights only when loss crosses a threshold, the CPU never calls `.tolist()` to trigger a `D2H` sync. Instead, it pre-allocates fresh `dst` slots for all active requests up front. Whenever a row misses the update condition, an in-graph kernel simply copies `pool[src]` into `pool[dst]`.

---

## 3. When Upstream Tensors Move to New HBM Addresses: How Do You Pass a Live Pointer Through a Fixed int64 Table?

We allocate `pool` and `TableLayout` ourselves, so their base pointers remain unchanged. **External tensors handed over by upstream host stages (such as freshly produced sampler feedback tensors) are not under our control.** Whenever upstream resizes its `Batch Size`, PyTorch's caching allocator can free the old block (say `0x7f881200`). Next, it allocates a new block at a different HBM address (say `0x7f889a00`).

At first glance that looks like a catch-22. Passing the external `Tensor` directly as a graph argument freezes old address `0x7f881200` into the command buffer. On the next replay, the kernel reads freed memory. Yet if you do not pass the tensor into the graph, how can in-graph ops read upstream data?

Look one layer beneath PyTorch's `Tensor` wrapper at the hardware representation, and the answer is right there—**wait a second: under 64-bit unified virtual addressing (UVA) on modern GPUs, isn't a device pointer (`T*`) physically just an ordinary `int64` integer?**

CUDA Graphs freeze the _base addresses of kernel entry buffers_. They never freeze the _`int64` numbers stored inside a fixed-address buffer_. So we never pass the external tensor as a graph argument at all. Before each replay, the CPU calls `external_tensor.data_ptr()` to grab its current 64-bit address. It then writes `(ptr, stride0, stride1)` as three plain `int64` integers into `descriptor[0..2]` inside `TableLayout` (at fixed `0xAAAA0000`). On replay, the kernel dereferences the live HBM block automatically.

![Direct tensor arguments read freed HBM after reallocation, whereas fixed-address int64 table indirection swings the dereferenced pointer to the live block each step](/assets/img/pllm/blog/assets/06-pointer-swing.gif){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Inside Triton, loading `int64` slots from constant `descriptor`, casting back to a typed pointer `T*` in registers, and gathering strided rows takes 10 lines:

![Loading int64 descriptor slots from fixed-address TableLayout and casting back to a 2D device pointer in Triton](/assets/img/pllm/blog/assets/06-fig3.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

```python
@triton.jit
def _gather_rows(descriptor, rows, output, width: tl.constexpr):
    row = tl.program_id(0) // tl.cdiv(width, 256)
    col = (tl.program_id(0) % tl.cdiv(width, 256)) * 256 + tl.arange(0, 256)
    # Capture binds only constant `descriptor`; runtime casts the loaded int64 back to T*
    address = tl.load(descriptor).to(tl.pointer_type(output.dtype.element_ty))
    stride0 = tl.load(descriptor + 1)
    stride1 = tl.load(descriptor + 2)
    index = tl.load(rows + row)
    value = tl.load(address + index * stride0 + col * stride1, col < width, 0)
    tl.store(output + row * width + col, value, col < width)
```

One `.to(tl.pointer_type(...))` cast decouples the capture lifetime of the frozen CUDA Graph from the allocation lifetime of upstream tensors.

---

## 4. What Does CUDA Graph Capture Actually Record: Why Do Warmup, Cross-Stream GC, and `torch.compile` Trip Over Stateful Graphs?

Once an `int64` routing table resolves all three layers of dynamic addressing, running stateful CUDA Graphs in production still surfaces strange failures. Live weights get silently corrupted, captures abort intermittently, or compiler fusion makes latency worse.

You do not need to memorize these as disconnected gotchas; all three follow from one underlying mechanism. **A CUDA Graph recorder does not understand Python math—it simply records every memory store and allocator event hitting the capturing stream.** **At the same time, mutating a persistent state pool in place clashes directly with pure-functional graph compilers.**

Trace forward from those two facts, and three classic traps explain themselves:

1. **Warmup and capture execute real instructions, so unmasked in-place writers corrupt live state.**  
   Before `torch.cuda.graph` capture, standard practice runs 3 warmup passes on a private stream so cuBLAS and Triton finish lazy workspace allocations. If the graph ends with an in-place paged `AdamW`, 3 warmup passes plus 1 capture pass overwrite live parameters four times with uninitialized scratch buffers. The fix follows directly: call `destinations.fill_(-1)` before warmup and capture to mask all destination slots. All four passes become strictly read-only against `pool`, and real destination slots are restored on replay.
2. **Allocator events are recorded too, so background cross-stream `gc` frees abort capture.**  
   When `operation not permitted when stream is capturing` fires intermittently, engineers usually hunt for stray `.item()` calls. The real culprit is often Python's cyclic garbage collector (`gc`). Allocating wrapper objects mid-capture can trip a GC threshold and finalize a dead tensor. If that tensor was last used on _another_ CUDA Stream, its C++ destructor emits a cross-stream free event into the allocator. That event hits the capturing stream and aborts capture immediately, so capture windows must be wrapped with `gc.disable()`. A similar pool-lifecycle trap appears with device-side conditional `IF` nodes: PyTorch's C++ internals increment the graph memory pool refcount twice across conditional scope entry and exit, whereas `CUDAGraph.reset()` decrements it once. Checking pool refcounts exposes the manual scope release needed to stop pool leaks.
3. **When an in-place state pool meets `@torch.compile`, check profiler wall time rather than counting kernels.**  
   After capturing a training step, wrapping it in `@torch.compile` looks like an easy way to fuse fifty small ops. In our measurements, side-stream kernel launches did drop from `59` to `25`. Yet per-step GPU duration regressed from **`~180 µs` to nearly `260 µs`**. Opening the profiler showed why: the compiler inserted a `~40 µs` `clone_paged_adamw_slice` kernel before `AdamW`. `AOTAutograd`'s Functionalization pass requires side-effect-free pure functions, so seeing an in-place write into the persistent state pool caused it to clone the slice out and copy it back. Once CUDA Graphs have already erased CPU launch overhead, layering pure-functional compilation onto in-place pools wastes HBM bandwidth on defensive copies.

---

## 5. What Zero-Recapture Graphs Buy—and Their Two Invariant Boundaries

This fixed `int64` descriptor-table architecture powers all per-request online training graphs in **[pLLM](https://github.com/LinesHogan/pLLM)**. At 128-way concurrency on a 7B model, asynchronously updating the `20 KB` routing table takes `~6 µs` on the CPU. Replaying the full forward loss, backward pass, and paged `AdamW` step takes `~600 µs` on the GPU—with zero recaptures and zero `D2H` synchronization.

There is no free lunch in systems engineering. Trading multi-bucket graphs for "one graph, zero recaptures" via `Padding Sink` and `int64` pointer tables comes with two explicit boundaries:

1. **Full-capacity GEMM compute during low concurrency**: When active requests fall below capacity $$R$$, padded rows issue zero state writes, yet they still participate in fixed-shape forward and backward matrix multiplies. Size $$R$$ to realistic peak concurrency rather than over-provisioning arbitrarily.
2. **Strict row independence along `dim=0` in loss functions**: Live rows and `Padding Sink` rows share the same `batch` tensor, so losses and normalizations must stay independent along `dim=0`. Any unmasked cross-row `.mean()` mixes `0.0` sink values directly into live request gradients.

---

### Codebase Map

Corresponding static-graph descriptor table and pointer-indirection implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Fixed-address routing table & asymmetric `Padding Sink` (`TableLayout`)**: state-pool routing and single-graph capture runtime
- **External dynamic tensor `int64` descriptor gather & paged `AdamW` kernels**: Triton `_gather_rows` and in-graph optimizer execution path

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
