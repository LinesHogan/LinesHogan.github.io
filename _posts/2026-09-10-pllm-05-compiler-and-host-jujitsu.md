---
layout: post
title: "在 `torch.compile` 与多卡 TP 中并发执行残差干预与快权重更新：找准动态意图与静态图的接缝"
title_en: "Concurrent Residual Interventions and Fast-Weight Updates Under `torch.compile` and Tensor Parallelism: Finding the Seam Between Dynamic Intent and Static Graphs"
date: 2026-09-10 12:25:00 +0800
last_modified_at: 2026-12-08 22:05:09 +0800
description: "一条完整链路打通图内干预与在线快权重训练：借 fused_add_rms_norm 接缝与 data_ptr() 进图、10 行 make_fx 剪掉 61,440 个多余内核、grad → vmap(chunk_size=1) → compile 配 float32 增量破解 99.99% 精度吞没、以及双假图对比自动证明 TP > 1 零通信更新（系统与架构专栏 · 支持 EN / 中文 一键切换）"
description_en: "Open-source Test-Time Training (In-Place TTT) and activation steering scripts routinely hardcode assert len(input_ids) == 1 (Systems & Architecture · Bilingual EN / 中文)"
tags: pllm vllm inference-systems
categories: systems
blog_track: systems
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: systems-internals
pllm_order: 5
pllm_code: "#05"
pllm_badge_zh: "极客拆解 · 编译图与快权重"
pllm_badge_en: "Deep Dive · Compiled Fast Weights"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="在 `torch.compile` 与多卡 TP 中并发执行残差干预与快权重更新：找准动态意图与静态图的接缝" data-title-en="Concurrent Residual Interventions and Fast-Weight Updates Under `torch.compile` and Tensor Parallelism: Finding the Seam Between Dynamic Intent and Static Graphs" data-desc-zh="一条完整链路打通图内干预与在线快权重训练：借 fused_add_rms_norm 接缝与 data_ptr() 进图、10 行 make_fx 剪掉 61,440 个多余内核、grad → vmap(chunk_size=1) → compile 配 float32 增量破解 99.99% 精度吞没、以及双假图对比自动证明 TP &gt; 1 零通信更新（系统与架构专栏 · 支持 EN / 中文 一键切换）" data-desc-en="Open-source Test-Time Training (In-Place TTT) and activation steering scripts routinely hardcode assert len(input_ids) == 1 (Systems &amp; Architecture · Bilingual EN / 中文)" data-published="2026-09-10" data-updated="2026-12-08">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 测试时训练（In-Place TTT）与激活引导的开源实现，常在入口硬编码 `assert len(input_ids) == 1`。这并非算法无法并行，而是动态研究代码与静态编译引擎存在结构性冲突。只要沿编译器既有的不变量切开四道接缝，就能在不分叉 vLLM、不写 C++/CUDA 内核的前提下跑通并发。在残差层，用 `fused_add_rms_norm` 的双输入接缝配合 `make_fx` 尾加法剪枝，可消除 61,440 个额外内核（恢复 99.5% 吞吐）。在快权重层，`grad → vmap(chunk_size=1) → compile` 锁住了跨 batch 确定性。独立的 `float32` 增量缓冲则避免 99.998% 的更新被 `bfloat16` 吞没。在多卡层，启动期对比全局与分片双 `FakeTensor` 图，可静态拦截破坏 `TP > 1` 零通信等价性的跨维收缩。

</div>

> **系统与架构专栏（5/14 · 极客拆解 · 编译图与快权重）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/zh/05-compiler-and-host-jujitsu.md)

推理期自适应算法正在把推理从“只读前向”推向“边算边改”。In-Place TTT 会把 MLP 的 `down_proj` 当作每请求快权重，每攒够一段上下文就在线更新。激活引导则会按请求在残差流上动态叠加方向向量。

但翻开这些项目的参考代码，入口处往往躺着同一行断言：

```python
assert len(input_ids) == 1, "only support bs=1 for inference"
```

我们想让算法作者直接用普通 PyTorch 写干预与快权重逻辑。同时，这套代码还要跑在生产引擎的 continuous batching、`torch.compile`、CUDA Graph 与多卡张量并行（`TP > 1`）上。可每次尝试最直观的写法，编译器和运行时都会立刻反噬。

这些反噬表面上像四个互不相干的坑，本质上指向同一个设计问题：**动态的用户意图，究竟该在什么接缝上接入编译器的静态图？**

如果不分叉 vLLM 源码，也不维护定制 C++/CUDA 扩展，唯一的出路就是顺着编译器与宿主算子的既有不变量去切分边界。下面按从层间激活到层内权重、从单卡到多卡的顺序，依次拆解这四道接缝。

---

## 一、进入编译图：`fused_add_rms_norm` 元组接缝与动态会话句柄

第一道矛盾出现在最基础的问题上：用户的残差干预函数，该挂在模型的哪里？

教科书里的 Transformer 在每个子层末尾都有一次独立加法：`x = x + sublayer(norm(x))`。但在 vLLM 的真实执行图中，这个独立 `+` 节点并不存在。为省去每子层一次 HBM 读写往返，vLLM 推迟了上一子层的残差加法。它直接被融合进**下一子层开头**的 `fused_add_rms_norm` C++ 内核。

这套融合覆盖全模型 `2L + 1` 处归一化节点，恰好留出一道干净的接口。到达 `fused_add_rms_norm` 入口时，子层输出 `branch` 与主干残差 `residual` 尚未相加。两者仍以双张量元组 `(branch, residual)` 存在。把干预挂在这里，未干预的层就能继续直通原厂内核，零调度成本。

![未融合子层边界的两次 HBM 往返与 vLLM 全模型 2L + 1 处 fused_add_rms_norm 未合并双输入元组接缝](/assets/img/pllm/blog/assets/05-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

找准位置后，下一关是如何不触发 Dynamo 断图（graph break）。断图的代价立竿见影。在 `Qwen2.5-0.5B` 的 32 并发基准上，断图退回 CUDA Graph 外部跑 Python 回调只有 `4,258 tok/s`。留在编译图内则可达 `12,174 tok/s`，吞吐相差近三倍。

要留在图内，标准做法是把宿主回调包成不透明的 `@torch.library.custom_op`。但这个接口只接受 `Tensor` 和基础标量（`int`、`float`），不接受 Python 会话对象。直觉做法是传一个整型 `session_id: int`，进算子后再查进程级路由表。

单实例下这招完全正常。可只要在同一进程里关掉第一个引擎、再拉起第二个同架构引擎，激活值就会串台。原因在于 Dynamo 的特化规则：凡是非 `Tensor` 的 `int` 入参，都会被当作**编译期常量**写死进 AOT 缓存。第二个引擎命中缓存后，会继续读取槽位 `1` 的旧会话。

解法在于严格区分“静态拓扑”与“动态实例”。每个引擎会话在启动期本就持有一张常驻显存的路由张量 `reads[0]`。只要会话存活，CUDA 显存分配器就不会把它的物理地址分给别人。

因此，我们把 `reads[0]` 作为 `Tensor` 传入 `custom_op`。运行期直接取其 64 位设备地址 `reads[0].data_ptr()` 去查路由表。这样既复用 AOT 缓存，又实现跨实例隔离。至于层内挂载序号 `hook: int`，它本来就是编译期常量，保留为 `int` 还能省去运行期传参。

顺带一提，同进程反复启停引擎还会暴露另一处显存泄漏。Dynamo 全局字节码钩子里的编译器闭包默认不会卸载，会把已关闭实例的编译图钉在显存里。在会话 `close()` 时对全局钩子做一次启动前后快照差集清理，即可回收这数十 GiB 显存。

![Dynamo 将整型标量入参固化为 AOT 常量导致跨实例碰撞，改用常驻路由张量 data_ptr 物理地址实现动态会话隔离](/assets/img/pllm/blog/assets/05-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 二、保住原厂融合：用 `make_fx` 剪除冗余尾加法

留在编译图内只是避免了断图，并不代表保住了算子融合。接入复杂干预之前，先挂一个最简单的恒等函数 `def identity(x, y): return x + y`，测一下纯框架边界成本。

在 `Qwen2.5-0.5B` 生成 8,192 个 token 的基准上，这行恒等代码让吞吐跌到原生 vLLM 的 **65.8%**。GPU 发射的内核数从 `104,837` 暴涨到 `166,277`，平白多出 **61,440** 个小内核：

- `37,119` 个 `memcpy` 与 `12,240` 个 `direct_copy`：来自进出端口的临时缓冲搬运。
- `12,288` 个 `zero_`：输出端口的预清零，写完马上被覆盖。
- `12,288` 个独立 `bfloat16` `aten.add`：用户返回了单张量 `x + y`，迫使残差加法落回 HBM，再由 `rms_norm` 重新读出。

端口拷贝和预清零靠复用缓冲即可拿掉，真正的难点是那 `12,288` 次独立加法。我们不该要求算法作者为了迎合融合内核去改写数学表达式。那么，能不能把单张量输出 `out` 强行拆成 `(out - x, x)` 再交给 `fused_add_rms_norm`？

数值对账否决了这个捷径。多出的一次 `bfloat16` 减法与重加法会改变中间舍入位点。序列对数概率相对 `float32` 参考值的最差误差，会从原生的 `0.243` 恶化到 `0.394`。

既要零新增内核，又要保持 `bfloat16` 逐比特一致，就必须在绑定期看清表达式结构，而非在运行期反解数值。我们用 `make_fx` 在零存储的 `FakeTensor` 上追踪一次用户函数。接着检查输出前的**最外层根节点**是不是 `aten.add.Tensor`：

```python
body = make_fx(trace, tracing_mode="fake", _allow_non_fake_inputs=True)(samples, arguments)
output = next(node for node in body.graph.nodes if node.op == "output")
(tail,) = output.args[0]
if isinstance(tail, fx.Node) and tail.target == torch.ops.aten.add.Tensor and not tail.kwargs:
    left, right = tail.args  # 校验形状与精度匹配后剪除末尾加法，直接输出左右操作数元组
    set_tuple_output(body, output, (left, right))
    body.graph.erase_node(tail)
    body.recompile()
```

![单张量返回迫使独立发射 aten.add 与额外 HBM 往返，make_fx 剪除根节点加法后直接将双操作数元组交回 fused_add_rms_norm](/assets/img/pllm/blog/assets/05-fig3.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

这套图变换的边界直接对齐原厂内核契约。只要根节点是同形状、同精度的张量加法，末尾加法就会被剪除。左右操作数 `(left, right)` 会直接送进 `fused_add_rms_norm`。无论子树里藏着门控乘法、低秩投影还是非线性激活（如 `x + gate * silu(y @ W)`），都能命中这条快路径。

实测中，`61,440` 个额外内核全部归零，吞吐回到原生 vLLM 的 **99.5%**。如果追踪图本身就是纯恒等 `x + y`，系统会直接卸载该层钩子。只有当根节点本身是非线性算子（如 `tanh(x + y)`）时，才交由独立 `torch.compile` 融合成单个 Inductor 内核。此时仅多付一次不可避免的 HBM 读写。

---

## 三、去掉快权重的 `assert bs == 1`：锁形状与 FP32 增量隔离

残差接缝只改层间激活，模型权重本身依然只读。In-Place TTT 更进一步。它在前向途中每攒够 `chunk = 1024` 个 token，就在线更新每条请求私有的 `down_proj` 快权重。在 `Qwen3-4B` 上，该矩阵形状为 `[2560, 9728]`，更新后须立刻对后续 token 生效。

在 continuous batching 下，同一个 batch 里有多条活跃请求会同时触发更新。要把单请求的标量损失求导变成跨请求并发编译图，函数式变换的嵌套顺序与分块参数缺一不可：

```python
eager = torch.func.grad(loss)
# 1. 冻结底座权重维度传 None 零拷贝广播；2. 显式设定 chunk_size=1 锁定单次 GEMM 行数
eager = torch.vmap(eager, in_dims=(0, 0, None, 0), chunk_size=1)
compiled = torch.compile(eager, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
```

这里卡着两道容易踩空的约束。

第一是**组合顺序（`grad → vmap → torch.compile`）**。先用 `torch.func.grad` 在单请求内部对掩码标量损失求导，再用 `torch.vmap` 沿请求维向量化。共享只读的底座大权重在 `in_dims` 中传 `None`，实现零拷贝广播。最后由外层 `torch.compile` 将整批前反向编译成单张静态图。

第二是**用 `chunk_size=1` 锁住跨 batch 数值确定性**。做 batching 却写 `chunk_size=1` 看似反直觉，实则是为了防住 cuBLAS 的分块漂移。一旦更新算式包含激活与冻结底座的矩阵乘（`x @ base.T`），不加限制的 `vmap` 会把 $$B$$ 条请求拼成一次 `[B * C, H]` GEMM。

矩阵行数 $$M$$ 随并发数 $$B$$ 变化时，cuBLAS 会切换分块（tile）内核。这会改变内部 `bfloat16` 的归约顺序。同一条请求单独跑和拼进不同大小 batch 跑，算出的梯度末位就会漂移。加上 `chunk_size=1` 后，每次底座 GEMM 严格锁定在 `[C, H]`，且所有分块仍留在同一张编译图内执行。

并发求导跑通后，在 `Qwen3-4B` 真实 In-Place TTT 检查点上做数值对账，还会撞上一处更隐蔽的精度坑。**克隆 `bfloat16` 底座并原地累加更新（$$W \leftarrow \text{BF16}(W + \Delta W)$$），会丢掉 99% 以上的梯度。**

根源是浮点数的**大数吃小数（Swamping）**。`bfloat16` 只有 **7 位尾数**，最小相对精度步长约 $$2^{-7} \approx 0.78\%$$。按原论文超参，每次分块更新矩阵的 Frobenius 范数被裁剪在 `1e-5` 量级。

统计该检查点第 0 层 `down_proj`（共 **24,903,680** 个参数），后果一目了然。把范数 `1e-5` 的更新直接加到 `bfloat16` 底座上，**24,903,680 个元素中只有 472 个发生变化**。其余 **99.998%** 的更新小于当前权重的最小尾数台阶，被硬件舍入归零，保留下来的更新范数仅剩 **0.97%**。

解法同样是把“静态底座”与“动态增量”拆开。共享只读的底座权重 $$W$$ 留在 `bfloat16`。每条请求只维护一份从零初始化的 **`float32` 独立增量缓冲 `delta`**。

微小梯度在 `float32` 的 23 位尾数中围绕零点精确累加，既不复制底座权重，也不怕尾数吞没。前向读取时只需补算 `inputs @ delta.to(inputs.dtype).T`，叠加到底座输出上即可。

在单卡 4k 上下文实测中，这套拆分方案在单请求 `bs = 1` 下就快于官方单流 Hugging Face 基线（`59.6 tok/s` 对 `54.8 tok/s`）。在 16k 上下文下领先约 21%。并发拉到 `bs = 4` 时，吞吐进一步提升至 **`111.4 tok/s`**。

---

## 四、扩展至多卡张量并行（`TP > 1`）：复用通信与双图静态校验

单卡并发跑通后，更大的模型需要开启多卡张量并行（`TP > 1`）。以 `TP = 2` 为例，`down_proj`（`RowParallelLinear`）按特征列切成两半。每张卡只持有半宽输入 `[C, H/2]` 与权重 `[Out, H/2]`，算完局部矩阵乘后由宿主发起一次 `all-reduce` 求和。

前向读取路径可以顺势搭便车，做到零新增跨卡通信。我们不在 `RowParallelLinear.forward` 外层拦截，而是下沉一层挂在 `quant_method.apply` 处。赶在宿主 `all-reduce` **之前**，把本卡分片的增量投影以 `float32` 累加进局部和。这样跨卡归约后只做唯一一次 `bfloat16` 舍入。

真正的正确性风险潜伏在前向内更新（`@pllm.train_in_forward`）。当每张卡只拿着半宽特征 `[C, H/2]` 时，各卡各自跑一遍更新函数，结果是否还等价于单卡全宽执行？这完全取决于算式有没有跨特征维收缩：

- **沿序列维收缩的外积更新（如 TTT 的 `values.T @ inputs`）**：收缩的是分块长度维 `C`，被切分的特征列 `H/2` 彼此独立。各卡本地算完拼起来，恰为单卡全宽结果，无需跨卡通信。
- **沿特征维收缩的重构或范数**：例如 `pred = inputs @ base.T` 或 `inputs.square().sum(-1)`，被切开的 `H` 维在算子内部求和收缩了。缺少跨卡 `all-reduce` 时，每张卡只用半边特征算残差，会在零报错下静默写坏快权重。

为上千个 ATen 算子手写分布式分片规则，维护成本会瞬间失控。更轻量的抽象是让编译器在启动期自己做一次**形状比例比对**。

我们用 `make_fx` 在 `FakeTensor` 上对更新函数追踪两次：一次喂全局宽 `H`，一次喂单卡分片宽 `H/2`。做完死代码消除后，把两张图的存活节点逐一对齐。若某算子吃进了 `2 : 1` 缩放的分片输入，产出的张量却在两图中形状相同，就说明分片轴在其内部发生了局部收缩。启动器随即抛出明确诊断，拒绝加载该无通信更新函数。

![全局宽 H 与分片宽 H/2 双 FakeTensor 计算图逐节点对比：外积更新保持分片轴减半放行，特征维内积因分片轴收缩在启动期拦截](/assets/img/pllm/blog/assets/05-fig4.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 五、工程边界与运行时开销

这四道接缝构成了 [pLLM](https://github.com/LinesHogan/pLLM) 的核心编译底座，支撑 `@pllm.custom_residual` 与 `@pllm.train_in_forward`。它无需修改上游源码，兼容 vLLM `0.27` 至 `0.32`。实际部署时，需要清楚两项明确的工程边界：

1. **源算子级 CUDA Graph 捕获成本**：启用残差干预时，模型主图采用源算子级 CUDA Graph 捕获，而非全模型 Inductor 整图融合。这样做是为了避免嵌套 FX 追踪冲突，并保证中性参数下逐比特一致。在 7B 模型全部 28 层同时挂载恒等钩子的压力测试下，吞吐保持在原生 vLLM 的 **97%**，约 3% 是保留这道接缝的固定开销。
2. **全秩 `float32` 显存占用与前缀缓存约束**：全秩 `float32` 增量缓冲的显存占用与被干预层参数量成正比。在 4B In-Place TTT 上，单条请求的 `float32` 状态根约占 `714 MiB`。此外，由于不同请求的内部层激活或快权重轨迹各自独立，启用内部层状态改写时必须关闭 Prefix Caching。

---

## 代码坐标

上述机制在 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) 中的关键符号与运行时入口：

- **声明式用户入口**：`@pllm.custom_residual`（层间残差干预）与 `@pllm.train_in_forward`（前向内分块快权重更新）。
- **编译图桥接与动态会话寻址**：不透明算子 `@torch.library.custom_op("pllm::model_site", ...)`；宿主路由字典 `_SITES` 以常驻路由张量物理地址 `reads[0].data_ptr()` 为键，拓扑挂载序号 `hook: int` 保留为编译期常量。
- **同进程多生命周期显存回收**：会话 `close()` 时对 `torch._dynamo.convert_frame._bytecode_hooks` 与 `CleanupManager` 执行快照差集清理，释放残留编译器闭包引用的模型显存。
- **FX 尾加法剪枝与 TP 分片校验**：绑定阶段基于 `FakeTensor` + `make_fx` 执行 `aten.add.Tensor` 根节点剪枝与 `H` vs. `H/2` 双图收缩轴比对；`RowParallelLinear` 前向增量在 `quant_method.apply` 处赶在宿主 `all-reduce` 前完成 `float32` 局部叠加。

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Open-source Test-Time Training (In-Place TTT) and activation steering scripts routinely hardcode `assert len(input_ids) == 1`. The bottleneck is not algorithmic parallelism, but structural friction between dynamic user code and static serving compilers. Rather than forking vLLM or writing custom C++/CUDA kernels, concurrent serving reduces to cutting four clean seams along the compiler's existing invariants. Hooking `fused_add_rms_norm`'s unmerged tuple boundary with dynamic tensor-pointer handles and pruning root additions via `make_fx` eliminates 61,440 extra kernels (retaining 99.5% throughput); composing `grad → vmap(chunk_size=1) → torch.compile` over isolated `float32` delta buffers preserves batch-invariant GEMM rounding and stops `bfloat16` from swallowing 99.998% of updates; and diffing global against sharded `FakeTensor` graphs at startup statically rejects cross-shard contractions that would break zero-collective `TP > 1` updates.

</div>

> **Systems & Architecture (5/14 · Deep Dive · Compiled Fast Weights)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/en/05-compiler-and-host-jujitsu.md)

Inference-time adaptation turns serving from read-only forward passes into live state updates. In-Place TTT treats selected MLP `down_proj` matrices as per-request fast weights updated every token chunk; activation steering injects per-request direction vectors into the residual stream. Yet open their reference `generate` entrypoints, and the same guard almost always sits at the top:

```python
assert len(input_ids) == 1, "only support bs=1 for inference"
```

Our goal is straightforward: let algorithm authors write ordinary PyTorch for residual interventions and fast-weight updates while still running on production continuous batching, `torch.compile`, CUDA Graphs, and Tensor Parallelism (`TP > 1`). Every time you try the obvious implementation, however, the compiler and runtime push back.

Those failures look like four unrelated systems bugs, yet they all stem from one recurring design question: **where is the exact seam between dynamic user intent and the compiler's static graph?**

Without forking vLLM or maintaining custom C++/CUDA extensions across upstream releases, the only clean path is to align each mechanism with the invariants already enforced by the host runtime and compiler. Below, we walk through all four seams—from inter-layer activations to intra-layer weights, and from single-GPU batches to multi-GPU Tensor Parallelism.

---

## 1. Entering the Compiled Graph: The `fused_add_rms_norm` Tuple Seam and Dynamic Handles

The first tension is basic: where should a user's residual intervention actually attach?

Textbook Transformers end every sublayer with a standalone addition: `x = x + sublayer(norm(x))`. In vLLM's execution graph, that standalone `+` node does not exist. To save one full-hidden-width HBM round-trip per sublayer, vLLM defers each residual addition and fuses it into the _next_ sublayer's `fused_add_rms_norm` C++ kernel.

That fusion spans all `2L + 1` normalization sites and exposes a uniform boundary. At every `fused_add_rms_norm` entry, the sublayer output `branch` and running `residual` are still unmerged, arriving as a two-tensor tuple `(branch, residual)`. Attaching at this tuple boundary leaves unhooked layers on the unmodified native C++ kernel with zero dispatch overhead.

![Unfused sublayer boundary with two HBM passes versus vLLM's 2L + 1 fused_add_rms_norm unmerged tuple seams](/assets/img/pllm/blog/assets/05-fig1.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

With the seam located, the next hurdle is avoiding Dynamo graph breaks. Breaking the graph is immediately expensive: on a 32-request `Qwen2.5-0.5B` benchmark, dropping out of CUDA Graphs to run Python callbacks yields `4,258 tok/s`, whereas staying in-graph reaches `12,174 tok/s`—nearly a 3× gap.

The standard bridge into a Dynamo graph is an opaque `@torch.library.custom_op`. However, its schema only accepts `Tensor` arguments and primitive scalars (`int`, `float`), not Python session objects. The intuitive workaround is passing an integer `session_id: int` to look up a process-global routing table.

That works fine for a single engine instance. The moment the same process closes Engine #1 and launches Engine #2 on the same architecture, activations cross-contaminate across sessions. Dynamo specializes every non-`Tensor` `int` input as a **compile-time constant** baked directly into the AOT cache; Engine #2 hits that cached artifact and keeps reading slot `1` from the closed first session.

The fix is separating _static topology_ from _dynamic engine identity_. Every engine session already owns a persistent GPU routing tensor `reads[0]`. While the session is alive, the CUDA caching allocator cannot assign its physical address to any other tensor.

Passing `reads[0]` as a `Tensor` argument and keying the host routing table by its 64-bit device address `reads[0].data_ptr()` preserves AOT cache reuse while isolating concurrent or sequential engine instances. Meanwhile, the layer site index `hook: int` genuinely is a compile-time constant, so keeping it as an `int` lets Dynamo specialize each call site with zero runtime argument cost.

Repeated in-process engine lifecycles also expose a companion GPU memory leak. Compiler closures registered in Dynamo's global bytecode-hook registry are not unloaded automatically and pin closed engine graphs in HBM. Taking a before/after snapshot diff on `close()` and removing the session's hooks reclaims tens of GiB cleanly.

![Dynamo baking scalar int arguments into AOT constants versus dynamic session addressing via persistent Tensor data_ptr](/assets/img/pllm/blog/assets/05-fig2.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 2. Preserving Host Fusion: Pruning Redundant Root Additions with `make_fx`

Staying inside `custom_op` prevents graph breaks, yet it does not automatically preserve upstream operator fusion. Before running complex interventions, attach a trivial no-op—`def identity(x, y): return x + y`—to measure raw boundary cost.

On an 8,192-token `Qwen2.5-0.5B` benchmark, that single line drops throughput to **65.8%** of native vLLM. Total GPU kernel launches jump from `104,837` to `166,277`—an extra **61,440** kernels:

- `37,119` `memcpy` and `12,240` `direct_copy` launches staging tensors into and out of port buffers;
- `12,288` `zero_` kernels pre-clearing output buffers that are overwritten immediately;
- `12,288` standalone `bfloat16` `aten.add` kernels—because returning a single summed tensor `x + y` forces the residual sum out to HBM instead of keeping it in registers inside `fused_add_rms_norm`, only for `rms_norm` to read it back.

Buffer reuse removes the staging copies and zero-fills, leaving the `12,288` standalone additions. We should not force algorithm authors to rewrite their math just to satisfy a fused C++ kernel. Could we instead split an arbitrary single-tensor output `out` algebraically into `(out - x, x)` and feed that to `fused_add_rms_norm`?

Numerical parity rules that shortcut out. Adding an extra `bfloat16` subtraction and re-addition shifts intermediate rounding points, degrading worst-case sequence log-probability error against a `float32` reference from `0.243` to `0.394`.

To get both zero extra kernels and bit-identical `bfloat16` rounding, we inspect the expression structure at bind time rather than inverting floats at runtime. Tracing the user function once on zero-storage `FakeTensor`s via `make_fx` checks whether the **outermost root node** feeding the output is `aten.add.Tensor`:

```python
body = make_fx(trace, tracing_mode="fake", _allow_non_fake_inputs=True)(samples, arguments)
output = next(node for node in body.graph.nodes if node.op == "output")
(tail,) = output.args[0]
if isinstance(tail, fx.Node) and tail.target == torch.ops.aten.add.Tensor and not tail.kwargs:
    left, right = tail.args  # Once shapes/dtypes match, prune the root add and emit (left, right)
    set_tuple_output(body, output, (left, right))
    body.graph.erase_node(tail)
    body.recompile()
```

![Single-tensor return forcing standalone aten.add and an extra HBM round-trip versus make_fx root-addition pruning feeding fused_add_rms_norm directly](/assets/img/pllm/blog/assets/05-fig3.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

This pass mirrors the native kernel's input contract directly. Whenever the root node is a shape- and dtype-compatible tensor addition, pruning it hands `(left, right)` straight back to `fused_add_rms_norm`. Gated multiplications, low-rank projections, and nonlinearities inside either operand—such as `x + gate * silu(y @ W)`—all take this fast path.

In benchmarks, all `61,440` extra kernels drop to zero and throughput returns to **99.5%** of native vLLM. If the traced graph is purely `x + y`, the hook uninstalls itself entirely. Only when the root operator itself is non-additive (e.g., `tanh(x + y)`) does an isolated `torch.compile` pass fuse the user math and output write into a single Inductor kernel, paying one unavoidable HBM round-trip.

---

## 3. Breaking `assert bs == 1` for Fast Weights: Shape Locking and FP32 Delta Isolation

Residual seams only modify activations between layers while leaving model weights read-only. In-Place TTT goes deeper: every `chunk = 1024` tokens during the forward pass, each request differentiates a loss and updates its private `down_proj` fast weights (`[2560, 9728]` on `Qwen3-4B`), with subsequent tokens reading the updated weights immediately.

Under continuous batching, multiple requests hit chunk boundaries in the same batch. Turning a single-request scalar loss into a deterministic batched compiled graph depends on an exact functional composition:

```python
eager = torch.func.grad(loss)
# 1. Broadcast frozen base weights via None; 2. Lock GEMM M-dimension via chunk_size=1
eager = torch.vmap(eager, in_dims=(0, 0, None, 0), chunk_size=1)
compiled = torch.compile(eager, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
```

Two constraints govern this pipeline.

First is the **composition order (`grad → vmap → torch.compile`)**. `torch.func.grad` differentiates the masked scalar loss within a single request first, then `torch.vmap` maps across the batch dimension. Passing `None` in `in_dims` for the shared frozen base weight gives zero-copy broadcasting, and the outer `torch.compile` lowers the entire forward-and-backward pass into one static graph.

Second is **locking batch-size invariance with `chunk_size=1`**. Setting `chunk_size=1` inside `vmap` looks counter-intuitive when batching, yet it prevents cuBLAS tile drift. Whenever the update multiplies activations by the frozen base weight (`x @ base.T`), unchunked `vmap` flattens $$B$$ requests into a single `[B * C, H]` GEMM.

As the row count $$M$$ changes with active batch size $$B$$, cuBLAS heuristics switch tile kernels and alter internal `bfloat16` reduction order. The same request then produces slightly different gradients depending on co-scheduled batch size. Setting `chunk_size=1` locks every base-weight GEMM at `[C, H]` while keeping all chunks inside the same compiled graph.

Once batched differentiation runs, numerical verification on a real `Qwen3-4B` In-Place TTT checkpoint exposes a severe precision cliff: **cloning `bfloat16` base weights per request and accumulating updates in place ($$W \leftarrow \text{BF16}(W + \Delta W)$$) discards over 99% of every update.**

The culprit is floating-point **swamping**. `bfloat16` has only **7 mantissa bits**, giving a minimum relative step of $$2^{-7} \approx 0.78\%$$. Under the paper's `1e-5` Frobenius-norm update clipping, adding an update directly onto Layer 0's `down_proj` (**24,903,680** parameters) modifies **only 472 elements**. The remaining **99.998%** fall below half a ULP and round to zero, leaving just **0.97%** of the intended update norm.

The fix again separates _static base state_ from _dynamic per-request delta_. Keep the shared base weight $$W$$ read-only in `bfloat16`, and store each request's update in a zero-initialized **`float32` delta buffer `delta`**.

Small gradients accumulate cleanly around zero in `float32`'s 23-bit mantissa without duplicating base weights. Forward reads simply add `inputs @ delta.to(inputs.dtype).T` onto the base linear projection. On a single GPU at 4k context, this isolated `float32`-delta design already beats the `bs = 1`-only Hugging Face reference at `bs = 1` (`59.6 tok/s` vs. `54.8 tok/s`, and +21% at 16k context), scaling to **`111.4 tok/s`** at `bs = 4`.

---

## 4. Scaling to Tensor Parallelism (`TP > 1`): Zero-Extra-Collective Reads and Dual-Graph Verification

Larger models require multi-GPU Tensor Parallelism (`TP > 1`). Under `TP = 2`, `down_proj` (`RowParallelLinear`) shards both input activations `[C, H/2]` and weights `[Out, H/2]` along the feature axis. Each GPU computes a local partial matmul, followed by a single host `all-reduce`.

Forward reads piggyback on that existing collective at zero communication cost. Instead of wrapping `RowParallelLinear.forward` after reduction, we sink the hook down to `quant_method.apply` _before_ vLLM's `all-reduce`, accumulating each rank's local delta projection in `float32` into the partial sum. Reduction then completes with a single final `bfloat16` cast.

The real correctness hazard hides in `@pllm.train_in_forward` updates. When each rank only holds half the features `[C, H/2]`, running the user's update locally matches single-GPU execution only if the math never contracts across the sharded feature axis:

- **Token-axis outer products (`values.T @ inputs` in TTT)**: contract along chunk length `C`, leaving the sharded `H/2` columns independent. Local per-rank updates concatenate to the exact single-GPU result with zero communication.
- **Feature-axis contractions (`pred = inputs @ base.T` or `inputs.square().sum(-1)`)**: contract across the sharded `H` axis. Without an explicit cross-rank `all-reduce`, each GPU computes half the sum and silently corrupts its fast weights without raising any shape error.

Writing manual sharding rules for over a thousand ATen operators is a maintenance trap. A far simpler abstraction is letting the compiler verify **dimensional scaling invariance** at startup.

We trace the update function twice on `FakeTensor`s via `make_fx`: once at global width `H`, and once at shard width `H/2`. After dead-code elimination, we align live operator nodes pair by pair. If any operator consumes a sharded input (scaling `2 : 1` between the two graphs) yet produces an output with identical shape in both graphs, the sharded axis contracted locally inside that operator. Startup aborts immediately with an operator-level diagnostic.

![Dual FakeTensor graph diffing at global width H versus shard width H/2 admitting outer-product updates and rejecting feature-axis contractions at startup](/assets/img/pllm/blog/assets/05-fig4.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 5. Operational Boundaries and Trade-Offs

Together, these four seams form the execution backbone for `@pllm.custom_residual` and `@pllm.train_in_forward` in [pLLM](https://github.com/LinesHogan/pLLM), running without upstream patches across vLLM `0.27`–`0.32`. Two clear operational boundaries come with the design:

1. **Source-operator CUDA Graph capture overhead**: When custom residual hooks are active, the main model graph captures over source operators rather than whole-model Inductor fusion to avoid nested-FX tracing conflicts and guarantee bitwise neutral parity. Even with identity hooks attached across all 28 layers of a 7B model, throughput holds at **97%** of native vLLM (~3% fixed seam cost).
2. **Full-rank `float32` delta footprint and Prefix Caching**: Full-rank `float32` delta buffers scale linearly with adapted parameter count (`714 MiB` per request state root on 4B In-Place TTT). Because internal activations or fast weights diverge per request, Prefix Caching must be disabled whenever in-layer state mutations are active.

---

## Codebase Map

Key entrypoints and runtime symbols in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Declarative decorators**: `@pllm.custom_residual` (sublayer residual stream interventions) and `@pllm.train_in_forward` (chunked in-forward fast-weight updates).
- **Dynamo bridge & dynamic session routing**: opaque `@torch.library.custom_op("pllm::model_site", ...)` dispatching into host table `_SITES` keyed by persistent routing tensor address `reads[0].data_ptr()`, while static site index `hook: int` stays compile-time specialized.
- **In-process multi-lifecycle VRAM reclamation**: `close()` snapshot-diffs `torch._dynamo.convert_frame._bytecode_hooks` and `CleanupManager` to release compiler closures that would otherwise pin closed engine graphs in HBM.
- **FX root-add pruning & TP sharding verifier**: bind-time `FakeTensor` + `make_fx` pass pruning terminal `aten.add.Tensor` nodes into `(left, right)` tuples and diffing `H` vs. `H/2` graphs for sharded-axis contractions; `RowParallelLinear` delta reads hook `quant_method.apply` prior to host `all-reduce`.

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
