---
layout: post
title: "给 `All-Reduce` 做一次 Voight-Kampff 测试：三次骗过 `torch.fx` 验证器的错误放行"
title_en: "A Voight-Kampff Test for `All-Reduce`: Three Expressions That Fooled a `torch.fx` Verifier"
date: 2026-12-01 17:45:00 +0800
description: "行并行层做完局部矩阵乘后，单卡与分片张量形状同为 [B, O]，单靠 FakeTensor 形状对比拦不住 All-Reduce(SUM) 合并算错。从 2 + 3 = 5 的直觉与 16 行可运行 make_fx 验证器出发，拆解 node.all_input_nodes 去重放行 z * z、算子包名字符串匹配漏掉 floor 取整除法、以及零工厂出口特例被 .view(-1).fill_(1.0) 绕过的根因与修复代码，并给出纯 CPU 双分片差分自检写法（工程与排障笔记 · 支持 EN / 中文 一键切换）"
description_en: 'After local RowParallelLinear matmul, 1-GPU and sharded tensors share identical [B, O] shapes so shape checks miss broken All-Reduce(SUM) merges. Builds a 16-line CPU make_fx verifier step by step, then dissects three false approvals (node.all_input_nodes deduplicating z * z, string-prefix matching on "div" admitting floor division, and a zeros_like carve-out bypassed by out.view(-1).fill_(1.0)) plus a pure-CPU two-shard differential test. (Engineering & Debugging Notes · Bilingual EN / 中文)'
tags: pllm pytorch triton debugging
categories: engineering-notes
blog_track: engineering-notes
blog_series_zh: "pLLM"
blog_series_en: "pLLM"
pllm_synced: true
pllm_track: engineering-notes
pllm_order: 105
pllm_code: "N05"
pllm_badge_zh: "编译图与张量并行"
pllm_badge_en: "FX Graphs & Tensor Parallelism"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="给 `All-Reduce` 做一次 Voight-Kampff 测试：三次骗过 `torch.fx` 验证器的错误放行" data-title-en="A Voight-Kampff Test for `All-Reduce`: Three Expressions That Fooled a `torch.fx` Verifier" data-desc-zh="行并行层做完局部矩阵乘后，单卡与分片张量形状同为 [B, O]，单靠 FakeTensor 形状对比拦不住 All-Reduce(SUM) 合并算错。从 2 + 3 = 5 的直觉与 16 行可运行 make_fx 验证器出发，拆解 node.all_input_nodes 去重放行 z * z、算子包名字符串匹配漏掉 floor 取整除法、以及零工厂出口特例被 .view(-1).fill_(1.0) 绕过的根因与修复代码，并给出纯 CPU 双分片差分自检写法（工程与排障笔记 · 支持 EN / 中文 一键切换）" data-desc-en="After local RowParallelLinear matmul, 1-GPU and sharded tensors share identical [B, O] shapes so shape checks miss broken All-Reduce(SUM) merges. Builds a 16-line CPU make_fx verifier step by step, then dissects three false approvals (node.all_input_nodes deduplicating z * z, string-prefix matching on &quot;div&quot; admitting floor division, and a zeros_like carve-out bypassed by out.view(-1).fill_(1.0)) plus a pure-CPU two-shard differential test. (Engineering &amp; Debugging Notes · Bilingual EN / 中文)">
  <a class="zine-pill-link" data-i18n-zh="pLLM 项目主页与文档 →" data-i18n-en="pLLM Project &amp; Docs →" href="/pllm/">pLLM 项目主页与文档 →</a>
  <a class="zine-pill-link" data-i18n-zh="全部博客分类索引 →" data-i18n-en="Blog Categories →" href="/blog/">Blog Categories →</a>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 在多卡行并行线性层（`RowParallelLinear`）里，把自定义旁路增量并入主干局部和可以共享同一次 `All-Reduce(SUM)`，省掉一轮跨卡集合通信；但局部矩阵乘完成后单卡与分片张量形状同为 `[B, O]`，靠 `FakeTensor` 形状对比拦不住算错。我们用 `make_fx` 在 CPU 上手写了一个静态验证器检查跨卡加性保持，却接连被原始 FX 图的三处细节骗过：输入节点自动去重放行了 `z * z`、算子包名字符串匹配漏掉了 `floor` 取整除法、零张量出口特例被 `.view(-1).fill_(1.0)` 绕过。本文按渐进示例逐一拆解这三处 FX 读图盲区与修复代码，并给出 20 行纯 CPU 双分片差分自检写法。

</div>

> **工程与排障笔记（#5 · 编译图与张量并行）** · [pLLM 项目主页与文档](/pllm/) · [全站博客分类目录](/blog/) · [GitHub 原文 ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/personal/05-fx-verifier-and-allreduce-bugs.md)

在《银翼杀手》里，Voight-Kampff 测试存在的唯一理由，是从外表分不出仿生人与真人。在多卡张量并行（Tensor Parallelism）下，做完局部矩阵乘之后的张量面对的是同一个困境。

先拿两张 GPU 算一笔直白的数字账。Transformer 的行并行线性层（`RowParallelLinear`）会把输入特征沿最后一维切成两半，权重矩阵同步按行切成两半：GPU 0 用自己那一半算出局部和 `y0 = 2`，GPU 1 用另一半算出局部和 `y1 = 3`，最后通过一次跨卡 `All-Reduce(SUM)` 相加，还原出单卡真值 `2 + 3 = 5`。

如果要在这一层顺手叠加一个自定义增量（例如低秩旁路、轻量门控或投影读出），朴素做法是主干归约一次、旁路再归约一次，白多一轮跨卡通信。只要把两者的局部和在归约前先加在一起，把 $$\operatorname{AR}(y_r) + \operatorname{AR}(\Delta_r)$$ 合并为一次 $$\operatorname{AR}(y_r + \Delta_r)$$，就能省掉第二次集合通信（这里省的是跨卡通信轮次，不是 GPU 内核融合）。

可并不是所有算式都能放进这次共享归约。沿用上面 `z0 = 2`、`z1 = 3`（单卡总和 `z = 5`）的例子，拿三条下游变换过一遍 `All-Reduce(SUM)` 立刻见分晓：

- **线性缩放 `2 * z`**：单卡得 `2 * 5 = 10`；双卡各算各的再求和得 `4 + 6 = 10`，一致，可以合并；
- **平方 `z * z`**：单卡得 `5 * 5 = 25`；双卡各自平方再求和得 `4 + 9 = 13`，少了跨卡交叉项 `2 * 2 * 3 = 12`，算错；
- **常量 `1.0`**：单卡得 `1.0`；两张卡各返回一个 `1.0` 再求和变成 `2.0`，被卡数放大了，算错。

麻烦在于，局部矩阵乘落地之后，单卡张量和分片卡上的局部和形状就已经都是 `[B, O]`。上面三条路径在常规的 `FakeTensor` 形状检查里全都会亮绿灯，只有真跑进多卡 `All-Reduce` 才会把数算歪。

![行并行局部乘输出形状已与单卡一致，但不同变换过 All-Reduce(SUM) 后结果分叉](/assets/img/pllm/blog/assets/personal-05-fig1-zh.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

因此需要一条明确的数学准入条件：分片维收缩之前允许任意非线性计算（只要收缩后形成合法局部和），但一旦形成局部和（`PartialSum`），之后到 `All-Reduce(SUM)` 之间的这段变换 $$g$$（参数 $$\theta$$ 各卡一致）必须满足加性保持：

$$g\!\left(\sum_{r=0}^{P-1} z_r;\; \theta\right) = \sum_{r=0}^{P-1} g(z_r;\; \theta)$$

---

要在不拉起多卡进程的前提下在 CPU 上毫秒级检查这条性质，最顺手的工具是 PyTorch 自带的 `make_fx`。我们先给计算图里的每个张量标上三类分布式语义：

- `Sharded(dim)`：沿维度 `dim` 切分在各张卡上（例如 `RowParallelLinear` 的输入分片）；
- `Replicated`：每张卡上值相同（例如独立参数、Python 标量、各卡一致的输入）；
- `PartialSum`：各张卡上的张量相加才等于单卡真值（例如局部矩阵乘产出 `z0 = 2, z1 = 3`）。

如果你之前没写过 FX Pass，先看一段 5 行代码就能认全 `make_fx` 产出的对象。把最简单的合法缩放 `2.0 * z` 交给 `make_fx`：

```python
import torch
from torch.fx.experimental.proxy_tensor import make_fx

gm = make_fx(lambda z: 2.0 * z)(torch.zeros(2, 4))
print(gm.graph)
```

打印出来的计算图只有三行：

```text
graph():
    %z_1 : [num_users=1] = placeholder[target=z_1]                               # 输入占位节点
    %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%z_1, 2.0), kwargs = {})
    return mul                                                                   # output 返回节点
```

每个 `call_function` 节点有三个核心字段：算子重载 `node.target`、位置参数 `node.args`、关键字参数 `node.kwargs`。顺着图从 `placeholder` 走到 `output`，只要返回值依然保持 `PartialSum`，就允许并入共享 `All-Reduce`。

照这个思路写出来的第一版最小验证器只有 16 行，再配一个 4 行双分片对账辅助函数（下面整段可直接拷进本地 CPU Python 运行）：

```python
def naive_admit(fn) -> bool:
    gm = make_fx(fn)(torch.zeros(2, 4))
    roles: dict[torch.fx.Node, str] = {}
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            roles[node] = "partial"
        elif node.op == "call_function":
            op = str(node.target).split(".")[1]
            inputs = [n for n in node.all_input_nodes if n in roles]
            if op in ("add", "sub") and len(inputs) == 2 and all(roles[n] == "partial" for n in inputs):
                roles[node] = "partial"
            elif op == "mul" and sum(roles[n] == "partial" for n in inputs) == 1:
                roles[node] = "partial"
            elif op == "div" and len(inputs) == 1 and roles[inputs[0]] == "partial":
                roles[node] = "partial"
        elif node.op == "output":
            return roles.get(node.args[0]) == "partial"
    return False

def check_tp2(name, fn, a, b):
    single = fn(a + b)[0, 0].item()
    tp2_sum = (fn(a) + fn(b))[0, 0].item()
    print(f"{name:10s} | admit={naive_admit(fn)!s:5s} | 1-GPU={single:5.1f} | TP=2 sum={tp2_sum:5.1f}")

z0, z1 = torch.full((2, 4), 2.0), torch.full((2, 4), 3.0)
check_tp2("scale", lambda z: 2.0 * z, z0, z1)
check_tp2("add_bias", lambda z: z + 1.0, z0, z1)
```

基准测试完全符合预期：`scale` 放行且两边都是 `10.0`，`add_bias`（`PartialSum + Replicated` 会把 `+ 1.0` 加两遍）被成功拦下：

```text
scale      | admit=True  | 1-GPU= 10.0 | TP=2 sum= 10.0
add_bias   | admit=False | 1-GPU=  6.0 | TP=2 sum=  7.0
```

一切看起来井井有条，直到我们开始往里喂真正的对抗用例。

---

**第一处误判出在乘法计数上：明明规定“只允许 1 个 `PartialSum` 输入”，为什么二次项 `z * z` 还是过了？**

把 `case_square` 喂给上面的 `check_tp2`：

```python
check_tp2("square", lambda z: z * z, z0, z1)
# square     | admit=True  | 1-GPU= 25.0 | TP=2 sum= 13.0
```

单卡算出 `25.0`，双卡归约算出 `13.0`，`naive_admit` 却放行了。回头看 `naive_admit` 里判定乘法的那两行：

```python
inputs = [n for n in node.all_input_nodes if n in roles]
if op == "mul" and sum(roles[n] == "partial" for n in inputs) == 1:
    roles[node] = "partial"
```

把 `make_fx(lambda z: z * z)(torch.zeros(2, 4))` 里的 `%mul` 节点属性打出来，原因立刻暴露：

```text
mul.args            -> (%z_1, %z_1)   # 实参槽位有 2 个
mul.all_input_nodes -> [%z_1]         # 按节点身份去重，长度变成 1
```

![z * z 在 make_fx 图里有两条实参边，但 node.all_input_nodes 去重后只剩一个节点](/assets/img/pllm/blog/assets/personal-05-fig2-zh.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

`node.all_input_nodes` 的本意是图遍历用的去重前驱集合，不是算子的位置参数列表。`%z_1` 同时占了左右两个操作数位置，去重之后只剩一个名字，验证器数出 `1` 个 `PartialSum`，就把二次项认成了线性缩放。

修法直接拆实参树保留重数，同时把乘法条件写成正向约束：

```python
from torch.utils._pytree import tree_leaves

args = [x for x in tree_leaves((node.args, node.kwargs)) if isinstance(x, torch.fx.Node)]
if node.target in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar):
    if sum(roles.get(n) == "partial" for n in args) == 1 and all(
        roles.get(n) in ("partial", "replicated") for n in args
    ):
        roles[node] = "partial"
```

这样不仅拦住 `z * z`（`PartialSum * PartialSum`），也会把 `PartialSum * Sharded` 以及带未知角色的乘法一并挡在门外。

---

**第二处误判出在除法匹配上：同样叫 `div`，为什么 `rounding_mode="floor"` 把双卡和算成了 `0`？**

除以各卡一致的非零常数确实保持加性：$$(z_0 + z_1) / c = z_0 / c + z_1 / c$$。但拿地板除法试一下 `z0 = 2.0, z1 = 2.0`：

```python
check_tp2("floor_div", lambda z: torch.div(z, 3.0, rounding_mode="floor"), z0, z0)
# floor_div  | admit=True  | 1-GPU=  1.0 | TP=2 sum=  0.0
```

单卡先加再向下取整得 $$\lfloor (2+2)/3 \rfloor = 1.0$$，双卡各取整再求和得 $$\lfloor 2/3 \rfloor + \lfloor 2/3 \rfloor = 0.0$$，`naive_admit` 照样放行。

问题就在前面偷懒写的那一行字符串切片 `op = str(node.target).split(".")[1]`。把普通除法与取整除法的 `make_fx` 节点靶标并排打印出来：

```text
z / 3.0                                  -> target=aten.div.Tensor,      kwargs={}
torch.div(z, 3.0, rounding_mode="floor") -> target=aten.div.Tensor_mode, kwargs={'rounding_mode': 'floor'}
```

按 `.` 切完取第 1 段，`aten.div.Tensor` 和 `aten.div.Tensor_mode` 都变成了字符串 `"div"`。只看算子包名、不看具体重载与 `kwargs`，直接把非线性的 `floor` / `trunc` 取整除法和普通浮点除法混成了一类。

修复时放弃字符串匹配，直接绑定精确的 `OpOverload` 白名单：

```python
LINEAR_DIV = (torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
if node.target in LINEAR_DIV and node.kwargs.get("rounding_mode") is None:
    lhs, rhs = node.args[0], node.args[1]
    if roles.get(lhs) == "partial" and _is_nonzero_replicated(rhs, roles):
        roles[node] = "partial"
```

除法左右操作数不对称，放行条件需要分两条写清：

- **分子必须是 `PartialSum`**：拒绝 `3.0 / z` 这类把局部和放在分母里的非线性变换；
- **分母必须各卡一致（`Replicated` 或 Python 标量）且非零**：既拒绝 `z / z` 与分片分母，也规避零分母在 IEEE 754 下的分叉——当 $$z_0 = 1.0, z_1 = 0.0, c = 0.0$$ 时，单卡算出 $$(1 + 0)/0 = +\infty$$，双卡算出 $$1/0 + 0/0 = +\infty + \text{NaN} = \text{NaN}$$。

---

**第三处误判出在全零特例上：为什么 `out.fill_(1.0)` 拦得住，隔一层 `.view(-1).fill_(1.0)` 就漏过去了？**

有时候用户写的旁路分支在未激活时只想返回一个全零增量 `torch.zeros_like(z)`。回到开头的规则：如果每张卡都返回相同的常数 $$c$$（`Replicated`），经 $$P > 1$$ 张卡求和后会变成 $$P \cdot c$$，在实数上要让 $$P \cdot c = c$$ 成立，唯一解就是 $$c = 0$$。

顺着这个推论，我们给验证器补了三条零工厂规则——出口允许返回 `"partial"` 或 `"zero"`：

```python
ZERO_OPS = (torch.ops.aten.zeros.default, torch.ops.aten.zeros_like.default, torch.ops.aten.new_zeros.default)
if node.target in ZERO_OPS:
    roles[node] = "zero"
# 出口：return roles.get(node.args[0]) in ("partial", "zero")
```

加完这条特例后，我们立刻拿直接原地写 `case_direct_fill` 测试，验证器返回 `False`，顺利拦住了；可一换成隔一层视图的 `case_view_fill`，验证器竟然放行了：

```python
def case_direct_fill(z):
    out = torch.zeros_like(z)
    out.fill_(1.0)
    return out

def case_view_fill(z):
    out = torch.zeros_like(z)
    out.view(-1).fill_(1.0)
    return out

# direct_fill | admit=False | 1-GPU=  1.0 | TP=2 sum=  2.0
# view_fill   | admit=True  | 1-GPU=  1.0 | TP=2 sum=  2.0
```

把两个函数的 `make_fx` 图（省略无关关键字参数）并排对比，差异藏在最后两行：

```text
# case_direct_fill：ProxyTensor 把 out 重绑到 %fill_
%zeros_like = aten.zeros_like.default(%z_1)
%fill_      = aten.fill_.Scalar(%zeros_like, 1.0)   # users=1
return fill_                                        # <-- 出口指向 fill_，被拦住

# case_view_fill：修改发生在视图节点上，out 仍绑定 %zeros_like
%zeros_like = aten.zeros_like.default(%z_1)         # users=2
%view       = aten.view.default(%zeros_like, [-1])
%fill_      = aten.fill_.Scalar(%view, 1.0)         # <-- users=0，悬在支路上
return zeros_like                                   # <-- 出口仍指向 zeros_like，被放行
```

![out.fill_(1.0) 会把返回值重绑到 %fill_，而 out.view(-1).fill_(1.0) 经共享存储改写后 output 仍指向 %zeros_like](/assets/img/pllm/blog/assets/personal-05-fig3-zh.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

`case_direct_fill` 之所以被拦住，是因为 `out.fill_(1.0)` 直接把 Python 变量 `out` 重绑到了 `%fill_` 上，给人制造了“原地修改都会串进返回值”的错觉。一旦中间多了一层 `out.view(-1)`，`%view` 与 `%zeros_like` 共享同一块底层存储，`.fill_(1.0)` 把底层全零改写成了 `1.0`，出口 `output` 却依然直指 `%zeros_like`。在非函数化的 `make_fx` 图里，节点数据边并不代表完整的值与存储副作用依赖。

顺带提一个手写图切片时常见的坑：上面 `case_view_fill` 里悬空的 `%fill_` 虽然 `num_users = 0`，但它的 `node.is_impure()` 为 `True`，所以 PyTorch 自带的 `eliminate_dead_code()` 会保留它；如果你自己从 `output` 反向遍历剪枝却忘了检查 `is_impure()`，连这个写节点都会一起剪丢。

针对这类视图别名写入，修复边界需要分两档说清：

- **本文的轻量非函数化验证器**：直接删掉零工厂出口特例，不再允许“看创建算子名就推断返回时刻仍为全零”。明确说，这只是撤回一条依赖“后续无别名修改”的不安全捷径，并不等于实现了通用别名分析。同时不要试图用 `0.0 * z` 绕过去构造全零——在 IEEE 754 下 `0.0 * inf` 会算出 `NaN`，照样不安全；
- **需要跨原地写追踪数值属性的通用编译器 Pass**：不要在原始非函数化图上打补丁，应在 `make_fx` 前先套一层 `torch.func.functionalize`。把 `case_view_fill` 交给 `make_fx(functionalize(case_view_fill))` 后，视图原地写会被消解为纯值边 `zeros_like -> view -> fill(1.0) -> view_1 -> return view_1`，副作用重新变成显式数据依赖。

---

《银翼杀手》里耐人寻味的地方，在于测试仪自己也得经得起检验。写静态验证器同样如此：只靠肉眼审查自己写的规则，验证器和作者容易互相放行，直到多卡上线把数算歪。

给这类验证器做自检不需要拉起多机 NCCL 进程组，把加性保持定义直接翻译成 20 行纯 CPU 双分片差分测试即可：

```python
def check_verifier_case(admit, fn, *, should_admit: bool) -> None:
    admitted = admit(fn)
    assert admitted is should_admit, f"expected admit={should_admit}, got {admitted}"
    if not admitted:
        return

    # 凡是验证器放行的算式，在 CPU 上用双分片模拟 All-Reduce(SUM) 做数值对账
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        z0 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        z1 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        expected = fn(z0 + z1)
        actual = fn(z0) + fn(z1)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
```

测试分两层跑：

1. **确定性反例集先上**：把 `z * z`、`torch.div(z, 3.0, rounding_mode="floor")`、`3.0 / z`、`case_view_fill` 这类定向反例全部钉死为 `should_admit=False`，任何规则回退都会立刻报红；
2. **放行集再跑随机双分片对账**：对所有放行算式用多组随机 `(z0, z1)` 对照 `fn(z0 + z1)` 与 `fn(z0) + fn(z1)`。这里用 `assert_close` 而不是逐比特相等——浮点加法本身不满足严格结合律，允许舍入容差，但不会放过 `25` 对 `13` 或 `1.0` 对 `2.0` 的结构性错误。

这套 `torch.fx` 准入检查目前跑在开源项目 `pLLM` 的 `TP > 1` 行并行读出验证里。它的工程边界同样明确：逐节点语义传播只证明充分条件，不是全能符号代数求值器。像 `(z + 1.0) - 1.0` 这样中间节点离开 `PartialSum`、靠后续代数抵消才恢复线性的算式会被保守拒绝。代价只是拒掉少数绕远路的写法，换来的是零分布式初始化、毫秒级静态检查，以及不再把非加性算式放进共享 `All-Reduce`。

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** In a tensor-parallel `RowParallelLinear` layer, adding a custom delta into the backbone's local sum lets both share a single `All-Reduce(SUM)` and saves a collective round-trip. After local matrix multiplication, however, 1-GPU and sharded tensors share the exact same `[B, O]` shape, so `FakeTensor` shape checks will not catch broken math. We wrote a small CPU `make_fx` verifier to check cross-rank additivity, only to watch three FX graph quirks slip past it: `node.all_input_nodes` deduplicating `z * z`, string-prefix matching on `"div"` admitting floor division, and a zero-factory carve-out bypassed by `out.view(-1).fill_(1.0)`. This note walks step by step through each failure, its minimal fix, and a twenty-line pure-CPU two-shard differential test for checking the verifier itself.

</div>

> **Engineering & Debugging Notes (#5 · FX Graphs & Tensor Parallelism)** · [pLLM Project & Docs](/pllm/) · [All Blog Categories](/blog/) · [GitHub Source ↗](https://github.com/LinesHogan/pLLM/blob/main/blog/personal/en/05-fx-verifier-and-allreduce-bugs.md)

In _Blade Runner_, the Voight-Kampff test exists for one reason: from the outside, a Replicant is indistinguishable from a human. After the local matrix multiplication in a tensor-parallel `RowParallelLinear` layer, tensors present the exact same problem.

Start with concrete numbers on two GPUs. `RowParallelLinear` splits the input activation along its last dimension and splits the weight matrix along its input rows: GPU 0 computes its local sum `y0 = 2`, GPU 1 computes `y1 = 3`, and a single cross-GPU `All-Reduce(SUM)` adds them to recover the single-GPU answer `2 + 3 = 5`.

When a workload adds a custom side branch at that layer—such as a low-rank delta, a light gate, or a projection readout—running one `All-Reduce` for the backbone and a second for the side branch wastes a collective round-trip. Adding both local sums before reducing merges $$\operatorname{AR}(y_r) + \operatorname{AR}(\Delta_r)$$ into $$\operatorname{AR}(y_r + \Delta_r)$$ and removes that second collective (this saves a collective communication round, not GPU kernel launches).

Not every expression can enter that shared reduction. Using the same `z0 = 2`, `z1 = 3` (single-GPU total `z = 5`), test three downstream expressions through `All-Reduce(SUM)`:

- **Linear scaling `2 * z`**: 1-GPU gives `2 * 5 = 10`; summing per-rank results gives `4 + 6 = 10`. Safe to merge.
- **Squaring `z * z`**: 1-GPU gives `5 * 5 = 25`; squaring per rank and summing gives `4 + 9 = 13`, dropping the cross term `2 * 2 * 3 = 12`. Wrong.
- **Constant `1.0`**: 1-GPU gives `1.0`; returning `1.0` on two ranks sums to `2.0`, scaling the constant by the rank count. Wrong.

The catch is that once the local matmul finishes, the 1-GPU tensor and every per-rank shard already have the exact same shape `[B, O]`. Standard `FakeTensor` shape checks pass all three paths without a whisper until multi-GPU execution drifts.

![RowParallel local matmul matches 1-GPU shapes yet diverges across All-Reduce(SUM) depending on linearity](/assets/img/pllm/blog/assets/personal-05-fig1-en.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

That gives us a crisp admission rule: nonlinear ops are fine _before_ contracting the sharded dimension (as long as the contraction forms a valid local sum), but once a `PartialSum` is formed, any subsequent transform $$g$$ (with rank-identical parameters $$\theta$$) before `All-Reduce(SUM)` must preserve additivity:

$$g\!\left(\sum_{r=0}^{P-1} z_r;\; \theta\right) = \sum_{r=0}^{P-1} g(z_r;\; \theta)$$

---

To check that property on CPU in milliseconds without spawning distributed workers, we trace the function with PyTorch's `make_fx` and propagate three distributed semantics:

- `Sharded(dim)`: partitioned across ranks along `dim` (such as the `RowParallelLinear` input shard);
- `Replicated`: identical value on every rank (independent parameters, Python scalars, replicated inputs);
- `PartialSum`: per-rank tensors whose sum equals the single-GPU value (such as `z0 = 2, z1 = 3`).

If you have never written an FX pass before, five lines are enough to see the whole graph representation. Trace the simplest valid scaling `2.0 * z`:

```python
import torch
from torch.fx.experimental.proxy_tensor import make_fx

gm = make_fx(lambda z: 2.0 * z)(torch.zeros(2, 4))
print(gm.graph)
```

`make_fx` produces a three-line graph:

```text
graph():
    %z_1 : [num_users=1] = placeholder[target=z_1]                               # input node
    %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%z_1, 2.0), kwargs = {})
    return mul                                                                   # output node
```

Every `call_function` node exposes three fields: the op overload `node.target`, positional `node.args`, and keyword `node.kwargs`. Walk forward from `placeholder` to `output`; if the returned node still carries `PartialSum`, admit it into the shared `All-Reduce`.

That first verifier takes sixteen lines, paired with a four-line two-shard check (paste straight into a local CPU Python session):

```python
def naive_admit(fn) -> bool:
    gm = make_fx(fn)(torch.zeros(2, 4))
    roles: dict[torch.fx.Node, str] = {}
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            roles[node] = "partial"
        elif node.op == "call_function":
            op = str(node.target).split(".")[1]
            inputs = [n for n in node.all_input_nodes if n in roles]
            if op in ("add", "sub") and len(inputs) == 2 and all(roles[n] == "partial" for n in inputs):
                roles[node] = "partial"
            elif op == "mul" and sum(roles[n] == "partial" for n in inputs) == 1:
                roles[node] = "partial"
            elif op == "div" and len(inputs) == 1 and roles[inputs[0]] == "partial":
                roles[node] = "partial"
        elif node.op == "output":
            return roles.get(node.args[0]) == "partial"
    return False

def check_tp2(name, fn, a, b):
    single = fn(a + b)[0, 0].item()
    tp2_sum = (fn(a) + fn(b))[0, 0].item()
    print(f"{name:10s} | admit={naive_admit(fn)!s:5s} | 1-GPU={single:5.1f} | TP=2 sum={tp2_sum:5.1f}")

z0, z1 = torch.full((2, 4), 2.0), torch.full((2, 4), 3.0)
check_tp2("scale", lambda z: 2.0 * z, z0, z1)
check_tp2("add_bias", lambda z: z + 1.0, z0, z1)
```

The baseline looks clean: `scale` passes with `10.0 == 10.0`, while `add_bias` (`PartialSum + Replicated`, which adds `+ 1.0` twice) is rejected:

```text
scale      | admit=True  | 1-GPU= 10.0 | TP=2 sum= 10.0
add_bias   | admit=False | 1-GPU=  6.0 | TP=2 sum=  7.0
```

Then we tried three adversarial expressions.

---

**First false approval — multiplication counting: if we required exactly one `PartialSum` input, why did `z * z` pass?**

Run `z * z` through `check_tp2`:

```python
check_tp2("square", lambda z: z * z, z0, z1)
# square     | admit=True  | 1-GPU= 25.0 | TP=2 sum= 13.0
```

Single-GPU computes `25.0`, two-rank reduction computes `13.0`, and `naive_admit` returns `True`. Look back at the two lines handling `mul`:

```python
inputs = [n for n in node.all_input_nodes if n in roles]
if op == "mul" and sum(roles[n] == "partial" for n in inputs) == 1:
    roles[node] = "partial"
```

Printing the `%mul` node's attributes from `make_fx(lambda z: z * z)(torch.zeros(2, 4))` shows the mismatch right away:

```text
mul.args            -> (%z_1, %z_1)   # two positional operand slots
mul.all_input_nodes -> [%z_1]         # deduplicated by node identity, length 1
```

![z * z has two argument edges in make_fx, but node.all_input_nodes deduplicates them into one](/assets/img/pllm/blog/assets/personal-05-fig2-en.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

`node.all_input_nodes` is a deduplicated predecessor set intended for graph traversal, not an ordered operand list. Because `%z_1` occupies both operand slots, deduplication collapses `(%z_1, %z_1)` to `[%z_1]`, making a quadratic look like linear scaling.

Fix it by flattening the argument tree to preserve multiplicity and writing a strict positive rule for `aten.mul`:

```python
from torch.utils._pytree import tree_leaves

args = [x for x in tree_leaves((node.args, node.kwargs)) if isinstance(x, torch.fx.Node)]
if node.target in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar):
    if sum(roles.get(n) == "partial" for n in args) == 1 and all(
        roles.get(n) in ("partial", "replicated") for n in args
    ):
        roles[node] = "partial"
```

That rejects `PartialSum * PartialSum`, `PartialSum * Sharded`, and unknown roles in one pass.

---

**Second false approval — division matching: both ops are named `div`, so why did `rounding_mode="floor"` sum to `0`?**

Dividing by a rank-identical non-zero constant preserves additivity: $$(z_0 + z_1) / c = z_0 / c + z_1 / c$$. Now try floor division on `z0 = 2.0, z1 = 2.0`:

```python
check_tp2("floor_div", lambda z: torch.div(z, 3.0, rounding_mode="floor"), z0, z0)
# floor_div  | admit=True  | 1-GPU=  1.0 | TP=2 sum=  0.0
```

Single-GPU computes $$\lfloor (2+2)/3 \rfloor = 1.0$$, while per-rank floor division sums to $$\lfloor 2/3 \rfloor + \lfloor 2/3 \rfloor = 0.0$$, yet `naive_admit` approves it.

The culprit is the string slice `op = str(node.target).split(".")[1]`. Print the `make_fx` targets for true division and floor division side by side:

```text
z / 3.0                                  -> target=aten.div.Tensor,      kwargs={}
torch.div(z, 3.0, rounding_mode="floor") -> target=aten.div.Tensor_mode, kwargs={'rounding_mode': 'floor'}
```

Splitting on `"."` and taking element `1` flattens both `aten.div.Tensor` and `aten.div.Tensor_mode` to `"div"`. Matching only the family prefix dropped the overload suffix and `kwargs`, treating nonlinear `floor` and `trunc` division like true floating-point division.

Drop string slicing and bind exact `OpOverload` objects instead:

```python
LINEAR_DIV = (torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
if node.target in LINEAR_DIV and node.kwargs.get("rounding_mode") is None:
    lhs, rhs = node.args[0], node.args[1]
    if roles.get(lhs) == "partial" and _is_nonzero_replicated(rhs, roles):
        roles[node] = "partial"
```

Because division is asymmetric, the operand rules split into two conditions:

- **Numerator must be `PartialSum`**: rejects `3.0 / z`, where the partial sum sits in the denominator;
- **Denominator must be rank-identical (`Replicated` or scalar) and non-zero**: rejects `z / z`, sharded divisors, and the IEEE 754 zero-divisor split where $$z_0 = 1.0, z_1 = 0.0, c = 0.0$$ gives $$(1+0)/0 = +\infty$$ on one GPU but $$1/0 + 0/0 = +\infty + \text{NaN} = \text{NaN}$$ across two.

---

**Third false approval — the all-zero carve-out: why does `out.fill_(1.0)` get caught while `out.view(-1).fill_(1.0)` slips through?**

Sometimes an inactive branch wants to return an all-zero delta via `torch.zeros_like(z)`. Returning the same constant $$c$$ (`Replicated`) on $$P > 1$$ ranks sums to $$P \cdot c$$, and over real numbers $$P \cdot c = c$$ has only one solution: $$c = 0$$.

Following that logic, we added a three-line exit carve-out allowing `zeros`, `zeros_like`, or `new_zeros` directly:

```python
ZERO_OPS = (torch.ops.aten.zeros.default, torch.ops.aten.zeros_like.default, torch.ops.aten.new_zeros.default)
if node.target in ZERO_OPS:
    roles[node] = "zero"
# Output check: return roles.get(node.args[0]) in ("partial", "zero")
```

We immediately tested an in-place mutation (`case_direct_fill`) and watched the verifier reject it. Then we inserted one `.view(-1)` call (`case_view_fill`), and the verifier let `1.0` walk straight through:

```python
def case_direct_fill(z):
    out = torch.zeros_like(z)
    out.fill_(1.0)
    return out

def case_view_fill(z):
    out = torch.zeros_like(z)
    out.view(-1).fill_(1.0)
    return out

# direct_fill | admit=False | 1-GPU=  1.0 | TP=2 sum=  2.0
# view_fill   | admit=True  | 1-GPU=  1.0 | TP=2 sum=  2.0
```

Put both `make_fx` graphs (with unrelated kwargs omitted) next to each other, and the structural difference stands out immediately:

```text
# case_direct_fill: ProxyTensor rebinds out to %fill_
%zeros_like = aten.zeros_like.default(%z_1)
%fill_      = aten.fill_.Scalar(%zeros_like, 1.0)   # users=1
return fill_                                        # <-- output points to fill_; rejected

# case_view_fill: mutation hits the view while out stays bound to %zeros_like
%zeros_like = aten.zeros_like.default(%z_1)         # users=2
%view       = aten.view.default(%zeros_like, [-1])
%fill_      = aten.fill_.Scalar(%view, 1.0)         # <-- users=0, dangling side branch
return zeros_like                                   # <-- output still points to zeros_like; admitted
```

![Direct out.fill_(1.0) rebinds output to %fill_, while out.view(-1).fill_(1.0) mutates shared storage while output still returns %zeros_like](/assets/img/pllm/blog/assets/personal-05-fig3-en.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

`case_direct_fill` gave a false sense of security because `out.fill_(1.0)` rebound the Python variable `out` to `%fill_`. Once `out.view(-1)` creates a view sharing the same underlying storage, `.fill_(1.0)` overwrites the buffer to `1.0` while `output` still returns `%zeros_like`. In an unfunctionalized `make_fx` graph, node def-use edges do not represent complete value and storage-effect dependence.

One related pitfall when slicing FX graphs by hand: even though `%fill_` above has `num_users = 0`, `node.is_impure()` is `True`, so PyTorch's `eliminate_dead_code()` keeps it alive. A custom backward slicer from `output` that forgets `is_impure()` will silently drop the write node altogether.

Two distinct fix boundaries apply here depending on what your pass needs:

- **Inside this lightweight, unfunctionalized verifier**: delete the zero-factory exit carve-out. Be honest about the scope—this removes an unsound shortcut that assumed no later aliased write, rather than implementing general alias analysis. And avoid constructing zero via `0.0 * z`, since in IEEE 754 `0.0 * inf` evaluates to `NaN`;
- **Inside a general pass that must track value properties across mutations**: do not patch alias heuristics onto a raw graph. Wrap the callable with `torch.func.functionalize` before `make_fx`; `make_fx(functionalize(case_view_fill))` rewrites the aliased write into a pure value chain `zeros_like -> view -> fill(1.0) -> view_1 -> return view_1`, turning the storage side effect back into an explicit data edge.

---

The enduring twist in _Blade Runner_ is that the testing instrument itself is never above suspicion. Static verifiers are no different: reviewing your own propagation rules by eye leaves blind spots intact until multi-GPU outputs drift.

You do not need an NCCL process group or multiple GPUs to test the verifier. Translate the additivity invariant directly into a twenty-line pure-CPU two-shard differential check:

```python
def check_verifier_case(admit, fn, *, should_admit: bool) -> None:
    admitted = admit(fn)
    assert admitted is should_admit, f"expected admit={should_admit}, got {admitted}"
    if not admitted:
        return

    # For every admitted function, simulate two-rank All-Reduce(SUM) on CPU
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        z0 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        z1 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        expected = fn(z0 + z1)
        actual = fn(z0) + fn(z1)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
```

Run it in two tiers:

1. **Deterministic counterexamples first**: pin `z * z`, `torch.div(z, 3.0, rounding_mode="floor")`, `3.0 / z`, and `case_view_fill` to `should_admit=False` so any regression fails immediately.
2. **Randomized two-shard checks on every admitted case**: compare `fn(z0 + z1)` against `fn(z0) + fn(z1)` across random inputs. Use `assert_close` rather than bitwise equality—floating-point addition is not strictly associative, so rounding tolerance is expected while structural bugs like `25` vs. `13` or `1.0` vs. `2.0` fail loudly.

This admission check now runs in the open-source `pLLM` project's `TP > 1` row-parallel readout verification. Its boundary is explicit: node-by-node propagation proves a sufficient condition, not general symbolic equivalence. Expressions like `(z + 1.0) - 1.0`—which step outside `PartialSum` at an intermediate node and recover linearity only by later algebraic cancellation—are conservatively rejected. Rejecting a few clever cancellations is a small price for millisecond CPU checks with zero distributed setup and no bad math entering `All-Reduce`.

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
