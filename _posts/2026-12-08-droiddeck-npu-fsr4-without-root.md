---
layout: post
title: "在 Droid-Deck 上用 NPU 跑 FSR4，而无需 Root"
title_en: "Running FSR 4 on the NPU in Droid-Deck Without Root"
date: 2026-12-08 22:07:54 +0800
last_modified_at: 2026-12-08 22:07:54 +0800
description: "拆解借助 Gemini 与 Codex 完成的 Vela #16 与 DroidDeck #3896 两个 PR：不重写超分管线、不 Root、不关 SELinux，如何让未解锁平板上的 Linux 游戏容器把 FSR 4 卸载到高通 Hexagon NPU。（工程随笔 · 支持 EN / 中文 一键切换）"
description_en: "Unpacking two PRs built heavily with Gemini and Codex (Vela #16 and DroidDeck #3896): how an unrooted, SELinux-enforcing Android tablet lets a Linux game container offload FSR 4 to Qualcomm's Hexagon NPU without rewriting the upscaler stack. (Engineering Note · Bilingual EN / 中文)"
tags: android npu fsr4 droiddeck vela
categories: essays
blog_track: essays
blog_badge_zh: "工程随笔"
blog_badge_en: "Engineering Note"
related_posts: true
---

<div class="zine-dispatch" data-title-zh="在 Droid-Deck 上用 NPU 跑 FSR4，而无需 Root" data-title-en="Running FSR 4 on the NPU in Droid-Deck Without Root" data-desc-zh="拆解借助 Gemini 与 Codex 完成的 Vela #16 与 DroidDeck #3896 两个 PR：不重写超分管线、不 Root、不关 SELinux，如何让未解锁平板上的 Linux 游戏容器把 FSR 4 卸载到高通 Hexagon NPU。（工程随笔 · 支持 EN / 中文 一键切换）" data-desc-en="Unpacking two PRs built heavily with Gemini and Codex (Vela #16 and DroidDeck #3896): how an unrooted, SELinux-enforcing Android tablet lets a Linux game container offload FSR 4 to Qualcomm's Hexagon NPU without rewriting the upscaler stack. (Engineering Note · Bilingual EN / 中文)" data-published="{{ page.date | date: '%Y-%m-%d' }}" data-updated="{{ page.last_modified_at | default: page.date | date: '%Y-%m-%d' }}">
  <a class="zine-pill-link" data-i18n-zh="Vela PR #16 ↗" data-i18n-en="Vela PR #16 ↗" href="https://github.com/zrprod9-cmyk/vela/pull/16" target="_blank" rel="noopener">Vela PR #16 ↗</a>
  <a class="zine-pill-link" data-i18n-zh="DroidDeck PR #3896 ↗" data-i18n-en="DroidDeck PR #3896 ↗" href="https://github.com/Droid-Deck/DroidDeck/pull/3896" target="_blank" rel="noopener">DroidDeck PR #3896 ↗</a>
  <div class="zine-lang-switch" role="group" aria-label="Language">
    <button type="button" class="zine-lang-btn" data-lang-target="en" aria-pressed="false">EN</button>
    <button type="button" class="zine-lang-btn is-active" data-lang-target="zh" lang="zh-CN" aria-pressed="true">中文</button>
  </div>
</div>

<div class="zine-lang-panel" data-lang-panel="zh" lang="zh-CN" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR：** 在未 Root、开启 SELinux 的 Android 设备上，想让 Linux 游戏容器用上高通 Hexagon NPU，常见思路只有两种：在容器里重造权限代理，或者在 Android 侧重写整套超分管线。Vela `#16` 与 DroidDeck `#3896` 走了更轻的路径：保留 Vela 的 Linux 游戏侧不变，只把后台服务移到 Android 侧，通过共享内核套接字和相同 UID 直接通信。权限上借系统原生库声明唤醒厂商库内置的 HAL 回退通路，数据上从 `AHardwareBuffer` 取出底层 `dma-buf` 交给两侧零拷贝复用。几十行 JNI 桥接代码即可复用 Vela 上游全部 53 张图与功耗调速器；前提是设备固件向普通应用公开 `libcdsprpc.so`，且用户需自备高通运行时与模型文件。

</div>

先坦诚交代这篇随笔的性质。和我平时逐行推敲的 pLLM 系列不同，最近提给开源社区的两个 PR——[Vela PR #16 ↗](https://github.com/zrprod9-cmyk/vela/pull/16) 和 [DroidDeck PR #3896 ↗](https://github.com/Droid-Deck/DroidDeck/pull/3896)——高度依赖 Gemini 和 Codex 共同摸索完成。

我自己并不是 Android 底层或高通驱动熟手，折腾它的动机也很单纯。手里有一台未解锁、未 Root 的联想拯救者 Y700 五代（骁龙 8 Elite Gen 5）。用 DroidDeck 里的 Linux 容器跑《赛博朋克 2077》时，纯靠 GPU 跑 Vela 的 FSR 4 只有 24.8 帧，旁边的高通 Hexagon NPU 却一直闲着。

代码跑通、PR 发出去之后，我复盘了一遍整个改动。哪些是 Vela 上游原本就做好的，哪些只是常规跨平台移植，又有哪些判断真正解决了社区原本认为无解的卡点？下面不堆砌底层 API 细节，按事后理顺的顺序记下来。

---

## 一、先划清边界：Vela 原本做了什么，为什么搬到 Android 会受阻

看到“在平板上用 NPU 跑 FSR 4”，容易误以为这两个 PR 从零实现了超分模型和调度引擎。事实并非如此。

游戏内拦截、FSR 4 的前后处理着色器、Linux 侧的 Vulkan 隐式层，以及 53 张预编译好的 NPU 计算图，**全部来自 Vela 上游**。连那套按帧间隔自动升降频、空闲后撤回功耗投票的调速器，也是上游自带的。在 Vela 面向的 Linux 掌机系统（armadaOS）上，整套管线原本就能把超分卸载到高通 NPU 上运行。

问题出在运行环境的前提变了。Vela 在 Linux 掌机上虽强调“守护进程非 root 运行”，但那是靠安装时一次 `sudo` 改掉设备节点权限，再另起一个高权限监听服务换来的。落到一台零售版未 Root Android 平板上，会遇到三个具体限制：

- **权限受限**：DroidDeck 只是普通 Android 应用。在 SELinux 强制模式（Enforcing）下，直接打开 NPU 设备节点或内核共享内存节点都会被拒绝。
- **两个运行时隔绝**：DroidDeck 用 Linux 容器（glibc）跑 Steam 和 Proton 游戏，高通厂商 NPU 库与 Android 版 QNN 运行时则在 Android 侧（Bionic）。Linux 容器无法直接加载 Android 侧的厂商动态库。
- **内存拷贝开销过高**：FSR 4 每帧要在 GPU 和 NPU 之间交换几十兆字节的特征数据。如果先拷回 CPU 再跨进程转发，光拷贝就会耗掉几毫秒，抵消卸载到 NPU 的收益。

因此，在未 Root 的 Android 上跑通整条链路，需要同时解决三个问题：跨运行环境对接、无 Root 获取 NPU 会话权限、以及两侧零拷贝共享内存。

---

## 二、跨环境对接：复用 Vela 原有的跨进程边界

面对 Android 与 Linux 两个运行时不兼容，社区此前大致有两种做法。一种是把高通 NPU 驱动和通信栈搬进 Linux 容器。另一条更常见的路线（如 Winlator-NeuralScale 和 GameNative）则是在 Android 侧从头重写超分桥接层、通信协议与模型封装。

前者在未 Root 设备上走不通。后者可行，代价却是分叉出另一套生态——Vela 上游调优好的 53 张图、多款超分模型和动态功耗调速器都无法直接复用。

这两个 PR 的第一个关键判断，是**不重写上层，也不改动 Vela 的 Linux 侧代码，直接复用 Vela 原有的跨进程边界**。

Vela 原本就把自己拆成了两段：游戏进程里的 Linux Vulkan 层，以及独立后台进程 `fsr4npud`，两边通过本地套接字通信。而在 DroidDeck 里，Android 宿主进程和 Linux 游戏容器共享同一个 Linux 内核，也共享两项常被忽略的资源：

1. **同一个内核网络命名空间**：Linux 抽象本地套接字不依赖文件系统路径。只要在同一网络命名空间里，Android 进程监听的套接字名，Linux 容器里的游戏进程可以直接连上，无需挂载路径。
2. **同一个真实的 Android UID**：无论 Linux 容器内部如何映射用户名，内核看到的始终是 DroidDeck 这个应用的 UID。`fsr4npud` 原先就会核对客户端 UID 防止无关进程乱连，两边同属一个 UID，这道校验自然通过。

于是改动量小了很多。PR 1 把 `fsr4npud` 改造成可在 Android 侧运行的嵌入式库，PR 2 在 DroidDeck 里用几十行 JNI 把它拉起来。Linux 容器里只需要只读挂载 Vela 原版的 Vulkan 层目录。Vela 的游戏插件、Linux Vulkan 层和通信协议全部保持不变，DroidDeck 直接接上了整个 Vela 生态。

![Linux 游戏容器与 Android NPU 服务跨内核抽象套接字对接的架构切分](/assets/img/blog/droiddeck-npu-fsr4/fig1-boundary.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 三、无 Root 访问 NPU：厂商库内置的 HAL 回退通路

进程边界确定后，下一个难题是权限。普通 Android 应用直接打开 `/dev/fastrpc-cdsp` 会立刻被拒绝，SELinux 日志里会记录明确的拦截。社区此前的普遍判断是：要么 Root 关掉 SELinux，要么自己逆向厂商系统服务去借句柄，再自编译一套开源 FastRPC 客户端。

我们在 Y700 上跑第一版最小探针时，也差点印证了这个判断。清单里明明已经声明加载高通厂商通信库 `libcdsprpc.so`，测试程序一跑，系统依然报错找不到库。

对比两版测试包的系统信息后，才发现卡在一个意外细节上。第一版探针为了省事，打的是只含 C 代码、没有 Java 字节码（DEX）的纯原生 APK。Android 的库加载器在应用缺少代码标记时，不会把清单里的原生库声明挂进搜索范围。换成带正常应用代码的 APK（DroidDeck 本身就是正常应用）后，清单里一行可选的 `<uses-native-library>` 声明，就让应用合法加载到了 `libcdsprpc.so`。

更关键的发现出现在加载后的厂商日志里。当 `libcdsprpc.so` 发现当前进程打不开硬件设备节点时，它没有直接退出，而是打印了一句回退日志：**自己通过系统服务通道（HAL）向高通后台服务申请到了合法会话**，并在 NPU 上建出无特权的隔离执行域（Unsigned PD）。之后只要把应用私有目录下的 DSP 组件路径排在环境变量最前面，高通运行时就会自动载入对应的 NPU 固件库。

换句话说，大家以为必须 Root 或手写权限代理才能做的事，高通厂商库内部原本就留好了面向普通应用的合规通路。

这里的适用边界也必须说清：**这条路径取决于设备厂商的固件策略**。联想 Y700 五代和部分小米机型把 `libcdsprpc.so` 列进了公开库清单，普通应用一行声明就能通。但在 AYN Thor 这类把该库藏起来的固件上，普通应用依然找不到它，这条路也就无法生效。

---

## 四、零拷贝共享内存：从 `AHardwareBuffer` 取出内核 `dma-buf`

控制通路打通后，瓶颈落在了数据面上：GPU 算完预处理特征，怎么把几十兆字节的张量零拷贝交给 NPU，算完再交回 GPU？

在 Linux 掌机上，Vela 优先直接向内核的 `/dev/dma_heap/system` 申请共享内存。但在未 Root 的 Android 上，普通应用同样打不开这个节点。如果退而求其次，在 Android 侧起一个 Vulkan 设备来分配内存，Android 侧加载的是高通闭源显卡驱动，和 Linux 容器里游戏使用的开源 Mesa Turnip 驱动并不是同一套实现。

PR 1 在这里采用了一个简洁的折中方案（`--alloc ahb`）：

1. **向 Android 图形服务申请**：在 Android 侧调用对所有应用开放的 `AHardwareBuffer` 接口，申请一块纯线性缓冲。底层分配由系统图形服务代劳，无需 Root 权限。
2. **取出底层内核 `dma-buf`**：`AHardwareBuffer` 虽然是 Android 对象，底层物理载体在内核里依然是标准的 `dma-buf`。PR 1 在运行期取出它的底层文件描述符，并在客户端断开前一直持有该对象引用，防止系统提前回收。
3. **同一描述符双端映射**：Android 侧把这个描述符直接注册给高通 QNN 运行时供 NPU 访问。另一边则通过本地套接字传给 Linux 容器里的 Vela Vulkan 层，由开源 Mesa Turnip 驱动直接导入。

这样，一块由 Android 系统图形服务分配的物理内存，同时映射给了 Android 侧的高通闭源 NPU 驱动与 Linux 容器里的开源显卡驱动。Windows 游戏经由 Turnip 写完特征后，Hexagon NPU 直接原地读写，全程零次 CPU 像素拷贝。

![单个 Android AHardwareBuffer 对应的内核 dma-buf 同时映射给 Android 侧高通 NPU 与 Linux 侧开源 Turnip GPU](/assets/img/blog/droiddeck-npu-fsr4/fig2-shared-memory.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

需要补一句，零像素拷贝不等于零额外开销。为了保证异构设备间的缓存一致性，Vela 原有的守护进程每帧仍会做一次轻量缓存清理，实机中位耗时约 0.43 毫秒。另外，从 `AHardwareBuffer` 取底层句柄用到了早期 NDK 公开头文件之外的运行期符号，这是为了不抬高最低 SDK 版本所做的实用取舍。

---

## 五、从能跑起来到能提上游 PR：隔离进程与零闭源入库

解决上面三个问题，已经足够在自己机器上跑出帧率截图。但要把改动整理成能合入 Vela 和 DroidDeck 上游的 PR，还有两个绕不开的工程问题。

第一个是**故障隔离**。高通 NPU 驱动在极端情况下会卡死在内核调用里，进程内部无法优雅取消。Vela 在 Linux 上的做法很干脆：看门狗超时后直接结束后台进程，迫使内核回收硬件句柄、重置 NPU 会话，再由 systemd 自动拉起。如果把 `fsr4npud` 直接放进 DroidDeck 主进程，NPU 一卡死，整个游戏就会跟着闪退。

因此 PR 1 在把守护进程改造成嵌入式库时，剥离了它对宿主信号处理的侵入、补全了正常退出的资源清理，同时保留了硬件卡死时主动退出的机制。PR 2 则在 Android 清单里为它单独辟出一个 `:npu` 独立进程，并跳过该进程里所有不必要的界面与运行时初始化。即便 NPU 真的卡死重启，退出的也只有 `:npu` 这个小进程，游戏会话不受影响，Vela 会自动回退到 GPU 渲染。

第二个是**开源仓库的干净度**。高通 QNN 运行时和 SDK 头文件受闭源协议约束，如果编译依赖高通 SDK 或把闭源库放进仓库，既会卡住社区 CI，也会埋下许可证隐患。好在 `fsr4npud` 全程通过动态加载函数表调用 QNN，PR 1 手写了一份只含所需子集的精简开源 C 头文件，让 Android 构建彻底摆脱高通闭源 SDK。PR 2 在默认构建下只编一个空桩，不提交任何闭源二进制，也不复制 Vela 源码；只有本地配好路径、且设备私有目录放齐用户自备资产时，整条桥接链路才会激活。

至于两个 PR 里剩下的代码——兼容 Android 标准库的线程绑核与日志转发、满足新系统 16 KiB 页对齐的链接参数、超时兜底以及单元测试——都属于常规的跨平台移植与工程收尾，并无特殊技巧。

---

## 六、实机数据、已知局限与一点随感

测试环境是未 Root、SELinux 强制开启的联想拯救者 Y700 五代，软件栈为 Vela v0.23.1、QAIRT 2.48 运行时与 DD-Turnip 1.2.0。在《赛博朋克 2077》内置基准测试（`960×540 → 1920×1080`，`fsr4fast`）下，三组对照结果如下：

| 运行模式               |            平均 FPS | 最低 / 最高 FPS | NPU 单帧中位耗时 |       GPU 回退次数 |     电池温度变化 |
| ---------------------- | ------------------: | --------------: | ---------------: | -----------------: | ---------------: |
| GPU 基线（`fsr4fast`） |             `24.84` | `19.19 / 32.17` |                — |                  — | `35.7 → 36.5 °C` |
| NPU `perf` 模式        | `33.26`（`+33.9%`） | `24.45 / 45.89` |        `3.59 ms` | `0`（共 2,465 帧） | `29.9 → 32.5 °C` |
| NPU `auto` 节能模式    | `31.58`（`+27.1%`） | `21.86 / 44.06` |        `4.45 ms` | `0`（共 2,344 帧） | `32.5 → 35.1 °C` |

`auto` 模式下，Vela 自带的功耗调速器完整保留了下来。运行中它会自动把频率从 `turbo` 逐步下调，游戏暂停空闲 3.04 秒后撤回 NPU 功耗投票，恢复渲染后再重新拉起。53 个图监听端口在 `auto`、`eco`、`perf` 三档下全部正常。

这套方案的真实局限也一并列清楚：

- **挑设备固件**：前提是厂商固件向普通应用公开了 `libcdsprpc.so` 与对应系统服务通道，不是所有高通 Android 设备都能生效。
- **不自带闭源资产**：出于许可证边界，运行时仍需用户自行在应用私有目录放齐匹配版本的 Android 版高通 QNN 库、DSP 固件库以及 Vela 模型图文件。
- **芯片覆盖还在早期**：DroidDeck PR 目前默认扫描并校验骁龙 8 Elite Gen 5 对应的 HTP v81 资产，要覆盖更早几代骁龙芯片还需进一步泛化。

回过头看这次经历，最直观的感受其实和 AI 协作本身有关。如果放在两年前，让我一个平时写深度学习系统、对 Android 链接器命名空间和高通 FastRPC 都算半个外行的人，跨越 Windows 游戏、Linux 容器、开源显卡驱动和 Android 厂商 HAL 去排查这些问题，大概率翻两天日志就放弃了。借助 Gemini 和 Codex 反复做最小探针、核对系统日志和二进制接口布局，原本要耗几周的跨层排障被压缩进了很短的时间窗口。

但代码来得越快，人反而越容易停留在“帧率涨了、测试过了”的表层满足感里。事后把这两个 PR 拆开，分清哪些是上游 Vela 原本的积累，哪些是常规工程胶水，哪些又是真正绕开系统限制的那三四个关键判断——对我自己来说，这才是折腾完之后最有收获的部分。

</div>

<div class="zine-lang-panel is-hidden" data-lang-panel="en" lang="en" markdown="1">

<div class="zine-tldr" markdown="1">

**TL;DR:** Offloading FSR 4 from a Linux game container to Qualcomm's Hexagon NPU on an unrooted, SELinux-enforcing Android device usually looks like a choice between two heavy roads: rebuilding FastRPC access inside the container, or rewriting the whole upscaler stack on Android. Vela `#16` and DroidDeck `#3896` take a lighter route: leave Vela's Linux game-side Vulkan layer as-is, move only its small daemon onto Android, and connect both ends over a shared kernel socket under the same app UID. Android's native-library declaration activates the HAL fallback already built into Qualcomm's vendor library, while `AHardwareBuffer` yields a raw kernel `dma-buf` for zero-copy sharing between QNN and Mesa Turnip. Roughly 80 lines of JNI unlock all 53 upstream Vela graphs and its power governor, subject to OEM firmware exposing `libcdsprpc.so` and users supplying matching QNN libraries and graph files locally.

</div>

A quick note on what this post is—and is not. Unlike the pLLM deep dives where I worked through every design detail by hand, the two upstream PRs discussed here—[Vela PR #16 ↗](https://github.com/zrprod9-cmyk/vela/pull/16) and [DroidDeck PR #3896 ↗](https://github.com/Droid-Deck/DroidDeck/pull/3896)—were built heavily with Gemini and Codex.

I am far from an Android internals or Qualcomm driver specialist. The detour started with a mundane annoyance: on an unrooted Lenovo Legion Y700 Gen 5 (Snapdragon 8 Elite Gen 5) running _Cyberpunk 2077_ inside DroidDeck's Linux container, GPU-only FSR 4 via Vela averaged `24.84 FPS`, while the Hexagon NPU right next to the GPU sat idle.

Once the patches worked and the PRs were up, I wanted to open the hood and sort out what had actually happened. Which parts already belonged to upstream Vela, which parts were routine porting glue, and which few decisions genuinely solved the blockers people assumed were immovable? Keeping the jargon light and skipping low-level API minutiae, here is what stood out when I took the two PRs apart.

---

## 1. Drawing the Line: What Vela Already Built, and Why Android Gets Blocked

At first glance, "running FSR 4 on the NPU in DroidDeck" sounds as if these PRs implemented a neural upscaler from scratch. They did not.

The in-game hooks, the FSR 4 pre- and post-processing shaders, the Linux implicit Vulkan layer, and all 53 precompiled NPU graph binaries are **all upstream Vela**. So is the adaptive power governor that clocks the NPU down when frames have slack and drops its vote when idle. On armadaOS—the Linux handheld OS Vela targets—that pipeline already runs FSR 4 on Qualcomm's NPU.

The friction comes from how different an unrooted retail Android tablet is from a Linux handheld. Vela's Linux setup also describes its daemon as unprivileged, yet its installer uses `sudo` once to open device permissions for the `render` group and runs a privileged system listener alongside it. On a stock, unrooted Android device under SELinux Enforcing, an app like DroidDeck faces three concrete constraints:

- **Direct device nodes are closed.** Opening Qualcomm's NPU device node or the kernel shared-memory heap directly fails immediately with permission denied.
- **Two incompatible C runtimes.** DroidDeck runs Steam and Proton inside a Linux container (glibc), whereas Qualcomm's preinstalled vendor NPU library and Android QNN runtime live on the Android side (Bionic). The Linux container cannot simply load Android vendor shared libraries.
- **CPU copies destroy the budget.** FSR 4 exchanges tens of megabytes of feature tensors between the GPU and NPU every frame. Bouncing that data through CPU memory across processes would burn several milliseconds per frame and wipe out the NPU gain.

Getting this working without root therefore meant solving three problems at once: bridging the Android/Linux boundary, obtaining a legitimate NPU session under SELinux Enforcing, and sharing tensor memory with zero CPU pixel copies.

---

## 2. Bridging the Runtimes: Reusing Vela's Existing Process Boundary

Confronted with the split between Android and Linux, community efforts generally leaned in one of two directions. One was dragging a custom NPU driver stack into the Linux container; the other, more common route (taken by Winlator-NeuralScale and GameNative) was rewriting the whole upscaling pipeline, protocol, and model packaging natively on Android.

The first route stalls without root. The second works, but forks the entire ecosystem and leaves Vela's 53 graphs, multi-model catalog, and power governor behind.

The key decision across these two PRs was **not rewriting the upper layers and leaving Vela's Linux-side code unchanged, reusing Vela's existing process boundary instead**. Vela already splits its work across two processes: a Linux Vulkan layer inside the game process talks over a local Unix socket to a small background daemon (`fsr4npud`). Inside DroidDeck, the Android host and the Linux guest run on the same kernel and share two things that make this split lightweight:

1. **The same kernel network namespace.** Linux abstract Unix sockets do not live on the filesystem. A socket name opened by an Android service process is immediately reachable from the Linux game container without bind-mounting any path.
2. **The same underlying Android UID.** Whatever user mapping the Linux container displays internally, the kernel sees both the Android service and the game process as the exact same app UID. Vela's daemon checks the connecting peer's UID to reject outside callers, so that security check passes automatically.

That keeps the patch small. PR 1 builds `fsr4npud` as an embeddable Android library; PR 2 hosts it inside DroidDeck through roughly 80 lines of JNI glue; the Linux container only mounts Vela's read-only Vulkan layer directory. Vela's game hooks, Linux Vulkan layer, and wire protocol stay untouched, while DroidDeck inherits the full Vela NPU ecosystem.

![Architecture split between DroidDeck Linux guest and Android host over a shared abstract socket](/assets/img/blog/droiddeck-npu-fsr4/fig1-boundary.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

---

## 3. Reaching the NPU Without Root: The Vendor Library's Built-In HAL Fallback

Once the daemon sits on the Android side, the next blocker is permissions. Opening `/dev/fastrpc-cdsp` directly returns permission denied, backed by an explicit SELinux denial. The reasonable assumption in DroidDeck's own notes was that an unrooted app would have to reverse-engineer Qualcomm's vendor DSP service interface, borrow an open descriptor itself, and ship a custom-patched FastRPC library.

Our very first minimal test APK on the Y700 nearly reinforced that assumption. Even after declaring Qualcomm's vendor library `libcdsprpc.so` in the Android manifest, loading it failed with library not found.

Comparing package metadata across two test builds revealed a surprisingly mundane quirk. The first probe was a native-only APK with no Java bytecode (DEX). Without the app-code flag that accompanies DEX, Android's native loader never wired the manifest's native-library declaration into the process's search namespace. Once tested in a normal Android app containing DEX (which DroidDeck already is), that single optional `<uses-native-library>` entry made `/vendor/lib64/libcdsprpc.so` load cleanly.

The key finding showed up in the vendor library's own logs right after loading. When `libcdsprpc.so` saw that direct access to the device node was denied, it did not give up. It logged a fallback and **automatically went through the system DSP service (HAL) to open a session**, creating an unprivileged execution domain (`Unsigned PD`) on the NPU. Pointing the DSP search path at the app's private directory first let the Hexagon runtime load the matching NPU skeleton library without elevated privileges.

In other words, the sanctioned unrooted path already lived inside Qualcomm's preinstalled vendor library.

The boundary here is just as important as the shortcut: **it only works on firmware where the device maker exposes `libcdsprpc.so` to normal apps**. Lenovo's Y700 Gen 5 and some Xiaomi phones list it as a public vendor library, so the manifest declaration works out of the box; handhelds like the AYN Thor hide that library from app namespaces, and this shortcut cannot unlock them.

---

## 4. Zero-Copy Shared Memory: Pulling a Kernel `dma-buf` Out of `AHardwareBuffer`

With the control path working, the remaining bottleneck is data movement: handing tens of megabytes of per-frame tensors back and forth between the Linux GPU driver and the Android NPU runtime without copying pixels on the CPU.

On Linux handhelds, Vela asks the kernel's system DMA heap directly for a shared buffer. Unrooted Android apps are blocked from opening that device node. Spinning up a Vulkan device inside the Android service does not help either, because Android loads Qualcomm's proprietary Vulkan driver rather than the open-source Mesa Turnip driver used by the game inside the Linux container.

PR 1 sidesteps both problems with a clean middle path (`--alloc ahb`):

1. **Allocate through Android's graphics service.** On the Android side, the daemon calls the standard unprivileged `AHardwareBuffer` API for a linear buffer. Android's privileged graphics allocator fulfills the request with no root required.
2. **Extract the underlying kernel `dma-buf`.** Although `AHardwareBuffer` is an Android object, its linear allocation is still backed by a standard Linux kernel `dma-buf`. PR 1 extracts the underlying file descriptor at runtime and holds the `AHardwareBuffer` reference until the client disconnects and unregisters its tensors.
3. **Map one descriptor on both sides.** On Android, that descriptor is registered directly with Qualcomm's QNN runtime so the NPU maps the physical pages. Across the local socket, the same descriptor goes to Vela's unchanged Linux Vulkan layer and is imported directly by Mesa Turnip.

One allocation from Android's graphics service ends up shared directly between Qualcomm's closed Android NPU stack and the open-source Linux GPU driver running a Windows game—with zero CPU pixel copies.

![Single Android AHardwareBuffer backing a kernel dma-buf shared zero-copy by Qualcomm NPU and Linux Mesa Turnip GPU](/assets/img/blog/droiddeck-npu-fsr4/fig2-shared-memory.svg){: style="display: block; max-width: 100%; height: auto; margin: 1.5rem auto;" }

Zero pixel copies does not mean zero overhead. Vela's daemon still runs a quick CPU cache-maintenance pass per frame to keep heterogeneous memory coherent (around `0.43 ms` median on device). Reading the raw handle out of `AHardwareBuffer` also relies on a runtime symbol outside the old Android API 26 public header—a practical trade-off to keep DroidDeck's minimum SDK untouched.

---

## 5. From Working Prototype to Upstream PRs: Process Isolation and Clean Repos

Solving those three problems is enough for a local benchmark screenshot. Upstreaming the work into Vela and DroidDeck, however, requires solving two practical engineering concerns.

The first is **fault isolation**. If Qualcomm's DSP driver wedges inside a kernel call, the blocked thread cannot be cancelled cleanly from user space. On Linux, Vela's watchdog handles a stuck NPU bluntly: it exits the daemon immediately so the kernel tears down the DSP session, and systemd starts a fresh instance. Embedding `fsr4npud` directly into DroidDeck's main app process would turn an NPU hiccup into a full game crash.

PR 1 therefore converts the daemon into a clean library—no touching host signal handlers, deterministic teardown on normal stop—while deliberately keeping the hard exit when a real NPU call hangs. PR 2 hosts that library inside a dedicated `:npu` Android service process and skips heavy launcher initialization there. If the NPU ever wedges and forces `:npu` to exit, the game session stays alive and Vela falls back to GPU upscaling.

The second concern is **keeping proprietary files out of open-source repositories**. Qualcomm's QNN runtime and SDK headers carry proprietary licenses that break open CI builds and complicate redistribution. Because `fsr4npud` loads QNN dynamically through C function tables anyway, PR 1 includes a compact, clean-room C header covering only the small QNN interface subset the daemon calls, allowing Android builds with zero proprietary SDK headers. PR 2 compiles a zero-dependency no-op stub by default, commits zero proprietary binaries and zero copied Vela sources, and activates the bridge only when the user stages matching runtime assets in the app's private storage.

Most of the remaining lines across both PRs—thread affinity and `logcat` adjustments for Bionic, 16 KiB ELF page alignment, timeouts, and unit tests—are ordinary cross-platform engineering: necessary for reliability, with no special tricks.

---

## 6. Device Numbers, Boundaries, and a Note on Building with AI

Tested on an unrooted, SELinux-enforcing Lenovo Legion Y700 Gen 5 with Vela v0.23.1, QAIRT 2.48 Bionic libraries, and DD-Turnip 1.2.0 in _Cyberpunk 2077_'s built-in benchmark (`960×540 → 1920×1080`, `fsr4fast`):

| Mode                      |            Avg FPS |   Min / Max FPS | Median NPU Exec |      GPU Fallbacks |     Battery Temp |
| ------------------------- | -----------------: | --------------: | --------------: | -----------------: | ---------------: |
| GPU baseline (`fsr4fast`) |            `24.84` | `19.19 / 32.17` |               — |                  — | `35.7 → 36.5 °C` |
| NPU `perf`                | `33.26` (`+33.9%`) | `24.45 / 45.89` |       `3.59 ms` | `0` (2,465 frames) | `29.9 → 32.5 °C` |
| NPU `auto`                | `31.58` (`+27.1%`) | `21.86 / 44.06` |       `4.45 ms` | `0` (2,344 frames) | `32.5 → 35.1 °C` |

Under `auto`, Vela's power governor worked as designed. Clocks stepped down dynamically during lighter windows, the NPU power vote was released `3.04 s` after the game paused, and voting resumed cleanly when rendering continued. All 53 graph sockets came up cleanly across `auto`, `eco`, and `perf`.

The real limitations are just as clear:

- **Firmware-dependent.** This route requires OEM firmware that exposes `libcdsprpc.so` and its underlying HAL to unprivileged apps; it will not work on every Snapdragon Android device.
- **No bundled proprietary assets.** Users still have to place matching Android QNN libraries, the DSP skeleton library, and Vela graph binaries into the app's private directory themselves.
- **Early hardware scope.** The DroidDeck PR currently validates and scans for Snapdragon 8 Elite Gen 5 (HTP v81) assets; supporting older Hexagon generations will need generalization.

Stepping back, what stayed with me most was the workflow itself. Two years ago, as someone who mostly works on ML systems and barely knew Android linker namespaces or Qualcomm FastRPC, tracing a stack spanning Windows games, a Linux container, Mesa Turnip, Android Gralloc, and Hexagon DSP would probably have ended after two evenings of reading logs. Running rapid minimal probes and checking system behavior with Gemini and Codex compressed weeks of cross-layer trial and error into a very short stretch.

Yet the faster working code appears, the easier it becomes to mistake a higher FPS counter for genuine understanding. Taking the two PRs apart afterward—separating upstream Vela's foundation from routine porting glue, and isolating the three or four decisions that actually worked around the system limits—ended up being the most worthwhile part of the whole exercise.

</div>

<script defer src="/assets/js/bilingual-post.js"></script>
