# MegaMoE 全局 BLOCK_M=128 设计方案

状态：已在 `megamoe-128block-test1.0` 分支实现并完成 CPU 回归，尚未完成 Host/设备编译和 NPU 验证。更新日期：2026-12-11。实现和 PR5 修复同步记录见第 16、17 节；数据正确性验收以第 18 节的最新要求为准。

源码基线：`DeepGEMM-pr3-dispatch-v5` 的 `7c66414`（PR #5），其上游为 PR #3 的 `173bb19`。PR #5 原提交已确认存在 Combine 多写者、队列/SQ/CQ 游标错配和 Dispatch ready 地址混用。本分支已合入修复提交 `9cdc0b2332487a15b9ee76b84cdef8403cbf4525`；修复后仍只有 CPU 证据，不能视为已验证的设备基线。

## 1. 目标与范围

将 DeepGEMM-Ascend 中融合 MegaMoE 的逻辑 `BLOCK_M` 从 256 统一改为 128，让 Dispatch 更早交付一个可供 GMM1 使用的完整逻辑 block。GMM1、SwiGLU、GMM2、Combine 的调度和进度均采用新的 128 行 block。

这次采用全局方案，替代此前“GMM1 128、SwiGLU/GMM2 仍按 256”的讨论。一个完整 128 行逻辑 block 对应两个 64 行的 FIX/SwiGLU stage；不增加两个 GMM1 子块汇合成 256 行的特殊协议。

改动仅在 DeepGEMM-Ascend 仓库内完成，复用现有 TileXR SDK，不修改 TileXR。不修改普通独立 GEMM、Attention、MegaGate、MegaMHC 的 tile、通用 contiguous GEMM 对齐或硬件常量。

“全局”包括两套融合实现及其 shared/routed 路径：

- 原生融合实现：`deep_gemm/include/deep_gemm/mega_moe.hpp`，使用 `layout/mega_moe.hpp`、`scheduler/mega_moe.hpp` 和 `comm/mega_moe.hpp`。
- URMA Dispatch 融合实现：`ep64_dispatch/mega_moe.hpp`，使用同目录的 layout、scheduler、comm 和传输适配。
- C++ Host workspace、JIT、Python 接口、no-dispatch 重放、七模式验证和构建产物。

既有支持范围内的 MTE、URMA、POD Union/V2～V5 都不能只因修改公共 layout 被遗漏。它们按实际支持的模式编译和回归，不要求原本不支持的组合获得新能力。

## 2. 期望行为及边界

BS256 指每 rank 256 token。topk6、384 expert、EP64 且路由均衡时，平均每 expert 收到：

```text
64 × 256 × 6 / 384 = 256 行
每 rank 持有 384 / 64 = 6 个 expert
```

该配置由每 expert 一个 256 行逻辑 block，变为两个 128 行逻辑 block。新 block 的有效 token/scale/元数据交付完成、必要控制条件满足后，GMM1 可以启动，无需等待该 expert 的其余 128 行。

这不等于“任意累计收到 128 行就立即启动”。首版保留现有确定性 row 映射、expert prefix 和 metadata 准备方式；启动依赖分配给该 block 的实际行已就绪。尚未准备的 source count、共享专家调度、未就绪的特定 source 或网络 chunk 都可能继续阻塞。

尾块按实际有效行启动，不要求凑够 128 行。expert 总行数小于 128 时，在已知该 expert 总行数且这些行交付后即可执行；不能无限等待不存在的后续行。空 expert 不产生 routed block。

继续保留现有按 `FRAC_MN=16` 均分 expert 行区间的方式，而非强制前 128 行、后 128 行连续截断。例如 257 行分为 3 个 block 时，现有均分规则产生 96、96、65 行，而不是 128、128、1 行。所有阶段、参考和重放必须使用相同映射。

## 3. 核心参数决策

| 参数/语义 | 原值或现状 | 新方案 | 原因 |
| --- | --- | --- | --- |
| 两套 MegaMoE `BLOCK_M` | 256 | 128 | 全部逻辑 block 采用同一行粒度 |
| `BLOCK_N` | 256 | 256 | 保持 N 维分块及 gate/up 布局 |
| `BLOCK_K` | `L0ASizeBytes / BLOCK_M`，当前为 256 | 固定为 256 | 防止 M 减半导致 K 翻倍、L1 溢出 |
| `kNumEpilogueStages` | 2 | 2 | 保持现有两级 FIX/SwiGLU 流水 |
| `STORE_BLOCK_M` | 128 | 64 | 每个新 block 分两个 64 行 stage |
| `MAD_M` | 根据有效行选择 M128/M256 | M128 | 所有新 block 的有效行不超过 128 |
| `kNumFastSrcSlotsPerExpert` | 4096，由 completion block 数×M 推导 | 显式保留 4096 | 保持既有每 rank token 支持上限和 metadata 容量 |
| `kNumCompletionMBlocks` | 16 | 保持 16 | 保持以 block 为单位的调度/回收机制；对应最大行窗口从 4096 变为 2048 |
| `kDispatchExpertChunkRows` | 16 | 16 | 本次不联动更改传输打包粒度 |
| 架构常量 | 32 AIC、64 AIV 及 L0/L1/UB 大小 | 保持 | 不改变核角色和硬件容量定义 |

不新增面向用户的 128/256 运行时切换开关。对照使用独立源码版本和构建产物，避免 workspace 的两种布局在同一 handle 中混用。

需要保留 4096 的是 token/metadata 容量，不是把 completion block 数改为 32。两者原来的乘法关系在新方案中显式解除。

## 4. AIC、AIV0 与片上内存布局

### 4.1 必须固定 BLOCK_K

当前两套 kernel 均使用 `BLOCK_K=L0ASizeBytes/BLOCK_M`。仅把 M 改成 128，会让 K 从 256 变为 512：

```text
三份 L1A：3 × 128 × 512 × 1B = 192KiB
三份 L1B：3 × 256 × 512 × 1B = 384KiB
A/B 合计：576KiB > L1 的 512KiB，尚未包含 SF
```

因此，两个 kernel 的 `BLOCK_K` 都固定为 256，保留 K 方向载入、FP4 展开和 MAD 的已有步长。

### 4.2 AIV0 与 AIC 必须使用一致的 L1B 地址

固定 K 后，新 L1 数据区为：

```text
L1A：3 × 128 × 256 = 96KiB，起点 0
L1B：3 × 256 × 256 = 192KiB，起点 96KiB
SF 区：起点 288KiB
```

当前 AIV0 以 `kNumL1AStages * L0ASizeBytes` 定位 L1B（192KiB），AIC 则按 `l1a.offset(kNumL1AStages)` 推导。M128/K256 时两者不再相同，必须把 AIV0 改为从实际 L1A tile 大小推导同一偏移；不能只缩 AIC 的 L1A。

### 4.3 SF chunk 容量要向下对齐

当前 `kNumSFPairsPerChunk` 直接用剩余 L1 字节数除以 SF stage 数和 M/N 行数。M128/K256 时：

```text
原始 SF pair 数 = floor(224KiB / (4 × (128+256) × 2B)) = 74
每个 K block 需要 256/64 = 4 个 SF pair
可用 SF pair 数 = floor(74/4) × 4 = 72
```

两套 kernel 的计算都应按 `BLOCK_K/MX_SF_DIVISOR` 向下对齐，然后再分配 `l1_sfa/l1_sfb`；以实际 ptr 对齐和 `offset` 结果为最终依据。断言 SF chunk 大于 0、能容纳一个 K block，且最终地址不超过 L1。直接保留 74 会触发现有整除断言。

### 4.4 L0 与执行形状

沿用已有 `MMAConfig<128>`，保留两个 L0 stage 及当前 M/N/K 硬件对齐。检查所有 N 分片的 L0C 地址、L0A/B 复用 event 和最后一个 K block 的更新标志。

删除或合并已经重复的 M128/M128 分支；不保留不可达的 M256 特化作为隐藏第二种布局。`valid_m` 保持真实行数，只有 MAD 的参与行数按 `FRAC_MN` 对齐，padding 不计入发送行数和 expert count。

## 5. Dispatch、metadata、调度与 progress

### 5.1 统一 block 映射

两套 layout 都设为 M128。`get_routed_m_blocks()`、expert block 行范围、`pool_block_begin`、`token_dst_metadata` 回写和 `ExpertCursor` 必须来自同一分块规则。

每 expert 的 block 数为 `ceil(expert_rows/128)`，各 expert 独立处理尾块，不能先把全卡行数相加再除以 128。各 block 用现有 FRAC 均分规则定位有效行；记录中的 24-bit block 编号要按新的最大 block 数重新校验。

`routed_m_block_count` 的低位继续表示逻辑 block 数，高位继续表示 metadata 发布者到达计数；block 数变多不意味着到达计数翻倍。`kCountValueMask` 的上下界按最大合法配置核对。

### 5.2 Dispatch 输入就绪

接收端保留各核按行步进的 pull 方式，但完成条件改为当前 M128 block 的有效行全部交付。`kDispatched` 按新 block 发布；所有 32 个发布角色仍按原协议贡献，包括本 block 没有有效行的核。

GMM1 继续等待该 block 的所有必要发布者，不将 `expected=kNumAICores` 随 M 减半。核数和行数是两个维度。

`routed_input_requested`、首波 pull、打包优先级以及 `prev_pull_blk` 相关条件全部使用新的 block 编号，保持“GMM1 等待输入时可推动其生产者”的依赖关系。

### 5.3 三条执行流水保持相同 task 序列

AIC、AIV0 权重流水、AIV1 epilogue 使用同一调度器。它们都看到 M128 的 routed/shared block 数，不增加两种 M 粒度 cursor。

保留 locality domain 的 N 分工、任务编号结构和现有 lookahead 规则，先以正确性验证，不同时调优 lookahead。任务数增加会影响轮次和 weight 重用，需要记录性能，但不能据此修改核角色。

### 5.4 首块 MTE 优化

继续保留 `first_block_mte`：触发条件仍是第一个逻辑 pool block，随着全局 M128，该 block 的最大有效行数变为 128。不会保留一个额外的 256 行首块。

同步核对 first-block request 的 `(BLOCK_M+1)` 申请与索引、`first_gmm1_x_rows`、`first_x_segments`、trace 中首块行数及可读条件。默认开启的 MTE 拉取与默认关闭的 `direct_first_x`、`dispatch_urma_first_block` 是不同优化，不能混为一个开关。对仍支持的非默认路径也完成编译检查。

## 6. SwiGLU、量化与 GMM2

完整 128 行 GMM1 task 的 FIX 输出分成两个 64 行 stage。小于等于 64 行的尾块只使用第一个 stage；65～128 行使用两个 stage。生产端与消费端的 stage 编号、`kLinear1Full/Empty`、等待/通知次数一致。

`num_issued_gemms` 与 `num_completed_gemms` 继续按一个完整 GEMM task 计数，不按 64 行 stage 加两次。SwiGLU 对每个有效 stage 执行量化，该 task 的所有 stage 写回完成后贡献一次 `kLinear1Ready`。

需要核对和修改：

- AIC FIX 目的 UB 与 AIV1 的 `ub_accum` 都改为 64×256 BF16 stage，保持两端地址一致。
- route weight、SwiGLU 的 output SF、后续 scratch 和 reduce UB 偏移从新尺寸推导；不保留旧的 128 行 UB 偏移常数。
- `vf_swiglu_quant<..., STORE_BLOCK_M>` 接受 STORE=64；检查 2 行向量循环和奇数有效行的 padding 读取及尾行写回。
- Linear2 SF 的物理布局从 `[M-block,K-pair,256]` 改为 `[M-block,K-pair,128]`，写入步长和 GMM2 读取步长一致；不能仅检查 tensor 元素总数。
- GMM2 的 task、输入 offset、有效行和输出 ring 都使用 M128；等待同 block 的全部 Linear1 N task 完成，N task 数仍由 hidden/intermediate 和 BLOCK_N 决定。
- shared expert 的 M block 同样变为 128，shared weight 宽度、shared Linear2 K 维度保持原值。

## 7. Combine、Reduce 与通信要求

Combine 按 M128 的 routed output 读取真实 BF16 行，继续根据源 route metadata 写回 token/topk 对应的 `combine_input`。block 数增加不改变 token 对应的 topk 槽位，也不增加真实输出行数。

以下内容应保持原语义：

- URMA 仍按现有行或 batch 组装 WQE；全局 M128 不要求一个 WQE 必须发送 128 行。
- Dispatch chunk=16、Combine batch/overlap 按 BS 的现有策略不机械减半。
- Reduce 仍按 token 累加 topk 与 shared 输出；reduce 的 token mask、输出形状、topk 维度及数学运算不因逻辑 M 改变而减半。
- `combine_input` 的主索引仍是 slot×注册 token 容量＋token index，不变成 block×128。

必须更新或检查的是 Combine 的 block ready、`token_dst_metadata` 中的 block ID、`kCombineSent`、完成 prefix、共享输出 ready 的 block 数推导和 ring 回收。

通信约束沿用[PR #5 通信域改造](https://github.com/LingquLab/DeepGEMM-Ascend/pull/5)：非本卡 payload 走 URMA，同 server 必须使用 FullMesh，跨 server 按发送端 rank/core 公式选 2口/6口；控制统一走 peer-memory；自身卡不走 URMA；首块 MTE 特例保留。M128 不修改 QP 数量、端口选择或控制通道。

## 8. 容量、ring 与复用

### 8.1 token 容量与 completion 窗口解耦

两套 layout 将 `kNumFastSrcSlotsPerExpert` 显式设为 4096，保留 Python 策略与 Host 的既有上限。`kDispatchExpertChunksPerExpert` 和 ready stamp 的最大 ordinal 仍按 4096/16 推导，并核对 stamp 位宽。

`kNumCompletionMBlocks` 保持 16。完成回收窗口变为最多 2048 个逻辑行，相比旧版 4096 行更小；本次不为了保持旧的行窗口而把 block 数改成 32。

### 8.2 ring 按新布局重新分配

保留 `get_num_ring_blocks()` 的任务窗口和 block 计数推导，重新计算实际 `num_ring_rows`。例如 ring 为 48 block 时，行容量由 12288 变为 6144，不宣称 GM 用量一定减半：progress、metadata、padding 和其他注册区仍须整体计算。

三处复用依赖必须保持：

1. Dispatch 覆盖旧 L1 输入前，等待其 Linear1 消费完成。
2. SwiGLU 覆盖旧 L2 输入前，等待其 GMM2 消费完成。
3. GMM2 覆盖旧输出前，等待对应 Combine 源读取/发送完成。

每处依赖使用新 block ID、ring 取模和 completion window 结束点。覆盖跨 ring、多轮、最后不满 16 block 的窗口及 POD Union phase 边界，不能假定 block 数必为 16 的倍数。

现有为低延迟预留 `BLOCK_M/2` 行上界的 allocation 公式不可仅因 M128 就删除。保留保守上界，先验证实际 block 数始终不超分配；本次不附带内存压缩优化。

### 8.3 no-dispatch 重放容量

相同 expert 行数在 M128 下需要更多 block，裁剪模式更容易超过 ring 容量。必须保留集体拒绝溢出重放的行为，不能绕过检查或使用已覆盖数据。

不承诺此前所有 BS 的裁剪组合仍可重放。例如 EP16、BS1024、topk6、384 expert 的均衡平均值为每 expert 256 行，每 rank 24 expert：从 24 block 增到 48 block；若 skew 使有效 block 数超过 ring，必须明确失败。正常 full 的流式 ring 与冻结重放的限制分开记录。

## 9. Host、Python、缓存与兼容性

### 9.1 两套 Host/设备 layout 同步

`csrc/apis/mega_moe.hpp` 的 size query、slice、stage views、重放视图与设备使用同一 M128 布局。两套 layout 的 `BLOCK_M`、fast-slot 容量应有一致性校验，防止仅修改一套。

所有 rank 使用同一版本重建 Host 扩展及 kernel。旧的 workspace offset、缓存 routed 输入、重放 handle 和 raw SF 存储不能跨版本复用；从原始输入和权重重新准备。

保持现有 Python 公开调用参数和输出 tensor 形状，不要求调用者传 BLOCK_M。新增内部导出 `_mega_moe_block_m`（或等价 stage view 字段）供 Python 查询实际 block 行数；它与已有 `_mega_moe_block_n` 的用途不同。

### 9.2 清理 Python 中真正表示 M 行数的硬编码

- `deep_gemm/mega/no_dispatch.py`：expert block 计数、shared block 偏移、重放签名/restore。
- `tests/megamoe_tilexr_modes.py`：shared block、expert block、有效行索引、参考收集、清毒与 progress 恢复。
- `tests/test_megamoe_no_dispatch_cpu.py`：更新按 256 固定行计算的期望；CPU 纯函数可显式接收 block_m，使核心边界检查无需加载 NPU 扩展，实际调用传 Host 导出的 128。

不能把所有 `256` 和 `255` 全局替换：`h//256` 可能是 N-block 数，255 可能是 NaN 字节填充值或 FP8 指数，通用 GEMM 的 MK alignment=256 不属于此次改动。

### 9.3 JIT 与安装包

两套入口都重新编译；确认现有 Deep-JIT header/source 指纹能区分 M128 和 M256。`csrc/jit/jit.hpp` 已将 `deep_gemm/` include 路径交给 Deep-JIT，不能未经检查就声称当前 kernel 名会误命中缓存，也不为此次修改新增整套缓存系统。

`scripts/package_megamoe_run.sh` 的 native cache key 已包含 `csrc` 和 `deep_gemm/include` 的 Git tree；保留该机制，核对干净构建、复用构建和远端包实际哈希。现有离线 manifest 如使用，重新生成 include/ELF 哈希，并记录实际 block_m；不修改 TileXR 内嵌或子模块中的旧算子来实现本次需求。

## 10. Timer、trace 与性能证据

复用现有 timer 二进制协议和事件类别；仅改变事件所指向的逻辑 block 粒度，不无故修改协议版本。结果 metadata 记录 `block_m=128`、`store_block_m=64`、`block_k=256`、源码及构建版本，旧报告仍标记 M256。

task/block 事件数可能增多；检查 `MAX_DYNAMIC_ITER=8192`、tagged sidecar=256 和 phase record 容量是否够用。保留溢出拒绝导出行为，若合法用例确实超限，再按最坏任务数同步扩大 Host/Device 分配，不预先把所有容量翻倍。

证明“更早启动”要同时提供：metadata 完成、首个 M128 block 的 Dispatch 完成、首条 GMM1 MAD、SwiGLU/GMM2 与最终输出时间点。不能只比较更短的 M128 kernel 片段，或把 issue 时间当硬件完成时间。

与旧版做相同 BS、模型、routing、端口、核角色、timer/clock 设置的对照。M128 可能增加权重重复读取、task、同步和 WQE 调用频率；首发更早不保证端到端耗时更低。

## 11. 文件改动清单

| 模块 | 文件（相对 DeepGEMM 仓库） | 必须处理的内容 |
| --- | --- | --- |
| 公共/原生布局 | `deep_gemm/include/deep_gemm/layout/mega_moe.hpp` | M128、4096 容量解耦、ring/progress 上界与 POD 相关行范围 |
| Dispatch 布局 | `deep_gemm/include/deep_gemm/ep64_dispatch/layout.hpp` | 同步 M128/容量、首块申请、workspace 分配与上界 |
| 两套主 kernel | `deep_gemm/include/deep_gemm/mega_moe.hpp`、`ep64_dispatch/mega_moe.hpp` | 固定 K256、统一 L1B offset、SF chunk 向下对齐、M128 compute、FIX/SwiGLU M64 stage、同步和 ring 复用 |
| 调度 | `deep_gemm/include/deep_gemm/scheduler/mega_moe.hpp`、`ep64_dispatch/scheduler.hpp` | M128 cursor、行范围、task replay、共享专家与既有 POD 调度；公式正确可只补验证 |
| metadata/通信 | `deep_gemm/include/deep_gemm/comm/mega_moe.hpp`、`ep64_dispatch/comm.hpp` | expert prefix、block count、token/block 映射、首块请求；检查硬编码与新布局一致 |
| SIMD | `deep_gemm/include/deep_gemm/simd/mega_moe.hpp` | 验证 STORE=64、奇数尾行和 SF 写入；无行为缺口时不改数学实现 |
| Host | `csrc/apis/mega_moe.hpp`、必要时 `csrc/jit_kernels/mega_moe.hpp` | 导出 M 参数、size/slice/views、JIT 实例化与容量检查 |
| Python | `deep_gemm/mega/no_dispatch.py`、`inference.py`、必要时类型声明 | 消除 M256 假设、保持容量文档和实际一致 |
| 验证入口 | `tests/megamoe_tilexr_modes.py` 等直接使用 M stride 的调用方 | 参考索引、清毒、重放计数与新 layout 一致 |
| 核心回归 | `tests/pod_union_schedule_cpu.cpp`、`combine_qp_layout_cpu.cpp`、no-dispatch/timer/API CPU 测试 | 使用真实 M 参数及独立预期，不以匹配源码文字替代行为检查 |
| 运行与文档 | `docs/pr3/`、现有能力/性能说明及必要 manifest 产物 | 新 layout 参数、已测范围、旧数据版本归属 |

不是表中所有文件都必然需要修改；对已经由参数正确推导的代码，保留实现并提供验证。不会因本次改动直接改变 Reduce 的 token mask 或通用 weight N/K 布局。

## 12. 实施顺序与交付边界

1. **固定基础版本和对照。**确认 PR #5 或后续采用提交的实际可用性；保存 M256 基线。先记录构建和运行是否本来通过，避免把通信域已有缺陷归因于 M128。
2. **同步 layout 与编译几何。**两套 M128、显式 fast-slot=4096、K256、L1B offset、SF chunk 对齐、M128 计算分支；通过 Host 与设备编译再推进。
3. **核对所有生产/消费和清理边界。**按 Dispatch→GMM1→FIX/SwiGLU→GMM2→Combine→Reduce 逐段检查新 block ID、SF stride、tail、ready、ring 和 epoch。
4. **同步 Host/Python 视图和重放。**导出 M，删除真正的 M256 字面量，保持 N/K、mask 和 dtype 常数。测试真实边界和失败行为。
5. **按传输分层实测。**先单卡与小规模有通信调用，再 EP64。先功能和队列回收，随后 timer/clock、trace 和正式性能对照。
6. **简化、审查和交付。**检查两套实现差异、单一数值来源、无无关 QP/端口改动；提交代码及匹配文档。没有设备证据时，只能按验证范围交付草稿，不能标记 EP64 提前启动已通过。

实现基于 PR #5 的 `7c664145f6c4c6c583a9df5a5a94c95c3a4a4c43`，使用独立分支 `megamoe-128block-test1.0`；不更新 PR #5 分支。设备验证缺失时，不能把实现交付写成 EP64 功能验收。

## 13. 验证矩阵与通过标准

### 13.1 CPU 和布局行为

- 枚举 expert 行数 `0,1,15,16,17,63,64,65,127,128,129,255,256,257,4095,4096`，验证 block 数、FRAC 均分行范围、有效行完整且不重不漏、最大有效行≤128。
- 多 expert 包括空 expert，验证每 expert 独立 padding；257 行要验证 96/96/65 的真实均分结果。
- 枚举所有 AIC/AIV0/AIV1 task：每 task 覆盖一次、三方序列一致、N 分工不变；POD phase 边界和 completion 窗口有独立断言。
- 验证不同配置所有 workspace 区间无重叠、slice 不越界、SF 物理 stride=128；fast-slot=4096，stamp 位宽、block ID 和 progress 范围可容纳。
- ring 正好装满、超过一个 block、多个回绕、最后一个不足 completion window；冻结重放溢出时所有 rank 明确拒绝。
- JIT 构建和加载证据证明使用新 header；不能拿 CPU Python 通过代替设备编译。

可复用的现有检查入口（实施后按新增覆盖补充，并记录最终命令）：

```bash
PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_megamoe_no_dispatch_cpu.py'
PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_dispatch_urma_api_cpu.py'
PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_megamoe_tilexr_cpu.py'
PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_megamoe_timer_cpu.py'
PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_pod_union_flash_policy_cpu.py'
git diff --check
```

C++ layout/scheduler/Combine 回归按其现有编译入口执行；新增独立的 M128 预期值，不能仅把所有测试期望随常量替换。

### 13.2 Host 和设备编译

在匹配的 Ascend950/A5 与 CANN 环境构建 Host 扩展，并 dry-run/JIT 编译两套实现：MTE、URMA Dispatch、URMA Combine、shared=0/1/2、既有 LL0/LL1、timer 开关、各支持的 POD 模式和七模式裁剪。原本不支持的组合保持显式拒绝。

验收 L1/UB/L0 静态断言、两端 event 配对、device API 形参、JIT 参数和全部模板实例。构建来源、工具链版本、命令、退出码和日志随结果保存。当前 CMake 为 IDE/debug 入口，实际构建沿用项目的 Torch extension/package 流程，不把 cmake configure 成功当 kernel 编译成功。

### 13.3 NPU 正确性与提前启动

- 单卡先验证 shared/routed、odd tail、SF 量化和最终输出；再验证同 server FullMesh、跨 server shared QP 与 self MTE 路径。
- EP64 主用例为 H5120/I2304、E384、topk6、BS256、shared1、balanced；实际每 expert 的输入行数随路由记录，不以平均数代替。
- 构造受控到达：第一新 block 所需数据齐全，后续 block 延迟，确认首个 GMM1 MAD 出现在后续 block 完成前；保留首块 MTE 优化时标明输入来源。
- 对小于 128 的有效尾块与 129～257 行专家确认能够结束，不要求尾块凑足 128；零 token、零路由 expert 和大 BS 仍可收尾。
- 覆盖 balanced/uniform/skew，BS32/64/128/256/512/1024；4096 容量边界在原支持的调用范围内单列验证，不能只通过容量声明验收。
- 七模式按其执行阶段验收；普通 API 支持范围内的 LL0、RMSNorm、FP32 输出、POD V2～V5 另测，或明确留下未验证范围。
- 用独立数学/原始输入参考核对最终输出、expert counts、真实发送行数、每 route 权重和重复调用。比较 M256/M128 时允许不同 packed row 顺序，按 route 匹配；block ID 不要求逐字节一致。
- 由现有数学误差标准验收 GMM 数值；不能为了 M128 放宽容差。更改 MAD_K/分块可能改变浮点舍入，不承诺跨版本所有中间值逐 bit 相同。同一版本裁剪与 full 的已有精确对照仍保留。
- 最终确认所有进度完成、源缓冲生命周期正确、工作区释放和本轮 NPU 占用收尾；随后再做 10 次预热＋30 次正式采样的匹配性能比较。

## 14. 已决事项与实施风险

需求已明确：全局逻辑 M128，SwiGLU/GMM2 同步使用 M128；不再等待两个 M128 汇合为 M256。本方案将 K256、双 64 行 epilogue、fast-slot=4096、completion block=16 作为配套实现选择。

主要风险是 L1B 两端偏移不一致、SF chunk 未对齐、Python 重放沿用 256 行、尾块的事件次数错误、ring 缩小后的覆盖，以及把 ready 门槛变小误写成保证任意到达 128 行就启动。上述风险都有对应的验收项。

没有新增需要用户选择的功能开关或通信后端。后续若基础版本存在实际编译/通信缺陷，应先查明并单列修复范围；不能在本文中把未验证的 QP 适配视为 M128 的正确性保证。

## 15. 核对依据

以下为实际读取的本地文件，可直接用于实施：

- `deep_gemm/include/deep_gemm/common.hpp`
- `deep_gemm/include/deep_gemm/layout/mega_moe.hpp`
- `deep_gemm/include/deep_gemm/ep64_dispatch/layout.hpp`
- `deep_gemm/include/deep_gemm/mega_moe.hpp`
- `deep_gemm/include/deep_gemm/ep64_dispatch/mega_moe.hpp`
- `deep_gemm/include/deep_gemm/simd/mega_moe.hpp`
- 第 11 节列出的 scheduler、comm、Host、Python 和回归文件。

设计以本地源码和容量推导为依据；实现与验证状态见下节，未提供 NPU 正确性或性能结论。


## 16. 实现与验证记录（2026-12-10）

### 16.1 已实现

- 两套 layout 均采用 `BLOCK_M=128`、`BLOCK_N=256`、`BLOCK_K=256`，显式保留 fast-slot=4096 和 completion-block=16。
- 两套 kernel 的 AIV0/AIC L1B 均从 96KiB 开始，SF chunk 向下对齐到 72 pair；A/B/SF 共使用 504KiB L1，保留原有溢出断言。计算统一实例化 M128，FIX/SwiGLU 使用两个 64 行 stage。
- Dispatch、GMM1、SwiGLU、GMM2、Combine、shared 路径的 block、stride、progress、ring 公式继续从公共常量推导；Reduce 仍按 token/topk 工作。未改变通信域、QP 选择和 WQE 批量策略。
- Host 编译期检查两套 M/K、epilogue-stage、fast-slot 参数相同，导出 `_mega_moe_block_m`、`_mega_moe_block_k`、`_mega_moe_store_block_m`；stage views 也提供 `block_m`。
- no-dispatch 和七模式参考从 Host 读取 M，按每 expert 独立计数并保留集体溢出拒绝。TileXR 测量结果 JSON 记录 M128/K256/STORE64。
- 完整保留按 16 行均分的映射：129 行是 80/49，257 行是 96/96/65。没有引入固定 128/128/尾行切分。

### 16.2 CPU 检查

在仓库根目录执行；Python 环境需要 NumPy，C++ 回归使用现有 CPU stubs，不能证明设备 API 或异步流水正确。

```bash
PYTHONPATH=tests python3 -m unittest discover -s tests -p '*cpu.py'
for test in megamoe_block_m pod_union_schedule combine_qp_layout combine_window_progress; do
    c++ -std=c++20 -Itests/timer_cpu_stubs -Ideep_gemm/include \
        "tests/${test}_cpu.cpp" -o "/tmp/${test}_m128_cpu"
    "/tmp/${test}_m128_cpu"
done
git diff --check
```

Python CPU 回归：60 项通过。上述四个 C++ 回归编译、运行通过。

新增 `tests/megamoe_block_m_cpu.cpp` 直接调用原生和 URMA 的 production layout/scheduler，覆盖 LL0/LL1、16 个行数边界（含 4095/4096）、空 expert、129/257 的独立预期、shared 129 行产生两个 block、32 核任务不重不漏。POD V2～V5 的 source 分组、completion window、任务分工和 V5 相位边界由既有 C++ 回归覆盖；Combine QP 行分工使用实际 M128。

### 16.3 尚未验证的边界

本机没有 CANN、Ascend 编译器和 NPU。实际尝试：

```bash
python setup.py build_ext --build-temp /tmp/megamoe-m128-host-build \
    --build-lib /tmp/megamoe-m128-host-lib
```

在导入 `torch` 时退出（`ModuleNotFoundError: No module named 'torch'`，退出码 1），尚未进入 C++ 编译；本机也没有 `torch_npu` 及匹配的 CANN 开发环境。没有生成 M128 wheel、JIT ELF 或可部署的运行包。

Host/设备模板编译、SF72 stride 的目标版本支持、FIX/SwiGLU 双 stage 的异步行为、URMA 通信和 ring 多轮回收、EP64 数值与受控提前启动、性能对照均待在匹配环境验收。第 13 节是后续验收矩阵，不表示这些项目已执行。PR #5 基础通信行为也没有因本次 CPU 检查获得硬件验证。

所有 rank 必须重建并加载同一版本 Host 扩展和 kernel，重新分配 workspace；禁止复用 M256 的 handle、SF 数据或 no-dispatch 快照。既有 M256 性能报告和已部署安装包的验证结论不适用于本分支。


## 17. M128 同步 PR5 修复（2026-12-11）

### 17.1 合入内容

保留 `e087d7f` 的 M128 实现，通过普通 merge 合入 PR5 修复 `9cdc0b2`；不重写已推送历史。生产代码自动合并，README 的版本说明冲突已处理。

Dispatch 和 Combine 都按 `owner = dst_rank % 32` 分核。EP64 每核负责 `core`、`core+32` 两个目的槽位；本卡使用 Memory，同 server 使用 FullMesh，跨 server 保留发送端 rank/core 的二口/六口选择。Combine 遍历当前 M128 block 的真实 route metadata，仅由目的 rank 的 owner 发送该行；没有数据的核仍按既有协议贡献 block progress。

Combine 批次绑定物理 SQ，shared QP 的多个目的 rank 使用同一组游标；换到另一条物理 SQ 前先提交并回收。批次重新读取 GM 中的 SQ head/tail，以 SQ frontier 回收，处理跨阶段已回收目标和 uint32 回绕。同核提交 Dispatch 前先发布 UB 中未提交的 Combine WQE，防止占用相同槽位。Combine 实际发送行数单独计数。

内部 descriptor 从 32B 改为 40B：URMA remote VA 用于 payload WQE，独立 peer-memory VA 用于 ready，且 ready 在 payload 完成后发布。Host 描述头与设备 helper 分离，设备访问保留地址空间限定。完整修复依据见仓库 `docs/pr3/pr5-queue-fix.md`。

### 17.2 保留的 M128 参数与行为

- 两套 `BLOCK_M=128`、`BLOCK_N=256`、`BLOCK_K=256`；FIX/SwiGLU 两个 64 行 stage。
- AIV0/AIC L1B 起点均为 96KiB；SF chunk=72 pair，总 L1 用量 504KiB。
- fast metadata 支持上限仍为 4096 token，completion window 仍为 16 个 block；典型 48-block ring 为 6144 行。
- expert 行区间继续按 FRAC_MN=16 均分，129 行为 80/49，257 行为 96/96/65；Host/Python 重放读取实际 M。
- GMM1 的 Dispatch ready 仍需要全部 32 个发布角色；GMM2 等待全部 GMM1 N task，计数不能随行数减半。
- Reduce 的 token/topk 数学语义、默认首块 MTE 特例、AIC/AIV 角色及 TileXR SDK 均保持。

### 17.3 合入后验证

合入后重新运行，61 项 Python CPU 测试及 5 个 C++ 回归通过：`megamoe_block_m_cpu.cpp`、`pod_union_schedule_cpu.cpp`、`combine_qp_layout_cpu.cpp`、`combine_window_progress_cpu.cpp`、`tilexr_queue_cpu.cpp`。前四项命令见 16.2；队列测试的固定 TileXR SDK 及 CPU stub 命令见 `docs/pr3/pr5-queue-fix.md`。

队列测试补充从 `UINT32_MAX` 开始的批次，覆盖一次 UB→SQ 拷贝同时跨越 SQ 物理环尾和 uint32 游标回绕，并检查两个槽位中真实 WQE 的序号、目的 TPN 与 remote VA。M128 cursor/task 测试继续覆盖 16 个行数边界、空 expert、LL0/LL1 和 shared 129 行产生两个 block。

CPU 检查不覆盖完整设备 kernel 的异步流水。Host/设备构建、EP16/64 数值和链路、受控 GMM1 提前启动及性能仍未验收，不能沿用 PR5 原提交或旧 M256 的实测结论。运行前全部 rank 必须重建 Host 扩展/kernel，并重新创建 40B descriptor 和 M128 workspace；不能复用旧 descriptor、handle 或重放快照。


### 17.4 独立审查与验证修正

子 agent 对 M128 相对修复后 PR5 的完整差异做独立审查，确认 M128 的行分配、双 64 行 stage、SF stride、L1 布局和 PR5 队列修复完整保留，未发现已确认的生产代码缺陷。

审查发现一项 P2 验证缺陷：七模式的预期 Combine URMA 行数只统计跨 server 来源，遗漏同 server FullMesh，会误报正确发送。已改为统计所有非本卡来源，并保留本 rank 专家范围筛选；新增 self、同 server、跨 server 混合计数回归，同步补回 PR5。修正后由子 agent 聚焦复核，61 项 Python CPU 测试独立复跑通过，未发现新问题。对应行数统计补正已作为 `7cfb675` 补回 PR5。审查与 CPU 检查仍不能替代目标环境的 Host/设备编译和 NPU 验收。


## 18. 最终输出校验范围（2026-12-11）

按用户最新要求，统一 full/七模式入口的数据正确性只以最终输出判断。删除 URMA 行数、expert stats、metadata、token/scale、route weight、routed/shared output 和 combine_input 的对拍及对应快照、计数 collective；optional stats 传 None。结果记录不再生成 `expert_counts` 或 `urma_rows`，控制器不再要求这些中间数据字段。

含 Combine 的模式直接比较最终输出；只运行 Dispatch 的模式在 event 区间外补齐 GMM 和 MTE Combine；no-combine/no-dispatch-combine 在区间外补齐 MTE Combine，再比较最终输出与准备 full 的结果。每轮都实际检查最终输出，不使用中间快照代替。准备 full、补齐 launch 不记录被测阶段的 timer/phase/clock。

必要的输入准备、buffer 清毒、prefix/count/progress 恢复和 ring 容量前置约束继续用于构造有效调用。补齐 Combine 前清除各 route 的 active token 返回槽，防止旧数据掩盖漏写；这些操作用于构造输入与控制状态，不对中间 buffer 做数据正确性判断。

61 项 Python CPU 测试通过，包含最终输出记录不依赖中间计数、最终输出检查任一失败时拒绝通过的回归。没有进行 NPU 实测；裁剪模式补齐路径仍需目标环境验证。

本轮改动已由独立子 agent 复核，两个分支的 61 项 CPU 测试独立复跑通过，未发现尚未解决的确认缺陷。
