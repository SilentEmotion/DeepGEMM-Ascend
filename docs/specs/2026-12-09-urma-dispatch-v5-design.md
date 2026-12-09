# PR3 URMA Dispatch + V5 Combine：实现与测试方案

日期：2026-12-09

## 目标与候选

在 PR #3 的 `84048d5e30531cd99e63d2253329a8bba417ebd0` 基础上扩展原生融合入口，使 `dispatch_urma_write=True`、`combine_urma=True`、`union_sync='v5'` 可同时使用。在用户指定的新八机上测试 EP64、每卡1024 tokens、balanced、LL1、H5120/I2304、E384/topk6/shared1、clamp10、BF16。

这是“基于 PR3 的扩展候选”，结果不能标为未经改动的 PR3 性能。使用独立分支，不覆盖 PR3 源分支或既有工作区。

## 已确认的代码边界

- `deep_gemm/mega/inference.py` 在创建 URMA Dispatch buffer 时拒绝 POD Union，调用时拒绝 URMA Combine。
- `csrc/apis/mega_moe.hpp` 的 Dispatch workspace、Combine 队列准备和 launch 也各自限制上述组合。
- `ep64_dispatch` 使用独立的 layout/scheduler/kernel；原生 V5 的分组、分段和 lag 调度位于另一套 `layout/mega_moe.hpp`、`scheduler/mega_moe.hpp`、`comm/mega_moe.hpp`、`mega_moe.hpp` 中。
- HCCL allocation 已分别持有 Dispatch 和 Combine 的 `UrmaChannels`；可沿用独立队列生命周期。
- TileXR 现有入口限定 EP16。本次扩展原生 EP64 路径。

## 实现方案

1. 沿用 PR3 的 URMA WRITE Dispatch 发送、接收和 payload staging，接入原生 Combine URMA 的独立每核 SQ/CQ；同机 Combine 保留现有 MTE 路径。
2. 向 Dispatch workspace、JIT 参数和设备 kernel 传递 V5 配置。保留现有 off/MTE、TileXR 入口行为；本次新增支持范围为上述 EP64 LL1 Flash1024 full 用例，不扩展其他 op-mode 或 Union 版本。
3. 将现有 V5 的源 rank 分组、M-block 分段与 lag 调度接入 Dispatch 接收后的本地 ring 消费。使 source metadata、route weight、激活和 Combine 目的位置使用同一行映射；AIC、AIV0、AIV1 使用相同的 block 顺序。
4. 复用现有 V5 分组 drain 和 Combine 完成发布规则。所有 URMA payload 在对应 CQ 完成后才允许发布 reduce-ready，ring slot 在最后读者与传输完成后才能复用。保留最终跨 rank 完成信号。
5. 实现与验证 Host 接口约束后才开放 Python 调用；不得仅删断言或在不支持时自动换回 MTE/v0。

关键风险是新的 URMA Dispatch 接收布局与 V5 行顺序不一致，以及 ring 回绕和 CQ 未完成导致的提前发布。CPU 行映射/调度检查和离线设备编译用于先定位这些边界；设备结果才证明运行可用。

## 固定测试脚本的必要改动（申请一次性批准）

保持既有 `driver.py`、`prepare.py`、`runner.py` 机制，增加可复用 job 参数 `dispatch_urma_write` 并向 owner buffer 透传；结果记录实际 Dispatch/Combine/Union 模式。版本、hosts、container、Python、工作区仍使用运行配置选择。

计时 helper 的 Event 边界和统计公式保持原样。新增候选若需要适配 PR3 测试类接口，仅在固定 prepare 中进行一次参数适配，不创建每用例启动脚本。修改后冻结，后续仅换 job JSON。

## 环境准备与验证顺序

1. 检查新八机已有容器的 Python/Torch/Torch-NPU、CANN、编译器与头文件；选一致环境，隔离构建与安装，不修改宿主机 CANN 或覆盖其他用户的包。
2. CPU 检查：合法组合可达 native；off/MTE 原约束保持；行映射逐行覆盖且目的地址正确；分段进度和 ring 复用无遗漏。
3. 编译 Host wheel 和目标设备 kernel，记录源码提交、兼容性适配、wheel/hash。若需要非已有的环境适配，记录具体原因，不把改动隐藏在测试中。
4. 正式计时前做一次最终输出对照，放在 Event 外；默认不做 URMA 行计数等中间产物断言。出错后才启用中间检查定位。
5. 64P BS1024 balanced，10次预热，5批×20调用；Event 外同步，不开 profiling/timer。每批取64卡最大耗时，五批求平均作为主指标，同时给中位数与最慢卡/rank/host。
6. 启动前每5秒检测新八机0–7卡，最多等5分钟。失败停止并保留现场，只清理能核实归属本任务的进程。

## 新机器与顺序

`141.61.94.99, .103, .107, .111, .139, .143, .147, .151`，每机8个连续rank。前四机和后四机形成 V5 两组；该逻辑分组不表示已验证硬件 POD 拓扑。

## 交付

独立分支中的扩展代码、必要的核心回归测试和固定脚本参数改动说明；绿区保存完整原始结果。汇报实际候选提交及每轮最大值的平均，不用历史旧机器数据作为同环境性能对照。
