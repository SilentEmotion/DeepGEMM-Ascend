# PR5 队列与控制地址修复

本文记录 PR5 基于 `7c66414`、保持 M256 的通信正确性修复；M128 的同步状态见文末。只修改 DeepGEMM，使用现有 TileXR SDK。

本次遵循通信域统一方案：`peer % 32` 是唯一发送 owner；两个阶段使用同一 owner，跨 server 按发送端 `rank % 4 == core % 4` 选择 2 口，否则 6 口，同 server 使用 FullMesh，本卡使用 Memory。

整改顺序：

1. 区分 descriptor 中的 URMA remote VA 与发送端可访问的 peer-memory VA；ready 只写 peer-memory。
2. Dispatch 和 Combine 均按目的 rank 分核，消除同一物理 QP 的跨核写者。
3. Combine 批次绑定物理队列，换队列先提交并回收；切换批次从队列读取 SQ frontier，CQ 消费数不再充当 SQ target。
4. 同一核交替执行 Dispatch 和 Combine 前提交未发布的 Combine 批次；允许共享队列中已有任务，通过同一组全局游标继续提交和回收。
5. 添加 CPU 行为回归，检查真实适配代码的地址、队列切换、跨阶段交替及非零游标；运行已有 CPU 回归。缺少 CANN/NPU 时明确保留硬件验证缺口。

Host/device 头分离及设备地址空间修正复用后续分支已有改动 `6bde93e`、`a06ab13`，不引入其 EP32 扩展和启动器。

## 实现

- `TileXRChannel` 内部描述从 32B 改为 40B，单独记录 `remote_base` 和 `peer_memory_base`。Host 从 TileXR 的远端注册信息生成前者，从 `CommArgs.peers[peer] + 4MiB` 生成后者。token/scale 使用前者，ready 使用后者；payload 完成后才发布 ready。
- TileXR 的 Dispatch priority owner 直接处理 `core`、`core+32` 两个槽位并跳过本卡。Combine 从 route metadata 中筛选同一 owner 的目的 rank，每个真实行只发送一次；本卡行继续通过 Memory 写回。
- Combine 的 UB 批次只包含同一物理 SQ 的 WQE。目的 rank 不同但导入同一 shared QP 时可以在同一批次内；切换到不同 SQ 时先提交并回收，再读取新 SQ 的 head/tail。FullMesh 和 shared QP 不共享缓存游标。
- 回收目标为 SQ 的单调位置，与 CQ 消费条目数分开。Dispatch 已经回收的旧 Combine 目标直接视为完成；使用有符号差值处理有界窗口内的 uint32 回绕。
- 在同核执行 Dispatch priority 发送前，提交已经在 UB 中组装的 Combine 批次，避免 Dispatch 从尚未更新的 SQ head 占用相同槽位。下一个 Combine 批次重新读取 GM 队列状态。
- Combine 实际提交行数单独计数，避免把 Dispatch 共用 SQ 造成的 head 增量或换队列后的初始 head 记为 Combine 行数。
- Host 描述头只包含纯 C++ 类型；设备 helper 移至 `tilexr_queue.hpp`，并保留设备地址空间限定，防止 Host 引入设备 API 或在设备端复制描述时丢失指针地址空间。

本次保持 Host 已有的 TileXR priority-owner 配置；Hcomm 路径继续使用原有分工。没有增加核角色、QP、通信后端或运行时开关。两个目的卡走不同物理 SQ 时会增加批次提交与回收；性能变化需另做对照，不能将本次正确性修复称为性能优化。

## 已执行验证（2026-12-11）

使用固定 TileXR `365cb557d05ffa9d94e5d04b41596d08a3df0385` 的真实头文件与其现有 UDMA CPU stub，不修改 SDK：

```bash
# TILEXR_SOURCE 指向上述固定版本的 TileXR checkout。
c++ -std=c++20 -Itests/timer_cpu_stubs -Ideep_gemm/include \
    -I"$TILEXR_SOURCE/include" -I"$TILEXR_SOURCE/tests/udma/unit/stubs" \
    tests/tilexr_queue_cpu.cpp -o /tmp/pr5-tilexr-queue-cpu
/tmp/pr5-tilexr-queue-cpu
PYTHONPATH=tests python3 -m unittest discover -s tests -p '*cpu.py'
git diff --check
```

- 队列行为回归编译、运行通过：调用 production Combine/TokenWriter/queue 适配器，覆盖 FullMesh/shared 切换、shared QP 的目的 rank 别名、非零且不相等的 SQ/CQ 游标、Dispatch/Combine 交替、uint32 回绕，以及 URMA VA 与 peer-memory VA 不同的 ready 发布。CPU stub 将 copy/event 当同步操作，不能验证设备上的实际异步顺序。
- 60 项既有 Python CPU 测试通过。
- `pod_union_schedule_cpu.cpp`、`combine_qp_layout_cpu.cpp`、`combine_window_progress_cpu.cpp` 编译、运行通过。
- Host 独立包含 `tilexr_channel.hpp` 的纯 C++ 语法检查通过，不需要 TileXR 设备头。
- 在临时副本中分别恢复旧 ready 地址和旧的 `sq_tail != target` 条件，队列回归均以断言失败检出错误；这些临时副本未加入仓库。

## 独立审查

按用户要求，由独立子 agent 对完整修复 diff、调用路径、CPU 测试和固定 SDK 进行只读 review；审查者独立复跑队列回归、60 项 Python CPU 测试和 diff 检查，均通过，未发现已确认的阻断缺陷。审查指出的过期 SDK QP 上限注释已修正。设备编译、异步顺序及 EP64 集成验证仍保留为未验证范围。

## 尚未执行的验证

环境检查没有发现 CANN toolkit、`ccec`/`bisheng` 或 `npu-smi`。实际尝试 `python setup.py build_ext` 在导入 `torch` 时失败（`ModuleNotFoundError`，退出码 1），尚未进入 Host C++ 编译。没有生成新 wheel/JIT ELF，也没有进行 NPU 链路、数值或性能测试。

后续在匹配的 A5/CANN 环境先完成 Host 与设备编译，再验证 EP16/64、同 server FullMesh、跨 server 的 2口/6口以及 self Memory，覆盖七模式、重复调用、ring 回绕、空路由和 skew。实测前需重建全部 rank 的 Host 扩展与 kernel，并重新创建 descriptor/workspace；旧 32B descriptor 不能跨版本复用。

PR5 保持 draft，以上 CPU 结果不表示设备验收通过。M128 分支已合入本次修复，合入后的检查与限制见 [M128 设计方案第 17 节](block-m128-design.md)。


## 最终输出校验范围（2026-12-11）

按用户最新要求，统一 full/七模式入口的数据正确性只以最终输出判断。删除 URMA 行数、expert stats、metadata、token/scale、route weight、routed/shared output 和 combine_input 的对拍及对应快照、计数 collective；optional stats 传 None。结果记录不再生成 `expert_counts` 或 `urma_rows`，控制器不再要求这些中间数据字段。

含 Combine 的模式直接比较最终输出；只运行 Dispatch 的模式在 event 区间外补齐 GMM 和 MTE Combine；no-combine/no-dispatch-combine 在区间外补齐 MTE Combine，再比较最终输出与准备 full 的结果。每轮都实际检查最终输出，不使用中间快照代替。准备 full、补齐 launch 不记录被测阶段的 timer/phase/clock。

必要的输入准备、buffer 清毒、prefix/count/progress 恢复和 ring 容量前置约束继续用于构造有效调用。补齐 Combine 前清除各 route 的 active token 返回槽，防止旧数据掩盖漏写；这些操作用于构造输入与控制状态，不对中间 buffer 做数据正确性判断。

61 项 Python CPU 测试通过，包含最终输出记录不依赖中间计数、最终输出检查任一失败时拒绝通过的回归。没有进行 NPU 实测；裁剪模式补齐路径仍需目标环境验证。

本轮改动已由独立子 agent 复核，两个分支的 61 项 CPU 测试独立复跑通过，未发现尚未解决的确认缺陷。
