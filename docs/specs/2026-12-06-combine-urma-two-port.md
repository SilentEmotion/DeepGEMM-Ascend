# EP32/EP64 Combine 的2口与6口路径

目标为 `baimangmang3/DeepGEMM-Ascend-public` 的 `develop/main`，起点 `77feb86`。
当前会话已确认采用按行分工、间隔选核及同 server MTE，保留目标分支现有 timer 和时钟对齐接口。

## 行分工与路径

每个 M-block 中，core c 处理 c、c+32 等行，目标 rank 从每行 metadata 获取。
每 server 8 卡，rank 按 server 连续编号，仅支持显式启用的 EP32/EP64 low-latency Combine。
同 server（含 self）使用原 MTE 复制路径。跨 server 时，
`core % 4 == rank % 4` 的8核使用 lane1/2口，其余24核使用 lane0/6口。
每核只初始化和使用选中的一条 SQ，缓存该 lane 上各跨 server peer 的完整描述。
Scalar 构造 WQE，不引入按 peer 分工、Vector metadata 扫描或 Vector WQE 构造。

## 集成步骤

1. Host 从 HCCL Clos 拓扑的本地带宽系数发现2口/6口 endpoint，交换各 rank 的 endpoint 描述，
   按 lane 建立独立 channel/SQ。资源随对称内存 lease 释放。
2. API 增加 collective `prepare_combine_urma()` 和默认关闭的 `combine_urma` 参数；
   保留 `timer`、`before_launch` 的位置与行为。JIT 仅对 URMA specialization 使用 C++17。
3. Kernel 预留一份完整 peer 表及 WQE staging，在等待 GMM2 时提交已有批次；
   ring 窗口归还及最终 sentinel 前提交并收齐 CQ，保持 MTE/跨核完成顺序。
4. 测试入口支持 URMA，正确性对照 MTE，计数仅包含跨 server 行；文档说明启用方式及拓扑约束。

## 验证边界

允许本地语法、CPU 路由和现有接口回归检查。不启动 NPU 正确性、性能测试或远端测试。
CPU 检查覆盖每核仅一个 lane、每 server 各选核组的分布、同 server MTE、每行一次，
以及 balanced 32P/BS1024、64P/BS256 的路由计数。保留目标分支现有 timer 与 clock-align 检查。
当前环境没有 CANN 编译器，设备编译与运行结果须另行验证。

## 本地检查结果

- C++17 路由检查含 ASan/UBSan 通过；现有 device timer 的 CPU stub 检查通过。
- Python 语法检查通过。现有 timer/clock-align Python 检查8项通过，1项失败：
  `test_timer_off_measurement_requires_correct_mode_and_common_clock` 的 fixture 缺少
  `low_latency`。在独立临时目录中运行未修改的 `77feb86`，复现同一失败。
- 未启动 CANN 编译、NPU 正确性、NPU 性能或远端测试。
