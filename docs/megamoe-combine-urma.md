# MegaMoE Combine 的2口/6口通信

EP32/EP64 可选择使用 URMA 发送跨 server 的 BF16 Combine 行，同 server 使用 MTE。
要求每 server 8 卡、rank 按 server 连续编号，HCCL 拓扑提供带宽系数为2和6的 Clos endpoint。
目标工具链为 CANN 9.3，硬件为 dav-3510；其他工具链尚未验证。
其他规模继续使用默认 MTE Combine。

先在所有 rank 上为对称 buffer 建立通信资源，再在所有 rank 上使用相同选项调用：

```python
urma_rows = sym_buffer.prepare_combine_urma()
deep_gemm.fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=shared_l1_weights,
    shared_l2_weights=shared_l2_weights,
    low_latency=True,
    combine_urma=True,
)
```

其余权重、shape 与 low-latency 限制沿用原接口。`urma_rows` 返回每个发送核的跨 server
payload 行数；读取前等待 stream 完成。`combine_urma` 默认为 `False`，`timer` 与
`before_launch` 可继续使用。

行按 `row % 32` 分配给核。满足 `core % 4 == rank % 4` 的8核使用2口路径，
其余24核使用6口路径。各核可以发送给所有跨 server 目标，每核使用一条 SQ。
这保证选核数量为1:3；实际流量比例取决于路由分布和就绪时间。

在原有多机测试启动命令中添加 `--combine-urma --low-latency 1` 可启用该实现。
`tests/test_mega_moe.py` 会对照 MTE 输出，并核对跨 server 行数。
`--routing balanced` 使用固定的均衡专家列表；`uniform` 使用随机路由。

CPU 路由检查可独立运行：

```bash
c++ -std=c++17 -Wall -Wextra -Werror -I deep_gemm/include \
    tests/combine_qp_layout_cpu.cpp -o /tmp/combine_qp_layout_cpu
/tmp/combine_qp_layout_cpu
```

该检查覆盖 balanced EP32/BS1024 和 EP64/BS256 的分工与比例，不能代替 CANN 编译、
NPU 正确性及性能验证。本次合入未启动 NPU 测试或远端性能测试。
