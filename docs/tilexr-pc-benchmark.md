# 从 PC 测试 TileXR 融合 MegaMoE

`scripts/run_tilexr_benchmark.py` 通过 SSH 直接启动各主机容器中的现有 TileXR worker，无需容器间 SSH，也不使用原生 HCCL 通信域。先在 PC 拉取固定版本源码和依赖，再将构建结果部署到各容器的相同路径。

```bash
python scripts/run_tilexr_benchmark.py \
  --hosts <host0> <host1> <host2> <host3> \
  --container <container> --python <python> \
  --repo <deepgemm-snapshot> \
  --tilexr-source <tilexr-source> --tilexr-install <tilexr-prefix> \
  --bs 512 --num-experts 192 --local-ranks 8 \
  --dispatch-urma --combine-policy urma-v0 --routing balanced \
  --warmups 10 --iterations 30 --correctness-rounds 3 \
  --remote-run-dir <remote-output-root> --output <pc-output>
```

主机、解释器、模型形状、BS、专家数、路由、Dispatch/Combine 配置、端口、通信域及轮数均来自参数。`--dry-run` 只打印各 worker 的参数。支持每机 8 卡的 8/16/32/64 卡拓扑；单机不支持 URMA Dispatch，LL0 和 POD Union/V5 仍不属于该 TileXR 路径的支持范围。

启动前检查所选设备的进程占用，每 5 秒重查，默认最多等待 120 秒。状态不明或忙碌时不启动 worker。worker 超时只终止本次创建的进程组，错误与节点日志路径保存在 PC 的节点 JSON 中。

保持 PR 的有限值、重复输入、expert 计数及 MTE Combine 对照检查，检查均在 Event 区间外。正式采样沿用 PR 的单次融合调用 NPU Event；默认预热 10 次、采样 30 次，不启用 GM timer、clock 或 profiler。`mean_of_round_max_us` 对每轮所有 rank 的最大值取平均，另报这些最大值的中位数、最慢卡和逐轮最大值。这里测量整个融合调用，不把结果称为单独的 Combine 传输时间。

32 卡适配增加了 Python/Host 拓扑入口，保留 PR 的 destination-indexed descriptors、64 个 shared QP、同机 FullMesh 与本卡 MTE 路径。设备编译和实机结果需另行验证；CPU 检查不能证明通信性能或设备正确性。
