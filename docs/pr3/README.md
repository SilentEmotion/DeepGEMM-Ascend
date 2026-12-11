# PR3：使用 TileXR 通信域运行 MegaMoE

本指南用于双机各8卡、EP16：TileXR负责通信域和peer-memory，选择URMA时也持有SQ/CQ；DeepGEMM执行MTE或迁移的URMA Dispatch、GMM及Combine。支持七种阶段组合，包括仅运行非通信计算的`no-dispatch-combine`。建议先以BS32、timer0/clock0确认正确性，再按能力矩阵开启打点。

当前统一验证入口只核对最终输出；URMA 行数及 URMA/Memory buffer 等中间产物不参与数据正确性校验。裁剪模式在计时区间外补齐缺失阶段后检查最终输出，具体范围见[校验说明](pr5-queue-fix.md)。

`megamoe-128block-test1.0` 分支采用全局 128 行 block，并已合入 PR5 的 `9cdc0b2` 队列与 ready 地址修复。配套参数、布局和验证记录见 [M128 设计方案](block-m128-design.md)。该分支仅完成 CPU 回归，尚无 Host/设备编译或 NPU 结果；下文历史 16p 记录不代表 M128 已通过，运行前须重建全部 rank 的扩展、kernel、descriptor 和 workspace。

入口已补充每机8卡的EP8/16/64拓扑：EP8使用MTE，URMA Dispatch接受EP16/64。PR3 历史布局将 Dispatch 和 Combine 分到不同 QP 区间；PR5 已改为 64 个 shared QP 加 7 个 FullMesh QP，两阶段按目的 rank 共用发送 owner。PR5 的队列与 ready 地址修复、构建要求和验证范围见[修复记录](pr5-queue-fix.md)。当前 PR5 仅完成 CPU 回归，尚未完成 CANN/设备编译和实机验收；下文历史 16p 结果不适用于 PR5。绿区因资源占用已暂停，不能据本文自动恢复测试。

**a5-31-22/23的16p full已跑通**：2026-12-08，BS32、URMA Dispatch＋URMA Combine、三轮功能校验、timer0/clock0，16rank全部通过且前后空闲。已部署的主机可直接使用“首次运行”中的命令和现成`env-bind.sh`，无需重新clone、构建或覆盖环境文件。

历史基础验证覆盖五组参数、每组七模式、16rank×3轮；原生旧DeepEP的三个通信API另有BS32、clock1、30轮event记录。当前统一验证入口中，TileXR只使用rank信息和同域Host bootstrap，不初始化Torch process group；原生裁剪使用HCCL完成计数与验证。最新验证范围与收尾状态见[能力矩阵](../megamoe-capabilities.md)，不能把历史候选的结果扩大到新控制入口或全部组合。

本次收尾完成七项16p控制与参考验证，112份rank记录数值/控制检查通过。六项原控制器通过；原生仅GMM1024测试体通过，但即时资源后查出现归属未确认PID，原失败回执保留，后续独立检查16卡idle、锁释放。按用户要求停止后续测试，完整性能矩阵与phase等未测组合保留原标记，见[本组验证记录](validation-16p-control.md)。

历史六模式的timer1＋clock1＋phase trace记录见[此前归档](../megamoe/results/tilexr-a531-capabilities-validation.json)；最新状态与原生对比以[能力矩阵](../megamoe-capabilities.md)及[性能报告](../megamoe/pr1-pr3-16p-comparison.md)为准。

完整支持范围见[能力矩阵](../megamoe-capabilities.md)，实现和正确性口径见[TileXR Dispatch说明](../tilexr-dispatch.md)。本路径不修改PR2和TileXR PR268的稳定子模块固定。

## 依赖与准备

- 每台Ascend950/A5主机使用设备0–7，LL1、BF16；本指南命令仍以已验证的EP16为例。EP8/64拓扑已实现未实测；跨机须有相互可达的SSH、控制网络及可用的跨机UDMA链路。
- 两端准备兼容的CANN 9.3开发环境、驱动、Python、PyTorch和torch_npu。Host扩展构建需要支持C++20和`<format>`的编译器、pybind11及Deep-JIT所需的elfutils开发文件。
- 使用匹配的[TileXR PR268](https://github.com/LingquLab/TileXR/pull/268)源码和通信库；本轮部署沿用固定源码`365cb557d05ffa9d94e5d04b41596d08a3df0385`。适配镜像了内部通信布局，不保证任意TileXR版本兼容。
- 统一验证控制复用该SDK的`HostAllGatherTimeout`；365cb尚未在公共头声明此入口，当前Linux AArch64适配绑定其已验证C++导出符号。升级SDK时须核对原型与导出，缺失会明确报错。各rank须同序交换相同宽度的数据；clock为1/2/2个int64，计数为固定形状CPU tensor。传输异常后的资源清理仍由有界运行器记录并收尾，不能据进程退出宣称SDK已正常销毁。
- CANN版本名相同不代表shared-QP接口齐全；实际加载的`libra.so`必须提供`RaCtxQpBind`和`RaCtxQpUnbind`（或对应小写符号）。本机对P257缺少这两个接口，TileXR域创建返回`-7`，即使普通HCCL测试通过，也不能据此判断shared-QP可用。应选择完整且匹配的工具链重新构建，不单独替换`libra.so`。
- DeepGEMM包声明了TileLang依赖，`import deep_gemm`会加载HC prenorm的TileLang实现；即使不跑baseline，也需要兼容的TileLang Ascend包。本路径的融合kernel使用Ascend C＋Deep-JIT，TileXR通信域本身不要求TileLang。
- 正式启动前确认16卡空闲，并取得两端约定的设备资源锁；不终止其他任务。已有匹配环境的官方HCCL Test资格记录应复用，不能将其他机器上的通过当成本机资格。

在Linux构建主机准备源码，以下命令均为Bash。`WORK`使用双机可访问的实验目录；使用非共享盘时，须向另一端同步源码、安装目录和环境文件，并保持绝对路径一致。

```bash
WORK=/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207
mkdir -p "$WORK"
git clone https://github.com/LingquLab/DeepGEMM-Ascend.git "$WORK/DeepGEMM-Ascend"
git -C "$WORK/DeepGEMM-Ascend" fetch origin pull/3/head
git -C "$WORK/DeepGEMM-Ascend" checkout --detach FETCH_HEAD
git -C "$WORK/DeepGEMM-Ascend" submodule update --init third-party/deep-jit third-party/magic_enum

git clone https://github.com/LingquLab/TileXR.git "$WORK/TileXR"
git -C "$WORK/TileXR" fetch origin pull/268/head
git -C "$WORK/TileXR" checkout 365cb557d05ffa9d94e5d04b41596d08a3df0385
git -C "$WORK/TileXR" submodule update --init 3rdparty/spdlog
```

创建`$WORK/env-bind.sh`，在两端分别校验其中的路径。它只配置工具链、库和缓存，timer/clock等功能仍由命令行开关控制：

```bash
# env-bind.sh示例；替换为两端实际可用的CANN和Python环境。
source /mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207/cann-bind/cann-9.3.0/set_env.sh
export PATH=/mnt/weight/c00996840/ai/tmp/megamoe-ep64-combine-20261206/python/bin:$PATH
export LD_LIBRARY_PATH=/mnt/weight/c00996840/ai/tmp/megamoe-ep64-combine-20261206/python/lib:/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207/install-bind/lib64:$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64:$ASCEND_HOME_PATH/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/mnt/weight/c00996840/ai/tmp/megamoe-ep64-combine-20261206/python/lib
export OMP_NUM_THREADS=1
export USE_LIBUV=0
export MAX_JOBS=2
# 本机对的177.31.x.x控制网络接口；其他环境按实际路由选择。
export HCCL_SOCKET_IFNAME=enp35s0f2
export TILEXR_UDMA_ROOTINFO_PATH=/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207/rootinfo/$(hostname).json
```

构建TileXR核心通信库即可，不需要启用TileRelay、MoonEP或普通MegaMoE离线adapter：

```bash
source "$WORK/env-bind.sh"
/usr/bin/cmake -S "$WORK/TileXR" -B "$WORK/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/install-bind" \
  -DTILEXR_BUILD_UNITEST=OFF -DTILEXR_BUILD_EP=OFF \
  -DTILEXR_BUILD_MEGA_MOE=OFF -DBUILD_TESTING=OFF
/usr/bin/cmake --build "$WORK/build" -j4
/usr/bin/cmake --install "$WORK/build"

REPO="$WORK/DeepGEMM-Ascend"
PYTHON=/mnt/weight/c00996840/ai/tmp/megamoe-ep64-combine-20261206/python/bin/python3
bash "$REPO/scripts/package_megamoe_run.sh" \
  "$REPO" "$(git -C "$REPO" rev-parse HEAD)" "$PYTHON"
```

如Host编译器缺少`<format>`，应在环境文件中指定具备完整C++20标准库的`CXX`，并配置该工具链与elfutils的头文件/链接路径；不要直接复用另一台主机上不存在的工具链绝对路径。

两端必须使用同一解释器路径及匹配版本的torch/torch_npu，不能只检查node0。当前统一TileXR入口不需要Gloo进程组；原生入口按实际管理网络配置`HCCL_SOCKET_IFNAME`。本轮为避免NFS运行时读取阻塞，实际使用两端缓存`/tmp/c00996840/pr1-pr3-perf-0e590ce`中的Python/CANN/SDK，并将重要日志和results回收共享目录。上述环境文件仅为示例，须替换为两端实际路径；归档源码若不带Git元数据，不能直接用于launcher的Git打包，应使用完整checkout。

两台主机各生成一次自己的RootInfo，不能将一台的EID配置复制给另一台。现有系统默认RootInfo缺失时，使用已有`mindcluster-tools`生成到实验目录，并通过上面的TileXR路径配置加载，无需恢复或覆盖`/etc`中的备份文件：

```bash
mkdir -p "$WORK/rootinfo"
mindcluster-tools rootinfo --output "$WORK/rootinfo/$(hostname).json"
```

## 首次运行：full、URMA Dispatch＋URMA Combine

在node0（a5-31-22）运行统一launcher。第一台主机就是本地node0，因此必须从该主机执行；两端应能使用launcher传入的地址相互连接。可以先在`--hosts`中使用可解析的名称，也可改为各自可达的IP。

```bash
WORK=/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207
REPO="$WORK/DeepGEMM-Ascend"
PYTHON=/mnt/weight/c00996840/ai/tmp/megamoe-ep64-combine-20261206/python/bin/python3
source "$WORK/env-bind.sh"
mkdir -p "$WORK/a5/full"
cd "$WORK/a5/full"
set -o pipefail
bash "$REPO/scripts/launch_megamoe_ep64.sh" \
  --hosts 177.31.22.1 177.31.23.1 --num-processes 8 \
  --repo "$REPO" --env-file "$WORK/env-bind.sh" --python "$PYTHON" \
  --comm-backend tilexr --dispatch-urma-write --op-mode full \
  --tilexr-source "$WORK/TileXR" --tilexr-install "$WORK/install-bind" \
  --tilexr-domain 60 --tilexr-rounds 3 \
  --num-tokens 32 --routing balanced --LL 1 \
  --combine-policy urma-v0 --timer 0 --clock-align 0 \
  --port 59122 --timeout 900 2>&1 | tee launcher.log
```

脚本名包含`ep64`，但实际world size由主机数×每机进程数确定，这里是16p。launcher固定H5120/I2304、E384/topk6/shared1；`--num-tokens`表示每rank token数。

`--combine-policy auto`保留原有形状策略，EP16会选择MTE；测试URMA Combine须显式传`urma-v0`。两种策略的Dispatch均为迁移的URMA Dispatch，不能把auto的成功描述为URMA Combine已通过。

## 切换模式和打点

数据通路是参数组合，不按PR另分后端：

| 参数 | Dispatch | Combine |
| --- | --- | --- |
| `--comm-backend tilexr --combine-policy mte` | 原生MTE kernel＋TileXR memory domain | MTE |
| 再加`--dispatch-urma-write` | 迁移的URMA WRITE（含同机/首块MTE路径） | MTE |
| `--comm-backend tilexr --dispatch-urma-write --combine-policy urma-v0` | 同上 | 原URMA v0调度＋TileXR队列 |
| `--combine-policy auto` | 由是否传Dispatch开关决定 | 保留原形状策略，当前EP16选择MTE |

普通memory-only MTE域尚不提供URMA队列。被裁剪的通信阶段不传输payload，policy只影响区间外的full准备。

| `--op-mode` | 被测阶段 |
| --- | --- |
| `dispatch` | 仅Dispatch |
| `combine` | 仅Combine |
| `no-combine` | Dispatch＋GMM |
| `no-dispatch` | GMM＋Combine |
| `no-dispatch-combine` | 仅GMM：Linear1、SwiGLU、Linear2及shared expert |
| `dispatch-combine` | Dispatch＋Combine |
| `full` | Dispatch＋GMM＋Combine |

裁剪模式在被测区间外准备参考数据、恢复工作区及核对结果；纯通信模式模拟专家输出，不代表真实GMM计算。大BS裁剪模式须满足ring容量，不能直接将full的大BS通过范围推广过去。

在首次命令上按需修改或追加以下独立开关，默认均关闭：

| 参数 | 用途与边界 |
| --- | --- |
| `--timer 1` | 原生v4 GM逐事件timer；默认10次预热后导出第11次CSV/Perfetto JSON。部分poll细分槽未移植，非旧kernel逐事件等价测量 |
| `--timer-warmups 10` | 独立timer trace前的预热次数，可设非负整数；默认10已测，非默认值待实机验证。不改变正式性能采样的10预热＋30轮 |
| `--clock-align 1 --align-mode at-first` | 借用TileXR尾部mailbox校准并定时放行；时钟标量、计数及验证barrier复用同域Host bootstrap，TileXR统一入口不创建Torch process group |
| `--clock-align-lead-us 200000` | 放行提前量，范围1000～10000000us；不会自动重试错过deadline的调用 |
| `--dispatch-phase-trace` | 独立捕获阶段NPY/JSON。URMA为设备细分事件；MTE为原生GM timer真实事件投影，并附事件字典。两者source及ID不同，不能直接按ID比较。可与timer0/1同时使用，MTE新路径待实机验证 |
| `--measure-timer` | 额外10次预热＋30轮正式stream-event采样，导出逐轮rank极差和最慢rank分布；不是task PMU |
| `--measure-combine` | 仅full/no-dispatch，要求timer1及measure-timer；原生GM包络包含等待与流水重叠，不是纯传输时间 |

TileXR仅接受`--align-mode at-first`，在选中融合launch前执行对齐，不提供kernel内部阶段屏障。`--align-mode every`暂不支持，入口禁用；不启用、不测试，也不列入后续补测计划，等待用户明确开放。`--profile-timer`、msprof kernel CSV、EP32和6/6+2端点选择尚不支持；EP8/64按前文说明属于已适配未完成设备验证。裁剪模式的新timer/clock组合存在未测试与未通过项，开启前请查能力矩阵。

裁剪模式在event之外生成full参考并冻结输入；同一采样窗口逐轮恢复控制字、清毒、执行选中kernel及精确校验。no-combine及仅GMM的首次产出还在event外组合一次MTE Combine，清毒后的逐route交付与最终输出精确对full，通过后缓存已验证的canonical参考，后续每轮仍精确核对；变更种子的功能调用分别准备。`no-dispatch-combine`的被测kernel不进行Dispatch/Combine，准备、验证和clock校准仍可在区间外通信。批量对比统一最大容量和实际progress跨度，避免布局差异影响结果。

MTE phase使用原生v4 timer捕获真实cycle，文件标记`native_gm_timer_projection`，事件ID从1000起并附`event_names`；按实际记录数分配，不截断。timer0时仅独立phase launch临时启用GM timer，正式性能轮次仍关闭；timer1时复用正常第11次trace捕获。ISSUE与轮询包络反映标量指令提交或等待，不能当作硬件完成时间，且只有部分早期事件带tile tag。公共收尾同步及GMM2/FIX等待不代表执行了Combine通信。该新能力已完成CPU校验，尚未完成16p实机验证；旧DeepEP三个通信API不因此获得设备phase能力。

## 日志、结果与通过条件

launcher在当前目录创建带唯一后缀的`megamoe_ep16_timer*`目录，包含打包日志、各node日志、rank结果及`tilexr_summary.json`；正式采样另有`tilexr_distributions.json`，timer和phase产物位于各node/case子目录。远端stage位于源码的`.megamoe-runs/`，日志与结果回收后再做清理。

至少同时确认：launcher退出0、16rank齐全、正确性验证通过、开启的trace完整，并在两端检查本轮worker退出与设备占用。仅看到通信域初始化成功、Host构建成功或单个rank输出，均不表示算子已跑通。

## a5-31-22/23部署记录

### 历史通过记录（2026-12-08）

- 固定源码`df91146b6902d8a935a526bc92b9ac836d1ee646`；TileXR源码仍为上述`365cb557`，未修改通信算法或kernel来绕过环境问题。
- 环境：两端共享Python3.12.14、torch2.12.0+cpu、torch_npu2.12.0.post2、TileLang0.1.15；整套CANN9.3.0（toolkit innerversion `V100R001C13B036`）位于`$WORK/cann-bind/cann-9.3.0`。该副本来自23号既有`/home/tyf/env_1028/cann-9.3.0`，只修正实验副本的安装前缀和内部绝对链接，没有修改原工具链或系统配置。
- 运行环境文件为`$WORK/env-bind.sh`，TileXR安装目录为`$WORK/install-bind`。共享Python的lib路径优先，Host编译器使用`$WORK/host-cxx-bind`；在23号使用`/usr/bin/cmake`构建，避免共享Python中旧shebang脚本的干扰。
- 官方HCCL资格：`hccl16-bind-20261208-031052`，同两机设备0–7、AIV-only、4096B、1轮预热＋2轮正式、`-c 2`，退出0且`check_result: success`，前后16卡空闲。该记录后续直接复用，不重复执行。
- 算子运行：`full16-bind-20261208-031913`，两节点及launcher均退出0，16rank×3轮；H5120/I2304、E384/topk6/shared1、balanced、LL1、BF16。URMA Combine与同输入MTE Combine逐元素零容差对拍、expert counts、重复一致性、有限值及每rank跨机96行核对通过。
- 本轮timer、clock、phase trace和正式采样均关闭，只有功能结论；不能将此前a5-8的计时组合通过范围视为本机对已测试。
- 前后16卡均idle，无强杀；最终两端无本轮worker/lease，`/tmp/megamoe-eight-npu.lock`均可获取。

日志和结果位于：

```text
$WORK/full16-bind-20261208-031913/launcher.log
$WORK/full16-bind-20261208-031913/summary.json
$WORK/full16-bind-20261208-031913/megamoe_ep16_timer0_12080318_8dcc98e4e57c/
$WORK/validated-full16.json
```

[16p实测归档](../megamoe/results/tilexr-a531-full16-validation.json)包含16份rank记录、完整入口、前后检查、环境及已解决的失败边界。实验目录实际分配约15.31GiB（含完整CANN副本、源码、构建与日志），共享盘剩余约283.68TiB；共享目录只统计一次。

### 前期准备与失败历史（2026-12-07起）

2026-12-07，候选`df91146`：a5-31-23可SSH连接、设备0–7无运行进程，Python3.12／torch2.10.0+cpu／torch_npu2.10.0.post7／TileLang0.1.15导入通过；使用CANN9.3.0.P257构建独立TileXR通信库及PR3 Host扩展成功，打包快照的`deep_gemm`导入和`libtile-comm.so`动态加载均退出0。未修改所引用的既有Python环境。

实验目录为上述`WORK`；`$WORK/TileXR`软链接到已有固定源码归档`/mnt/weight/c00996840/ai/tmp/tilexr-pr268-pr1-20261207/source`。部署使用独立`env.sh`、Host编译器wrapper、`install/`和`code/`，不覆盖此前a5-8的部署目录。构建日志为`tilexr-build.log`、`deepgemm-build.log`，准备回执为`prepare-result.json`；目录实际分配约67.5MiB，共享盘剩余约283.7TiB（准备回执时快照）。

a5-31-22（177.31.22.1）前期SSH超时/断连，准备阶段未启动16p；12月8日双向连接恢复。随后依次遇到Python路径不一致、Gloo IPv4/IPv6混选、P257缺少shared-QP符号、默认RootInfo缺失；分别通过共享解释器、固定Gloo管理接口、整套匹配CANN副本、任务目录内各主机RootInfo解决。原始失败目录均保留，不将旧候选Host导入成功当成设备验证。

[旧准备回执](../megamoe/results/tilexr-a531-prepare.json)保留当时的候选、快照、Host构建/导入状态与空间占用，仅代表前期准备；当前实机结论以上述新归档为准。入口相关12项CPU检查及launcher `--help`检查通过。
