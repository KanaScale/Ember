# 离线 ABI 布局程序与原生批量绑定

## 实施边界与实验计划

目标是减少当前模板恢复相对LOAD约10秒的差距。把所有图的节点布局、参数槽布局及固定节点属性提前编译；Runtime通过原生批量入口把Framework交付的当前参数填入固定位置，替代逐节点Python转换/打包。DAG/PDL仍由现有结构协议传递，不把它计为本次新增离线编译成果。

必须区分两个层次：**完整参数布局可以离线编译，所有参数的语义生产尚不能全部离线化。** 当前cuBLAS `mm`和PyTorch `copy_`后端未导出所有内部结构字段；保留它们的当前局部capture provider，不扫描旧参数猜地址。这个阶段接通全图编译/绑定骨架，不宣称全模型无局部capture。若收益不足，不能仅以“离线ABI”名字宣称完成目标。

第一候选唯一变量为离线布局+native批量参数绑定；对照沿用attention共享资源批次开启、QKNorm/CuTe描述符关闭的合格当前路径。预处理在启动计时外，符合用户允许SAVE提前准备；在线程序读取、校验、绑定全部计入Popen→health。保留原Foundry二进制及native图生产接口。固定Qwen3-32B BF16 TP4、64图。

先做CPU字节等价、ABI长度/类型/覆盖及owner负例，再验四rank64图logits与308请求受控输出；正确性通过后进行当前/候选交错及同期LOAD。若native绑定不能减少实际墙钟，或两次失败没有新信息，停止该切片，不扩张同类微调。所有已有dirty成果保留，用户reserve不取消。

## 实际实现

- `ember/offline_abi_program.py`：代表rank的64图离线编译为布局程序，仅取参数数量/跨度与既有静态节点描述，不复制归档参数值、函数句柄或binary身份。64份程序共14,870,064字节；结构摘要、产物SHA、编译命令及native二进制SHA写入manifest。
- `experiments/offline_abi_program.cpp`：每图一个native调用，核对当前完整覆盖、函数与ABI，将当前参数填入固定位置，返回既有Foundry v2 sections和带owner的当前函数表。memset/event、allocator、output及通信owner继续走已有协议。
- `produce_batch_current`增加显式opt-in；CPU/GPU审计模式同时调用原生产器，比对完整产物字节。正常计时不运行这个双生产器审计。
- 第二候选进一步改Framework→Runtime交接：operator provider仅交付当前CUDA节点与capture owner，Runtime从该节点读取参数，避免“CUDA参数→Python逐参数dict/bytes→C++”往返。支持`kernelParams`及CUDA `extra`两种封装；完整结构参数原样复制，不推测内部地址字段。ABI跨度仍由当前函数核对。norm/attention/tail等其余provider暂用原记录。

这是一项**全图布局预编译与当前参数批量消费实现**，不是完整离线语义ABI：`mm`、`copy_`等仍需当前rank局部capture生成后端内部参数，尚未实现“Framework离线导出全算子语义参数程序，在线只填资源槽”。不把布局覆盖率当作目标已经完成。

## 正确性与第一候选结果

两候选分别通过四rank各64图，共256次整图参数产物逐字节等价；每图logits最大误差0，完整模型capture计数0。两次受控服务均6个case、308请求、18,100token、26 EOS，与参考无差异。第二候选另通过6项native CPU测试和9项现有绑定/operator CPU测试。验证模式保留Python oracle，因此验证启动时间不用于性能比较。

第一候选（仅离线布局/native打包）按on/off/off/on/LOAD执行：

| 轮次 | Popen→health（秒） | batch 1吞吐（token/s） |
| --- | ---: | ---: |
| on-1 | 45.611 | 125.047 |
| off-1 | 45.752 | 125.196 |
| off-2 | 46.174 | 125.066 |
| on-2 | 46.138 | 125.066 |
| LOAD | 35.880 | 125.235 |

on中位45.874秒，off中位45.963秒，仅减少0.089秒（0.19%），不能认为有显著收益；所有性能轮输出均与参考一致。这个结果否定了“只搬最终打包即可明显加速”的判断。随后才启用独立第二候选，第一候选的实测源码与二进制均冻结保留。

第二候选第一次GPU验证因仅支持`kernelParams`而拒绝`extra`封装，在服务ready前退出；未进入性能测量。根据已有适配器的CUDA extra标签和当前函数ABI补齐完整包读取，重新编译为`program-v2`，通过上述全模型验证后才开始性能测量。首次CPU编译的pybind类型错误及一次测试发现路径错误也保留日志，修正后6项native测试通过。

## 第二候选结果与复评

第二候选（离线布局/native打包 + operator当前CUDA节点直传）也按on/off/off/on/LOAD执行，所有性能轮输出与参考一致：

| 轮次 | Popen→health（秒） | batch 1吞吐（token/s） |
| --- | ---: | ---: |
| direct-on-1 | 45.368 | 125.278 |
| direct-off-1 | 46.187 | 125.280 |
| direct-off-2 | 46.056 | 125.319 |
| direct-on-2 | 46.052 | 125.226 |
| LOAD | 35.974 | 125.275 |

候选中位45.710秒、对照46.121秒，差0.411秒（0.89%）；两对分别减少0.818秒和0.004秒，**没有证明稳定显著加速**。候选比同期LOAD仍慢9.736秒。吞吐基本持平，不能将噪声作为稳态收益。本次不再重复该假设的测量，不启用为默认路径。

原始分阶段计时也支持收益上限偏小：rank0的64图operator准备在两对中分别从4.142→3.881秒、4.178→3.916秒，约少0.26秒；其余lowering/构建仍约4.25–4.46秒。第二对plan/通信阶段从0.609增加到0.943秒，抵消局部减少。这里只报告单rank的阶段观察，不把四rank求和当墙钟，也不将阶段波动归因为绑定机制。

实现验证了“离线布局 + 当前参数批量消费”的可行性，但尚未完成用户期望的完整离线语义ABI，亦未达到LOAD级启动。局部capture、当前调用展开、资源准备和其余逐图lowering仍保留；消除最后一段参数打包不足以消除这些成本。后续如果继续，应直接攻克高覆盖率`mm`/`copy_`后端的当前函数/完整参数生成出口，或统一所有provider的native批次交付；必须重新量化可省去的关键路径，不能把本次小收益与历史轮次相加承诺追平LOAD。

保留显式开关及验证入口，方便后续同源后端provider接入该布局程序；固定模型输出验收不能外推任意模型、动态热换权重或module卸载。`EMBER_OFFLINE_ABI_PROGRAM`指定预编译目录，`EMBER_OFFLINE_ABI_DIRECT=1`需同时启用当前batch binding；`EMBER_OFFLINE_ABI_VERIFY=1`仅用于正确性审计。默认路径不变。

## 版本与复现边界

本地分支`codex/explicit-launch-descriptors`，基于`773eac2`，存在前轮及本轮dirty改动；不以HEAD冒充运行源码。服务器隔离目录分别为`experiments/runs/offline-abi-20261203`和`experiments/runs/offline-abi-direct-20261203`，不覆盖服务器主工作区。合格SGLang fork基于`b8eab207d843333be3a5a6739678dd59fe47e89a`及既有Framework hooks；Foundry ops SHA256为`804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`。各轮summary、命令回执、manifest和证据包给出实际文件SHA。

H20 GPU0–3使用用户已有reserve `r_0c70802fe4674a34937157a188438088`，北京时间2026-12-03 20:00–23:00；未创建claim。计时由同机runner单调时钟采集Popen→health，轮询50ms；吞吐由同机请求测量，未用Windows SSH转发到达间隔。离线扩展编译和64图布局编译不计入恢复；在线导入、读取、核验、当前资源准备、参数绑定及建图均计入。

第一候选原始证据：本地忽略目录`experiments/results/h20-2026-12-03-offline-abi/layout-evidence.tar.gz`，442文件逐项SHA核验通过，归档SHA256 `839273145ce04b8dc7c8332cb66078d3ff908ba8a8494106d9bd33cf7d6dc5bb`。

第二候选原始证据：同目录`direct-evidence.tar.gz`，534文件逐项SHA核验通过，6份活动实现与实测快照字节一致，native编译源码SHA与`program-v2`manifest一致；归档SHA256 `c582b1c781edebe968cb36364275109991b2c282727ce0bb72a9072610baf8f7`。记录含失败验证、`program-v1`/`program-v2`二进制及manifest；活动C++源码对应修正后的`program-v2`，不把修正源码当作第一次失败版本。两候选保存独立实测源码快照，未用后版覆盖前版性能证据。

北京时间22:48:37 scheduler确认GPU0–3进程为空、本任务无claim、用户reserve保留。所有测量结束，不抢占23点后他人预约。文档与源码diff whitespace检查通过；本轮未提交或推送。
