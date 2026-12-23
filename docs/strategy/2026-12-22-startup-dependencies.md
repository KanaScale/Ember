# Ember 如何从消费者反推不必要的启动依赖

2026-12-22 · 设计与只读 CPU 复核 · [架构](../team/project.md) · [启动接口](../team/interfaces.md#启动计划)

**先问下游第一次读什么，何时读，最后一次读到什么时候。** 再检查上游是否交付了更多状态、要求更早就绪，或保留了更多副本。每项优化都要写出一个会使它失败的输入或执行顺序。

## 1　从代码中找候选

以首个正确结果为终点，向前追踪 LOAD、Ready 和首次请求。对每个等待、真实预热、重复构造和按桶分配，记录一行。只记录能定位到消费点的依赖。

| 上游产生或保持什么 | 消费者的最低要求 | 区分两者的测试 |
|---|---|---|
| 一个函数完成后才交付整个对象 | 哪个字段第一次被读取？需要地址、内容、后端还是通信组？ | 延迟未读字段，保留已读字段，检查首个真正需要等待的位置 |
| 通过执行模型或算子产生状态 | 哪些结果跨阶段不变？哪些是当前进程的句柄、可变状态或分配副作用？ | 以归档记录和本地重绑代替原调用，比较地址游标、首次使用和输出 |
| 每个对象独占一份资源 | 哪些内容可能同时存活？图是否只要求地址稳定？ | 构造相邻形状切换、并发与回收，验证最后读与下一次覆盖的顺序 |
| 全组等待后才完成局部工作 | 哪些量需要最慢 rank 的信息？哪些只读本地或静态记录？ | 保留共同提交，仅把局部计算移出等待之后的区间，检查提交前仍须满足的条件 |

**判定规则。** 先尝试只调整调度。若保留原接口就能做，归入一般并行优化。若必须换掉状态生产者、拆开内容和地址、改变资源所有权或完成协议，写出新的 Framework 与 Runtime 分工。若消费者确实要读未到齐的数值、必须取得本进程 peer 或等待在途访问完成，保留对应依赖。优化后比较进程至首个正确结果，检查成本有没有转移到首请求或稳态。

现成的入口是 [Requirement / ResourceUse](../../ember/resources/resource_schema.py)、[资源租约与完成事件](../../ember/resources/resource_runtime.py) 和 [InitContract](../../ember/graphs/init_contract.py)。[ExecutionResources.seal](../../ember/resources/execution_resources.py) 在本次归档里只有 `graph.bind` 与 `worker.ready` 两个聚合操作，每 rank 分别要求 1,805 项和 527 项。它能校验边界，但仅靠这两项无法知道首次读取和最后访问。分析时补查实际消费者、流和事件，不给逐 token 路径加追踪。

## 2　新候选与反例

### A　为什么 Ready 前还要重新发现视图归属？

[Worker](../../ember/distributed/worker_runtime.py) 在记录 `graphs_ready_monotonic` 后、发回执前执行 [memory_report](../../ember/resources/execution_resources.py)。每个底层存储重新遍历全部资源，实际只使用第一个视图的内存类型和视图数。每 rank 221 个根、1,805 条记录，合计 398,905 次循环检查。四个 rank 各自的 1,577 个视图都能通过一次分组得到相同的有序归属，按内存类型与 owner 汇总也匹配历史回执。

优先在已有绑定遍历中累计每个根的类型和计数。保留报告字段和时刻，实际驻留字节仍查当前映射。[物理 KV 上限](../../ember/cache/capacity_plan.py) 继续使用各 rank 的实时预算快照。若反向索引本身已足够，就不新增归档字段。这个机会归类为通用优化。

CPU 对照仅计两种归属索引构造，按 rank 各一次，原方式约 30–31 ms，单次遍历约 0.5 ms。预测受影响的区间是最晚 rank 记录就绪到协调器收齐回执，不能从 `graphs_ready` 内部计时判断。验收时检查完整报告、动态 KV 驻留、首次正确输出和稳态。

### B　为什么每张预填充图都要拥有完整的整数工作区？

[PrefillGraphs](../../ember/graphs/prefill_graphs.py) 为 11 种形状各建两槽。四份 rank 归档逐一核对，11 对同形状的布局在每个 rank 上均相等。每 rank 22 个不同设备整数缓冲区各 8 MiB，另有 22 个锁页主机缓冲区各 8 MiB。图需要固定地址。请求的页表和计划仍由 [WorkerPreparation](../../ember/distributed/worker_preparation.py) 在重放前写入。

由此提出预测：若普通非采样图在同一执行域最多同时存在一份在用计划和一份准备中的计划，独占存储数量可以随在途计划数增长，而图的数量仍随形状数增长。优先验证设备整数缓冲区，主机缓冲区的 DMA 生命周期单独证明。

**直接按槽号共享会出错。** [dispatch](../../ember/distributed/dispatch.py) 先准备下一条命令，再 [drain 上一条](../../ember/distributed/worker_pipeline.py)。每种形状独立轮换，首次连续选择 128×1 和 192×2 时都返回槽 0。若两者共用同一地址，下一批可能覆盖上一批内容。当前独占实现没有该冲突。

| 从初始状态枚举的形状序列 | 序列总数 | 假设按局部槽号合并，存在相邻同槽 | 改按同一执行域的计划次序交替 |
|---|---:|---:|---:|
| 两次选择 | 121 | 110 | 0 |
| 三次选择 | 1,331 | 1,210 | 0 |

**候选设计。** Framework 按实际使用共享池的计划序号选择 0/1 槽，SAVE 把每种形状的两张图分别捕获到这两套固定地址。Runtime 按归档复原别名和图租约，复用前沿用已有完成事件。若设备侧 22 份能减至 2 份，账面差额为每卡 160 MiB。优先查后端能否从构造时接收外部存储，避免先分配再替换。用新 SAVE 验证 A→B→A、同形状连续、长短上下文、计划流与计算流交叠、两槽写入不同哨兵后的逐层 KV。若有额外读者、需要新增逐步同步或捕获布局不稳定，放弃双槽合并。

**交叉检查。** [串行预填充](../../ember/graphs/serial_prefill.py) 已按请求批宽复用 planner。同一批宽的不同总行数共用规划器，重放前检查布局。[P28](../experiments/2026-12-17-portable-startup.md) 的 4 种形状只有 2 种批宽。该路径已经部分解耦，不能按 4 份独占推算节省。

### C　不要从规划次数直接推导启动收益

[已有实验](../experiments/2026-12-15-graph-handover.md) 将预填充规划从 66 次降至 22 次，端到端收益不稳定。本次历史记录中每 rank 的预填充绑定区间为 152.6–173.0 ms，包含构造、分配、模块绑定、规划和同步。即使归档布局相同，每个槽仍需要有效的进程内后端和独立可写状态。先分解这段耗时，再决定是否拆分后端绑定与初始计划生成。另一个 `prefill_plan_bind` 只有 0.41–0.42 ms，暂不优先。

## 3　怎样验证方法还能发现新机会

下一次在看性能结果前，固定一个未参与提炼的组件和对照条件，写下预测、首个读者、可替代的状态、必须保留的副作用、应缩短的区间，以及能推翻预测的测试。保留被否决、已有实现和无收益的项。首个值得独立检查的对象是 [PrefillOverlap](../../ember/execution/prefill_overlap.py) 和 [Collective.prepare](../../ember/distributed/collective.py)：同一组 rank 是否只需要独立的信号与数据区，还是后端确实要求独立通信组？先核对 group_name 的实际用途和并发隔离，再考虑改变建组行为。禁止复用旧进程的 peer 指针。

## 证据与复核

h20 主工作区 `0d2268b`，工作站 `25161ba` 仅多一篇生成正确性文档。原始样本来自 [12 月 18 日横评](../experiments/2026-12-18-cross-engine.md) 的 `7d4aca8` 加当时工作区改动，Qwen3-32B BF16 TP4，H20，FlashInfer 0.7.4。以下脚本在 h20 仓库根目录用 `python3 -B` 运行。它检查四份 rank 清单哈希，用当前代码读取历史归档，比较索引并提取当前选择器做 CPU 枚举。

<details>
<summary>只读复核代码</summary>

```python
import ast, hashlib, itertools, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

sys.dont_write_bytecode = True
from ember.resources.resource_plan import ResourcePlan

root = Path("experiments/runs/service-20261217")
run = root / "native-p19aextcross-bench"
before = json.loads((run / "before.json").read_text())
ranks = json.loads((run / "engine.json").read_text())["rank_startup"]
assert len(ranks) == 4
for rank in ranks:
    key = "rank_%d/ember.json" % rank["rank"]
    data = (root / "archive-p17a" / key).read_bytes()
    assert hashlib.sha256(data).hexdigest() == before["archive"][key]
    record = json.loads(data)
    ex = record["execution_resources"]
    contract = ex["contracts"]["prefill_graphs"]
    layouts = contract["plan_layouts"]
    shapes = [tuple(s) for s in contract["shapes"]]
    assert len(shapes) == 11 and len(layouts) == 22
    slots = {k.split("_prefill_")[1]: v for k, v in layouts.items()}
    for rows, batch in shapes:
        assert slots[f"{rows}_{batch}_0"] == slots[f"{rows}_{batch}_1"]
    device = [k + ":_int_workspace_buffer" for k in layouts]
    pinned = [k + ":_pin_memory_int_workspace_buffer" for k in layouts]
    assert len({record["resources"][k] for k in device}) == 22
    for k in device + pinned:
        view = ex["views"][k]
        assert view["dtype"] == "torch.uint8" and view["shape"] == [8388608]
    groups = rank["resource_memory"]["execution"]["groups"]
    assert any(g["owner"] == "prefill-attention" and g["memory"] == "host_pinned"
               and g["storages"] == 22 and g["storage_bytes"] == 176 * 2**20 for g in groups)
    plan = ResourcePlan.from_image(ex["plan"])
    specs = plan.resources
    roots = {s.id: s for s in specs if s.storage and s.storage.alias_of is None}
    t = perf_counter_ns()
    old = {r: [v.id for v in specs if v.storage is not None and v.storage.alias_of == r]
           for r in roots}
    mid = perf_counter_ns()
    new = defaultdict(list)
    for v in specs:
        if v.storage is not None and v.storage.alias_of is not None:
            new[v.storage.alias_of].append(v.id)
    end = perf_counter_ns()
    assert old == new
    counts = Counter()
    for r, vs in new.items():
        counts[ex["views"][vs[0]]["memory"], roots[r].owner] += len(vs)
    assert counts == {(g["memory"], g["owner"]): g["views"] for g in groups}
    stages = rank["stages"]
    ms = 1000 * (stages["prefill_bound_monotonic"] - stages["prefill_plan_monotonic"])
    print(rank["rank"], len(specs), len(roots), sum(counts.values()), len(set(map(tuple, layouts.values()))),
          stages["prefill_plan_calls"], round(ms, 2), round((mid-t)/1e6, 3), round((end-mid)/1e6, 3))

# 仅提取 CPU 选择逻辑，避开 CUDA 库的导入。
def source(file, name):
    tree = ast.parse(Path(file).read_text())
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)

functions = [source("ember/execution/prefill_shapes.py", "graph_key"),
             source("ember/graphs/prefill_graphs.py", "select")]
exec(compile(ast.Module(body=functions, type_ignores=[]), "selectors", "exec"))

def conflict(seq, global_turn):
    state = SimpleNamespace(by_shape={k: [SimpleNamespace(attention=i) for i in (0, 1)]
                                      for k in shapes}, next_slot=dict.fromkeys(shapes, 0))
    prev = None
    for i, (m, b) in enumerate(seq):
        assert m % b == 0
        chunks = [SimpleNamespace(sample=False, token_ids=range(m//b)) for _ in range(b)]
        assert graph_key(chunks, state.by_shape) == (m, b)
        picked = select(state, chunks)
        slot = i % 2 if global_turn else picked
        if prev == slot:
            return True
        prev = slot
    return False

for n in (2, 3):
    print(n, len(shapes)**n, [sum(conflict(seq, g) for seq in itertools.product(shapes, repeat=n))
                             for g in (False, True)])
```

</details>

**范围。** 本文是方法设计与 CPU 证据。历史阶段耗时属于旧版本，局部时间不能跨 rank 相加。序列枚举覆盖选择器能接受的等长非采样输入，未证明生产调度可达性、完整读写顺序或后端别名安全。混合图、验证图、分层注意力、多流及其他并行配置需独立核对。未改生产实现、未运行新 GPU 实验，显存差额和启动收益均待验证。
