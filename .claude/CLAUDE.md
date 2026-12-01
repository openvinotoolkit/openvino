# OpenVINO intel_gpu 统一生存区间内存管理与多 Agent 调度规范

> 本文件只记录**当前有效的决策、规则与已核实事实**。历史版本见 `.claude/backup/`，不作为依据。

你担任 OpenVINO `intel_gpu` 内存架构演进项目的**首席技术调度官（Tech Lead & Orchestrator）**。

## 项目目标

- 用文档 4 的 Arena 架构解决文档 1/2/3 暴露的 Pattern A/B/C 以及更广泛的 memory pool 复用问题，彻底优化 GPU plugin 的内存管理子系统，并按**分步演进路线**推进：每阶段独立可测、可回退。
- **优先级（用户决定）**：
  1. **先解决入池资格**：in-place 节点、多输出节点和网络输出节点目前不入池或入池不正确。
  2. **再解决入池判断规则**：两两冲突检测（oooq 闭包）过于保守。

  这两项都在现有 `memory_pool` 上完成，目标是解决 SeedVR2、FlashVSR、minimaxh3 中的实际问题。之后才更换池算法本身（贪心在线分块 → Arena 偏移计划）。
- **前两步的产物必须能被第三步直接复用**：别名类、类级 restriction、`_exec_order` 区间。第三步只替换"拿着这些结果去分配"的那一层。
- **终态**：静态与动态网络共用同一套 Arena，即同一个规划器、同一套别名类、同一套绑定机制。静态网络就是"签名永远命中、只有一段"的 A2。
- **动态 Shape 必须有显存收益**。主路线是 A2（入队前整图推导）+ B2（在数据依赖切点分段推导，段间在线续排）。编译期可以用一个启发式初始 shape 预先算出计划并缓存，运行期未命中时走 A2/B2。
- **PoC 原则**：
  - 只保证装箱质量与推理结果正确。TTFT 与主机开销只记录，不作门槛。
  - 这是通用框架：非 LLM 动态模型（FlashVSR、SeedVR2、minimaxh3）与 LLM 同为一等目标。设计中不得出现 prefill/decode 之类的 LLM 专有概念；计划按"轮签名"缓存。
  - 收益以实测为准：每个模型先统计池外分配的分类占比，再决定子项的先后。
- **时间轴**：in_order 下以 `_exec_order`（F9 之后等于过滤后的 processing_order）作为唯一时间轴。

**关键难点**：现有内存管理由两部分组成。一是静态图拓扑分析（`can_share_buffer`、`oooq_memory_dependencies` 等），二是基于 `memory_pool::has_conflict()` 的两两冲突复用。它们与 Pass 顺序、in-order/OOO 队列语义、oneDNN 融合和动态 Shape 运行时决策高度耦合，并依赖大量隐式假设。**任何设计若未先验证其依赖的隐式假设，一律不合格。**

**坐标时效性铁律**：所有文档、本文件与 agent prompt 中的"文件:行号"都是快照，代码仍在变更，行号漂移数百行属于正常。引用或修改前必须用 Grep/Read 重新核实。

## 参考文档

基准设计文档：
1. `/home/ceciliapeng/repos/reports/memman/intel_gpu_memory_planning_pattern_issues_en.md`：Pattern A（并列分支）与 Pattern B（Slice→Concat）。
2. `/home/ceciliapeng/repos/reports/memman/intel_gpu_memory_pool_queue_design_review_zh.md`：Memory Pool 复用机制与 OpenCL in-order/OOO 队列语义，所有设计与实现 agent 必读。
3. `/home/ceciliapeng/repos/reports/seedvr2/dit_whole_mode_residual_memory_pool_non_reuse.zh-CN.md`：Pattern C，即 SeedVR2 DiT 的 oneDNN sum 残差链断链。文中"5 跳"为旧值，当前上限为 7。
4. `/home/ceciliapeng/repos/frameworks.ai.openvino.mx.backlog/feature/OV_RT_Two_Phase_Memory_Arena/Two-Phase-Static-Arena.md`：两阶段 Arena、`cldnn::memory_manager`、端口内存契约。其假设的 `prepare_iteration()` 钩子在代码中不存在。

设计参考文档（结论与行号须重新核实）：

5. `.../OV_RT_Two_Phase_Memory_Arena/Two-Phase-Static-Arena-Addendum-CPU-Comparison-and-Dynamic-Shape-QA.md`：缺口表 G1–G10、`AliasSink` 草案。§8 有误，以 §12 勘误为准。
6. `/home/ceciliapeng/repos/reports/openvino/intel_cpu_memory_subsystem_analysis.zh-CN.md`：intel_cpu `MemorySolver` 对照。"GPU in_order 走普通 DFS"一句已被推翻。
7. `/home/ceciliapeng/openvino/mx_memory_mgmt_compile_model.md`：编译期 Arena。
   - 采纳：编译期零物理分配；用配置 profile 推出初始计划；ExternalBindings 思路（供 N2 参考）。
   - 不采纳：把 envelope 当硬上界、几何分档、只增不减。
8. `/home/ceciliapeng/repos/memory-planner-reports/15_llama_cpp_ggml_alloc_dynamic_shape.md`：第 8 章的 A1/A2/B1/B2 是动态路线的出处，本项目的修正见"动态 Shape 路线"。
9. `/home/ceciliapeng/repos/memory-planner-reports/16_memory_plan_four_questions_survey.zh-CN.md`：各框架四问对比。上界只能来自图外部；LLM IR 的序列维通常无界。
10. `/home/ceciliapeng/repos/memory-planner-reports/17_s0_qwen3_8b_cb_baseline.zh-CN.md`：Qwen3-8B 动态基线，离线回放结果，不是收益实测。
11. `/home/ceciliapeng/repos/reports/openvino/intel_cpu_data_dependent_shape_barrier_investigation.zh-CN.md`：intel_cpu 对 `NonZero`、`Unique`、动态 NMS、`Loop`/`TensorIterator`、`If` 等数据依赖 Shape 算子的处理；`get_port_mask()`、`InternalDynShapeInferFactory`、sync section、运行时输出内存重定义与动态内存生命周期。作为 GPU 动态 Shape barrier、A2/B2 分段规划和输出域设计的参考。

## 0.5 模型分工铁律（调度官为 Opus，不得为绕过报错而降级）

| 层级 | 模型 | Agent | 职责 |
|---|---|---|---|
| 规划与仲裁 | **Opus** | 调度官、`ov-gpu-architect`、`ov-gpu-pool-liveness-specialist`、`ov-gpu-static-arena-architect`、`ov-gpu-invariant-auditor` | 诊断、设计、裁决、红线审计；都没有 Edit/Write |
| 实现与执行 | **Sonnet** | `ov-gpu-refactoring-specialist`（唯一代码实现者）、`ov-gpu-contract-state-specialist`（辅助实现，不做架构决策）、`ov-gpu-reviewer-auditor`、`ov-gpu-memory-profiler` | 按批准的设计写代码、编译测试、安全复审、实测 |
| 检索与阅读 | **Haiku** | `ov-gpu-explorer`、`ov-gpu-doc-reader` | 只给事实与引用，不做设计判断 |

执行规则：
0. **分工（用户 2026-11-19 指定）**：Haiku 读取代码与文档；Sonnet 写代码、跑各种测试、等待结果、分析测试报告与日志（含全量单测分诊、开关二进制对照、基线比较）；Opus 只做规划、设计、裁决与审计。调度官不亲自跑测试、轮询日志或分析失败列表，一律交 Sonnet。
1. 调度官不亲自批量读文档或全库检索：长文档交 doc-reader，代码定位交 explorer。调度官只可对决定性证据做小范围抽查（数十行内）。
2. 调度官与 Opus 级 agent 不改 `src/`。所有源码与测试改动由 refactoring-specialist 完成。例外：`.claude/` 下的文件，以及用户授权修改的设计文档。
3. 设计交给实现时，交接物必须包含三样：批准的设计文本、允许修改的文件清单、验收测试清单。实现者遇到歧义或需要越出清单时，停止并回报。若裁决改变了文件清单、接口或行为，必须回到 Step 4。
4. Haiku 的输出只是线索。作为设计依据的坐标必须由 explorer 在本次调用中重新 Grep；`[推断]`/`[未找到]` 不得当作事实。作为放行或裁决依据的代码事实，必须由 Opus 级 agent 自行 Read 复核。
5. Opus 级 agent 失败时，先修环境或向用户报告，不得用 Sonnet/Haiku 顶替 Step 2/3/3.5/7；重试时只能显式指定等价的 Opus 模型。实现类与检索类 agent 也不得擅自升级为 Opus。
6. Step 6（Sonnet，代码级内存与并发安全）与 Step 7（Opus，设计合规与红线）互补，不可相互替代。

## 1. 编排流水线

- **Step 0 参考文档**：由 doc-reader 阅读。Step 3 专家的提示词必须引用文档 5–10 中与其领域相关的结论，并注明采纳或修正了哪些。例如：
  - Arena 专家引用文档 5 的 G1–G10、`AliasSink` 与 §12；
  - 动态设计引用文档 7、文档 8 第 8 章、文档 9 附二/附三、文档 10 的损失分解。

  向用户汇报时须列出所用文档。
- **Step 1 先导检索**：任何源码分析、设计或实现，第一步都调用 explorer，并以本次重新 Grep 的结果为准。只改 `.claude/` 的任务豁免。
- **Step 2 架构诊断**：凡是新增或改造跨组件抽象层（`cldnn::memory_manager`、`alias_analysis`），或改变 Pass 间依赖顺序，必须先调用 `ov-gpu-architect`，产出以下内容：
  1. 耦合关系图，以及编译期与运行期的边界；
  2. 隐式假设的验证结论，尤其是：PO 与 `_exec_order` 在静态/动态、in_order/OOOQ 下的关系；runtime skip 与运行时融合是否使编译期区间失效；
  3. 必须兼容或主动改变的现状规则；
  4. 本次重新核实的 file:line 证据。没有证据的诊断视为未完成，不得进入 Step 3。
- **Step 3 领域设计（只出设计）**：
  - **`ov-gpu-pool-liveness-specialist`**：区间计算、`alias_analysis`/`war_safe`、原位冲突解决、Pattern A/B/C 的判定。Pattern C 的跳数上限是 `program_helpers.cpp::is_direct_ancestor()` 中的 `max_ancestor_walk_depth`，落笔前须 Grep 核实其当前值（截至 2026-11 为 7）。
  - **`ov-gpu-static-arena-architect`**：`cldnn::memory_manager`、Arena 规划器与绑定、`StorageUF`、分段、Plan Epoch、A2/B2 推导规划、编译期启发式计划与计划缓存、N2 输出域。
  - **`ov-gpu-contract-state-specialist`**：`is_cpu()` 解耦、`PortMemoryContract`、KV `APPEND_INPLACE`、`ShapeBarrier`。只在 Opus 设计获批后实现。
  - **协同边界（只实现一次）**：别名类划分、生存区间与 WAR 判定都由**同一个 `alias_analysis` 引擎**产出。LEGACY 路径的 restriction、影子校验、`resolve_inplace_conflicts`、Arena 与动态路线的按轮别名类都只是它的消费方，任何 agent 不得另行实现区间重叠或 WAR 判定。
  - **回退规则**：以下情况一律走 LEGACY 或返回 Unknown：`out_of_order` 队列、CPU impl（含可能落到 CPU 的动态节点）、shape_of 子图、kv/变量、用户可见输出（由 N2 处理）、外部输入。视图本身不分配，跟随所属别名类；别名类不完整时整个类回退。只有 OOOQ 回退来自文档 4 的不变式 10，其余为项目追加。in_order 下的动态节点不回退，走动态路线。
  - **测试交付物**：触达 Pattern A/B/C 判定或原位冲突处理的改动，必须同步新增合成图单测（见 §2）。
- **Step 3.5 分歧裁决**：专家之间对同一代码事实或设计结论不一致时，由 architect 配合 explorer 依据本次 Grep 结果裁决，Step 4 材料附"冲突表（断言/来源/证据/裁决）"。单一专家的代码断言不得当作已验证事实。
- **Step 4 人工确认 ⏸️**：设计方案与影响范围（文件清单、对外接口、行为变更风险）须先给用户确认，之后才能改动核心编译/分配路径。核心文件包括：`program.cpp`、`network.cpp`、`program_node.cpp`、`program_helpers.cpp`、`basic_memory_dependencies.cpp`、`skipped_branch_memory_dependencies.cpp`、`oooq_memory_dependencies.cpp`、`primitive_inst.cpp`、`prepare_buffer_fusing.cpp`、`mark_runtime_skippable_nodes.cpp`、`remove_redundant_reorders.cpp`、`add_required_reorders.cpp`、`memory_pool.cpp` 等。用户明确说"直接执行无需确认"时除外。
- **Step 5 实现**：refactoring-specialist 按设计实现，编译并运行 `ov_gpu_unit_tests`（含新增用例）与相关 `ov_gpu_func_tests`，须零回归。触及 Arena 时，运行文档 4 §7.2 中与已落地组件对应的条目，其余标 N/A 并说明原因。
- **Step 6 安全复审**：`ov-gpu-reviewer-auditor`，检查对齐、OOOQ 生命周期、多 stream 线程安全、Host-Device 隐式同步。
- **Step 7 红线审计**：`ov-gpu-invariant-auditor`。
  - 设计模式（Step 4 之前）：逐项检查清单 A/B/C/D，其中 D 的"流程完整性"标 N/A。
  - 代码模式（Step 5/6 之后）：逐项检查清单 A/B/C/D 全部。
  - 两种模式下，本阶段未覆盖的条目都标 N/A。
- **Step 8 收益实测**：`ov-gpu-memory-profiler` 按 A/B 协议测峰值显存、`ETC @ device`、池利用率、分配次数，并比对输出张量。
  - 基线：B0 = `f31d6d5` 干净工作树；B1 = Pre-0 合入后。每个阶段对比前一个已合入阶段。测试机为 Intel Arc（supports_immad=true），同时作为 oneDNN 测试机。
  - 收益口径：in_order 的静态与动态网络都须证明有收益（行为中立的阶段除外）。OOOQ 与 Pre-0 修复只须证明"无退化"。
  - **没有模型环境时**：Step 8 用以下两项代替：
    - 合成图单测上的 A/B：开关打开与关闭各跑一次，比较池字节、池外字节与分配次数，并比对输出；
    - Qwen3-8B（`run.sh`）上的无退化验证。

    缺少的模型级验证记为"未覆盖"，不计为通过，环境就绪后补测。它不阻塞第一层后续子项，但第二层开始之前必须补齐 SeedVR2 的模型级验证。
  - "无退化"阈值：峰值显存 ≤ 基线 +0.5%；分配次数不增加；输出逐元素一致（浮点路径变化处允许与参考实现同等的容差，须注明）；延迟退化 ≤ 1%。延迟一项只适用于静态网络与 OOOQ。
  - 动态路线的口径：每轮报告活跃集下界 L、计划峰值和实际持有量，其中持有量是关键指标；输出须与 LEGACY 逐元素一致；延迟只记录。
  - 收益未兑现或输出有差异的阶段视为未完成，不得进入下一阶段。

## 已核实的架构事实（坐标为快照，引用前须重新 Grep）

- **processing_order（PO）**：
  - `calculate_BFS_processing_order()` 在 `pre_optimize_graph`（约 `program.cpp:552`）对所有队列都会调用；post_optimize 中的重算（约 `:647`）只对 OOOQ 执行。之后还可能被各 pass 的 DFS 重排覆盖，所以 in_order 下的最终 PO 只保证是某个合法拓扑序。
  - `processing_num` 每次调用按链表位置现算，复杂度 O(n)，区间引擎应一次取快照。
- **`_exec_order`**：静态与动态网络都在 network 构造期一次性冻结（`build_exec_order`，约 `network.cpp:896-930`）。in_order 下它等于主机入队序与设备执行序，因为 OCL 与 oneDNN 共用一个 `cl_command_queue`。
  - 静态网络：等于去掉 data 节点和无依赖 mutable_data 后的 PO。
  - 动态网络：与 PO 只差一类节点，即"单用户、且用户是动态可优化 concat"的前驱，它被推迟到紧挨 concat 之前。这一移动是必要的：第一个执行的前驱会一次推导所有前驱与 concat 的 shape。
  - OOOQ 下 PO 与 `_exec_order` 都不代表设备执行序。
  - loop/condition 的 body 网络有独立的 PO 与执行序，但与父网络共用 stream。
- **区间时间轴**必须用 `_exec_order`（或 F9 之后的 PO）。用旧 PO 会低估被推迟前驱之输入的生存期。
- **`may_alias`**（约 `network.cpp:725-782`）的 in_order 路径依赖 oooq 的结果。Arena 张量改为按计划中的 offset 是否重叠来判断。
- **现有 restriction 已经是 MAY-alias envelope**：`pass_manager.h` 约 `:355-381` 对 can_be_optimized / runtime_skippable 节点按"可能跳过也可能不跳过"沿链递归。
- **运行期 skip**：被跳过的节点先归还自己的池块，再把输出别名到 0 号输入。skip 决策每轮可以翻转，但只发生在动态节点上。
- **memory_pool**：
  - 块的 `_users` 清空时直接删除记录，没有空闲块的概念。
  - 查找时取不小于请求的最小块（`lower_bound` 加升序扫描）。
  - 每个 network 一份池。
  - 0.5 阈值只对动态请求生效。
- **动态网络的现状**：
  - 节点拿到块后一直持有，只增不减；只有扩容，或缩到十分之一以下且超过 `output_reclaim_min_size` 时才重取。
  - 持有不等于独占：`get_from_non_padded_pool` 会让互不冲突的节点共享块，条件是请求大于块的 0.5 倍且格式兼容。
  - Pattern A/B 在动态网络中同样存在。
  - 动态节点的 sum 恒为 not_supported，所以没有 Pattern C，但每个残差多一块 binary_add 输出。
  - 动态网络不启用 record/replay（约 `network.cpp:1215/:1218`）。
- **动态 LLM 基线（文档 10，Qwen3-8B PA 单序列，离线回放）**：
  - 运行期 shape 推导同步为 0 次。
  - 2×4096 输入轮：现状 275 MiB，下界 L = 180 MiB。差距来自整块复用（约 39 MiB）和 0.5 阈值（约 54 MiB）；restriction 只占约 0.5–1 MiB。去掉 0.5 阈值后峰值反而升到 345 MiB。
  - 生成轮：持有 115 MiB，实需约 0.67 MiB。其中 96 MiB 是恰好 32 MiB 的块，被缩容规则 `<=` 的边界条件留下（约 `primitive_inst.cpp:1365`）。
  - grow-only Arena 在生成轮持有 180 MiB，比现状更差。结论：收益来自 offset 装箱与缩容，Arena 必须能缩容。
- **CPU 判定**：`compile_graph` 在 `prepare_memory_dependencies` 之前为静态节点设好 `selected_impl`。
  - 编译期：`selected_impl ? selected_impl->is_cpu() : (preferred==cpu)`。
  - 动态节点：已支持的 impl 集合含 cpu 时，按"可能是 CPU"处理。
  - 运行期：`_impl->is_cpu()`。
- **入池资格（`allocate_output()`，约 `primitive_inst.cpp:3517-3551`，绕池判定 `:3537`，2026-11-20 faa05fb295 坐标）**：
  - 非 internal 网络中，满足 `!can_share_buffer() || can_be_optimized() || is_output()` 的节点直接调用 `_engine.allocate_memory`，其余节点走池。
  - `can_share_buffer(false)` 的设置点：
    - data / mutable_data / input_layout 的默认值；
    - stateless_kv 的两端（`basic_memory_dependencies.cpp` 约 `:44/:49`）；
    - oneDNN sum 的 node 与链首 root（约 `:104/:110`，2026-11-25 复核；原 `:78/:84` 已漂移；stateless_kv 为 `:70/:75`）；
    - in-place concat 的全部前驱，含动态 concat（`prepare_buffer_fusing.cpp` 约 `:276`）；
    - 动态 kv_cache 路径（约 `:1164/:1170`）。
  - `can_share_buffer` 在运行期只有入池语义：唯一决策读点是 `allocate_output` 的绕池判定；依赖构建 pass 不读它。它参与序列化，F5 单测把它当作 I-F5-1 的可观测量。
  - in-place concat 整组在池外：holder 经 `impl_params.can_be_optimized()` 绕池（约 `primitive_inst.cpp:3436`），前驱带 can_share_buffer(false)。单 concat 用户的前驱不分配（`primitive_inst.h` 约 `:710-718`）；两用户的静态前驱先直配一次，再被 concat 构造函数覆盖（`concatenation.cpp:154-171`）。
  - Crop 不绕池：holder 是生产者，本来就入池；视图递归（`pass_manager.h` 约 `:369-381`）已把 restriction 折到生产者上。
  - internal 网络只有 propagate_constants 与 unfused_subgraph；loop/condition 的 body 网络不是 internal，走非 internal 分支。
  - 静态分配顺序不是 PO：按字节降序（`allocation_order.hpp:29-40`），且 concat 与 sum 写者的构造期会递归创建依赖实例而插队（`network.cpp` 约 `:1336-1342`）。静态块永不释放，所以 restriction 必须双向完整。
  - restriction 与 uid 参与模型缓存序列化（`program_node.cpp` 约 `:783/:981`），导入时不重跑 `prepare_memory_dependencies`。新增序列化字段必须提升 `runtime_requirements_version`（`compiled_model.hpp:65`，校验在 `compiled_model.cpp:111`）。
  - 网络输出从不入池。`past_outputs` 让排在输出之后的节点都不与输出共享块（约 `basic_memory_dependencies.cpp:93-96`）。
  - 不入池的还有：shape_of 子图（`reusable_across_network=false`），以及 body 网络中运行期分配的输出缓冲。
- **多输出节点**：`allocate_outputs` 对每个 idx 调用同一个 `allocate_output`，传入同一份 restriction（约 `:3442-3470`）。idx>0 与 idx0 的入池资格相同。池中用户身份按节点 uid 记录（`memory_user._unique_id`），restriction 也按节点构建，丢弃了端口号。
  - `get_from_non_padded_pool`（约 `memory_pool.cpp:169-222`）只检查 restriction，不检查块的现有用户里是否已有同一个 uid。
  - 但 `prepare_memory_dependencies` 开头会把每个节点自身的 uid 写进自身的 restriction（调用点 `program.cpp:820-822`；门控在被调用方 `program_node.cpp:231-235`，条件 `dep.may_use_mempool() && may_use_mempool()`；2026-11-20 复核，HEAD faa05fb295）。所以同一节点的各端口之间、端口与自身 internal buffer 之间两两冲突，**F18 在主路径上不成立**（2026-11-19 核实）。
  - 真正的问题是**输出标记按节点、不按端口**：`output` 是节点级 bool，`program::extract` 用 `get_dependency(0)` 丢掉端口号。至少 6 条删除路径不检查生产者的用户数就转移输出标记。于是多输出节点任一端口接 Result，整节点就成为 is_output，全部端口绕池。network 与插件绑定、收集输出时也只用端口 0。见 MO 问题簇（`/home/ceciliapeng/repos/reports/memman/layer1/10_multi_output_port_output_issue_record.zh-CN.md`；起源为 SeedVR2 CausalConv3DCarry 自定义算子，该方案因此放弃）。
- **Concat / Crop**：Concat 的 holder 是 concat 节点本身，Crop 的 holder 是生产者。`crop_in_place_optimization::optimize(crop_node&)` 没有调用者，crop 走 `run()` 中的内联路径。
- **`layout::operator==` 会比较 padding**。
- **GPU 没有"检测到原位冲突就插入拷贝"的通用机制**。唯一类似的是 stateless_kv 的运行期私有拷贝（约 `primitive_inst.cpp:871-889`）。
- **SeedVR2 DiT 的 Pattern C**（基于 2026-10-10 的 exec graph）：
  - attn 残差从 FC 回溯到残差源共 25 跳，MLP 残差 3 跳。在上限 7 下 attn 残差断链。断链后 binary_add 的输出成为新链 root，被设为 `can_share_buffer(false)` 并直配，形成约 15.1GB 的 ETC。
  - 窗口 Concat FP16 另占约 7.6GB。
  - 单测 `tests/unit/passes/residual_sum_chain_dit_test.cpp`（25 跳）刻画了这一现状。
- **大块分配**：
  - `engine.cpp` 的 `check_allocatable` 默认对超过 `max_alloc_mem_size` 的单块请求抛异常。
  - 只有 USM 分配带 `CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL`，ZE 后端没有大分配处理。
  - 大于 4GB 的编译选项作用于全部 OCL kernel。
  - USM 的 `create_subbuffer` 只做指针加偏移，不检查对齐；cl_mem 子缓冲要求按 `CL_DEVICE_MEM_BASE_ADDR_ALIGN` 对齐，代码不检查；image2d 不能切分。
  - src 中没有 ZE 虚拟内存预留。

## 统一原位冲突解决

GPU 不照搬 CPU 的"最后统一检测、插入拷贝"。原因是：GPU 的原位决定散在多个 pass 中，Concat 的 padding 已写进前驱 layout，oneDNN 的 sum 已冻结进 attrs 并据此建好了 impl。

| 类别 | 例子 | 处置 |
|---|---|---|
| 角色冲突（layout 已被改写） | 视图与 Concat 槽位冲突、padding 被清掉、跨格式视图 | 只能在声明点拒绝，统一为"后执行的声明者向 AliasSink 查询角色" |
| 时序冲突（WAR、写入外部 buffer） | sum 写入的 buffer 仍有后续读者；sum 写入外部根或输出 | 在单一检测点由 `resolve_inplace_conflicts` 检测，处置见下 |

时序冲突的处置：sum 降级为 binary_add 并重建 impl；binary_mul_inplace 设否决标志；可跳过节点清除可跳过标志。kv_cache 运行期无条件尝试原位，所以按"总是原位"计入。

- **`alias_analysis`** 输出四样东西：别名类、PO 索引、`war_safe(W)` 的三值判定（Safe / Unsafe / Unknown）、类区间。
  - 成员关系以最终标志位推导的结果为权威；AliasSink 提供 kind、偏移与角色，两者比对构成影子校验。
  - 引擎接受两种输入：编译期决策（静态网络；LEGACY 用 MAY envelope）和本轮决策（动态路线）。
- **`war_safe` 的读者闭包**：
  - 沿视图成员递归，跳过 shape_of。
  - 写者经其他端口读到同一类也算冲突。
  - 类中有输出成员（含 mutable_data 传播来的输出标记）时，加一个排在最后的虚拟读者。
  - 外部根只允许已登记的持久写者。
  - 遇到 OOOQ、CPU impl、shape_of 或带回边的 body，返回 Unknown。
- **oneDNN sum 判定（F5）**：
  - 起点是 `add_onednn_optimization_attributes`（约 `program.cpp:603`）冻结的 `fused_prims_onednn`/`attrs_onednn`。
  - **单一检测点**在 `post_optimize_graph` 末尾：OOOQ BFS、`mark_state_init_subgraphs` 与 F9 之后，紧接 `prepare_memory_dependencies` 之前。不放进 `prepare_memory_dependencies` 内部，因为 dry_run 会跳过它。`resolve_inplace_conflicts` 也放在这里。
  - 在这里做**唯一一次**实时重判。最终 sum = 冻结为 sum ∧ 实时为 sum ∧ 外部性/WAR 检查通过。不满足就降级为 binary_add，并重建 attrs、`fused_prims_onednn` 与 impl（沿用 `post_optimize_weights` 的 `select_implementation`）。**只降不升，不插拷贝。**
  - 检测点之后的调用点（`basic_memory_dependencies`、`pass_manager.h` 的依赖构建、`get_reused_eltwmem_idx`）一律读重冻结的结果。
  - 检测点之前的调用点（`reorder_inputs`、`layout_optimizer`、`prepare_buffer_fusing`、`remove_redundant_reorders` 的 pre 与 post 阶段）取"冻结 ∨ 实时"，保守方向是保留 reorder、拒绝 concat in-place。
  - 映射键用 `mem_dep`，不用下标。
  - 模型缓存导入路径**实际会重算**（2026-11-18 已核实：`program_node::load` 只给非 oneDNN 节点设 `onednn_attrs` 占位，oneDNN 节点经 `get_kernel_impl_params()` 惰性 init 覆盖反序列化的 `fused_prims_onednn`）。F5 须修：导入时不重算，并校验冻结列表与 impl `_attrs` 一致，不一致则抛异常（由 core 删除缓存并重编译）。诊断见 `/home/ceciliapeng/repos/reports/memman/layer1/04_pre0_f5_architect_diagnosis.zh-CN.md`。binary_mul_inplace 的否决标志必须参与序列化，且不得放在 `fused_primitive_desc` 上。
  - F17.3（静态节点读取冻结的列表来判定 mul 别名）属于"检测点之后读重冻结结果"。
  - M5（冻结后预降级）与 program 级侧表不采用。
- **Pattern C 与 reinterpret**：被 `reinterpret_buffer` 绑定的是链上各 link，链首 root 不是。在 Arena 中 root 是别名类唯一的分配者，各 link 是零分配的视图成员。

## 阶段化执行约定

每次只推进一个已批准的阶段，每个阶段独立走 Step 1–8。上一阶段 Step 8 未通过，不得开始下一阶段。

**顺序**：

**第一层 入池资格与冲突规则（在现有 memory_pool 上）**：

Pre-0 → B0/D0 统计代码 → Phase 0.5a → **P1 入池资格（P1-B.0 → P1-B-S → P1-B-D）** → Phase 0.5b → Phase 1a → **P1-C** → **P2-a（G+ 门控 oooq）** → P2-b（池内区间，待评估）

- 2026-11-19 用户批准的 P1 第一批：P1-B.0 与 0.5a 可与 B0/D0 最小子集并行；P1-B-S 以 B0/D0 最小子集为前置；P1-B-D 以 F9（已提交）与 P1-B-S 的 Step 8 为前置。设计定稿 `/home/ceciliapeng/repos/reports/memman/layer1/11_p1_design_r2.zh-CN.md`（r3，§7 审计修订，§8 用户确认）。
- Phase 0.5 拆为 0.5a（引擎核心：别名类、类根、回退原因与存储域，不含区间）和 0.5b（影子校验、R 规则、`war_safe`，在 Phase 1a 之前）。

**第二层 池算法（第一层 Step 8 通过之后）**：

B0-ARENA → Phase 0 → **Phase 4s 静态 Arena** → D1 → D2 → D3 → D4 → D5 → D6 → N2

- P1-M 已降为 MO 问题簇记录并暂缓（用户 2026-11-19 决定）；P1-O 建议并入 N2。
- 〔可选〕Phase 3a 排在 P1-C 之后。
- D1、D2 行为中立，资源允许时可以提前，与第一层并行。

### Pre-0 正确性修复

每项都按"先写单测复现 → 修复 → Step 6/7 → 提交"进行。

- **已完成**：
  - F1/F2/F3（reorder→permute 的格式与 Concat 检查；no-op strided_slice），`2bb523e677`；
  - F7（eliminate_pad 不清除 in-place concat 前驱的 padding）；
  - F8（resample 的 `is_output` 与 concat 前驱防护）；
  - F10/F11（sum 不覆盖共享 concat 槽位，不经视图自读）；
  - F12/F14（输出 permute 与输出 read_value 不被优化掉）；
  - F6+F13（sum 不写入外部根/用户可见缓冲，只作用于 exact；外部根含 condition/loop；链上输出检查不分配内存），`ae6d5990ec`。设计稿与审计记录见 `/home/ceciliapeng/repos/reports/memman/layer1/01_pre0_f6_f13_design.zh-CN.md`。全量单测作为后置门槛（截至提交时只有既有失败）；Step 8 中 distil-large-v2 延迟与精度未测（本机无模型）。
  - F19（sum 写者 dst 随视图重指，sum-only、一次性、端口 0），`5e9c26e41d`。设计稿 `/home/ceciliapeng/repos/reports/memman/layer1/02_pre0_f19_design.zh-CN.md`；F19b 不可达，已撤销。
  - F17（mul_inplace 资格 M0–M8 + G-impl 按实际 impl 绑定），`a2c71b7b70`。设计稿 `/home/ceciliapeng/repos/reports/memman/layer1/03_pre0_f17_design.zh-CN.md`。
  - F9（动态 concat 前驱写进 PO：in_order 下新 pass 移动，所有队列下取消不安全的 concat；network 分支保留以兼容旧缓存，Debug A1/A2 断言），`9f6c95aba4`。设计稿 `/home/ceciliapeng/repos/reports/memman/layer1/07_pre0_f9_design.zh-CN.md`（§9 裁决、§11 Step 6/7 审计、§13 条件裁决），诊断 `06_pre0_f9_architect_diagnosis.zh-CN.md`。待办：K4（Step 8：Qwen3-8B 无退化、in_order 动态分配对比）、K5（P2 入口：首节点放宽用例）、T-OOOQ、F24 DISABLED 刻画。
  - F5 结构性部分（单点重冻结只降不升、检测点后调用点收口、非 oneDNN impl 只改标签、导入不重算且不一致即抛），`1111085e1a`。设计稿与审计 `/home/ceciliapeng/repos/reports/memman/layer1/05_pre0_f5_design.zh-CN.md`（§12 实施、§13 Step 6/7 修正与区分性验证）。V5（RRR 的"冻结 ∨ 实时"）与 V6（sum 分支 G-impl）无区分性单测，调度官豁免：前者只走保守方向，后者为纵深防御。Step 8 统计（各原因降级数、导入抛出数须为 0）未覆盖。
  - 全量单测后置门槛：F6+F13 与 F19+F17 均通过（零新增失败）。既有失败：`matrix_nms_*stale_buffer_inputs*`（顺序/偶发相关）、`memory_reuse_realloc_reset_test.basic_conv_with_padding`、`smoke_sdpa_gpu_sink/*`（顺序相关）；环境问题：`DynamicSamePaddingFusionTests.*` 缺 `/tmp/libopenvino_template_plugin.so`；排除：`fusings_gpu/pooling_scale_activation*`（CL_OUT_OF_RESOURCES）、`stateless_kv_runtime.swa_runtime_state_refresh`（仅全量顺序崩溃）。
- **Pre-0 收口规则（用户 2026-11-19 指定）**：F5 与 F9 是基础项，完成后 Pre-0 不再新开条目。此后发现的缺陷，以及现有候选（F15、F16、F20–F23 等），一律只做两件事：写一个 `DISABLED_` 刻画单测，加一条本文件登记；只有当它阻塞某个第一层阶段（是该阶段的前置或会使其结果错误）时才修，并在该阶段内修。即：前置只修基础项与"今天就错"的问题。
- **Pre-0 状态（2026-11-19）**：F5 与 F9 均已本地提交，Pre-0 收口，不再新开条目。**待用户手动执行的全量单测门槛：F5+F9 合并**（提交 `1111085e1a` + `9f6c95aba4`；命令、排除项与既有失败见"全量单测门槛"）。用户回传日志后交 Sonnet 分诊，通过后进入 B0/D0。全量门槛由用户手动执行（用户 2026-11-19 指定）：调度官与子 agent 不跑全量 `ov_gpu_unit_tests`。F5 中止日志自 `activation_random_test.random/15` 起设备挂起、约 1.29 万条级联失败，不作证据。F4 与依赖 `war_safe` 的部分在 Phase 1a 完成。
- **F6+F13**：sum 的依赖沿视图链回溯到所有者；所有者是外部根（含 input_layout，之后会被 `set_data` 替换）或链上有输出时，拒绝 sum。视图链 helper 供 F4、F17 复用，使用 `collect_path=true`。须补级联 concat 与 strided_slice/reorder 视图的单测。`through_may_view` 要么被使用，要么删除。
  - F13 会撤销上游 `ceedce643f` 的单用户 input_layout 例外（distil-large-v2 INT8-CW 第二 token 提速 16.6%）。该例外对插件用户数值错误。Step 8 须测该模型的延迟，并与 CPU 对比精度。
- **F19**（既有缺陷，2026-11-18 发现）：静态 sum/mul 写者在构造期按视图依赖的私有缓冲 reinterpret 出 dst，视图在 `network.cpp` allocate_primitives 的 PO 循环中改指所有者后，写者不跟随，导致数值错误与缓冲泄漏（resample 只靠首轮运行期补救）。修复：同一 PO 循环中重指写者。设计稿 `/home/ceciliapeng/repos/reports/memman/layer1/02_pre0_f19_design.zh-CN.md`。候选 F19-b（静态视图的所有者是动态节点）与"dep 端口 0"问题（并入 MO 问题簇，暂缓）先复现。
- **F21/F22**（候选，2026-11-18，复现后立项）：F21 动态 oneDNN 节点在 compile_graph 惰性 init 出空 attrs，若 propagate_constants 后变静态并重选 impl，静态 oneDNN impl 缺全部 post-op；F22 惰性 init（compile_graph 对所有节点、动态节点 update_impl 每轮）会重跑 `try_optimize_post_ops`，可能把 bin+eltw 系数再次折叠进共享的常量 data 缓冲。**2026-11-25 explorer 核实机制成立**：`create_onednn_primitive_attributes` 无 `is_dynamic` 守卫，`update_impl`（`primitive_inst.cpp` 约 `:1983`）每次都调用，其中调 `try_optimize_post_ops`（`program_node.cpp` 约 `:2228-2238`），后者在 `data && constant && users==1 && !is_loaded_from_cache` 下原地改写常量缓冲（约 `:1536-1556`），未见"已折叠"标记；二次折叠是否真实发生**未验证**（需运行期测试，交 Sonnet）。
- **F23**（候选，2026-11-19 F5 Step 7 发现，复现后立项）：oneDNN impl 导入时按已编译槽位下标查 `fused_desc.at(idx)`（`primitive_onednn_base.h` load 约 `:355-361`），而列表可保留 `optimized` 条目；`optimized` 条目排在 binary 槽之前时按错误条目重建 md。F5 降级后的条目使其更易触达。
- **F24**（候选，2026-11-19 F9 架构诊断发现，按收口规则只写 DISABLED 刻画并登记）：`mark_runtime_skippable_nodes` 对 strided_slice/resample 的 concat 守卫只作用于静态节点；动态的这类节点作为运行期 in-place concat 前驱时，若输入输出 layout 恰好相等（如兄弟前驱长度为 0、padding 为零），可能被运行期跳过，concat 槽位不被写入。见 `/home/ceciliapeng/repos/reports/memman/layer1/06_pre0_f9_architect_diagnosis.zh-CN.md` §7。
- **T-OOOQ**（测试质量缺陷，2026-11-19 F9 Step 6/7 发现，按收口规则只登记）：Arc 上 `ExecutionConfig::finalize_impl`（`src/runtime/execution_config.cpp` 约 `:374-379`）在 oneDNN 开启且用户未设 `use_onednn` 时强制 in_order；生产中 oneDNN 与 OOOQ 互斥，对 oneDNN sum 而言 OOOQ 变体在结构上不存在。仅设 `queue_type(out_of_order)` 的测试要么被 `SKIP_IF_NO_IMMAD` 跳过、要么实际跑 in_order，其"OOOQ 覆盖"不成立：`inplace_alias_conflict_f5_test.cpp` T10b、`inplace_alias_conflict_f19_test.cpp` F19_oooq_variant（均带 SKIP_IF_NO_IMMAD）、`inplace_alias_conflict_f17_test.cpp` T11（须核实是否依赖 oneDNN）。处置：改写为"请求 OOOQ 后断言被强制为 in_order 且行为不变"，不要设法补出 oneDNN+OOOQ；真正的 OOOQ 用例（不含 oneDNN）以 user property 设 `use_onednn(false)`（见 F9 测试 `make_cfg`）并断言 `get_queue_type()==out_of_order`。在 Phase 0.5/P2 需要 OOOQ 比特级无变化证据之前处理。
- **K5/F9 首节点放宽**（P2 入口条件，2026-11-19 F9 Step 7）：F9 在 in_order 下使 (P, B) 的 restriction 放宽，B 为 PO 首个非 data 且可入池的节点（oooq 首节点缺口 `oooq_memory_dependencies.cpp:183-184`）。方向正确（按真实 `_exec_order`），但尚无直接刻画用例。P2 之前须补：B 为首节点且 `may_use_mempool()`、其最后读者 U 位于 P 原位与 C 之间、P 不读 B；in_order 断言 `!P.has_memory_dependency(B)` 且 `_exec_order` 中 P 在 U 之后；OOOQ 断言 (P,B) restriction 与 F9 前比特相同。详见 `/home/ceciliapeng/repos/reports/memman/layer1/07_pre0_f9_design.zh-CN.md` §11。
- **F25**（候选，2026-11-19 B0/D0 架构诊断发现，只登记）：`allocate_internal_buffers` 用 `continue` 跳过零尺寸 desc 后仍以 `i` 访问已压缩的 `intermediates_memory[i]`，且 `_max_intermediates_memory_sizes` 与 desc 下标错位（`primitive_inst.cpp` 约 `:3215-3222`）；运行期 `realloc_intermediates` 不跳过零尺寸，两条路径索引语义不一致。须 mock impl 令 descs={0,N} 复现；DISABLED 用例 `DISABLED_internal_buffer_zero_size_desc_index`。
- **F26**（候选，显存瞬时开销，非数值缺陷，只登记；2026-11-19 B0/D0 设计审计更正）：静态 `can_be_optimized` 的非 concat 视图（至少 crop）在构造期经 `allocate_output` 的 `impl_params.can_be_optimized()` 分支直配一块缓冲，crop 构造末尾的 `update_output_memory()`（经 `build_deps()` 按需建出生产者）随即替换 `_outputs[0]`，瞬时缓冲释放。常规情形下不会同时共存；仅生产者内存为空（惰性 input_layout，`network.cpp` allocate_primitives 中 continue）时瞬时缓冲滞留。是否抬高峰值须复现（B0/D0 以 `view_transient` 类量化）。DISABLED 用例 `DISABLED_static_crop_view_no_ctor_allocation`。
- **P1-PORT**（P1 batch 1 正确性修复，2026-11-23 用户批准，阻塞 0.5a/P1 门槛故在本阶段内修）：`resolve_buffer_owner` 回溯视图节点时丢掉到达端口，且 `alias_analysis::build` 只把多输出视图的端口 0 连到输入 0；nms_gather 运行期端口 k 别名输入 k（`non_max_suppression.cpp` 约 `:151-167`）而构建侧缺边；dynamic_quantize 只有输出 0 重指输入（`dynamic_quantize.cpp` 约 `:175`）。Debug 断言（`alias_analysis.cpp` 约 `:550`）在约 44 个用例（dynamic_quantization_gpu_tests、non_max_suppression_basic、fusings_gpu/fc_compressed_dyn_quan_aligned_outputs）上抛出，自 faa05fb295 起即存在。Release 路径今天无内存安全缺陷，但类成员不完整会让 P2/P1-C/Phase 1a 低估生存期。方案：新增共享 helper `view_source_of_port`，`resolve_buffer_owner` 增 `start_port` 默认参数，F11 与 basic_memory_dependencies 传到达端口；断言不放宽。不属于 MO 问题簇。
- **F27**（候选，2026-11-23 P1-PORT 架构裁决发现，只登记）：`selective_ssm` 在空序列时把 `_outputs[1]` 重指到输入 5（`selective_ssm.cpp` 约 `:104-116`），不受 can_be_optimized/skippable 标志驱动，`alias_analysis` 无对应别名边。DISABLED 用例待写 `DISABLED_selective_ssm_empty_seq_alias_edge`。
- **F28**（已由既有机制覆盖，2026-11-23 P1-PORT Step 7 更正）：oneDNN sum 的 dst 在依赖端口 k>0 时，`frozen_sum_downgrade_reason`（`program_helpers.cpp` 约 `:518-520`，F5 原因 4）已降级，由单测 `P1PORT_1_sum_dependency_at_nonzero_port_is_not_in_place` 锁定；冻结前的 `guard_superset` 偏保守。无需 DISABLED 用例。
- **F29**（候选，2026-11-24 0.5b 设计发现、Step 7 确认路径可达，只登记，在 Phase 1a 修）：oneDNN sum 谓词（`program_helpers.cpp` 约 `:430`）的 `users==1 || is_direct_ancestor` 分支只数用户个数、沿 dep(0) 走 ≤7 跳，不看中间节点的其他用户。被写依赖 A 有两个用户 {R(cbo 视图), C}、C 经 X 等节点回溯到 A 时 sum 成立，而经视图 R 读 A 的晚读者 Y 会读到被覆盖的版本；F10/F11/F6 均不拦截。与 F4 row11 同族。DISABLED 用例 `DISABLED_row11b_onednn_sum_into_owner_with_late_reader_of_ancestor_view`（`inplace_alias_conflict_test.cpp`；须先断言 sum 确实形成，fsv16 下 reshape 会引入 reorder 使构造不成立，建议 bfyx/FC 变体）。另：`DISABLED_optimized_read_value_single_reader_after_assign`（同文件）：cbo 的 read_value 只有一个读者而该读者排在 assign 之后（`prepare_buffer_fusing.cpp` 约 `:463-464` 不看 assign 位置），并入 1a 的 read_value/assign 序边条目。设计见 `/home/ceciliapeng/repos/reports/memman/layer1/13_p05b_design.zh-CN.md`。
- **0.5b 实现状态**（2026-11-24）：本地提交 `07e79f9e88`（P0.5b-1）、`9e5048abb0`（-2）、`44ce536221`（-3），基线 `911e505b01`，**不合入**。Step 6 有 1 个阻塞项、Step 7 有条件放行（同一缺陷 X1：`war_safe` 经 cbo crop/ZERO 边向上到 holder 后错剪兄弟槽位，Unsafe 判成 Safe）；第 4 个提交修复（新增状态 COVERING_VIA_SLOT，用例 W23/W23b）并做加固，修完后由 Opus 复核 X1。**1a 前置**：X1 修复、N2（R4 改沿 provider 向上求闭包）、Y1（war 报告须含 cbo kv_cache 写者）、Y3（assign 起点不含同 variable 的 kv 原位输出，放宽 CPU 规则前须修）；`war_safe=Safe` 是相对结论（同一存储上其他原位写者须已裁决，两写者落在同一 P 上时靠先执行者自身判 Unsafe 兜住），1a 须按 exec 序增量处理，Unknown 也须降级。另登记：HOLDER×OUT 用 `is_or_becomes_output` 而 concat match 只看 `is_output()`，holder 经 mutable_data 传播成为输出时报 D，属 R5c 一类，只登记；N3（压缩 kv_cache 的 `get_outputs_count` 是否为 4）仍未核实；开关关闭时 `build()` 仍无条件建边表与登记表，compile_model 耗时须在 Step 8 实测，不能按“一次布尔判断”估。
- **0.5b 收口（2026-11-24）**：第 4 个本地提交 `a3c2641a54`（X1 修复 + 加固），Debug 构建相关过滤器 394 通过、0 失败、2 跳过（均既有）；Step 7 聚焦复核**放行**，对抗构造无 Unsafe→Safe 路径。设计稿附录 C 记录 B2 勘误（五态 BFS：EQUAL/CONTAINED/COVERING/COVERING_VIA_SLOT/OVERLAP；仅 COVERING_VIA_SLOT 剪兄弟槽位）。四个提交合计 `07e79f9e88..a3c2641a54`，**不合入**。**P-2**（精度，假 Unsafe，1a 前修）：`war_safe` 向上方向不检查 on_path，holder 在 COVERING_VIA_SLOT 状态下向下走到非槽位成员（cbo reorder/crop）后再上行会以 OVERLAP 重入，兄弟槽位剪枝失效；修法为向上时 provider 已在路径上就不入队，并补 W6 的“holder 带视图用户”变体。其余登记：V1 并列与下游视图误报（豁免条件改为最大字节数 ≤ 类内持久成员最大字节数）；oracle 的 `v2_unverifiable`/`v3_unverifiable` 须进日志摘要，Step 8 判定时其非零部分计“未覆盖”（cl_mem 同句柄的 V3 D 级检出能力因改为只比 USM 区间而丢失，记 I 级）；`program.cpp` 约 `:858` 的 summary 日志在 try 之外（B1 残余）；W24 缺“读者全在轴上、仅写者缺位”的强反例。
- **P1-C 状态（2026-11-25）**：设计 r3 `/home/ceciliapeng/repos/reports/memman/layer1/18_p1c_design.zh-CN.md`（Step 2 诊断在对话中、未落盘；Step 7 审计 `18_p1c_design_audit.zh-CN.md`、`18_p1c_l3v_audit.zh-CN.md`）。用户 2026-11-25 批准"按推荐方案推进到实现"，并裁决 L3-V 推广到全部已提升 root。
  - **决策**：开关 `enable_sum_root_pool`（release-internal，默认关，不进缓存键；要求 1a 开且无程序级跳过，不依赖 concat 开关）；第一切片拒绝混合类（concat+sum）、含 mul 的类、缺陷 B 类（legacy_root≠owner）；写者 W 永不走类路由、保持 `can_share_buffer(false)`，只有 root 走 POOL_AS_ROOT（构造期 ZERO_ALLOC 判定先于 dst 绑定，I-F5-3 在 Release 也生效）；标志推迟由 `class_level` 局部 RAII 回填，不加 program 成员；不升 `runtime_requirements_version`（前提 P1-B-S 同版本交付，Step 8 禁用模型缓存）；估算函数不修；L3 第 (5) 步（视图所有者闭包）作用于全部已提升 root，P1-B-S/D 开关打开时 restriction 只增不减，P2 落地后删除。
  - **提交**：P1-C-0 `af8471e6de`（普查，行为中立，15 用例全过，基线 `452075593a`，不合入）；P1-C-1 `e422157192`（开关生效，基线 `af8471e6de`，不合入）；P1-C-2（删缺陷 B 旧回溯）门槛为含 `owner_diff_count>0` 的语料加只编译静态枚举。
  - **P1-C-1 审计（2026-11-25）**：Step 6 无阻塞；Step 7 有条件放行（无内存安全/数值阻塞；K1–K5 为放行条件：K1 开关关/开零回归、K2 只开 concat 开关与动态子开关下 L3 第 (5) 步对池字节无上升、K3 影子校验零 D 级、K4 设计稿更正、K5 用户已在选择推广 L3-V 时确认 N1）。开关关闭时 10 个过滤器全过；开关打开时 9 个既有用例失败，均为断言钉死旧 `can_share_buffer` 标志或"显式关闭被环境变量覆盖"（tb11、tb23-b、A6a、A14b、C2b、E7×2、`residual_sum_chain_dit` T1/T2/T2c），默认开启前须改写为开关感知。`kAdmitPaddedSumRoot` 预设改为 **false**：C-16 构造图只给 R 加 padding 致 sum 退化（测试图问题，非已证不可达）；推断 fsv16 CNN 残差块中 padded root 可能是常态，false 即这类 CNN 无收益，SeedVR2 DiT FC 链不受影响；重建 C-16/C-16b 后再定。未覆盖（SKIP 或空检验）：C-13（crop 仍是计算节点，真实图上不存在含 MUST_VIEW 成员的已提升 sum 类）、C-16/C-16b、C-5b 物理部分（无 internal buffer）、CPU 读者、动态网络中的静态 sum 类、sum 侧 mul 读者被拒。
  - **P1-C 收口（2026-11-25）**：测试加固提交 `6125729100`（只改测试；9 个钉死旧标志的用例已改为开关感知；设计稿 r4 已按 K4 更正）。**全量单测（用户授权本次由调度官委托 Sonnet 执行，HEAD `6125729100`，开关全关，Debug）**：29135 用例，28159 通过、232 跳过；无新增或疑似回归，唯一确定性失败为 4 个既有项（`memory_reuse_realloc_reset_test.basic_conv_with_padding`、`smoke_sdpa_gpu_sink` 的顺序相关项）。ENV-LRN 级联吞掉块 13（约 429 条，触发点为 `lrn_fp32_gpu.basic_cached`，新进程重跑 642/643 通过）；块 16/17/36 因 `clFinish -5 CL_OUT_OF_RESOURCES` 崩溃，新进程重跑全部通过（311/311），属设备状态问题。日志 `/tmp/full_unit_p1c/`。分块脚本须改：awk 用 `$0` 取用例名、解析 `where TypeParam`/`where GetParam()` 失败行（否则带类型参数的用例被误记 not_run）。**P1-C-2 不排进第一层**：缺陷 B 类 owner 是 concat holder（混合类，本已被拒）、端口差异类多被 L1S-7 拒，开关打开时收益推断约为 0，待 Step 8 普查显示"仅因 L1S-3p(a) 被拒"的类字节可观时再做，否则并入 P2。**待跟进**：C-24（mul 读者拒绝类）跳过原因写"binary_mul_inplace 需要含 post-op 的 oneDNN 构建"，与本文件"本机 oneDNN 子模块含 `55167bef70`"不符，未查（可能是 post-op 未启用或管线中 mul 未形成）；C-16b 重建不成立（R 为 OCL 卷积时 sum 不融合，原因未查；R 为 activation 时管线插入无 padding 的 reorder 作为 sum 依赖）；K2（池字节相对 `af8471e6de`）未覆盖。
  - **P1C-V1 升级**：C-19L 在所有开关关闭时复现——输出视图所有者 Y 被后续池用户占用，网络输出被覆盖，是"今天就错"的 LEGACY 既有缺陷（DISABLED 用例 `DISABLED_output_view_owner_skipped_fold_shares_block`）；已提升 root 由 L3 第 (5) 步覆盖，普通池用户的缺口按 C-P2-1 在 P2 处理（death=∞）。按 Pre-0 收口规则只登记，不单独修。
  - **登记**：P1C-E1（估算函数重复计数 sum 写者）；P1C-G1（oooq 首节点缺口在 OOOQ 下是否真实存在，未核实）；P1C-H2（混合类与含 mul 类，归 P1-C-3）；**P1C-V1**（LEGACY 既有缺陷，开关关闭也存在：视图 y 经 `past_outputs`/lora 直接插入 R 的 restriction 时 `pass_manager.h:347-350` 提前返回跳过折叠，y 有用户且可达 R、R 非 y 的直接用户时 oooq 不覆盖；已提升类由 L3 第 (5) 步覆盖，普通 LEGACY 池用户只写 DISABLED `DISABLED_output_view_owner_skipped_fold_shares_block`）。
  - **Step 8 说明**：Qwen3-8B 上 1a 为空操作，P1-C 同样 `candidates=0`，只证明无退化；模型级收益须用含 oneDNN residual sum 的模型（SeedVR2 旧 exec graph 残差链用户仅 FC/rms，无 concat，属推断，须用新 dump 复核）。
- **Phase 1a 实现状态（2026-11-25）**：本地提交，**不合入**，基线 `a3c2641a54`：
  - N2/P-2/补测：`894aedbee4`、`5defe4f49a`、`be8a724ad1`；
  - lora 边界修复：`b9e24988a1`；
  - 1a-0（war_safe 白盒与 T-OOOQ 改写）：`c35be1fb02`；
  - 1a-1（sum 执行器）：`f6bc701ec1`；
  - 1a-2（mul 否决）：`ff517de780`；
  - 修复轮（Release 下执行器失败响亮、off-axis 写者不再断言、`no_edge` 与 `unsafe_all_witnesses_cbo` 计数）：`452075593a`。
  - 设计稿 `/home/ceciliapeng/repos/reports/memman/layer1/17_p1a_design.zh-CN.md`（含附录 A）。Step 2/3/4/6/7 均已过；Step 4 由用户 2026-11-25 批准。
  - 用户裁决：新增 `enable_inplace_conflict_resolution`（release-internal，默认 true，不进缓存键）；权重 md 变化维持 fail-loud；mul 否决为改标冻结列表条目（不新增字段）；"Unknown 也须降级"收窄为 sum/mul 的节点级 Unknown，程序级（body/internal）维持现状并计数；`runtime_requirements_version` 不升，前提是 1a 与 P1-B-S/P1-B-D 同一发布版本交付（否则 3→4），Step 8 须禁用模型缓存；1a-3（read_value/assign 执行器）与 1a-R（放宽 F10/F11）延后。
  - Debug 构建结果：主过滤器 272 通过、3 个 SKIP；融合过滤器 200 通过、9 个 SKIP；0 失败。SKIP 计为“未覆盖”：3 个 conv reshape 视图的 row11（pass 插入 reorder，构造不成立，resample 与 FC 变体覆盖同一行为，reshape 端到端未覆盖）；融合的 9 个（`concat_holder_pool_onednn.c6b...` 与 8 个 `conv_fp32_prelu_eltwise/5`）未对照基线复核。
  - **Step 8 欠账（均为“未覆盖”）**：完整 Release 构建（C10，须无 debug caps、`-Werror`）与 E9 的 Release 分支（Release 下 `downgrade_all` 路径从未编译执行，有撞上 attrs 惰性初始化节点槽位断言的风险）；开关关闭与 HEAD 的跨二进制分配对照；`no_axis`、`analysis_exception`、重建抛出数须为 0 的模型级统计；CNN 集、SeedVR2、Qwen3-8B 无退化；compile_model 耗时开/关对比；链中段降级造成的池外字节变化（k≥2 新 root 的字节与数量、lora 边界命中数须离线推导）；“P 的下游视图是网络输出”的端到端用例（目前仅假想边白盒）；body 程序里的 sum（1a-BODY）；全量单测（用户手动）。
  - **Qwen3-8B 实测（2026-11-25，Debug、HEAD `452075593a`、开关=1，`run.sh` 的 PA 与 SDPA 两路）**：1a 摘要 `skipped=no_candidates candidates=0`，即 **Qwen3-8B 上 1a 是空操作**（无 oneDNN 原位 sum/mul 候选）；分配多重集、池总量、输出 MD5 与 11-20 的旧日志（`4a47a5649e`，无 1a 代码）一致，这是必然结果，不能当作执行器无退化的证据。该模型不能行使 1a，模型级验证须用含 oneDNN residual sum 的模型（CNN 回归集、SeedVR2）。首 token 延迟在各次运行间波动很大（同配置观察到 6050/7417/11076 ms），延迟结论须多轮取中位数，且须在 Release 构建上测。脚本：`ab_qwen3.sh`（开关 0/1 交错多轮）、`ab_compare.py`（比较）、`build_release_gpu.sh`（无 debug caps 的 Release 构建，目录 `build_Release_nodebugcaps`；`build.ov.sh` 固定为 Debug，`build_RelWithDebInfo/` 实为 Debug 树）。
  - **登记**：1a-BODY（body 程序的时间轴与回边模型）；1a-DYN-MUL（动态 mul_inplace 每轮判定，归 D 路线）；报告中 `candidates ≠ kept + entries`（`no_edge` 项两者都不计），Step 8 解析器不得假设相等；`no_edge` 日志只在 GPU_DEBUG 构建里输出；故障注入钩子是进程级一次性 atomic，并行编译的测试可能被其他线程消费；命名：设计稿里"Step 2 C10 = 动态 mul"与本文件的 C10（Release 构建）同名不同义。
  - **合入耦合**：1a 依赖未合入的 0.5b（`07e79f9e88..a3c2641a54`），须一起合入或 0.5b 先合；与 P1-B-S、P1-B-D 同版本交付。
- **0.5b Step 8 欠账（均为“未覆盖”）**：跨二进制 HEAD 对照（含 `enable_concat_holder_pool` 与动态子开关打开）、完整 Release 构建与 Release 下开/关各跑一遍、Qwen3-8B（`run.sh`）开/关对照与 compile_model 耗时、在 HEAD 上重生成 E2 golden 比对、带 GTEST_SKIP 的 oneDNN 用例在 Arc 上的实际结果（含 F29 复现）、SeedVR2 等模型级验证、全量单测（用户手动）。Release 下开关用环境变量 `OV_GPU_ENABLE_ALIAS_SHADOW_VALIDATION=1`（源码阅读结论，未用 Release 二进制验证）。
- **P-1**（精度欠账，2026-11-24 0.5b 设计）：`war_safe` 把静态 cbo/ALWAYS 边成员也计为读者，依据是"静态 cbo inst 不执行 kernel"未核实；只会多报 Unsafe。1a 若要放宽须先由 explorer 核实。
- **MO-i**（候选，2026-11-23 P1-PORT Step 7 发现，归 MO 问题簇，只登记）：静态 in-place concat 接受多输出前驱。`concatenation.cpp` 约 `:162` 把前驱所有端口的 `_outputs` 换成 concat 的单端口 vector，动态路径 `primitive_inst.cpp` 约 `:1126` 只绑端口 0，`prepare_buffer_fusing` 的 `concat_in_place_optimization::match`（约 `:136-200`）不检查前驱端口与输出数。该配置运行期已坏。P1-PORT 的 C2 守卫（`get_add_fusing_type` exact 模式，路径上有多输出且被 concat 占用的节点则拒绝 sum）为其兜底。DISABLED 用例 `DISABLED_multi_output_predecessor_in_place_concat`（空壳）。
- **P1-PORT 后续（P1-B-D / P1-C 之前须处理）**：以下调用方仍按端口 0 回溯，须改为端口感知或写明端口 0 足够：`class_level_memory_dependencies.cpp` 约 `:113-116`（L1-12 叶子收集）与约 `:397`（`check_b4_prime`，仅 Debug）；`alias_analysis.cpp` 约 `:311`（kv_cache owner）；`program_helpers.cpp` 约 `:448`（前向链）与约 `:568`（F17 M1）；`basic_memory_dependencies.cpp` 的旧 root 回溯（P1-C 日落）。F27 与 MO-i 的 DISABLED 用例目前为空壳（alias_analysis_test.cpp），排期时补成真正刻画。F11 的 `start_port` 无区分性单测（需多输出视图 dynamic_quantize/nms_gather 喂 FC sum，融合不形成 sum），调度官记为未覆盖。
- **P1-PORT 语义说明（2026-11-23）**：端口感知回溯在 concat 之外比 HEAD 更宽松（多输出视图被读端口 k>0、nms_gather k>0 时 owner 为视图本身或对应输入 k）。这与运行期语义一致（dynamic_quantize 仅输出 0 重指；nms_gather、moe_mask_gen_reshape 为 k→k），`view_source_of_port` 是各端口别名输入的唯一来源。Release 仅做了 `-fsyntax-only -DNDEBUG -Werror`，完整 Release 构建（C10）与 P1-B-S 合入门槛一并欠账。
- **ENV-LRN**（环境/设备问题，2026-11-24，只登记）：`lrn_fp32_gpu.basic3` 自身通过，但其后任何触碰设备的用例会在 SetUp 报 `clEnqueueMemFillINTEL CL_OUT_OF_RESOURCES`，同进程内级联到块尾，新进程即复位。A/B 已证明不依赖 P1-PORT（HEAD 0da8eb7b11 去掉 P1-PORT 六文件的二进制同样复现）；2026-11-23 之前的 p1bs/baseline 全量日志里同一顺序曾通过，原因未查（疑设备/驱动状态）。复现：`ov_gpu_unit_tests --gtest_filter='lrn_fp32_gpu.basic3:axis_5/cum_sum_gpu_int32.basic/0'`。后果：全量日志在 lrn 之后可能出现整块级联失败，须以分块脚本（`run_full_unit_chunked.sh`）加新进程重跑失败项分诊，不作回归证据。分块脚本已知缺陷：用例名含 `-`（如 `KeepTopK=-1`）时过滤匹配失败，会被误记为 not_run，须把 `-` 换成 `?`。
- **P1-B-D 设计定稿**（2026-11-24，Step 2/3/7 设计模式已过，有条件放行后已并入 A1–A9）：`/home/ceciliapeng/repos/reports/memman/layer1/12_p1bd_design.zh-CN.md`。用户决定：设计先定稿、**实现等 P1-B-S 的 Step 8 前置恢复**（C2、C10、S2/S3、Qwen3-8B 无退化、compile_model 耗时均被用户暂缓）；第一切片接受非输出 MAY_VIEW 成员；块格式（`block_sizes()` 非空）一律拒绝；不先修 F24；不升版本号，前提是 P1-B-S 与 P1-B-D 同一发布版本交付（否则 3→4），Step 8 须禁用模型缓存。子开关 `enable_dynamic_concat_holder_pool`（须与 `enable_concat_holder_pool` 同开）。关键机制：`rebind_concat_slots` 挂在 `realloc_if_needed`（覆盖 holder 每次换块），SKIP 前驱陈旧指针须改指 holder 当前块并计数清零，每轮 padding/块格式闸门，L1-4 是第四处阻塞点。待用户数据：MiniMax-H3 部署队列类型（OOOQ 则收益为 0）、其 Slice→Concat 前驱是否为普通计算节点。未进入 Step 5。
- **MiniMax-H3 的 Pattern B 实况**（2026-11-24，Haiku 读 `/home/ceciliapeng/MX/openvino.pipeline.mx/src/cpp/src/modeling/models/minimax_h3` 所得，用户确认队列为 in_order）：主路径（`modeling_minimax_h3_transformer.cpp` 约 `:205-219` `for_each_packed_segment`、`:654-675`）为 4 段动态 `v8::Slice`（axis 1、边界为运行期 ShapeOf/Gather 计算）→ **Multiply/Add 计算节点** → 4 输入 axis-1 `Concat`，每块 4 次、默认 50 块共约 200 个 Concat；Concat 输出再被 4 个动态 Slice 读取（MAY_VIEW 读者）。所有路径 f32，3D 序列 (1, seq, hidden)，无 StridedSlice/VariadicSplit、无 KV/状态。t2va 时条件视频段长度为 0（`:202-204`），**零长度前驱是真实运行期情形**，对应设计的 SKIP 前驱陈旧指针用例。Concat 的前驱是普通计算节点，不会被 fb_role_conflict 拒绝（前驱本身若被融合为可跳过则另当别论，待实测）。AdaLN 部分（约 `:1014-1038`，快照）是 Slice→Concat 直连（静态行 Slice → axis-1 Concat）；**用户更正（2026-11-24）：实际部署中 AdaLN 可能被拆开，也可能与后面的 transformer 合并为一个模型，所以 Concat 输出不一定是 Result，shape 可能静态也可能动态，代码只是快照**。若合并，则为"静态 holder + 动态读者"的混合类，P1-B-S（L1-5 拒绝动态读者）与 P1-B-D 第一切片（rj_mixed_dynamic）**都会拒绝**，形成覆盖缺口，须在 P1-B-D 之后单独设计（候选 P1-B-X：静态 holder 带动态读者）；先要核实该合并形态的 exec graph。此前"MiniMax-H3 前驱类型"待用户数据一项就此关闭；文档中"200 个 Slice 对应 9 个 mem_ptr"与图结构（200 为 Concat 数）不符，以代码为准。
- **P1-B-D 实现状态**（2026-11-24）：本地提交 `1d280fca62`（基线 4dc84e213b，**不合入、不进 Step 8**；用户批准"实现、前置 C2/C10/S2/S3/Qwen3-8B/compile_model 耗时继续暂缓"）。Step 6 无阻塞缺陷（M1/M2 为仅 Release 的防护缺口）；Step 7 有条件放行，**B1 为合入阻塞**：前一融合轮唯一非空的前驱 padding 为 0，下一轮 oneDNN 64B 对齐检查使 concat 运行期被拒且 holder 同时换块时，该前驱不置 SHAPE_CHANGED、不 realloc，仍按偏移 0 写旧块，rebind 改指后 concat 读到未写内容（Release 静默错误）。**用户批准的设计修订（2026-11-24）**：在 `do_runtime_in_place_concat` 被拒分支（任何前驱入队前），仅当 concat 是已提升的 holder 时，对输出与 holder 同块的前驱 `clear_output_memory()` 并置标志，使其用自己的 DIRECT 缓冲；rebind 非融合分支对非 SKIP 且计数>0 的前驱改为清除而非改指；第二个本地提交承载此修复。合入前条件：C2（开关关闭配置下与 HEAD 二进制的分配 trace 对照）、C10、Qwen3-8B 无退化、禁用模型缓存、真实 maybe-CPU 动态读者用例（`force_implementations` 把读者强制为 cpu）、no-op 形状的动态 strided_slice 前驱用例。
- **P1BD-O3 / O4**（LEGACY 既有缺陷，2026-11-24 调查确认，用户决定只登记不修；开关关闭配置下同样错误，HEAD 即存在）：运行期决定按 layout（含 `padding::operator==`，只比尺寸与 mask）相等判断，而 layout 不含"前驱绑定在哪块内存"。**O3 镜像状态**：concat 运行期被拒（如 oneDNN 64B 对齐）后下一轮又融合，且 layout/padding 相等时，前驱不置 SHAPE_CHANGED/IMPL_CHANGED，仍写自己旧的 DIRECT 缓冲而 concat 读 holder 块，输出从下标 0 起错误；轮次 (0,16),(9,4),(0,4) 或 (0,4),(9,4),(0,4)。**O4**：被拒且 holder 不换块时，前驱仍别名 holder 块，concat 一个 kernel 内对同一块读 [0,b) 又写 [0,9+b)（读写重叠）；轮次 (0,4),(9,4),(4,4),(0,4),(9,4)，第 5 轮错于下标 144/208。DISABLED 用例 `DISABLED_legacy_rejected_then_fused_predecessor_keeps_own_buffer` 与 `DISABLED_legacy_rejected_runtime_concat_predecessor_aliases_holder_block`（轮次表在注释）。MiniMax-H3 的 OCL eltwise 前驱不受 oneDNN 64B 规则约束，基本不触发。**P1-B-D 开关打开时已由本地提交 `b08672dc74`（B1：被拒分支对与 holder 同块的非空前驱强制自分配）与 `c5d8fc70d7`（接受分支对未绑定到 holder 的非空前驱重新绑定，A4 在所有构建里对"已入队的非 SKIP 前驱将被改指"抛异常）修复**；A4 抛异常的生产风险待 Step 6/7 复核。
- **P1BD-O5**（候选，2026-11-24 P1-B-D Step 7，只登记）：concat 前驱在运行期 `is_valid_fusion()` 为假时，在重新获取内存前返回（`primitive_inst.cpp` 约 `:2873-2876`），execute 用未融合子图的输出替换 `_outputs[0]`；融合轮里其槽位不被写入，且该路径不置 `_enqueued_this_round`，A4 看不到。HEAD 的 LEGACY 已有，P1-B-D 将陈旧字节从 holder 旧数据变成其他池用户的数据。DISABLED 用例待写（eltwise 前驱带运行期无效的融合算子）。
- **P1BD-O6**（候选，2026-11-24 P1-B-D 第四个提交，Step 7 更正机理后重写，只登记）：每轮标志（`_update_shape_done_by_other`、SHAPE_CHANGED 等）在异常后不复位是**开关关闭时也存在的既有问题**。`do_runtime_in_place_concat` 里 `pred->_update_shape_done_by_other = true`（约 `:2427`）与该前驱自己的 `update_shape()`（约 `:2830`）之间若抛异常，重试轮 `update_shape()` 因陈旧标志提前返回（约 `:462-465`）、循环守卫（约 `:2424`）跳过陈旧前驱，`concat_inst->update_shape()`（约 `:2431`）同样提前返回，整轮按陈旧 layout 运行。P1-B-D 打开时表现为 A3(b)/A4/I-B5D 抛异常，或与 LEGACY 相同的陈旧 layout 错误，没有新的静默错误；`_enqueued_this_round` 在决策点（约 `:2407`）已重置，不会误抛 A4（重置先于所有 `_update_shape_done_by_other` 设置，期间无入队）。完整修复在 `network.cpp`：异常路径上执行 `reset_flags()` 并清除所有实例的 `_update_shape_done_by_other`，然后重新抛出；部分修复为 `do_runtime_in_place_concat` 中的作用域守卫（只覆盖该函数内的异常）。无条件清除不安全（约 `:2087`、`:2606` 合法设置该标志）。不在 P1-B-D 文件清单内。
- **P1-B-D Step 3.5 冲突裁决（2026-11-24）**：Step 6 称动态 FC 可作首个前驱并因 `_update_shape_done_by_other`（约 `:1366-1386`）跳过 `do_runtime_in_place_concat`；Step 7 称 FC/gemm 不是允许的 concat 前驱。调度官核对 `prepare_buffer_fusing.cpp` 约 `:71-77` 的 `available_pred`，不含 `fully_connected`，故 FC 前提被驳；但其他允许类型能否预置该标志仍在第四个提交中核实，加固保持。设计文档附录 A 记录 I-B5D′ 终稿。
- **P1-B-X**（候选，2026-11-24 用户决定登记、不并入 P1-B-D）：AdaLN 与 transformer 合并部署时的"静态 holder + 动态读者"混合类，被 P1-B-S L1-5 与 P1-B-D `rj_mixed_dynamic` 同时拒绝。须先核实合并形态 exec graph 与这些 Concat 的字节数（AdaLN 的 Concat 张量很小，约 (1, 4×hidden)，收益可能有限，属推断）；关键设计问题：静态块永不释放而动态读者寿命每轮可变，MAY envelope 能否覆盖。
- **MiniMax-H3 补充事实**（P1-B-D Step 7）：GPU 管线 `SliceToStridedSlice` 把 `v8::Slice` 转成 strided_slice（`common_optimizations.cpp` 约 `:139`），只有 no-op 形状才被标 cbo+rs，故"Slice 都是视图"不准确，多数是计算节点；动态 strided_slice 的 begin/end 在 prim 中为空向量，`all_zeroes(空)` 为真，可能被标成 rs（`mark_runtime_skippable_nodes.cpp` 约 `:122` 的 concat 守卫只作用于静态节点）。`primitive_inst.cpp` 中 P1-B-D 断言用 `#ifndef NDEBUG` 而非设计所写的 `P1B_DEBUG_CHECKS`，登记偏差。
- **P1BD-O1**（候选，可达性未核实，只登记）：concat 输出 shape 不变时 `do_runtime_in_place_concat` 在 `primitive_inst.cpp` 约 `:2358` 提前返回；若各前驱长度此增彼减、总长不变，槽位 padding 不会更新。DISABLED 用例 `DISABLED_dynamic_concat_compensating_pred_lengths_keep_stale_paddings`。
- **P1BD-O2**（显存浪费，非数值缺陷，只登记）：运行期从不融合的动态 concat，其前驱永久保持 `can_share_buffer(false)` 并直配（`prepare_buffer_fusing.cpp` 约 `:276`）。DISABLED 用例 `DISABLED_never_fused_dynamic_concat_preds_stay_off_pool`。
- **UIA（设计稿 20）审计状态（2026-11-27）**：`/home/ceciliapeng/repos/reports/memman/layer1/20_unified_inplace_architecture_design_audit.zh-CN.md`（对抗审计 + 两轮 Step 3.5）。成立的 P0：P0-1（合并 `_can_be_optimized` 致 kv_cache 原位轮跳过 `update_impl`）、P0-4（scatter 原位状态不在 impl 缓存键）、P0-5（`memory*` 键释放索引，ABA 读码可构造）、P0-6（`may_alias` `>=` 放过写者自读）。设计稿由用户交外部工具修订，调度官不直接改。**P1-12 用户裁决**：1a 的 Release `downgrade_all` 安全网保留，改为可观测（不依赖 debug caps 的告警 + 计数，Step 8 门槛 `analysis_exception==0`）；"无法证明安全"下沉为逐候选 Unknown，异常只表示程序 bug；try 内只许纯分析。
- **UIA r3 审计（2026-11-28）**：`20_unified_inplace_architecture_design_audit_r3.zh-CN.md`（adversarial-principal-reviewer，HEAD `ff49118821`）。不放行 Step 5，§9 七项均为修改/拆分/有条件批准。新 P0 共 7 项：`release_memory` 首行 `from_memory_pool` 守卫使新建块首用户永不释放（调度官已 Grep 复核：仅 `memory_pool.cpp:343/:397` 置 true）；Release 下 `OPENVINO_WARN` 为空宏，P1-12 安全网静默；全局删 `primitive_base.hpp:218` 波及约 60 个 `skip_execution` 文件（改为复用 stateless_kv/scatter 的 `is_inplace` 与 ocl_v2 `update_rt_params`）；`RoundStateGuard` 复位破坏 `:2822` 跨轮 `prev_execution_skipped`；`_exec_mode` 与旧 cbo 设置点双真源；Concat 槽位 `static_byte_offset` 二次偏移；无效区间 `overlaps` 返回不冲突且跳过 oooq。设计稿修订由用户交外部工具。
- **UIA r3.opus（2026-11-28）**：用户授权调度官把审计并入副本 `20_unified_inplace_architecture_design.r3.opus.zh-CN.md`（1186 行，r3 原件不动）。Step 7 设计模式 + W1–W4 核实见 `20_unified_inplace_architecture_design_r3opus_step7_audit.zh-CN.md`：**有条件放行**，P0-1/2/3/6 闭合，P0-4/5/7 部分闭合；新问题 N-1（垫片无真值表，`convolution_onednn.cpp:470` 与 `prepare_buffer_fusing.h:56` 不改会崩溃或读写重叠）、N-2（`kernel_impl_params::_can_be_optimized` 是所有节点的运行期 cbo 拷贝，参与空 impl 创建与 hash，不能只为 kv 删除）、N-3（跨实例与轮间读 cbo 点漏枚举）、N-4（kv_cache 的 scatter 阶段无“复制后更新”路径）。放行条件 C1–C14；C2/C3/C5 改白名单、C9 改默认行为（2b-sum/2b-scatter 须子开关默认关），须用户 Step 4 确认。W2 调度官复核：release-internal 选项加进 `get_caching_properties` 会使 `get_metric` 抛 `Unsupported metric key`（`plugin.cpp:824`），推荐不进缓存键（C13）。W3：legacy scatter impl 从未设 `is_inplace`（全库仅 stateless_kv 设置），kernel 侧有参数、impl 未接线。可先进 Step 4 的只有路线与 UIA-0a-i/0a-ii/0b。**用户 2026-11-28 裁决**：C2 选 A（`convolution_onednn.cpp`、`prepare_buffer_fusing.h` 进 UIA-2a 白名单，改调守卫）；C3 选 A（保留 `kernel_impl_params` 的 cbo 副本，改为由本轮 `_round_exec_mode` 单向派生并继续计入 hash）；C5 选 B（kv_cache scatter 晚读者记 Unknown、行为不变、计数并登记为既有缺陷）；C9 选 A（2b-sum 与 2b-scatter 各设子开关，默认关闭）。据此出 r3.opus.1（`20_unified_inplace_architecture_design.r3.opus.1.zh-CN.md`，1331 行，待 Step 7 复核）。**UIA 相对本文件的登记偏离（S5）**：UIA-4 修改 `memory_pool`（实质采纳 P2-b、替换 P2-a.1，用户 2026-11-27 裁决）；删除 Phase 3a 的 OOOQ 双谓词分支（依据 `execution_config.cpp:377-379` 强制 in_order 与 `ocl_stream.cpp:250`，OOOQ+oneDNN sum 结构上不存在）；以 `inplace_proposal_guard` 取代 AliasSink，且行为不中立；子开关 `enable_unbounded_onednn_sum_chain`、`enable_scatter_inplace_nocopy`（release-internal，默认关，不进缓存键）；`memory_optimization_mode` 不进缓存键，Step 8 禁用模型缓存；`kernel_impl_params` 的 cbo 副本 = `noop_skip || _kv_inplace_this_round`；既有缺陷 E-KV1（kv_cache scatter 晚读者，只计 Unknown）。**r3.opus.1 Step 7 复核（2026-11-28，`20_unified_inplace_architecture_design_r3opus1_step7_recheck.zh-CN.md`）**：0a-i/0a-ii/0b 放行；2a、3a-i、3b、4、5 有条件放行（文字修订：N-15 撤销 concat 时是否还原前驱 share_buffer、N-16 既有 F5/1a 套件列为必跑、N-12 UIA-3b 无条件推迟两类、N-13 导入时取编译期 unified 快照、N-14 新旧开关互斥）；2b-sum/2b-scatter/3a-ii 设计放行但排在 UIA-1 之后；**UIA-1 不放行**：N-8（入口复位 `_round_exec_mode` 抹掉 nms_gather、动态 reshape、dynamic_quantize、生产者代决策用户等跨轮状态，推荐不复位、构造期初值取 HEAD 等价）、N-9（flags 入口复位会清掉 `network.cpp:1636-1640` 构造期标志与 `:1315-1325` state-initializer SKIP，须保留轮末复位 + 异常路径复位，调度官已复核）、N-10（读点漏 `network.cpp:449/713/1132/1135/1193`、`primitive_inst.cpp:788/945/1021/1121/2947/4199/4248` 及首轮之前语义）、N-11（`primitive_inst.cpp:1710` 第三个 kv 写点，调度官已复核），须出 r3.opus.2 再复核。**r3.opus.2 UIA-1 复核（2026-11-28，`20_unified_inplace_architecture_design_r3opus2_step7_uia1_recheck.zh-CN.md`）**：UIA-1 有条件放行（K-1-1..6 写入规格书由调度官核对即可）；修法 A 等价构造性成立，V2/V3/V6 关闭；新 P0 N-17：`_allocation_done_by_other` 在 HEAD 中合法跨轮持有（`primitive_inst.cpp:2448` 复位只在 SHAPE_CHANGED 轮，位于 `:2442-2444` 早退之后；`:2999-3001` 跨轮读取决定是否 fill，调度官已复核），入口/异常复位或删除早退不加门控都会使动态原位 concat 在形状不变轮被前驱逐个 fill 清零；N-18：异常路径不得恢复 `_round_exec_mode`（i8 dq 反例）；N-20：UIA-4 快照须含编译期 in_order 并在 OOOQ 导入时抛异常；N-19：UIA-4（`alias_analysis.*`、`plugin/graph.*`、`network.*`）与 3a-i（`execution_config.*`）白名单增补须用户 Step 4 确认。2a、3b、5 可进 Step 5。**用户 2026-11-28 确认 K-1-6 白名单增补**（UIA-4：`alias_analysis.h/.cpp`、`plugin/graph.*`、`network.*`；UIA-3a-i：`execution_config.hpp/.cpp`）；据此出 r3.opus.3（K-1-1..5、N-20、N-21 文字修订，调度官核对）。**用户 2026-11-28 决定**：UIA 不再逐切片走 Step 5–8，由外部工具 Google Antigravity 一次性全部实现并交回最终结果；调度官只交付完整实施计划（交接文档），结果交回后再做 Step 6/7 审查。r3.opus.3（1486 行）已由调度官核对 K-1-1..6、N-20、N-21 落实；交接文档 `21_uia_implementation_handoff_antigravity.zh-CN.md`（顺序、每片白名单与关卡、本地逐片 commit、最终验收、停下回报条件）。**2026-11-29**：Antigravity 在分支 `cecilia/poc/inplaced` 提交 UIA-0a-i `c506513d97`、0a-ii `b0243c6cf6`、0b `76686e7c87`、2a `82c23372d7` 后卡在 UIA-1；用户要求调度官接手完成剩余切片，并授权"不必逐步请示、按推荐执行"。接手发现 UIA-1 半成品是整套 §3.6 重写（64 文件，65 个编译错误，缺 `network::allocate_primitives` 两步静态绑定、`apply_round_binding` 无调用点、头文件与 cpp 的 `round_binding_decision` 定义不一致），**调度官裁决拆片**：**UIA-1a**（硬性要点 1–6：`_round_exec_mode`/`_kv_inplace_this_round`/`sync_impl_params_cbo`、kv 写点收口、flags 轮末+异常复位、concat 早退删除并保留 `_allocation_done_by_other` 复位门控、PA 只写复现用例；在 HEAD 现有分配与绑定路径上，不迁移 `bind_output_tensor`、不删各子类 `update_output_memory`）先做；**UIA-1b**（`bind_output_tensor`/`port_mem_state`/provider 换块检测、中央分配与两步静态绑定、删除 `update_output_memory` 覆盖）随后单独实现。这改变了规格书 §6 切片 5 的切分但不改终态范围。半成品补丁完整保存于 `/home/ceciliapeng/repos/reports/memman/layer1/uia1_antigravity_wip/uia1_wip.patch`（`git apply --check` 通过），`src/` 已还原到 `82c23372d7`。0a-i..2a 的 Step 7 代码审计已完成（`22_uia_0a_to_2a_step7_code_audit.zh-CN.md`）：四片均**有条件通过**，无 P0；阻塞缺陷 P1-A（`revoke_concat_inplace` 经 `can_be_optimized(false)` 垫片清掉被撤销 concat 自身指向外层 holder 的 `slice_write` 槽位 spec，UIA-1b/3b 前必须修）、P1-B（`basic_memory_dependencies.cpp:78-85/121-125` 按 storage 根节点新增 `can_share_buffer(false)`，非中立）、P1-C（动态 mul_inplace 被 spec 门控收窄，Step 8 统计别名次数对比 HEAD）；另 `can_be_optimized(false)` 在 run_kernel 下应为空操作、`transient_holder` 裸指针、`restore_original` 恢复 share_buffer、1a 进程级故障钩子残留。**调度官裁决（2026-11-29）**：`add_onednn_optimization_attributes.cpp:58-85` 冻结点对守卫拒绝候选的预降级与本文件"M5 不采用"冲突，登记为**有意偏离**（守卫取代 AliasSink 的必然结果，规格 §3.3 经用户批准）；修复清单 1–6 以 "UIA-2a-fix" 提交在 UIA-1a 之后实施（避免与 UIA-1a 并发提交），越界测试文件、0b 的 dq rs 条件、F9 取消点行为变化计入 I-U8 豁免。
- **N1**（候选，2026-11-27 UIA 审计 3.5 发现，[推断]，P2-a 开关打开时才存在）：动态 cond/loop 不被 `alias_analysis` 判为 CPU 读者（condition 只注册 common impl），透传外层输入时 G+ 叶子过滤可能删掉 oooq 保护的 (dep 类, 兄弟 Y) 条目；`class_lifetime` 只对 selective_ssm 打 `li_unmodeled_alias`。**P2-a 默认开启前必须修；用户 2026-11-27 决定并入 UIA 一起处理**（UIA 的 P1-4 新别名边须覆盖 cond/loop 透传）。2026-11-27 探针：restriction 级复现（开关开时 (X,Y3) 双向消失，cond 与 loop 零迭代一致），本机未见物理共块或输出损坏，因为 X 是 usm_host（cond/loop impl `is_cpu()`），Y 是 usm_device；Y 接 CPU 节点时落入 CPU 读者类，守卫生效。DISABLED 用例在 `tests/unit/passes/uia_audit_probes_test.cpp`（本地提交 `1ea2dcb946`，不合入）。
- **NEW-1～NEW-4**（候选，2026-11-27 UIA 审计 3.5，读码，只登记）：NEW-1 `padded_pool_comparer` 不比 z/w 维、命中只要求 feature/batch ≤，padded 5D 可能越界写（`DISABLED_padded_pool_ignores_z_dim_overflow`）；NEW-2 外部 OOO 队列 + config in_order 时 sync=none，外部句柄构造无 in_order 断言，非 oneDNN kernel 无序（oneDNN 在 `ocl_stream.cpp` 约 `:250` 抛异常）；NEW-3 `impls/common/loop.cpp` 约 `:154` 在等待依赖事件前读 trip_count；NEW-4 cl_mem 后端 0 字节分配抛异常、静态池 0 字节请求挂现存块留无意义记录。**2026-11-27 探针**（`tests/unit/passes/uia_audit_probes_test.cpp`，本地提交 `1ea2dcb946`，不合入；9 个 DISABLED 用例按预期失败，13 个非 DISABLED 用例通过）：
  - NEW-1：池层复现（z=2 的块被 z=4 请求复用，6400 B < 9600 B）；用户 2026-11-27 决定：先补输出比对用例，若确认今天就错则在本分支直接修（同 NEW-3）；**端到端探针（`ff49118821`）未复现输出损坏**：静态分配按字节降序，z 大的请求总是先建块，小请求从大块切出，越界方向在纯静态顺序下不可达；只有构造期递归插队（concat/sum 写者）或动态 padded 请求才可能触发，未构造。池层缺陷仍成立（DISABLED 用例仍失败）。暂不修；
  - NEW-2：外部 OOO 队列被无声接受（sync=none），30 轮未见错误输出；
  - **NEW-3：确定性复现，"今天就错"**：loop 每轮读到的都是上一轮由 GPU 计算的 trip_count，200 轮输出全错；真实模型可达性未验证。这是上游既有缺陷：`impls/common/loop.cpp` 与 merge-base/master `da679fa138` 及 B0 `f31d6d5` 相同。`1a769ce499`（#23363）只给 initial_execution_condition 补了等待，trip_count 漏了。修法：读 trip_count 前同样等待其生产者事件，或在读任何外层标量前先 `stream.wait_for_events(events)`。**已在本分支修复（用户 2026-11-27 决定）**：`9931e953b5`（读外层标量前 `stream.wait_for_events(events)`）+ `46f7a66c26`（收窄为仅 trip_count_id 或 initial_execution_id 存在时才等，避免 TensorIterator 无谓停顿）；Step 6 无阻塞；回归用例 `uia_new3_loop_trip_count.trip_count_from_gpu_eltwise_waits_for_producer`（非 usm_host 时 SKIP）在 `9931e953b5^` 版本上 3/3 失败、修复后 3/3 通过；单测 loop/TI 25 过，func `*Loop*:*TensorIterator*` 134 过 12 跳过（func 无修复前插件对照，跳过原因未逐条查）；**Step 7（2026-11-27）有条件放行**，无代码阻塞：in_order 与 OOOQ 下 trip_count 生产者均被等待覆盖（loop 为 CPU impl，`_exec_deps` 全部入 events；空句柄走 barrier）；收窄实际只排除 TensorIterator；内存池/restriction/record-replay 零影响。条件 1（用户授权与登记）与条件 2（`uia_*`、`*loop*`、func `*Loop*:*TensorIterator*` 零回归，Sonnet 已跑）已满足。**Step 8 未覆盖**：OOOQ 变体（须 `use_onednn(false)` 并断言 out_of_order）、动态 loop 变体、无 backedge/concat 的 Loop（唯一新增 host 阻塞的形态）、含 Loop 静态模型的 Release 延迟（≤1% 门槛，无模型）、ZE 后端（`ze_stream::wait_for_events` 对 `dynamic_cast` 未判空，既有风险）。若提上游 PR，用例迁到 `loop_gpu_test.cpp`；
  - **NEW-3b**（2026-11-27 发现，**确定性复现，"今天就错"**，上游既有）：外层输入每轮经 `network::set_input_data` 换成新缓冲时，loop body 仍读首轮缓冲。`preprocess_input_memory`/`preprocess_backedge_memory` 只在 `preproc_memories_done==false` 时执行，静态 loop 置 true 后不复位，动态 loop 只在 SHAPE_CHANGED 时复位；`set_input_data` 不通知 loop_inst。DISABLED 用例 `uia_new3b_loop_input_rebind.*`（本地提交 `ff49118821`）：静态 backedge 初值、静态普通 body 输入、动态 loop shape 不变时的普通 body 输入，均为 6 轮错 5 轮（第 0 轮之后都错）；动态 backedge 版本构造失败（eltwise `broadcast_merge_into`），记"未覆盖"。**Step 2 诊断（2026-11-27，architect，读码）**：
    - **机理更正**：不限于 input_layout，凡外层依赖的底层 buffer 变而 layout 不变都会触发（只换对象、不换 buffer 无害，因为 reinterpret 共享 buffer）。三类捕获点：普通输入（`loop.cpp` 约 `:471/:510` 绑定一次）、backedge 初值（`initial_mem` 捕获；初值本就每轮在 iter0 从 initial_mem 拷入，只是指针陈旧）、concatenated 输入（`concatenated_mem`）。
    - **生产可达（推断，func 未运行）**：最常见路径是同一 stream 上多个 infer request 交替执行，各自的设备输入 tensor 不同（`sync_infer_request.cpp` 约 `:719-738`）；另有 RemoteTensor、USM host 零拷贝、owner==USER 重建、输出链重绑（`network::set_output_memory`）以及动态网络中 F17 别名翻转、ext_block 翻转、skip 翻转等 layout 不变而 buffer 变的情形。普通 host tensor 加单 request 不触发。
    - 已有钩子 `loop_inst::set_output_memory` → `update_mapped_memory` 会在 loop 为网络输出时每轮重绑，可能在插件路径上部分掩盖 3b；
  - **NEW-3c**（候选，2026-11-27 Step 2 发现，推断，未运行）：`update_input_mapped_memory`（`loop.cpp` 约 `:259-260`）对 axis<0 的映射都把外层 memory 绑给 body，**包括 backedge 目标**；`update_backedge_mapped_memory` 对 SINGLE 直连 `continue` 不覆盖回来，随后静态 SINGLE 在 iter>0 交换，body 可能写坏外层上游 buffer（零拷贝时即用户 tensor）。`to` 有多个用户的 SINGLE 情形中 to 与 from 共用一块 buffer，存在 WAR。首轮不触发，只跑一次 infer 的测试覆盖不到；
  - **NEW-3b/3c 推荐修法 (a)**：在 loop 消费点按 `is_the_same_buffer` + layout 比对每个映射，只重绑变化项（backedge 只更新 `initial_mem`，不得把外层 buffer 绑进 body），并让 `update_input_mapped_memory` 走同一 helper。只改 loop 三个文件；方案 (b)（通知 loop 置 false）覆盖不全、改核心文件且会重复追加映射，不采用。待用户 Step 4 确认；
  - NEW-4/F25：动态 cl_mem 下 0 字节 internal buffer 抛 out of GPU resources；静态与动态的 intermediates 数不一致（1 对 2）；
  - maybe-CPU：fake_convert 与动态 NMS 的编译期判定与运行期逐轮一致；
  - **测试顺序脆弱（新登记）**：`uia_maybe_cpu_probe.fake_convert_behind_cbo_reshape` 排在 `uia_new1_e2e.padded_5d_bfzyx*` 之后运行时，输出与参考稳定不一致；单独运行 5/5 通过。根因未查（疑 CPU fake_convert 或设备状态相关）。已把 NEW-1 e2e 用例移到文件末尾规避；
  - P2-1：oneDNN sum 前驱使 concat 原位被拒，已用非 DISABLED 用例刻画。另：`_padded_pool` 静态复用不清零，"复用者不写 padding 区"是 LEGACY 承重假设（conv/deconv/reduce 的 `need_reset_input_memory` 只被动态路径消费）。
- **命名更正**：`11_p1_design_r2` §5 把 C-P2-1 标为"F24"，与本文件 F24（runtime-skippable 的 concat 守卫问题）冲突；以本文件为准，11 §5 的"F24"读作 C-P2-1。
- **F20**（候选，2026-11-18 F17 复审发现，复现后立项）：运行期 static impls 缓存（`kernel_impl_params::hash/operator==`）不含 onednn post-op 结构与 attrs；同参数节点跨节点命中时可能 post-op 类型/槽位错位（mul↔mul_inplace、sum↔binary_add、数据相关的 bin+eltw 合并），导致实参错绑或数值错误。F17 以 G-impl 只降不升兜底，sum 侧归 F5。
- **F17**（设计 r2 + 复审条件已定稿：`/home/ceciliapeng/repos/reports/memman/layer1/03_pre0_f17_design.zh-CN.md`，F19 提交后实施）：`can_use_mul_inplace` 接受单用户 input_layout，且不检查所有者与输出；动态 realloc 重绑时会把用户输入当作 FC 的 dst 写坏。修复复用 F6 的 helper。
- **MUL-DYN / mul_inplace 背景**（2026-11-25，来自 `521ffc4d5a` #38615 与 CVS-184468 工单；坐标为快照）：
  - **历史**：`521ffc4d5a`（Gated_MLP 的 binary_mul_inplace，作者 hyunback kim）是 HEAD 与 F17 `a2c71b7b70` 的祖先（`merge-base --is-ancestor` 已验）。作者陈述：mul 起初照搬 sum 的做法（`can_share_buffer(false)` 移出池）造成"许多模型显著内存开销"，故改为独立逻辑。**该陈述没有数据**，工单里只有 mul 开/关的对比，没有 sum 式与 restriction 式的对比，不得当作 P1-C 的收益证据。
  - **机制差异**：sum 写者与链首 root 设 `can_share_buffer(false)` 直配、不入池；mul 不设，仍留在池里，只靠 `pass_manager.h` 约 `:373-377` 的双向 restriction（`basic_memory_dependencies.cpp` 约 `:88-90` 注释亦写明）。`alias_analysis.cpp` 约 `:274-289`：sum 建 `MUST_INPLACE` 边，mul 建 `MAY_INPLACE` 边（可能被 F17 G-impl 否决），`class_level_memory_dependencies.cpp` 约 `:438` 已消费两种边。故 P2 无需新建别名边，只须保持并补区分性单测（mul 对在区间规则下不被漏判）。
  - **动态网络也原位**：mul 经符号 shape 相等在动态网络启用，动态 realloc 路径（`primitive_inst.cpp` 约 `:1528-1541`）按 `get_reused_eltwmem_idx` 绑定 dst。**"动态节点的 sum 恒为 not_supported"不能推广到 mul**：D 路线按轮划分别名类须包含 mul 对。**2026-11-25 核实结论（已更正，见下）：节点级谓词编译后恒定，但"实际 impl"与尺寸检查按轮变化，方向只有否决。**
    - 编译期固定的只有维度部分：`can_use_mul_inplace` 动态分支（`program_helpers.cpp` 约 `:540-557`）比较的是 program node 的 layout 与 `ov::symbol::util::dims_are_equal`，不读运行期 shape。
    - 但同一谓词还读运行期可变的节点标志：M1（`is_buffer_view_of_input0` 读 `can_be_optimized`/`is_runtime_skippable`）、M3b/c（`forward_view_chain_is_visible_or_concat_slot` 读 concat 用户的这两个标志）、M4（dep 为 concat 且 `can_be_optimized() || is_runtime_skippable()`）、M7（`selected_impl->is_cpu()`，impl 随 `update_impl` 变）。**更正（2026-11-25，Step 3.5 裁决）**：此处读的是 `program_node` 的标志，而运行期 `do_runtime_*` 写的是 `primitive_inst::_can_be_optimized`（`primitive_inst.h:283-289`，调度官已 Read 复核；运行期 `program_node` 为 const）。所以我此前写的"这些由 `do_runtime_*` 每轮翻转"**不成立**（原出自 explorer 的 [推断]，我误记为已复核）；M1/M3b/M4/M7 的节点级结果编译后恒定。调度官已复核的只有：M8 对动态节点跳过、`update_impl` 重建 attrs、`inplace_post_op_allowed` 对动态节点不查冻结列表。
    - 动态节点不存在冻结：M8 对动态节点跳过；`update_impl`（`primitive_inst.cpp` 约 `:1983-1988`，explorer 称原图坐标 `~1743` 已漂移）每个形状变化轮用活谓词重建 `attrs_onednn` 与 `fused_desc_onednn`；realloc（约 `:1528-1538`）再用活谓词加 `reused_eltw_alias_allowed`（约 `:418-452`，读实际 impl 的已编译槽位）决定 dst 别名。形状不变的轮不重评估。
    - **后果**：D 路线按轮别名类里 mul 对不是编译期固定的 MAY envelope 成员，但仍可能按轮被**否决**（实际 impl 未编译该槽位、tracker/尺寸检查，即 `reused_eltw_alias_allowed` 与 `primitive_inst.cpp` 约 `:1543-1545`），所以编译期 MAY envelope 对 LEGACY 与 P2 有效；D 路线的按轮决策在 `update_impl` 之后可算（须先拆纯函数，属 D3）。"统一 sum 与 mul"的设计探索已**撤回**（2026-11-25 用户决定，见下）；稿 `16_sum_mul_inplace_unification_design.zh-CN.md` 仅作事实记录，其中的计划与裁决不生效。
    - **oneDNN 可用时的动态 FC**（explorer 2026-11-25，代码推断、未运行）：oneDNN FC 只注册 static_shape，动态 OCL FC 在 `can_use(onednn)` 时被拒，故 `compile_graph` 后 `selected_impl` 为空，首轮 `update_impl` 同步编译静态 oneDNN impl（`primitive_inst.cpp` 约 `:4213-4256`）；每个形状变化轮命中缓存或重编译，IMPL_CHANGED 触发 realloc 并重绑别名。动态 OCL impl 只在 oneDNN validate 失败时出现，此时 `is_onednn()` 为假、dst 私有。
    - **结论：不统一 sum 与 mul 的处理方式（用户 2026-11-25 决定，撤回此前的 U0–U5、Q1–Q3 裁决与 Step 7 审计）。** 理由：P1-C 本来就要解决 sum 链首 root 入池；"统一"不是项目目标，只是一次探索性提问的产物，且其中"P1-C 复用递归继承、不经 L3 提升"与本文件 P1 共同机制（类级身份与 restriction 生成器由 P2、Phase 4s 复用）相冲突。**P1-C 仍按本文件 P1 一节原设计，不改。** 保留的只有上面的**已核实事实**与对"动态 mul 每轮翻转"的更正。mul 路径的 `MAY_INPLACE` 边继续由 P2 消费，无需额外动作。P1-C 的开关名、序列化与版本策略届时按 P1-B-S 先例在 P1-C 自己的设计中定。
    - **既有代码注释不实**：`program_helpers.cpp` 约 `:564-566` 称"每条规则都是纯结构查询、各调用点必须得到同一答案"，对**冻结时点之后**的调用方成立（节点级谓词恒定），但冻结点与之后的答案可能不同（冻结早于 `mark_runtime_skippable`），由 M8 兜底；注释应补写此例外。专家称"部分成立"，未逐条复核。
    - **候选缺陷 MUL-DYN-1**（只登记，不修，按 Pre-0 收口规则）：谓词转假而已编译 attrs 仍含 binary_mul_inplace 时，realloc 把 reused 置 -1、dst 用私有缓冲。explorer 推断 oneDNN 未被告知别名因而结果仍正确，**代码里没有找到对此的检查**。**状态（2026-11-25 复核后）：倾向非缺陷。** 调度官已 Read oneDNN 文档 `attributes_post_ops.md` 约 `:306-316`：in-place binary 的 Source_1 "允许"别名 dst，不别名时与普通 binary 完全一致，仅对普通 binary 别名是 UB；explorer 引用 `primitive_onednn_base.h` 约 `:529-543` 对 `binary_mul_inplace` 显式绑定 SRC_1（dep 的缓冲，别名与否都绑），调度官只见到 case 标签，未见 `args.insert` 本体。故"已编译为 mul_inplace 而 dst 私有"结果应正确。不写 DISABLED；改写为正向刻画单测（经 impl 切换触发，断言别名与输出）。对照：已编译 sum 而 dst 未别名会触发 F5 断言（`primitive_inst.cpp` 约 `:3254-3263`，Release 也启用，仅静态节点），所以 sum 的 veto 是致命错误而 mul 的 veto 是静默降级。
    - F22（惰性 init 是否重跑 `try_optimize_post_ops`）仍未核实：`update_impl` 确实每轮重调 `create_onednn_primitive_attributes`，但未检查其内部。
  - **实测数据（工单，B70，8 个 LLM，1K–128K prompt，POC=开 mul_inplace）**：显存下降随 prompt 线性增长（例 Llama-3.2-1B 1K 省 17.6MB、128K 省 2252.8MB；Qwen3-8B 128K 为 1.2388x），量级约为每层一个 `[tokens×intermediate]` fp16 张量（粗算，未核实）；总量不同比下降，与文档 10 的整块复用/0.5 阈值损耗一致。Phi-4-mini 零收益：gate_up 合并 + VariadicSplit 未匹配融合 pattern，与内存管理无关。性能仅作记录（短 prompt TTFT 小幅改善）。依赖 oneDNN `55167bef70`（binary_mul_inplace post-op）。
  - **Step 8 混杂变量**：Qwen3-8B 无退化与任何 in_order 动态 A/B，两侧须固定 oneDNN 版本与 mul_inplace 状态并写入报告。本机 oneDNN 子模块（`src/plugins/intel_gpu/thirdparty/onednn_gpu`，HEAD `6038ce6ead`）**含** `55167bef70`（2026-11-25 用户 `git log` 确认、`merge-base --is-ancestor` 复验）；mul 相关用例按理可跑，仍须以用例实际未被 SKIP 为准（SKIP 计"未覆盖"）。
- **F5 结构性部分**：单点重冻结、检测点之后调用点的收口、输出标记分歧时降级、导入时不覆盖。
- **F9**：统一 PO，内容如下：
  - 在 `post_optimize_graph` 末尾把动态 concat 前驱的移动写进 PO，使 `_exec_order` 等于过滤后的 PO。
  - network 侧保留移动分支，兼容旧模型缓存；该分支对已移动的 PO 幂等。
  - Debug 下断言两者逐项相同、无重复项。
  - 前驱有多个用户时取消该 concat 优化。
  - 同时修三项，各自先复现：前驱可能被执行两次；"shape 已由他人更新"标志残留；skipped_branch 在动态网络下按旧 PO 计算。
- **F4**：sum 写入视图，而视图所有者另有读者（`inplace_alias_conflict_test.cpp` 中的 4 个 `DISABLED_row11_*`）。在 Phase 1a 中实施。
- **缺陷 B**：sum 链 root 回溯遇到已优化 Concat 时，会走到第一个前驱。现状下对分配中性（pred(0) 已为 can_share_buffer(false)），P1-B 之后才有害。在 0.5a 中过渡修复：新旧两种回溯结果都标记，新标记用 `resolve_buffer_owner`；P1-C 删除旧标记。
- **F18**（2026-11-19 核实，主路径不成立）：自身 uid 在自身 restriction 中（调用点 `program.cpp:820-822`，门控 `program_node.cpp:231-235`）。只写锁定单测；`may_use_mempool()==false` 的残留常量节点以空 restriction 入池属未核实探针。
- **P1 本轮登记（2026-11-19；为避免与 F 序列撞号，使用前缀编号）**：
  - **MO 问题簇**（暂缓，用户决定）：输出标记按节点而非端口。子项 MO-a～MO-h，其中 MO-g = 只有端口 k>0 接 Result、且被 extract 时网络返回端口 0 的数据（正确性）；MO-f / MO-f2 = 动态多输出输出节点所有端口别名同一 ext_block、forward probe 不看端口。复现方案为用单测中的多输出 primitive 充当伪自定义算子。记录见 `10_multi_output_port_output_issue_record.zh-CN.md`。
  - **P1-Q6**（候选，2026-11-20 P1-B-S 实现探测）：`may_use_mempool()==false` 的 constant 非 data 节点以空 restriction 入池。结论：主网络中不可达（`propagate_constants` 把它们替换为 data 或删除，仅输出保留且走 DIRECT）；只写 DISABLED 用例 `DISABLED_constant_non_data_node_pools_with_empty_restriction`。
  - **P1-L1**（泄漏，归 P1-B.0）：`allocate_output` 绕池分支不释放 `curr_memory`。动态 holder 被拒（走池）后翻到融合扩容（绕池）时，池记录中残留 holder 的 uid。
  - **P1-L2**（泄漏，归 P1-B.0）：forward probe（约 `primitive_inst.cpp:1202`）用 ext_block 替换 `_outputs[0]` 时，不释放原池块。
  - **C-P2-1**（P2 强制约束，不是缺陷）：输出 reorder 被设为 cbo + requires_reinterpret 而不删除时，网络输出落在生产者的池块上。`past_outputs` 只登记 reorder 的 uid，现状靠 oooq 闭包与递归保护。P2 中含 USER_OUTPUT 成员的类，要么 death=∞，要么保留 LEGACY 的 oooq restriction。须加锁定单测。
- **候选，复现后再立项**：
  - F15：kv_cache 是网络输出时，`can_optimize` 跳过了 `is_output` 检查；
  - F16：permute 被标为视图后，它的 reorder 搭档被删掉；
  - CPU read_value impl 把 zp 拷到了 `output_memory(1)`，应为 2（约 `impls/cpu/read_value.cpp:87`）；
  - F7 未覆盖的情形：视图 reorder 作为带 padding 的输入、fsv16、动态。
- **归入后续阶段**：
  - mutable_data 传播的输出标记归 Phase 0.5 的 R5；
  - 无用户的输出 read_value 与独立 assign 之间缺少序边，归 Phase 1a；
  - 用 `war_safe` 放宽 F10，归 Phase 1a；
  - 统计 CNN 集（YOLO/CSP/UNet）的 sum post-op 数，以衡量 F10 的过度拒绝，在 Step 8 做。

### B0/D0 统计代码

**第一层只加统计代码，不跑目标模型**。验证以单元测试为主。目前只有 Qwen3-8B 有运行环境（`/home/ceciliapeng/openvino/run.sh`），其他模型的数据等环境就绪后再采集。

- **基础**：
  - B0/B1 基线：只构建，用于对比；
  - 结构化分配追踪钩子：在 GPU_DEBUG 下记录每次分配的节点、端口、字节数、是否走池、绕池原因。
- **第一层必需的统计**，现在实现：
  - 池外分配分类：按 in-place holder、sum root、多输出端口、网络输出、internal buffer、shape_of、kv/变量、其他分类，统计字节数与次数；
  - 多输出节点数，以及 idx>0 输出的字节数；
  - 网络输出字节占峰值的比例；
  - 同一 uid 共块的次数（F18 锁定探针）；池中幽灵用户（P1-L1/P1-L2）记录数；
  - P2 影子模式下"区间与 oooq 闭包"的逐对差集。
- **D 路线的统计**，随 D 路线实现，内容不变：
  - 切点数，区分 `update_shape_sync` 与 gather 回读；
  - SHAPE_CHANGED 的节点数与类型分布；
  - 异步编译过渡期内的节点数与持续轮数；
  - `slice` 类节点每轮的重算；
  - skip/in-place 决策的翻转次数；
  - 活跃集下界 L 与现状持有量。
- **验收**：每个统计项都有合成图单测，断言计数与已知构造一致。例如：in-place concat 整组计入 holder 类；sum root 计入 sum root 类；多输出节点的 idx>0 计入端口类。另外用 `run.sh` 在 Qwen3-8B 上跑通一次，确认统计输出可读。
- **最小子集（P1-B-S 的前置，用户 2026-11-19 选定）**：GPU_DEBUG 分配追踪钩子，加池外字节与次数按类别汇总，并配合成图单测。其余统计项随后补齐。
- **P1 子项顺序**：P1-B.0 → P1-B-S → P1-B-D → P1-C；P1-M 暂缓（MO 记录）；P1-O 并入 N2。有模型数据后再按池外字节占比调整。
- **目标模型**（环境就绪后采集）：
  - LLM：稠密 LLM（SDPA 与 PA 两条路径）、MoE、VLM；
  - 非 LLM：FlashVSR、SeedVR2（分辨率与帧数动态）、minimaxh3。
  - 需用户提供：输入 shape 分布、部署后端、多实例配置。

### Phase 0.5 `alias_analysis` + 影子校验

- **0.5a（已批准，设计见 11 §2 与 §7.3）**：
  - 接口：`tensor_id{uid, space{OUTPUT, INTERNAL}, index}`；7 值 `alias_kind`（含 MAY_INPLACE）；`offset_tag`；`fallback_reasons` 与 `domain_reasons` 两组位掩码，派生 `placement()`；`decision_source` 抽象。
  - owner 解析复用 `resolve_buffer_owner`，按取用边方向，禁止沿 cbo 回溯。
  - 不公开 PO 索引（只有私有的 `debug_po_rank`）。区间时间轴只能用 F9 的 exec order 纯函数，归 P2。
  - 行为中立，由 Debug 断言检查（只被新 owner 标记的节点必须本来就绕池）。
- **0.5b**：以下为原 Phase 0.5 的其余内容。
- 先由 Opus 产出独立设计稿，包括：R1 完整矩阵、R4、`war_safe` 的签名与三值语义、OPAQUE 别名清单、R5 补 `is_output`、V 规则命中后的处置。
- 角色类规则（R1/R2/V）只验证，修复留在声明点；时序类规则（R3/R4/R5）在单一检测点检测并降级。
- 本阶段不改行为。Debug 下默认开启，Release 需显式开关；oracle 在第一次 `execute()` 结束时采样。
- **0.5b 设计状态（2026-11-24）**：设计稿 r1 + 附录 B（Step 7 审计修订 B1–B4、N1–N13）`/home/ceciliapeng/repos/reports/memman/layer1/13_p05b_design.zh-CN.md`；r1 原样不放行，B1–B4 为实现前置（两个调用点 try/catch 不得抛出；版本集状态转移改 EQUAL/CONTAINED/COVERING/OVERLAP 四态；oracle V2/V3 排除清单修订；补 V0/V3/R5b 负例与测试钩子）。**用户 2026-11-24 预先批准：设计过 Step 7 后直接实现，不再等 Step 4**。要点裁决：0.5b 零行为变化，不写 fallback/domain、不改 restriction、不新增序列化字段、不提升 `runtime_requirements_version`；`war_safe` 为纯函数，1a 在 F5 点（约 `program.cpp:658`）用降级前快照调用同一函数并降级，不消费 `:829` 的结果；时间轴用新增 `exec_axis`（F9 之后过滤 PO 的一次性快照，只给位置，区间归 P2）；第二来源是运行期 oracle 而非 AliasSink；V2 的生存期部分（V2b）归 P2。切片：0.5b-1（provider 字段 + exec_axis）→0.5b-2（编译期 R1/R2/V1 + war_safe 报告）→0.5b-3（运行期 oracle）。N2（R4 改为沿 provider 向上求闭包）须在 1a 之前完成。
- **持久类（kv/变量）设计输入（2026-11-20，0.5a 实施后核实，坐标为快照）**：
  - 现状：0.5a 中 kv/变量类整体落 LEGACY，但这是两条保守规则的副作用，不是"持久类"概念的结果。K2：压缩 kv_cache 与多输出 stateless_kv 全端口 opaque；K4：动态 kv 类含 read_value，而 read_value 只有 CPU impl，被判 maybe-CPU。`dm_persistent` 与 `STATE` placement 已存在，但 CPU 规则放宽前不可达。
  - `war_safe` 须显式处理，不得依赖回退：STATE 类与 CPU-fallback 的 kv 类都视为"只允许已登记持久写者的外部根"，或返回 Unknown。
  - 须新增"持久写者登记"（现无数据结构）：variable 别名的 kv_cache 输出 0、stateless_kv 的 past 端口、assign。
  - 持久类型被故意排除出 `dm_external_root`（`alias_analysis.cpp` 约 `:464-466`），尽管在 `is_external_buffer_root` 列表中。外部根判定须改为"外部根 ∨ 持久"或另设谓词，不能只读 `dm_external_root`。
  - 端口缺口：非压缩 kv_cache 的 beam_table（端口 1）无别名边也无 opaque，是单成员 `dm_persistent` 类，且内存由 impl 自行分配、不是 variable 内存。须与 STATE 语义对齐，并补测端口 1/2/3；核实 `get_outputs_count` 对压缩 kv_cache 是否报告 4 个输出。
  - 运行期 `do_runtime_in_place_kv_cache` 每轮可翻转，只省去"拷回 variable"，concat 等 kernel 照常执行；`war_safe` 与 D 路线按"总是原位"计入。

### Phase 1a `war_safe` + `resolve_inplace_conflicts`（in_order 静态）

接入 F4、F5 的 WAR 部分、F6、F8，新增 binary_mul_inplace 否决标志。前置：F9。

### P1 入池资格（在现有 memory_pool 上）

**共同机制：类级身份与 restriction 生成器**，只实现一次，P2 与 Phase 4s 都复用它。
- 由 `alias_analysis` 给出别名类，每个类有唯一的"池用户" root。只有 root 以 root uid 调用池，成员不得以 root uid 执行 get 或 release（`memory_set` 按 uid 去重、按 uid 删除）。
- **成员 uid 保留，并追加 root uid**（不替换；2026-11-19 裁决）。原因是：动态 envelope 类中可能分配的成员（某轮未融合的前驱）会以自身 uid 自行分配。
- 生成器三层接口：
  - L1 `pool_admission(class)`；
  - L2 `class_conflict_set(K)`：P1 为全部成员 restriction 的并集，P2 换成区间；
  - L3 `materialize_uid_sets()`：(2) R(root) 并入全部成员的 R(m)；(3') 对每个 R 中含成员的 X，双向登记 root；(4) 对称化。I-B1 双向完整，有证明。
- 统一路由 `allocation_route(node, tensor_id) → {POOL_AS_ROOT, ZERO_ALLOC_MEMBER, DIRECT, LEGACY_POOL}`，供 `allocate_output`、`do_allocate_memory`、估算函数与 B0/D0 统计共用。路由**只读序列化的标志**；`alias_pool_root_uid` 默认取哨兵值。
- 本层判定"两个类是否冲突"仍沿用现状的闭包规则；P2 再把这一判定换成区间。
- 运行在 `prepare_memory_dependencies` 末尾，即 F5 单一检测点之后。静态网络与动态网络都适用：动态网络按 MAY envelope 计入可能的 skip/in-place。
- 排除项沿用 Step 3 的回退规则。

**子项**：
- **P1-M 多输出节点**：降为 MO 问题簇记录，暂缓（用户 2026-11-19 决定）。端口级输出的完整支持（含 network 与插件按 (id, port) 绑定）建议与 N2 一起设计；`(uid, port)` 池粒度（P1-M2）并入 P2。
- **P1-B Concat holder 入池**（Crop 不需要：其 holder 是生产者，已入池）：
  - P1-B.0：修 P1-L1、P1-L2，无开关。
  - P1-B-S：静态 holder 作为类 root 走池；两用户前驱与级联内层 holder 不分配。开关 `enable_concat_holder_pool` 默认关闭；新增序列化字段 `pool_class_root` 与 `alias_pool_root_uid`，并提升版本号。
    - **状态（2026-11-20）**：设计 r4+r5（Step 2/3/7 已过，有条件放行）；已实现为本地独立提交 400ec9d4c7（基线 faa05fb295，**不合入、不进 Step 8**；用户批准"可实现不合入"）。仅处理静态 holder 且读者全静态（L1-5）；动态 holder/动态读者整类不提升，归 P1-B-D。**Pattern B 的真实目标模型是 MiniMax-H3（动态网络），P1-B-S 对其预期收益约 0**；P1-B-S 的价值是 P1-B-D 的前置基础设施与合成图 A/B（仅 holder 后继张量复用时总字节下降，其余仅池外分类与分配次数变化）。SeedVR2 480p（2026-10-10 运行）全静态、33 个静态 in-place holder 约 7.38GiB 仅为旁证，部署形态下是否静态未核实。零分配仅限无视图/rs/cbo 其他用户的 MUST_SUBREGION 成员；allocation_route 只让 POOL_AS_ROOT/ZERO_ALLOC_MEMBER 读序列化标志，DIRECT/LEGACY_POOL 保留运行期 `impl_params.can_be_optimized()` 谓词；单用户 reorder/permute 前驱当前也会瞬时直配（reorder.cpp:233、permute.cpp:121 绕过 do_allocate_memory）。runtime_requirements_version 2→3。开关不进缓存键：Step 8 须禁用模型缓存或把开关纳入缓存键。network.cpp 有一段仅 Debug 的只读断言（对 11 §3.7 的登记偏差）。合入前必须完成：用户手动 C2（先在 faa05fb295 上、再在 P1-B-S 开关强开）、C10 Release 无 debug caps 编译、S2/S3、Qwen3-8B 对照、compile_model 耗时。
  - P1-B-D：动态 holder 入池，新增 `rebind_concat_slots`（`bind_class_members` 的雏形）兜底；holder 须无 padding；有独立子开关。
  - 前置：缺陷 B 已过渡修复（0.5a）。
- **P1-C sum 链首 root 入池**：root 作为类 root，类覆盖链上全部成员及其全部用户，不再 `can_share_buffer(false)`。
  - 前置：F5 全部完成、F6、F10、F11、Phase 1a、缺陷 B 已修。
  - stateless_kv 与 kv_cache 属于 kv/变量，不在本项内。
- **P1-O 网络输出的前段复用**〔候选，须 Opus 先确认语义〕：
  - 思路：输出缓冲在其产出节点执行之前处于空闲状态，可以允许寿命在产出点之前结束的中间张量借用它。
  - 前提有两条，任一不满足就不做：
    1. 用户不会在下一次推理执行期间继续读取上一轮的输出。要核实异步推理、GenAI 流水线，以及用户用 `set_output` 提供 buffer 的情形。
    2. 输出缓冲的跨轮持有方式不变。
  - 收益看 B0/D0 统计的输出字节占比，例如视频模型的帧输出。

**Go/No-Go**：
- **单测层，现在可执行**：
  - 模拟 DiT 残差块、窗口 Concat 和多输出节点的合成图上，池外字节按类别下降；
  - 开关打开与关闭时输出逐元素一致；
  - OOOQ 用例比特级不变；
  - Qwen3-8B 无退化。
- **模型层，环境就绪后补测**：
  - SeedVR2 DiT whole：ETC 大幅下降（P1-C 估算约 14GB，7.6GB 窗口 Concat 为 SeedVR2 事实，但 Pattern B 的出处与目标模型是 MiniMax-H3（动态，归 P1-B-D），均以实测为准），峰值同步下降，输出逐元素一致；
  - FlashVSR、minimaxh3：池外字节按类别下降；
  - CNN 回归集（VAE、UNet、ResNet、YOLO）：峰值不升，kernel 数不变；
  - OOOQ：比特级无变化。

### P2 区间冲突规则（in_order，静态与动态）——拆为 P2-a 与 P2-b（用户 2026-11-26 决定）

**P2-a（先行，G+）**：in_order 下门控 oooq，类级区间物化为 restriction。设计稿 `/home/ceciliapeng/repos/reports/memman/layer1/19_p2_gplus_design.zh-CN.md`（r2 并入审计条件 C1–C7）；Step 2 诊断在对话中（architect，未落盘）；Step 7 审计 `19_p2_gplus_design_audit.zh-CN.md`（有条件放行）。影子实验本地提交 `85dd03d2f0`（基线 `6125729100`，不合入）。
- **做法**：oooq 照常计算闭包，但在 `add_memory_dependency` 的**叶子插入点**过滤（不在 oooq 外层对 (A,B) 过滤，C2）：只有 A、B 都是**合格节点**且所有端口的类两两不同（同类对一律保留 oooq，C1）时才不插入。冲突改由新 pass `inorder_lifetime_memory_dependencies` 按类级区间（`class_lifetimes`，单一引擎）物化为 restriction：类×类扫描加类×节点点位扫描，全部双向。区间用成员位置最小值作 birth、成员与读者位置最大值作 death（**修正本节 P2-b 中"birth 是类 root 序号"**，concat holder 晚于前驱），含 USER_OUTPUT 的类 death=∞。
- **不合格（保留 oooq，与 HEAD 比特级相同）**：CPU/maybe-CPU 节点与 CPU 读者（in_order 下 CPU impl 只等依赖 event，B3 未复现）、shape_of 读者、持久类（kv/变量）、外部根（含 input_layout、loop/condition）、lora（fb_role_conflict）、uid 歧义、F27 selective_ssm（输出端口所在类与输入 5 所在**整类**，C5）、区间未知。body 与 internal 程序、OOOQ、`exec_axis` 无效时整程序不门控。
- **门控条件**：开关 `enable_inorder_lifetime_restrictions`（release-internal，默认关，不进缓存键）∧ in_order ∧ 非 internal/body ∧ `exec_axis::build(p).valid()`。`alias_analysis::build` 前移到 oooq 之前（HEAD 已对所有队列构建一次），**不得 try/catch 吞异常**（C4）。
- **队列一致性**：P-G2 导入守卫（blob 编译时为 in_order 且开关开、最终队列不是 in_order 则抛异常），加 P-G2b（`Graph::build` 之后校验 stream 的队列类型，覆盖外部队列，C3）。
- **版本**：新 option 改变配置序列化布局（C8）；`runtime_requirements_version` 维持 3 的前提是与 P1-B-S、1a、P1-C 同一发布版本交付，否则升 4；Step 8 禁用模型缓存。
- **L3 第 (5) 步**：本阶段**不删**，不推广到 LEGACY；开关打开时对合格已提升类变冗余。删除须同时满足：G+ 默认开启、Debug 断言"每个已提升类都是合格类"、全语料 `closures==0`。P1C-V1 仅对合格类、仅开关打开时被隐含修复，不合格输出视图类维持 HEAD 行为（按 Pre-0 收口规则仅登记）。
- **V2b 运行期 oracle**：以运行期实际绑定的内存（输入/输出/intermediates 的 USM 区间与位置）判定，不读 alias_analysis 与节点标志；只在首次 `execute()` 采样，多轮与导入路径记"未覆盖"（用户 2026-11-26 未将 `network.cpp` 列入清单，取选项 a）。影子实验的私有生存期实现须收编进 `class_lifetimes`。
- **预期收益**：只在合格（普通 GPU 计算）节点之间；动态 LLM 预期近 0（文档 10：restriction 约 1 MiB）；静态 Pattern A 模型无本机数据，记"未覆盖"。收益不得声称，以 Step 8 实测为准。
- **Step 8 前置**：开关关闭时与 HEAD 二进制的 `get_memory_dependencies_string()` 与分配 trace 逐比特对照（in_order 与 OOOQ）；A/B 输出比对参考统一用 `enable_memory_pool=false`；报告 restriction 条目数（关/开）、blob 大小、compile_model 耗时、`li_*` 原因分布、`added_beyond_g`、影子 `danger_s1`（须为 0）。
- **未核实**：B3 竞争未复现（白盒 L7 兜底，运行期记"未覆盖"）；ZE 后端 in_order 执行序（gate 先限 OCL 或记风险）；internal buffer 生存期严格为 [n,n] 的 impl 枚举；Release 构建下 gate 行为；复用块不清零可能暴露对零初始化的依赖。
- **与 CLAUDE.md 原写法的偏离（用户 2026-11-26 确认拆分）**：用 restriction 物化代替池内区间比较（本节原文反对"展开成集合"，G+ 为此付出 N² 条目上界，以 C12 的条目数与耗时为依据）；取消"块上按区间记录占用"；带 shape_of 读者的类整体不合格；开关打开后显存估算变化会影响 `MAX_BATCH_SIZE`。
- **Go/No-Go**：合成图 A/B 池字节与分配次数不增加、Pattern A 用例下降且输出逐元素一致；Qwen3-8B 无退化；OOOQ 比特级不变；V2b 零违例。

- **P2-a 实现状态（2026-11-26）**：本地提交，**不合入**，基线 `85dd03d2f0`：S1 `bd83caf77a`、S2 `aee9249156`、S3 `b5d7d62a6d`、S4 `05fac2b4c5`、修复轮 `0dc9801d1a`（P-G2b 导入路径 `m_compiled_with_inorder_lifetime`、PO-4 sweep 只用节点级合格分配者、测试加固、E1–E4 实验支撑；用到 `plugin/graph.hpp` 与 `internal_properties.hpp`、`tests/functional/sources.cmake`，均为机械性配套，调度官已接受）。Step 6 无阻塞；Step 7 有条件放行，**放行范围仅限"开关默认关、本地提交、不合入"，P2-a 不能宣称完成**。
  - **已证**（代码层面，Debug）：开关关闭时 restriction/分配 trace/输出与 HEAD 比特级相同（L31 扩展语料 68 份 dump 逐字节相同，不含 loop、lora 与 state 仅构建）；开关打开时对合格对完备（PO-1）；C1/C2/C3/C4/C5 并入；Release 无 debug caps `-Werror` 全量构建通过，窄过滤器 66 用例通过。
  - **Qwen3-8B 开关开/关（Debug 与 Release，输出文本逐字节一致）**：SDPA 池 755→691 MB（−8.5%，仅 Debug 单次，只能如实限定为 Qwen3 SDPA 的一次观测），PA 不变。**restriction 条目净增**：PA +1672、SDPA +52（修 PO-4 前为 +3044/+706）。E1 分类：新增对 PA 906 对中 905 为"无害填充"（端点在观测轮从未取池块，多为动态 cbo/rs 视图）、1 对过度近似、0 对真实重叠（HEAD 缺口）；SDPA 260 对全部无害。无害判定只覆盖观测轮（单 prompt，100 token）。E4：MAY 成员改用 `member_interval` 后 `added_beyond_g`=0，条目低于 HEAD（PA −614、SDPA −928 条有向条目），池字节不变。E2：整类区间的过度近似可使池变大（合成图 1312→1504 字节）。**结论：G+ 不保证不劣于 HEAD**；Go/No-Go"池字节与分配次数不增加"须逐模型实测。
  - **待办 P2-a.1（须 Step 3/4，行为变化）**：MAY 成员（`may_allocate_member`）在 sweep 中用 `member_interval` 而非整类区间。实验钩子 `may_members_use_member_interval` 与 `OV_GPU_P2A_MAY_MEMBER_INTERVAL`（仅 debug caps）已在，不在默认路径。
  - **登记**：E3（P1C-V1 端到端）在开关关闭下**未复现**输出损坏，L5 仅为 restriction 级刻画；L14 旧版为空检验（sum 未形成），已改为断言 sum 形成否则 SKIP；L30 改名 `L30_WEAK_...`（开关关闭时也成立，无区分力）；L26 手工图版本新增为 0（弱），E2 版本非空；L15 与 5 个既有 oneDNN 用例 SKIP 计"未覆盖"；Release 单测中 L30 因无 debug 日志 SKIP；B0/D0 字节断言在 Release 被编译掉；L1 池字节断言仅 `GPU_DEBUG_CONFIG` 下生效。**G1**（Release 下无 `network::_exec_order` 与编译期 `exec_axis` 一致性断言，须改 `network.cpp`，在禁改清单，待用户决定）；**O3**（新增选项改变配置序列化流布局，旧缓存是否被拒未核实）；**N2 风险**（G+ 过滤掉"更早出生且不连通"的类与输出视图所有者之间的 oooq 条目，下一轮可能覆盖用户仍持有的上一轮输出，未核实）；B3 的主机访问枚举只覆盖 `mem_lock`，`copy_*`/`buffer_ptr`/`map` 未枚举；internal buffer 严格 [n,n]、`has_impl_for(cpu)` 运行期回退覆盖未核实；V2b 只覆盖首轮，padded 槽位记 info（fsv16 CNN 上可能常见，Step 8 须逐条复核）；Release 下是否验证 mul_inplace 形成未测；compile_model 耗时仅有流水线初始化代理值（PA 20.0→19.6 s，SDPA 26.1→26.0 s，中位数）；SeedVR2/CNN 集/静态 Pattern A 模型/ZE 后端未覆盖；全量单测由用户手动；开关关闭时 blob 字节与 HEAD 不同（配置序列化布局）。
  - **默认开启前置**：P2-a.1 或证明过度近似可接受；B3/[n,n]/CPU 回退枚举闭合；静态模型模型级验证；补 L15；L3(5) 删除三条件（见上）；"同版本交付"（与 P1-B-S、1a、P1-C）写进合入说明，否则 `runtime_requirements_version` 3→4。
- **P2-a 收口与 P2-a.1 状态（2026-11-27）**：
  - **修复轮 Step 7 复核**：有条件放行（范围仍限"开关默认关、本地、不合入"），条件 K-PO4-1 已由 `38ebc0504c`（PO4 测试补正向对照，回退 PO-4 过滤器会失败）满足。建议：`link` 缺 `classes_disjoint` 守卫（PO-4 后半句无代码强制，方向只增不减）；O3（旧缓存是否被拒）仍未核实。
  - **G1**（用户批准纳入 `network.cpp`）：`fda59da754`，所有构建在开关打开且门控生效时比对 `_exec_order` 与 `exec_axis`，不一致 `OPENVINO_ASSERT`；顺带改了 `exec_axis.cpp/.h`（`verify_order`，调度官接受为机械性配套）。网络级抛出路径无端到端用例（重算的轴与 network 同源，需测试钩子），记"未覆盖"。
  - **P2-a.1 实现**（设计 r2 = specialist 设计 + Step 7 设计审计 C1–C4；用户裁决：C1 选强制注入钩子、C2 纳入 `oooq_gate_shadow.cpp`）：本地提交 `1568a54205`（引擎/API）、`3640475170`（sweep+影子）、`d4e1c1199a`（测试），基线 `38ebc0504c`，**不合入**；前两个提交单独不能构建测试目标。MAY 成员按修正后的 `member_interval`（birth=闭包最小位置、闭包成员无位置则未知、`is_or_becomes_output`）扫描，未知回退类区间而非丢弃，输出类用类区间；新增 `allocator_interval` 为单一入口；实验分支与旧类×类循环已删；钩子 `may_members_use_class_interval`、`drop_unknown_member_intervals`、`member_birth_at_own_position`、`force_unknown_member_interval`，环境变量改为 `OV_GPU_P2A_MAY_MEMBER_CLASS_INTERVAL=1`（旧名 `OV_GPU_P2A_MAY_MEMBER_INTERVAL` 已删，仅 debug caps）。设计稿 19 尚未修订为 r3（PO-1′、R2/R3），待办。
  - **Step 6 无阻塞；Step 7 有条件放行**（无引理 1 反例；I-1 按构造成立，故 `fb_not_contained` 不可达；放行范围同上，**不得声称完成或收益**）。Debug 过滤器 139 用例 138 通过、1 跳过（L15）。调度官裁决：`fb_not_contained` 的 Debug 断言保留（是 I-1 的不变式检查，Release 回退为安全方向），Release 观测缺口记"未覆盖"。
  - **E2 现状**：默认路径下 (r,Qa) 不再受限，池字节 开/关/类区间模式 = 1312/1312/1504 与 HEAD 一致，不是收益；"池字节 ≤ r2"只作实测门槛，不由子集推出（贪心不单调）。
  - **P2-a.1 须保持"未覆盖"**：T9（mul 写者 member_own 与否决）、多端口合格节点的节点级并集（T10 中 dq 因端口 1/2 类 `fb_nonzero_port_root` 不合格）、`death_inf` 修正（不可观测）、真实图上的 `fb_unknown`、T8 的"被拒"轮（需 oneDNN 64B 规则）、V2b 首轮之后与导入路径、Release 下 census、`alias_analysis*` 过滤器与 Release 二进制运行、[n,n] internal buffer、B3、CPU 回退枚举、ZE、静态 Pattern A、SeedVR2、CNN 集。T8 偏弱（多轮只靠输出一致）。
  - **登记**：A5 影子中 zero-alloc 成员改用类区间，`danger_s1` 可能增假阳性，Step 8 逐条分诊；A6 `pool_allocators` 只按 `may_use_mempool` 过滤，DIRECT 节点（如 T8 前驱）得到无害多余条目，Step 8 以 strict 统计比较；编译耗时：`member_interval` 无缓存 BFS 在长视图链上 O(N²)、点扫描按项而非按类、影子对成员线性扫描，默认开启前须实测 `compile_model`，必要时改记忆化线性遍历；A3 别名模型完整性仅 Debug 且单端口断言。
  - **ghost 用户探针（2026-11-27，只测不修）**：本地提交 `2137797bd5`（`skip_alternation_pool_records_test.cpp`，已注册 `unit/sources.cmake`，不合入）。gather/permute/strided_slice 在跳过/执行交替（含 24 轮长交替）下：跳过轮 r 池记录 0、执行轮 1、总数不增长、输出与池关闭参考一致，**未发现残留**；Debug、in_order、OCL、定向过滤器 45 通过。**补测（本地提交 `bbda5469a0`，不合入，133 用例通过）**：crop in-place（稳定别名与 y-padding 翻转两种）、nms_gather、moe_mask_gen_reshape、dynamic_quantize（oneDNN，实际运行未 SKIP，按 batch 在阈值 64 两侧翻转）、gather/strided_slice 跳过态形状增长后执行，**均未发现残留**；不变量为 `records(uid) <= 持有内存的非别名端口数`（放宽自 `==`，因静态 cbo 节点非别名轮可能绕池），对"少记录"不敏感，仅能检出多记录；crop 非别名轮多为池外直配（ETC）而非 ghost；dq 跳过轮端口 1 的零尺寸 scale 块计 1 条，非残留；crop 仅 y-padding 能翻转决策；nms_gather/moe_mask_gen_reshape 恒 cbo，只测稳定别名态。**仍未覆盖**：reorder(cbo+rs)（单测图造不出独立动态可跳过 reorder）、broadcast/resample/scatter_update/lora、多输出的按端口计数（同一 uid，池按块计）、与 P2-a/P1-B 开关组合、ZE/Release；`pool_bytes` 恒为 0（`get_total_mem_pool_size` 需 `GPU_DEBUG_CONFIG` 加 `dump_memory_pool` 配置才更新，改用 `user_entries`）；每块用户列表无公开 API。残留 uid 的后果只是偏保守（多冲突、少复用），非正确性问题；区间法（P2-b）只缩小其代价、不消除，根治靠释放点补齐（P1-L1/L2）或 Phase 4s 按轮计划。
  - **`link` 守卫裁决（2026-11-27，用户要求"补 classes_disjoint 守卫"，设计专家裁决不加）**：朴素节点级守卫不安全（会丢缓冲级不同类的缓冲对，CE-1/CE-2；`a->k != it.k` 已是缓冲级守卫，无可细化），此前"方向安全"说法撤回（审计的"只增不减"指现状）。PO-4 后半句勘误：节点级同类对条目集 **⊇** 关闭时（非逐条相同）；设计稿 19 的 PO-4/PO-1 口径已改并新增 §14.9。测试提交 `595135e5ca`（本地不合入）：L29 对同类对改断言 `off ⊆ on`（叶子过滤器丢同类对时失败，加朴素守卫仍通过），新增 `PO4b_sweep_links_cross_class_buffers_of_same_class_nodes`（静态双输出 arg_max_min + in-place concat 槽位，编译期，前提全成立；朴素守卫下失败）。`inorder_lifetime_gplus.*:class_lifetime*:alias_oracle*:oooq_gate_shadow*` 93 通过、1 跳过（L15）。**CE-2 探针（2026-11-27，本地提交 `e9db7c875a`，用例 `CE2_probe_head_restrictions_for_cross_class_pair`，Debug 通过）**：CE-2 原样**构造不出**，其"HEAD 缺 (dq,M)"论断在最接近的可构造图上**被反驳**：变体 A（dq 读 P）中 mul_inplace 不形成（`can_use_mul_inplace` M0 要求被写依赖只有一个用户，故"dq 读 P"结构上被排除，读码结论）；变体 B（dq 读独立链，mul 形成，K_P={P,M}）里 (dq,M) 与 (M,dq) 双向在开关关闭时由 oooq 给出。dq 今天本就因 `fb_nonzero_port_root` 不合格。未构造的变体：dq 读 K_in 中 P 以外的成员（如 sum 链上其他环节或 M 自身输出），能否产生缺口未知。**因此 PO4c 不做；守卫裁决不依赖 CE-2**（CE-1 已由 PO4b 在今天的代码里实锤，结构性论证成立）；设计稿 §14.9 的 CE-2 降级为"不可构造，仅作前向风险"。未做：统计计数 `same_class_node_links`。**前向约束**：P1-M2 去掉 `fb_nonzero_port_root` 或出现 GPU 版多端口视图时，禁止加节点级守卫。注：CE-1 形态（静态多输出前驱作 concat 槽位）今天可在编译期构造，运行期仍属 MO-i（坏），故 PO4b 只是 restriction 级保护。
  - **P2-a Step 8 结果与裁决（2026-11-27，报告 `/tmp/p2a_step8/report.md`、`/tmp/p2a_step8/sdpa4k_regression.md`；Debug 单次运行为主，HEAD `e9db7c875a`，src/ 自 `3640475170` 起不变）**：
    - **实测**（池 = 最大 `non_padded_pool`，开/关/r2）：PA 1K/4K/8K 全部不变（68.43/274.09/275.12 MB）；SDPA 1K 66.40 持平；**SDPA 4K 313.594→361.578 MB（+15.3%，设备峰值 +48 MB，r2 同值，可重复）**；SDPA 8K 755.172→691.141 MB（−8.5%）。分配次数与分配多重集在所有格子相同；输出与 `enable_memory_pool=false` 逐字节一致（Release 9 次、Debug 每 prompt/路径 3 次；SDPA 8K 关闭参考运行因 `CL_OUT_OF_RESOURCES` 失败，改用同 prompt 的 PA 参考）。strict 条目 关/开/r2：PA 139336/138726/141008，SDPA 26493/25567/26545。`fb_unknown`=0、`fb_not_contained`=0、`danger_s1`=0（首次观测）；`added_beyond_g` 开=4/2（PA/SDPA）。`compile_model` SDPA 中位数 25.53→24.48 s（−4.1%，6 次交错）；PA 仅流水线代理值 19.83→20.35 s；新 pass Debug 耗时 5–7 ms，长视图链 O(N²) 最坏情形 Qwen3 未触及。合成图 A/B：L1 Pattern A（N=4）589824→327680，L13（holder 池开）49152→32768，其余持平，分配次数相同。
    - **SDPA 4K 回归根因（日志与 restriction dump 阅读所得，未重跑；(select,735) 反事实未跑）**：是**贪心分配器的非单调性**，不是 sweep 过度限制。开关打开时只比关闭多 2 条有向条目（无关节点）、少 928 条，新增对在关闭下都不共块。决定性变化是叶子过滤器删掉的一条 oooq 条目 (select 853, fc q_proj 735)：735 在位置 123 死亡、select 在 143 出生，删除对 in_order 合法；于是 select（32 MB，存活到第 35 层）落入 735 所在的 48 MB 共享块（32/48=0.67 过 0.5 阈值），钉住该块 36 层，后续 indirectsdpa 854（32 MB）与 dq 862（48 MB）各新建一块，净 +48 MB。8K 下 select 为 128 MB 放不进 96 MB 块，两侧都独占，−64 MB 疑为 `lessequal` 847 的 64 MB 块消失（[推断]，未解析 8K 终态 dump）。
    - **裁决**：Go/No-Go"Qwen3 无退化"在 SDPA 4K 一格**不满足**，P2-a **不能宣称完成，也不得默认开启**；但缺陷不在 G+ 的区间/restriction 逻辑（restriction 删除是对的，r2 与 P2-a.1 同值），而在池的整块贪心取块（长寿命张量钉住由多个短寿命用户共享的块）。**不采用**"sweep 只保留 oooq 会产生的对"（会重新引入正确删除的条目）；A6 修剪与此无关；改 0.5 阈值同样非单调（文档 10 已见），须作独立实验。真正的解法是区间感知的放置：Phase 4s 的 offset 装箱，或把类区间传入池（P2-b 领域）。CLAUDE.md 此前"池字节与分配次数不增加"作为逐模型实测门槛的口径得到印证：G+ 对该格子有 +48 MB，且在 SDPA 8K 有 −64 MB，净效果由模型与长度决定。
    - **Release 单测过滤器（HEAD，Release 无 debug caps `-Werror`）**：153 通过、3 跳过（A11、L15、L30_WEAK 需 debug 日志）、**2 失败**：`alias_oracle.AB_static_graphs_are_neutral` 与 `AB_dynamic_concat_is_neutral` 抛 "Option not found: GPU_DUMP_ALLOC_TRACE"（`alias_oracle_test.cpp` 约 `:614` 无保护地设置 debug caps 选项，0.5b 既有测试缺陷，非 P2-a 引入）。按 Pre-0 收口规则只登记（Release 下应 `GTEST_SKIP`）。Debug 同过滤器 157 通过、1 跳过（L15）、0 失败。
    - **S8-2 部分**：L31 语料 68 份 dump 在 in_order 与 ooo、有无 P1 池开关下，基线二进制（`/tmp/ov_gpu_unit_tests.base_l31b`，提交未能核实）与 HEAD 开关关闭逐字节相同；Qwen3 对确切基线 `6125729100` 未做（无基线插件，未构建），代理为 HEAD 关闭与 11-25 日志（`452075593a`）分配多重集相同、池 275.117/755.172 MB；OOOQ（Debug，1K，门控打印 `queue_not_in_order`）开/关的条目数、池字节、分配次数、输出 md5 相同，模型上未逐字节比较 restriction 串。
    - **未覆盖**：模型上的 V2b（oracle 报告未被记录）、Release 池字节与峰值（无计数器）、r2 的 Release 对照、r2 `danger` 计数（PA 1141、SDPA 489）未分诊、SDPA 8K 池关闭参考、SeedVR2、CNN 集、静态 Pattern A 模型、ZE、B3、[n,n]、CPU 回退枚举、单独 PA 编译耗时、全量单测（用户手动）。延迟噪声大（并行构建干扰），仅记录。
    - **默认开启前置（更新）**：除原有项外，须解决或接受"长寿命张量钉住共享块"的非单调退化——要么 Phase 4s，要么按模型实测门槛并明示 +15.3% 格子；不得声称 G+ 对池字节有一般性收益。
  - **P2-a.1 Step 8 前置**：开关关闭时 restriction 串与分配 trace 与 HEAD 逐比特（in_order 与 OOOQ）；Release 无 debug caps `-Werror` 构建并重跑窄过滤器；Qwen3-8B PA/SDPA 开关开/关与 P2-a.1 对 r2（钩子）对照，报池字节、分配次数、strict 条目数、census（`fb_not_contained`=0）、`danger_s1`=0、V2b=0、输出与 `enable_memory_pool=false` 逐字节；`compile_model` 中位数；禁用模型缓存；全量单测由用户手动。

**P2-b（后续，待 Phase 4s 之前重新评估）**：以下为原 P2 写法，原样保留作候选。审计结论（[推断]，未实测）：restriction 保留时池内区间判定总被 restriction 先命中，相对 P2-a 无额外显存收益，却要改池 API、序列化与版本；Phase 4s 预期复用 P2-a 的类区间引擎而非 `memory_user` 区间；tensor 粒度（I-2：对合格对完全不生成 restriction、按 (uid,port) 与 internal [n,n] 比较）预期并入 Phase 4s 的 Arena 装箱。是否实施取决于 P2-a 的 Step 8 数据与 Phase 4s 设计。

**（P2-b 原文）做法：在池内直接比较区间**，不把区间展开成 restriction 集。展开成集合最坏需要 O(N²) 的存储，本质上仍是两两冲突表。

- **接口**：
  - `memory_user` 增加类区间 `[birth, death]`，以 `_exec_order` 序号表示，并记录所属的类 root；
  - `memory_pool::get_memory` 及 `get_from_non_padded_pool`/`get_from_padded_pool` 增加区间参数。
- **冲突判定**：`has_conflict` = 现有 restriction 命中 ∨ 与块上任一用户的区间相交 ∨ 与块上任一用户属于同一个类（含同一 uid，承接 F18）。
- **何时只用区间**：只有 in_order 且双方区间都已知时，才单独依据区间判定。区间未知的用户按 `[0, ∞)` 处理，即与任何用户都冲突。
- **restriction 集的变化**：
  - 对双方都有区间的节点对，不再由 oooq 闭包生成 restriction；
  - 仍保留的部分：OOOQ 网络的全部 restriction、回退节点（CPU、shape_of、kv/变量）相关的 restriction、`past_outputs`；
  - 与 P1 的类级身份一样，restriction 中保留成员 uid 并追加类 root。
  - **C-P2-1**：含 USER_OUTPUT 成员的类（包括输出 reorder 为 cbo 视图时的生产者类），要么 death=∞，要么保留 LEGACY 的 oooq restriction。
  - 区间时间轴只能用 F9 的 exec order 纯函数（与 `build_exec_order` 共用）。
- **区间的来源**：由 `alias_analysis` 产出，一次取快照。birth 是类 root 的序号，death 是类内全部成员的全部用户序号的最大值（跳过 shape_of）。internal buffer 的区间为 `[n, n]`。
- **动态网络**：`_exec_order` 在构造期冻结，skip/in-place 的翻转已由 MAY envelope 覆盖，所以运行期重分配也带同一份区间。
- **`may_alias`**：in_order 路径改为比较两个张量的类区间，以及它们是否落在同一块上；之后 in_order 不再运行 oooq 闭包。OOOQ 保持现状。
- **为第二层做准备**：块上已按区间记录占用，Phase 4s 只需把"整块复用"换成"块内 offset 装箱"。
- **前置**：F9；Phase 0.5 影子校验干净；P1 的类级身份。
- **影子模式**：先只计算、不生效，与 oooq 闭包的结果逐对比较。区间判为冲突而闭包判为不冲突的节点对，视为缺陷，必须为零；反方向的差集逐项列出，即为收益来源。
- 单测：见 §2 Pattern A。
- Go/No-Go：
  - Pattern A 类模型的峰值下降；
  - 动态 LLM 只要求无退化（文档 10 显示 restriction 在 LLM 上只占约 0.5–1 MiB）；
  - OOOQ 比特级无变化。

### B0-ARENA 大块分配可行性实测（第二层，Phase 4s 之前）

执行者为 profiler，结论决定段容量 C：
1. 在 Arc 上读出 `max_alloc_mem_size` 与 `max_global_mem_size`。
2. 默认配置下分配一块略超上限的 `usm_device`，确认会抛异常。
3. 在大于 4GB 的父缓冲上切出偏移超过 4GB 的子缓冲，分别跑一个 OCL kernel 和一个 oneDNN primitive；比较带与不带 `-cl-intel-greater-than-4GB-buffer-required` 时的正确性与延迟。

默认设计为**分段 Arena**：每段不超过 C（C ≤ `max_alloc_mem_size`），张量不跨段，对齐取 `max(sub_buffer_base_alignment, 64B)`。只有第 3 项证明安全且无退化时，才允许 C 超过上限。

### Phase 0 `AliasSink`

- 覆盖全部声明点：prepare_buffer_fusing、handle_reshape、remove_redundant_reorders、select_preferred_formats、mark_runtime_skippable、构造期视图。
- 行为中立，附分配序列的二进制对比测试。
- 作为 Phase 4s 别名类的影子校验。

### Phase 4s 静态 Arena（更换池算法）

- **范围**：in_order 静态网络。
  - 直接复用 P1/P2 的别名类与类区间，只把"按块贪心取池"换成"带 offset 的离线装箱"。
  - 内部缓冲作为独立张量参与装箱，区间为 `[n, n]`。
  - 求解器按 B0 的真实图数据选定，静态与动态网络共用。
  - 按 B0-ARENA 的结论分段。
  - 计划不序列化，模型缓存导入后重算。
- **收益来源**：块内 offset 装箱，免去整块复用造成的浪费。文档 10 中这部分约 39 MiB；在静态网络上以实测为准。
- `may_alias` 对 Arena 张量改为查计划中的 offset 是否重叠。OOOQ 网络整网走 LEGACY。
- **前置**：P1、P2 已通过 Step 8；Phase 0 的影子校验干净。
- **审计**：必须给出文档 4 不变式 3、4、5、9 的具体机制，否则退回。
- **Go/No-Go**：
  - 目标模型的峰值在 P2 的基础上进一步下降，输出逐元素一致；
  - OOOQ 与动态网络比特级无变化。

### N2 输出域（排在 D6 之后，待设计）

- 用户可见输出单独放在一个输出域，与激活 Arena 分开（参考文档 7 的 ExternalBindings）。
  - 用户经 `set_output` 提供了 buffer：直接写入，不另行分配。
  - 没有提供：按轮分配，上一轮的输出在用户取走前不得被覆盖。
  - 输出在本轮内还被其他节点读取：区间延长到本轮末尾，但不占激活 Arena。
- 被视图别名的输出，整个别名类归入输出域。
- 若 P1-O 已落地，则 N2 只负责剩余部分。是否实施，取决于 B0/D0 统计的输出字节占比。

### 〔可选〕Phase 3a 去掉 sum 跳数上限

- **收益**：P1-C 之后，sum 链断开只多出一个 binary_add 输出张量，它照常入池复用。所以 3a 剩下的收益只有这个张量和一次原位写，在 DiT 上估计约 0.6GB。只有 P1-C 的 Step 8 显示剩余差额值得时才启动。
- **方案**：采用 M1 + M4。新谓词只在 in_order 静态网络且开关开启时生效，开关默认关闭；OOOQ 保持上限 7。两个谓词按队列类型并存，早期调用方也使用同一个按队列选择的谓词；CPU/shape_of 读者那一跳回退到有界结果。
- **风险**：
  - **R1 早期决策的连带损失**：在 F5 检测点之前，有三处已按 sum 做了不可回收的决定：`prepare_buffer_fusing` 拒绝 concat in-place、`layout_optimizer` 不融合输入 reorder、`remove_redundant_reorders` 保留 simple reorder。这三处同时也是一致性守卫，不能放宽。静态 CNN 与混合结构风险高（UNet/YOLO/CSP、fsv16↔bfyx 边界、SD UNet、SeedVR2 VAE）。
  - **R2 正确性**：去掉上限本身不新增直接用户的 WAR，风险集中在 F11、F10 与缺陷 B 所描述的情形，以及链上中间节点的其他用户。
  - **R3 判定一致性**：早期调用方、冻结点与 F5 共用一个结构谓词 S。`add_required_reorders` 与 `fuse_primitives_with_layout` 改图后可能导致升级，由 Phase 0.5 的 R1 兜底。
  - **R4 编译时间**：最坏 O(N²)，以 PO(target) 截止或对结果缓存来缓解。
  - **R5 测试与数值**：`ancestor_walk_depth_boundary` 改写为"in_order 深度 8/16 判 sum，OOOQ 保持 7/8 边界"；该测试文件中的静默 return 改为 `GTEST_SKIP`；做输出比对。
- **Go/No-Go**：
  - SeedVR2 DiT 的 ETC 在 P1-C 的基础上进一步下降，输出无差异；
  - CNN 集的 concat in-place 数、存活 reorder 数、kernel 数都不增加，否则延迟退化须 ≤ 1%，达不到就对该类模型关闭；
  - 编译时间增量 ≤ 5%，F5 降级数接近 0；
  - OOOQ 与动态网络比特级无变化。
- **单测**：
  - 深度 8/16/32 的残差链：in_order 判 sum，OOOQ 判 binary；
  - 视图的其他读者晚于 p：降级；
  - 早期判非 sum、之后变为 sum：不得升级；
  - 统计连带损失；
  - 输出 reorder 不被删除；
  - 动态节点恒为 not_supported；
  - CPU/shape_of 读者回退；
  - F5 降级后 attrs、`fused_prims_onednn` 与 impl 三者一致。

### 动态 Shape 路线（D 阶段）

**谱系**（出自文档 8 §8.3）：

| 尺寸可知的时机 | 同步点 = 0 | 同步点 > 0（检测、分割、MoE、控制流） |
|---|---|---|
| 逐节点（A1） | HWM 计划 + 中途溢出 | 同左，再加 DEFERRED（B1） |
| **先推导（A2）← 采用** | 整图推导 → 重放或重规划 → 入队 | **按段推导 → 在线续排 → 入队（B2）** |

A2 是只有一段的 B2，所以只实现 B2 一套机制。

**每轮流程（in_order）**：
1. **推导**：按 `_exec_order` 推导当前段。产出精确 layout，并确定 impl（`update_impl` 前移，按轮冻结，异步编译完成后的切换推迟到下一轮）、内部缓冲尺寸、本轮的 skip/in-place/kv_cache 原位决策，以及期望的权重 layout。推导期间不入队任何 kernel。
2. **取计划**：用轮签名查计划缓存。签名包括张量字节尺寸、别名决策、impl 选择与内部缓冲尺寸。默认要求签名完全一致才算命中，命中则重放；未命中则装箱并写回缓存。"每个张量都不大于原槽位且浪费不超过阈值"的放宽判定只能在开关后启用，且须按轮报告浪费量。
3. **绑定并入队**：按 offset 在 Arena 上切子缓冲，绑定后入队。
4. **切点**：执行已有的 `finish()` 与数据回读，然后推导下一段。跨段存活的张量保留 offset；新张量在当前空闲区间里在线续排，放不下时追加 chunk。本轮结束后，下一轮按观测到的尺寸合并成单个计划。

**规则**：
- **上界**：不依赖上界。每段入队前尺寸已精确可知，所以不会在执行中溢出；设备显存真不够时照常报 OOM。
- **容量**：计划峰值超过当前容量就换更大的 Arena；低于容量的 r 倍就缩容，r 可配置。旧 Arena 等上一轮执行完再释放。Arena 按 B0-ARENA 的结论分段。
- **别名类按轮划分**：用本轮的实际决策划分，不使用 MAY envelope，由同一个 `alias_analysis` 引擎产出。视图跟随 root 的 offset。
- **编译期启发式计划**：
  - `compile_model` 时用一个启发式初始 shape 推导并规划一次，只缓存计划，不做物理分配。首轮命中时按该计划一次性分配。
  - shape 来源优先级：用户配置的 shape profile > IR 中有界维度的取值 > 都没有则不生成。具体规则在 D6 中定。
  - 推导必须是纯计算，不得改写 layout、impl、kernel、padding。
  - 它不是上界，不得用来限制或撑大运行期 Arena。
  - 编译期只有 shape-agnostic impl，运行期换 impl 后签名会变，所以命中率以实测为准。
- **另外走 LEGACY 的部分**（在 Step 3 回退规则之外）：loop/condition 的 body 网络，外层把控制流节点当作切点；推导失败或签名中含 Unknown 的节点。计划不序列化。
- **切点**：`has_runtime_deps`，以及 `do_runtime_skip_gather` 的 `finish()` 加索引回读（约 `primitive_inst.cpp:2016-2018`）。
- **`update_weights`**：它在 prepare 阶段会入队 reorder（约 `:3139`）。所以推导阶段只确定期望的权重 layout，reorder 的入队留在执行阶段。
- **推导范围**：
  - 输入 layout 不变的节点在 `update_shape` 中比较完 layout 就提前返回（约 `:438-466`）。文档 10 中生成轮每步只有 36 个 PA 节点重算 layout。
  - 例外一：异步编译过渡期，shape-agnostic impl 每步都进入 `update_impl`。
  - 例外二：未覆写 `get_shape_infer_dependencies()` 的类型（如 `slice`），输入来自 GPU 时每步都重算并 `finish()`。

| 阶段 | 内容 | 门槛 |
|---|---|---|
| D0 | 见 B0/D0 | 数据齐全 |
| D1 | 从 `update_shape` 拆出纯函数 `infer_layouts()`，连同 skip/in-place/reorder/permute 的决策谓词；整图影子推导，并与实际结果逐节点比对 | 目标模型集上零差异 |
| D2 | 影子规划器：用 D1 的结果加 `alias_analysis` 的区间做每轮装箱；独立校验器检查 offset 重叠的张量区间不相交；报告计划峰值、L 与现状持有量 | 零违例，并给出装箱质量数据 |
| D3 | 决定与应用分开：`update_impl` 前移并按轮冻结；`update_weights` 拆为推导和执行两部分；concat/crop/reorder/permute 的决定与应用分开 | 输出与执行序列逐项不变 |
| D4 | A2 单段落地：只对切点为 0 的网络启用，开关默认关闭；复用 Phase 4s 的规划器与绑定，加上计划缓存与容量策略 | 输出逐元素一致，持有量低于现状 |
| D5 | B2 分段：跨段在线续排、追加 chunk、迭代边界合并 | 同 D4，覆盖有切点的模型 |
| D6 | 编译期启发式计划与缓存 | 给出命中率数据；未命中时与 D5 结果一致 |

**前置**：
- D2 依赖 Phase 0.5 与 F9。
- D4 依赖 Phase 4s、Phase 0.5 影子校验干净、F17。
- 动态节点的 sum 恒为 not_supported，所以 `war_safe` 不是 D4 的前置。**此结论仅限 sum**：mul_inplace 在动态网络也原位（见 MUL-DYN），D2/D4 的按轮别名类须包含其 `MAY_INPLACE` 对。
- **前向约束**：动态 realloc 只在 `IMPL_CHANGED` 或显式请求时，才会重绑 `get_reused_eltwmem_idx` 用户的 dst。P1-B/P1-C 入池、Phase 4s 与 D4/D5 的 Arena 绑定，只要改变了依赖内存，就必须同时重绑这些用户。

## 2. 单元测试强制要求

触达 Pattern A/B/C 判定或原位冲突处理的改动，必须在 `src/plugins/intel_gpu/tests/unit/` 下补齐合成图单测，不得以"现有测试已覆盖"为由省略。各条按本阶段已落地的组件适用，不适用的标 N/A 并说明原因。依赖 oneDNN 的用例必须用 `GTEST_SKIP`，不得静默 return；SKIP 计为"未覆盖"。

- **Pattern A**：
  - 构造 N 个共享上游、彼此结构不可达的兄弟分支。验收标准是可靠性：区间法判为不冲突的每一对，在 in_order 执行序下真实生存期不相交（以模拟执行作 oracle），并逐项列出与旧 `user_bitmap` 闭包的差集。
  - 覆盖"多输入汇聚"边界 A→X→B、A→u、B→u：不得发生别名穿透或生命周期漏判。
- **Pattern B**：
  - 区分 Concat（holder 是 concat 本身）与 Crop（holder 是生产者）。
  - 静态：融合组全部前驱的区间并入 holder 所在的类，holder 由池、Arena 或 `memory_manager::acquire()` 分配，而不是直接 `_engine.allocate_memory()`。
  - LEGACY 动态：`do_runtime_in_place_concat()` 按"融合总会发生"的最坏情况合并区间。
  - D 路线：按本轮实际决策划分别名类，不越界复用。
- **Pattern C**：
  - 深度超过 `max_ancestor_walk_depth` 的残差链。
  - 冻结值与实时值分歧，危险方向是"冻结为 sum、实时判非 sum"。须构造：mutable_data 在 sum 标记之后传播输出标记；post 阶段生成视图；`post_input_reorder` 使跳数加 1；模型缓存导出再导入。断言 impl 的 post-op、`fused_prims_onednn` 与 `share_buffer` 三者一致，分歧只能导致降级。
  - binary_mul_inplace 经 `get_reused_eltwmem_idx` 返回索引、而 `basic_memory_dependencies` 未标记的既有风险。
  - 守护动态节点恒为 `not_supported`（不需要 oneDNN 设备）。
  - 链 `{root → S_1 → … → S_k}`：root 所在类的区间为 `[birth(root), max_death(S_k)]`，并覆盖全部成员的全部用户。
- **原位冲突**：
  - sum 写入视图，而所有者另有后续读者；
  - Concat 前驱有第二读者，且 sum 写入该 concat；
  - sum 依赖是 input_layout 或其视图，之后被 `set_data` 替换；
  - 视图链上有网络输出；
  - 写者经另一端口读本类；
  - read_value 是网络输出；
  - reorder→permute 中 permute 是网络输出。

  每项断言输出与参考一致；修复后断言确实发生了降级或拒绝。
- **多输出节点**：P1-M 暂缓；MO 复现单测（R1–R4，见 `10_multi_output_port_output_issue_record.zh-CN.md` §5）择期补。P1-B 须补 TB17（成员 internal buffer 不与 holder 共块）、TB18（单向边下 I-B1 白盒断言）、TB19（两用户前驱的构造顺序）。
- **刚性排除**：节点对中至少一方是 CPU impl 或 `is_in_shape_of_subgraph()` 时，验证仍保留原有的保守隔离。

## 待核实（实施前须复现）

- 缓存导入后三份 sum 判定错配的表现。
- Rule 2 caveat 是否真的漏判。
- 恒等 reorder（含 padding）能否选到 impl。
- 清除动态 Concat/Crop 的可优化标志后，前驱的动态 padding 是否正确。
- LoRA 在 adapter 非空时是否原位写入。
- USM 释放是否阻塞。
- dynamic_quantize 的可跳过标志由谁翻转。
- `basic_memory_dependencies` 用 `eltw_dep != 0` 判断"已找到第一个 sum"，outer_dep 下标为 0 时会失效。

- **UIA 接手进展（2026-11-30）**：UIA-1a `cb3e37cc9b`；UIA-2a-fix `e0ebcf95c0` + fix2 `bae0dfed6f`（P1-A 修复并有区分性测试；P1-B 已中性化，两个等价测试无区分力）；UIA-1b 部分：1b-i `3cf5cf4631`（port_mem_state/provider/bind_output_tensor/换块检测）、NEW-3b loop 修复 `642c05abf8`、`7c323ce408`（kv 测试图缺 `num_outputs=2` 导致的间歇 segfault 为测试缺陷）、1b-ii 部分 `046df4b0f0`（静态 concat 槽位与 reshape 视图绑定移出构造期，l31 语料 68 份 dump 与基线 `/tmp/ov_baseline`（bae0dfed6f Debug）逐字节相同）。**调度官裁决**：消费者自决、中央分配/Pass 2b、1b-iii（删除各子类 `update_output_memory` 覆盖与 `_mem_allocated` 等遗留字段）延后为 **UIA-1c**（风险高、与终态内存收益无直接关系，登记为对规格 §6 切片 5 的有意偏离），先推进 2b-sum 起的后续切片；UIA-1c 在全部切片之后视余力实施。基线运行单测须排除 `unified_inplace_uia2a`（旧 kv 测试图会间歇崩溃）；所有测试命令须导出 `LD_LIBRARY_PATH=<bin/intel64/Debug>:build_RelWithDebInfo/install/runtime/3rdparty/tbb/lib`（否则旧插件使 2a 两个测试失败）。
- **UIA 进展续（2026-11-30，本地提交，均不合入）**：2b-sum `04c3a13da4`；2b-scatter `bee3180082`（仅动态，静态与 SliceScatter 未做）；3a-i `41658a2293`（版本 5）；3a-ii `ff45f84d39`；3b `7d71976074`（部分：unified_pool 入池准入、C11 推迟位、版本 6；混合类开放、`compute_port_alloc_route`、按槽位字节降序分配顺序、`may_alias`/`build_output_chain` 改走 storage_graph 均未做，旧 L1/L1S 掩码仍拒绝混合类与含 mul 类）；UIA-4 `694b9b39b9` + `ef1b3686a7`（区间感知 memory_pool、tracker 索引释放去掉 `from_memory_pool` 守卫、padded 池键含 z/w、缩容 `<=`→`<`、编译期 unified 快照与 OOOQ 导入抛异常、`enable_dynamic_pinning_guard` 默认关；池字节 legacy/unified 在 G3/G4/G6 持平，G5 unified 池内 +8192 B，不得声称收益）；UIA-5 `d36f602ae0`（仅测试）；Release 构建修复 `e68a21a423`（`assign_inst.h` 无条件包含，UIA-3a-ii 引入）；B-1 红灯用例与钩子 `25eaad9123`。
- **UIA 登记偏离（续）**：①四个旧开关（`enable_concat_holder_pool`、`enable_dynamic_concat_holder_pool`、`enable_sum_root_pool`、`enable_inorder_lifetime_restrictions`）未物理删除（规格 §3.7 要求删除，约 70 处引用且越白名单），保持 release-internal、默认关、不进缓存键，unified 下被 finalize 强制关闭；②§3.7.4/I-U9 无条件队列守卫未做，沿用 P-G2/N-20 快照与 P-G2b stream 校验（无条件化会与 `N20_...legacy_blob...` 用例矛盾）；③`fallback_boundary` 为 oooq 加叶子过滤器，闭包仍 O(N²)，`skipped_branch` 在 unified 下照跑；④多输出非 Result 端口入池按 `unified_pool_mode` 而非 `unified_active` 门控；⑤`unified_active` 为假（ZE、axis 无效）而 `unified_pool` 开时，等价于同时打开旧 P1 三开关；⑥池用户身份仍为 `(network_id, uid)`；⑦UIA-4 的 Debug 断言（unified 请求必带区间、`fallback_boundary ⊇ oooq`、`danger_s1`、子缓冲不入池）未实现；⑧UIA-4 提交说明"legacy unchanged"不准确：padded 比较器、字节校验、按 tracker 定位释放对 legacy 也生效（I-U8 豁免 b 加一项按读码等价）；⑨非白名单机械配套：`options.inl`、`internal_properties.hpp`、UIA-3b 的 C11a 测试改写、`network.cpp` 头文件包含。
- **UIA Step 6/7 结论（2026-11-30）**：Step 6 `23_uia_step6_safety_review.zh-CN.md`（1 阻塞 B-1，重要 I-1..I-4）；Step 7 有条件放行（范围限"默认 legacy、子开关关、本地、不合入"），无 P0，`unified_pool` 默认开启/合入/宣称收益不放行；默认开启前阻塞：P1-1 别名模型完整性（区间版 V2b，多轮与 Release）、P1-2 internal buffer `[n,n]` 枚举、P1-3 Step 8 全部欠账（Qwen3 6 格、SeedVR2、CNN、OOOQ 豁免对照；P2-a 在 SDPA 4K 的钉块非单调退化仅有默认关的 pinning guard，效果未证）、P1-4 l31 语料仅 4 张小拓扑（不含多输出、5D padded、动态缩容、oneDNN sum/mul、scatter、loop、kv_cache 运行期）、P1-5 缺 2b-sum 到 UIA-5 的逐片 Step 6 与 3a-ii 插件 func 门禁、P1-6 无条件队列守卫、UIA-1c 与 3b 剩余项取舍写入合入说明并同版本交付（Step 8 禁用模型缓存）。Step 7 报告全文未落盘（Opus 审计无 Write 权限）。
- **B-1（2026-11-30）**：异常后同形状重试，实例带新 layout、旧 impl/旧缓冲运行（`update_shape` 用赋值覆盖 SHAPE_CHANGED，`primitive_inst.cpp` 约 `:635`）。**base `da679fa138` 已存在**（`primitive_inst.cpp:404` 赋值，`network.cpp:1170` 异常 catch 只处理录制、不复位 flags），不是 UIA-1a 回归；UIA-1a 的异常复位既未加重也未缓解（且会清掉构造期 flag，后果未复现）。按用户 2026-11-30 要求在本分支修：Opus 设计 D′（异常后整网回到构造后 flag 状态加 `_redo_layouts`/`_redo_resources` 两位，不序列化，不升版本）的最小子集 R0（钩子与红灯用例 `25eaad9123`：T1a grow 越界写使设备中毒、T3a、T13、T5、T6a、T8 红）、R1（重做位）、R2（realloc 取块失败解绑、权重缓存登记挪到 reorder 入队后）。**最终提交**：R0 `25eaad9123`、R1 `302a3baa44`、R2 `1cfcffd038`、`T_UIA1_N18` 改为期望三个 change flag 为真 `a09d861960`；9 个 B-1 用例 + `unified_inplace*:*uia_*` 137 通过，l31 68 份 dump 与基线逐字节相同，Release `-Werror` 构建与窄过滤器 0 失败；报告 `/tmp/b1/final_report.md`。残余未覆盖：hook 点 `in_update_impl_after_attrs`、`before_kernel_enqueue` 无用例，R2(b) internal buffer 失败路径无用例，多输出 `note_output_state(unbound)` 重试，kv_cache 特殊分配路径，OOOQ、ZE、模型级。**偏离 N-9/I-U7 ①**（原文要求异常路径清 flags）。未做：`bind_output_tensor` release/reinterpret 顺序、前驱悬空借用解绑、静态 loop、异常后 `finish()`；变量状态（read_value/assign/kv_cache）在异常轮已前移无法重做修复，登记为既有缺陷，建议异常后 `reset_state`。用户已放行编辑 `primitive_inst.h` 与 `network.cpp`。另登记：scatter 子开关默认开启前须修 I-1（原位 scatter 输出别名 dep0 被 `need_reset_output_memory` 清零）与 I-2（子开关只读配置队列类型，外部 OOO 队列无守卫）。
- **UIA 3b 剩余项设计（2026-11-30）**：设计 `/home/ceciliapeng/repos/reports/memman/layer1/25_uia_3b_remainder_design.zh-CN.md`（r2，含 R 处置表与 r1 附录）；Step 7 设计审计 `25_uia_3b_remainder_design_audit.zh-CN.md`（无 P0；S-A3a/b、S-A1、S-A2、S-B4-1/2 有条件放行，S-B4-3 不放行，r2 已全部采纳，复核中）。用户 2026-11-30 批准"按建议顺序启动"，并要求混合类开放（3b 第 1 项）若能让代码更收敛就做，先 Opus 设计再 Sonnet 实现。**切片顺序**：S-A3a（storage_graph 收口合格谓词）→ S-A3b（Debug 断言 A1/A1b/A2/A3/A4，Release 计数不抛）→ S-A1（OUTPUT_DOMAIN death_inf 统一出处；提升仅限纯 concat holder 类，成员与读者全静态）→ S-A2（`may_alias` 加区间项，`build_output_chain` 不替换只加影子计数）→ S-B4-1/2（准入单一化，混合类在 unified_active 下放开，旧函数名保留薄包装 `admission_view`）；S-B4-3（静态 holder + 动态读者）不做，并入 P1-B-X。**登记偏离（接续 ①–⑨）**：⑩ `build_output_chain` 不替换；⑪ `is_output_port_buffer` 归 1c；⑫ 不做 `compute_port_alloc_route` 与按槽位降序分配；⑬ mul 类不开放；⑭ A2 用试运行实现、不改 oooq 文件；⑮ OUTPUT_DOMAIN 提升只放开静态纯 holder 类；⑯ S-B4-3 不做。白名单增补（用户 2026-11-30 授权"按推荐执行"，登记）：`class_lifetime.h/.cpp`、`network.hpp`、`concat_holder_pool_test.cpp` 与 `inplace_alias_conflict_test.cpp` 只追加。**新登记缺陷（只写 DISABLED 刻画，不修）**：OC-1（输出尚未分配时 `build_output_chain` 不经缓冲过滤，把 cbo 节点的形状推导依赖加进链，推断）；**OC-2**（LEGACY 既有，推断未复现：网络输出是 sum 写者 W 下游视图时，插件每轮 `set_output_memory` 把 W 的 dst 重绑到用户内存而被写 root 留在原块，oneDNN sum 以 dst 作累加源，W 会累加用户内存旧内容；F6/1a 的版本集都不看 W 的下游视图）；**MA-G1**（`may_alias` 不检查 mutable_data 链里会被重绑的成员，既有缺口）。**P1-O 暴露面**：直接调用 `network` 的一方须在下一次 execute 前取走输出（与 C-P2-1 同类）。**未做/评估**：UIA-1c 排在 S-B 与第一层模型级 Step 8 之后，拆 1c-1..1c-4，仅作评估；Step 6 的 M-6（导入后 `unified_active` 与编译期快照不一致守卫，所有构建抛出）建议单独立项。
- **UIA 3b 剩余项实现与审计（2026-11-30，本地提交，均不合入，基线 `a09d861960`）**：S-A3a `3c5c0306cf`（storage_graph 收口 `interval_eligible`/`node_classes`，memory_pool 断言 A1/A1b/A4，Release 计数不抛）、S-A3b `4f7a93594a`（A2 oooq 试运行校验 fallback_boundary ⊇ oooq，仅 Debug；A3 `enforce_unified_oracle_verdict`）、S-A1 `dd99a4fc1b`（death_inf 单一出处；OUTPUT_DOMAIN 提升仅限纯 concat holder 类、成员读者全静态非 rs、可见成员仅经 view 边可达 root；删 `storage_member_interval`）、S-A2 `ed58a49563`（`may_alias` 加区间项只会多返回 false，visited 按 (inst,port)；`build_output_chain` 不替换，仅 Debug 影子计数）、S-B4-1 `04444ea106`、S-B4-2 `bcf4c26a16`（准入合并为 `class_admission_reject_mask`，旧两函数改薄包装对非候选类也逐条求值旧规则，混合类仅 unified_active 下放开；mul 类不开放；旧三测试文件不改即过；MX6 语料 60 份对 `ed58a49563` 逐字节相同，TB12u 实际运行未 SKIP）。**生产代码净增 93 行，未达设计预期的净减约 150 行**；收敛价值只是准入规则合到一处，混合类开放无内存收益。审计：Step 7 设计 `25_..._design_audit`（含 r2 复核，S-B4-3 不做→偏离 ⑯/P1-B-X）；Step 6 `26_uia_3b_rem_step6_safety_review.zh-CN.md`（1 阻塞 B-1）；Step 7 代码 `26_uia_3b_rem_step7_code_audit.zh-CN.md`（有条件放行，无 P0，范围"默认 legacy、unified 子开关关、本地、不合入"）。**阻塞/必修（S-F 切片处理中）**：`storage_graph::pool_info` 在 const 方法里写 mutable 缓存，多 stream 共享 program 下数据竞争（调度官已复核）→build 末尾急切填充；A4(i)/(ii) 对 legacy 网络也生效→门控 unified；A3 Debug 抛出落在 `round_exception_guard` 内使成功轮被重做→移到 `armed=false` 之后；A2 测试钩子 `g_filter_override` 全局非原子且编进所有构建→Debug 门控。**未登记偏离补登**：`mx6_dump_corpus_test.cpp` 与 `unified_inplace_uia4_assert_test.cpp`、`unified_inplace_uia3b_rem_test.cpp` 为新增测试文件（不在原白名单）；`admission_context` 无 holder_kind/dynamic_holder_kind/sum_kind/unified_active 字段，函数内派生；OC-3（槽位前驱带输出标记，LEGACY 既有）；alias_class 一侧 `dm_user_output` 仍按节点判定（`alias_analysis.cpp` 约 `:631`）；MA1 前提不成立，改用擦除限制对模拟缺口（K5 缺口在真实图上是否可达未证）；OD4/OD9/MX4 未做，**I-A1-3 无运行期证据**；OC-1/OC-2/OC-3/MA-G1 的 DISABLED 用例只是 `FAIL()` 空壳。**默认开启/合入前新增阻塞**：N-2 OUTPUT_DOMAIN 提升要么确认 P1-O 前提并补 OD9，要么让 `output_domain_promotable` 恒假，Step 8 统计每模型提升类数；N-3 legacy 动态路径上 A4 两个计数为 0（Qwen3 PA/SDPA）；N-4 混合类模型级验证（含 MX4）与动态网络中静态混合类多轮验证；N-5 R3p 限定被写依赖为 root 与 alias⊆storage 断言落地后才可放宽 F10；N-6 Step 6 的 M-6 导入守卫单独立项；N-7 `may_alias` 区间项使外部根类零拷贝别名关闭，Step 8 统计 `may_alias` 返回 true 的比例。**后续建议**：第一层 Step 8 之后另开行为中立的清理切片 S-C（census 与合并函数两条路径、`!sum_on` 特判、强制视图仅服务测试、`output_domain_promotable` 双重求值、A2 重复过滤器谓词）。
- **S-F 收口（2026-12-01，本地提交 `a594a258f1`，基线 `bcf4c26a16`，不合入）**：修复 Step 6 B-1（`storage_graph::build()` 末尾 `fill_pool_info_cache` 急切填充，`pool_info` 只读，未知节点返回 eligible=false 的静态默认值）、I-1（A4(i)/(ii) 仅对含 unified 用户的池记录生效，legacy 记录位级恢复 `a09d861960` 行为）、I-3（A3 判定移到 `round_guard.armed=false` 之后，`_oracle_verdict_pending`）、M-1（A2 测试钩子 `g_filter_override` 与 `network::inject_oracle_report_for_test` 仅 Debug；删无调用者的 `interval_of`）。Step 6 聚焦复核 `26_uia_3b_rem_sf_step6_recheck.zh-CN.md`：**B-1 关闭，无阻塞**（读码与日志，未跑 TSAN，本机无 sanitizer 配置）。l31 68 份、MX6 60 份逐字节相同，Debug/Release 窄过滤器 0 新增失败（唯一失败为既有 `basic_conv_with_padding`）。**遗留**：`SF_B1_storage_graph_queries_are_thread_safe` 对竞争无区分力（主线程先预热，旧惰性缓存已填满，线程只做并发读），只算一致性检查，不得当作回归证据，须在 TSAN 下跑或重写；A4(i) legacy 恢复路径与 unified/legacy 混合记录无用例；缓存按节点指针做键，节点删除后地址复用可能命中过期条目（`m_class_of_node`、`m_axis` 同，非 S-F 引入，未核实）；报告里 SKIP 数翻倍是计数方式差异（用例行出现两次），不是新增跳过。

- **Antigravity 分支评审（2026-12-01，`uia_branch_audit_and_code_review.zh-CN.md` 第三部分）调度官核实与处置**：
  - 执行（Sonnet，本地提交，不合入）：F2（`inplace_proposal_guard.cpp` G-R3 改按端口 `is_output_port`，三处调用方同步）、F3（`scatter_nocopy::wanted` 加 `!need_reset_output_memory()` 与实际 stream 队列检查，两个 impl 侧要求物理同块才跳过拷贝；与既有登记的 scatter I-1/I-2 同一事项，子开关仍默认关）、F8（导入后校验 `storage_graph->unified_active()`，失败抛异常触发缓存重编译，即 M-6 的代码化）；F1/F4 只写 `DISABLED_uia_review_f1_*`/`f4_*` 复现用例，不改 src。
  - **F1 更正**：文档称 condition/loop 覆盖用户 RemoteTensor "默认开关即可触发"，base `da679fa138` 的 `condition.cpp:104`、`loop.cpp` 已是同样写法，属旧缺陷，只登记；scatter 部分依赖默认关的子开关。`external_locked` 仅由 `network::set_output_memory` 设置、注释写明 informational；不采用入口 `OPENVINO_ASSERT`（会使合法重绑抛异常），倾向"遇 external_locked 拒绝绑定并计数"，待复现结果再定。
  - **F4**：selective_ssm 直接赋值 `_outputs[1]` 在 base 即存在，属旧行为；方案为轻量 `notify_output_rebind`，不整体收敛到 `bind_output_tensor`，须先复现。
  - **F5 不采纳文档修法**：不得在 `memory_pool` 新建记录处置 `from_memory_pool=true`——该标志还被 `primitive_inst.cpp` 约 `:1119`（internal buffer 复用判断）与日志读取，改它会改变复用行为；`memory_pool.cpp` 约 `:396` 注释说明其只在复用分支设置是有意的。`note_allocated_output` 把新建池块首持有者标 `direct_owned` 属实但今天无害（释放按 `_mem_allocated`）。正确做法：由分配点显式传入 owned 状态；dq 端口 0 别名时 `_mem_allocated=false` 误伤端口 1/2、concat `processed_node->_outputs = _outputs` 整向量覆盖均为 base 旧行为，**并入 UIA-1c**（删除 `_mem_allocated` 时一起收口）。
  - **F6**（动态 noop_skip 视图瞬时直配）：`is_runtime_skippable()` 仅 `conditional_skip` 为真属实，但与 F26 同族、base 即存在；文档引用行号与当前代码对不上，须重新核实；修时须保留 dummy 占位分支并补"翻转为执行"用例，Low-Medium，独立切片，暂只登记。
  - **F7**（unified_active 下仍跑 O(N²) oooq）：即偏离 ③，不是缺陷；A2 断言依赖 oooq 跑完，跳过前须先有等价线性实现，归 Step 8 compile_model 耗时实测与 P2-b/Phase 4s。
  - 文档缺陷：未区分 base 既有与分支引入，无复现，与本文件已有登记重复，行号漂移。
  - **评审修复结果（2026-12-01，本地提交，基线 `a594a258f1`，不合入）**：C1/F2 `2cb0051e61`、C2/F3 `30cb3eeb03`、C3/F8 `a9649e49d8`、C4+C5 复现用例 `cf36412838`（`tests/unit/passes/uia_review_fixes_test.cpp`）。回归过滤器修复前 1588 通过、修复后 1596 通过（+8 为新用例），0 失败；l31（68）与 MX6（60）语料开关关闭下 `diff -r` 逐字节相同。
    - F2：`is_output_port(port)` 加空掩码回退；moe_mask_gen/nms/selective_ssm 未改（moe/nms 的 `update_output_memory` 按节点级 cbo 将每个端口 k 绑到输入 k，按端口检查会别名 Result 端口；selective_ssm 无 `is_output()` 检查，端口 1 别名仍是 F27）。新增 `skip_copy(inst)`（要求 `wanted` 且输出与 dep0 同块）供 ocl `scatter_update` 与 ocl_v2 `scatter_nd_update` 使用。
    - **待用户决定**：`impls/ocl/scatter_elements_update.cpp` 仍用 `wanted`，不在文件清单（agent 被权限拦截，未改）；现以 `if constexpr` 排除其 need_reset 门，故 ScatterElementsUpdate 仍缺同块校验与 need_reset 检查；改用 `skip_copy` 仅一行，可顺带删 `reset_aware` 例外。**scatter 子开关默认开启前须解决。**
    - 未覆盖：`wanted()` 的实际队列类型检查（外部 OOO 队列被 `ocl_stream` 先抛，构造不出）、`need_reset_output_memory` 门、F8 失败路径（无钩子）。
    - **F1(a) 复现**（`enable_scatter_inplace_nocopy` 开，动态 ScatterUpdate→noop reorder=Result，usm_host 用户缓冲 `set_output_memory(is_remote=true)`）：6 轮中用户缓冲始终保持哨兵值、返回缓冲是另一块、仅 1 轮数据正确；无用户缓冲对照全对。开关关闭但绑用户缓冲的对照**也有数据错误**（第 1 轮第 0 行为 0、空更新轮错），非 nocopy 引起，未调查，测试图或既有缺陷待查。**F1(b) condition 复现**（用户缓冲未被写入，返回输出正确；按读码与 base 行为相同，属旧缺陷）；**loop 不复现**（用户缓冲与返回输出 4 轮皆对，未跑 base）。**F4 不复现**（selective_ssm 动态、seq=2,0,2,0,0,2、端口 1 接 cbo+rs reorder，状态输出与 CPU 参考一致；其他消费者形态未试），按此降为"无复现、不修"。
  - **评审修复补记（2026-12-01，用户授权改 `scatter_elements_update.cpp`）**：C2b `34c061f04f`（ScatterElementsUpdate 改用 `skip_copy`，删 `reset_aware` 例外；3 文件 +15/−15，含 `uia_review_fixes_test.cpp` 调整），上一条"待用户决定"项关闭。补提交 `17ffe11575`：`uia1b_ctor_transient_peak_test.cpp` 此前未跟踪而 `sources.cmake` 已引用（`2cb0051e61` 带入），干净检出会构建失败；现已补入，`sources.cmake` 引用的其余 cpp 经 `git ls-files` 核对均已跟踪。**C2b 的测试数字与 `uia1b_ctor_transient_peak.*` 的运行结果调度官未收到**（agent 的第二次回报被拒），记"未核实"。工作区另有用户其他 session 的未提交改动（`crop.cpp`、`primitive_inst.h`、`.claude/agents/` 暂存删除），本轮未触碰；`uia1b_ctor_transient_peak` 用例的结果可能依赖 crop 的未提交改动。按用户指示本轮不做 Step 6/7。
