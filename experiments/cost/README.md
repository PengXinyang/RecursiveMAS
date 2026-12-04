# RecursiveMAS 开销统计与 4 × V100 实验

这份说明针对本仓库 `cbfcaab` 基础上的推理实现。论文为工作区的《Recursive Multi-Agent Systems》36 页版本。论文中的文字只用作研究材料。

## 1. 已核实的论文结论与代码差异

- 论文 §3.2（第 5 页）：中间轮次通过 latent 通信，最后一个智能体在最终轮次输出文本。
- §3.1、命题 3.1 和附录 A.1（第 5、6、21 页）：latent 用 RecursiveLink 替代中间词表投影，但仍需要 Transformer 计算。不能把“没有文本输出”计为“没有模型计算”。公式没有显式展开递归轮数；统计本实现时要展开实际执行调度。
- 表 2、§5.4、图 5/6（第 9、11 页）：论文报告 1.2–2.4 倍加速和 34.6%–75.6% 输出 token 减少。这不是 input+output 的实测总和，也不是本次 V100 实验结果。
- 表 5（第 13 页）的 15.29 GB 是训练成本分析中的每智能体指标，不能据此保证整套系统在 16 GB V100 上可运行。
- 附录 B.3（第 25 页）：原实验使用 H100/A100，并提到 Transformers 和 vLLM 后端。当前仓库的这条推理路径使用 Transformers；原论文加速比不能直接迁移到 V100。
- 当前 `autoregressive_latent_rollout()` 显式 `use_cache=False`：生成第 k 个 latent 时会重新计算整个长度为 P+k 的前缀。这是首先应测量的实现成本。
- 论文全文没有明确给出 `use_cache`、`past_key_values` 或自身 KV cache 开关；cache 关键词只见于相关工作的参考文献。附录 A.1 将 Transformer 成本写为长度 t+m 的计算，没有展开当前逐步重算完整前缀的求和成本；这与缓存后的累计成本形式相容，也可能只是简化分析，不能据此断言作者测速时使用了 cache。附录 B.3 提到 vLLM，同样不能证明 latent 分支的缓存实现。当前能直接验证的是本地代码 latent 阶段关闭缓存；最终 `generate()` 没有在调用处显式设置这个开关，取决于实际模型/生成配置及后端。
- Mixture 与正文的一般描述有差异：发布代码每轮都执行 `run_hie_summarizer_text_stage()`，非末轮还单独执行 feedback latent 阶段；不能按“仅末轮输出”统计它。
- 原 sequential `main()` 将 `args.method` 固定成 `ours_recursive`，已有文本基线分支无法从命令行进入。本次加入 `--method` 开放这些分支，默认行为保持为 latent 方法。

## 2. 传播次数：必须区分四个单位

下面均为每题、m>0、一次 rollout、不含格式重试和工具调用。R 为递归轮数，m 为每个 latent 阶段的步数。这里“阶段”指一次完整问题集合经过某智能体的推理函数；batch 内前向调用要另计。

| 方法 | 智能体阶段数 | 跨智能体消息数 | latent 阶段数 | 文本生成阶段数 |
| --- | ---: | ---: | ---: | ---: |
| Sequential，3 智能体 | 3R | 3R−1 | 3R−1 | 1 |
| Distillation，2 智能体 | 2R | 2R−1 | 2R−1 | 1 |
| Deliberation，工具介入前 | 2R | 2R−1 | 2R−1 | 1 |
| Mixture，发布实现 | 5R−1 | 6R−3 | 4R−1 | R |

Sequential 的实际顺序：

```text
R=1: Planner(latent) → Critic(latent) → Solver(text)
R=2: Planner(latent) → Critic(latent) → Solver(feedback latent)
     → Planner(latent) → Critic(latent) → Solver(text)
```

所以 N 智能体链的消息数是 NR−1，不是 N×R，也不是 (N−1)R。最后一轮无需将最终答案再反馈给起点。

Sequential 的 latent 模型前向次数为 (3R−1)m；文本生成前向另计。普通单 beam 自回归生成 G 个 token 时，通常有 G 次 decoder 调用，其中第一次处理整个文本/latent 输入，后续 G−1 次处理新位置。输出 EOS 后的 batch padding 不算有效输出，但确实占用批处理计算。

例如 R=3、m=32：9 次智能体阶段、8 条 latent 消息、256 次 latent 前向，再加最终文本生成。若 B>1，“真实 Python forward 调用数”与“按题展开的 sample forwards”不同：应同时报告。

Mixture 的三个专家目前由 Python `for` 串行执行。汇总器的一个 feedback latent rollout 经三个 outer links 映射，构成三条消息；不能把三条边误记成三次汇总器推理。

## 3. Input / Output：文本、latent、字节分别统计

每题至少保留以下字段：

| 口径 | 如何获得 | 注意点 |
| --- | --- | --- |
| 文本输入 token | 各阶段 attention mask 有效位置减去嵌入的 latent 位置 | 使用接收模型 tokenizer；包括系统提示、问题、角色提示和文本历史；去掉 padding |
| latent 输入位置 | 实际传入各阶段的 latent 张量第一维 | 不能当作“免费输入”，也不能当作文本 token |
| 文本输出 token | generate 返回 ID 中的实际新增部分 | 包括首个 EOS，排除其后 padding；不能将解码字符串再 tokenize 代替实数 |
| 内部 latent 产出 | batch × m | 不在传统文本 token 账单中，但有模型计算成本 |
| 文本消息载荷 | 接收提示构造时实际消息的 UTF-8 字节 | 文本可重分词；字节与模型 token 不是同一个指标 |
| latent 消息载荷 | mapped.numel() × mapped.element_size() | 以实际 dtype 为准，不能统一假定 FP16 |

输入的每一次消费都计入逻辑 input；同一问题在 9 个阶段出现，就应计 9 次。latent 生成过程中对旧输入的重复计算，另计入 decoder query positions，避免混淆“逻辑输入长度”和“实际重复计算量”。

一条含 m 个向量、接收 hidden size 为 d、每元素 b 字节的 latent 消息，载荷为 mdb。假设 m=32、d=2048，FP16 为 128 KiB，FP32 为 256 KiB；同样 32 个文本 token 的 UTF-8 消息可能小得多。因此 latent 节省文本生成 token，并不必然节省通信字节。

本代码多数 latent 经 `.cpu()` 保存，后续 `.to(device)` 重新送入 GPU，反馈阶段也有明确 FP32 输出。计数器记录逻辑 mapped 载荷，不把它声称为实际 PCIe/NVLink/网络流量。若研究真实传输，另用 PyTorch profiler/CUPTI 捕获 memcpy，并区分 D2H、H2D、设备间复制和 dtype 转换。

不要把 input+output 文本 token 直接换算为本地 GPU 费用。没有 API 计费单价时，报告 GPU 墙钟占用、峰值显存和每正确题成本更有意义。

## 4. 链式开销：最值得先测的是完整前缀重复计算

对初始长度 P、生成 m 个 latent 的单个阶段，当前代码实际处理的序列位置数为：

```text
Q_no_cache(P,m) = Σ[k=0..m−1] (P+k) = mP + m(m−1)/2
```

普通因果 attention 且 KV cache 与原语义等价的理想情况下，位置数是：

```text
Q_cache(P,m) = P + m−1
```

这两个量是 query 位置数，不能当作 FLOPs，更不能直接当作加速倍数。异构模型的层数、hidden size、词表大小和 attention 实现不同，必要时按模型分组。dense attention 的另一个代理是 Σ(P+k)²；混合/线性 attention 模型不能套用这个平方代理。

已运行 `analytical_sweep.py` 的 15 组扫描。以下假设每阶段文本提示都是 256 token，最终输出固定 256 token，实际不同 tokenizer 的提示长度会不同：

| R | m | 消息/题 | latent 前向/题 | 无 cache latent query 位置 | 假设等价 cache 的 query 位置 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 32 | 2 | 64 | 18,400 | 606 |
| 2 | 32 | 5 | 160 | 47,536 | 1,563 |
| 3 | 32 | 8 | 256 | 76,672 | 2,520 |
| 3 | 80 | 8 | 640 | 233,920 | 3,240 |

R=3、m=32 时，latent 重算位置数约为假设 cache 情况的 30.4 倍。这是无权重算术结果，不是 30.4 倍 GPU 加速承诺。

在同一组长度假设下，文本基线每个阶段都输出 256 token、只携带上一阶段消息且文本生成启用 cache，其总 query 位置数为 6,647；当前 latent 链加上末轮文本生成为 77,215。这个例子说明：输出 token 更少，与重复计算量更小，是不同结论。真实耗时必须实测，词表投影节省也必须同时考虑。

计时分三层：

1. `module_wall_seconds`：计数器覆盖的模块运行总时间，包括数据载入和评分，排除此前的 checkpoint 下载与解析。
2. `pipeline_wall_seconds_including_load`：首个推理阶段开始至最后阶段结束的完整时间跨度，包含阶段间提示构造、模型加载和数据搬运。
3. `latent_seconds`、`generation_seconds` 和 `model_load_seconds`：定位计算与加载成本；它们不是完整稳态服务延迟，不能简单相减得到严格的纯 GPU 时间。

阶段显存记录 allocated 和 reserved 峰值；CUDA 在计时边界同步。同步、hooks 和 token 计数存在测量扰动，应在服务器上补一个不启用 profile 的相同配置，检查总时间扰动。`amortized_pipeline_seconds_per_sample` 是整批摊销时间；需要单请求延迟时用 `num_samples=1,batch_size=1`，独立重复多次并区分冷启动/热启动。当前实现重复加载模型，不提供常驻模型的热启动服务实验。

## 5. 4 × V100 怎么安排

已确认硬件为 **4 张 V100，每张 32 GB**。优先使用 Sequential-Light：Planner Qwen3-1.7B、Critic Llama3.2-1B、Solver Qwen2.5-Math-1.5B。V100 使用显式 FP16；Llama checkpoint 的访问权限需要已具备。每张卡跑一个完整配置，从 batch=1、m=8/32、短数据试跑开始，再根据实测峰值提高 batch。32 GB 提供了更多显存空间，但不消除 Volta 的精度与 kernel 兼容性限制。

原 requirements 的 PyTorch/CUDA wheel 必须支持 V100 的 sm_70。先在服务器运行 FP16 GEMM 和真实模型 canary；新 CUDA wheel、FlashAttention-2、某些新模型专用 kernels 不应假定支持 V100。先沿用可用的 Transformers attention 路径。4 张卡不会自动组成一个 64/128 GB 统一显存池，当前 loader 也没有模型并行。

建议实验顺序：

| 阶段 | 配置 | 目的 |
| --- | --- | --- |
| Canary | 1 卡，2 题，R=1，m=8，最多 1000 输出 | 验证模型、适配器、FP16、数据、显存、计数器和完整答案 |
| Pilot | 4 卡各跑独立配置；固定 20 题；R=1/2/3，m=8/16/32/64/80，seed=42 | 定位瓶颈与 OOM，18 个配置（含 3 个文本基线） |
| 正式评估 | MATH500 500 题，3 个随机种子，相同模型与题目顺序 | 54 个配置；获得准确率和开销的配对比较 |
| 迁移检查 | MedQA 固定子集，加载对应任务 checkpoint | 看不同问题长度/结构是否改变最优预算 |
| 后续消融 | cache、常驻模型、稀疏依赖图分别单独改变 | 分清算法结构收益和工程实现收益 |

Pilot 可以 greedy；正式评估建议采样种子 42/43/44，num_rollouts=1，关闭答案格式重试以隔离推理开销。记录输出长度截断率、每题对错、总文本输入/输出、latent 前向、载荷、耗时、显存。比较相同准确率附近的成本前沿，而不是仅比最短输出。可补总时间/正确题数与配对 bootstrap 区间，正确题为 0 时成本记为不可定义。挑选 m、R 用验证集，保留测试集作最终报告。

固定公开 checkpoint 改变推理 R、m 是推理预算消融；不是重新训练每个预算的论文完整复现。公开 README 也说明其 reference checkpoint 不等同于所有任务的训练设置。纯文本基线共享本次选择的 checkpoint，不自动具备与论文 baselines 完全相同的训练条件。文本 token 上限是逐阶段上限，latent 的 m 是固定步数；这两者不会自动形成相同计算预算，必须报告实际消耗。

### 服务器命令（仓库根目录）

先一次性准备全部五组参考系统的 19 个模型/适配器仓库和九个评测数据集：

```bash
python scripts/download_assets.py
# 如果服务器本机使用 7890 HTTP 代理：
python scripts/download_assets.py --proxy http://127.0.0.1:7890
```

二选一执行即可。资源保存在 `local_assets/`，后续单卡与四卡命令自动离线读取，不需要填写四个 `--ckpt_override`。默认 MedQA 已改为完整的 1,273 道四选项测试题；旧的仓库 300 题属于另一评测子集，比较结果时须记录数据来源。重复执行会跳过已完成资源，失败项记录在 `local_assets/download_report.json`，其他资源继续下载；存在失败项时退出码为 1。需要原来的轻量资源组合时运行 `python scripts/download_assets.py --preset light`（包含旧 300 题 MedQA）。细节见 `inference/README.md`。latent 的 `use_cache=False` 保持不变。

然后执行单卡 canary；只有要替换为自己训练的 checkpoint 时才需要 `--ckpt_override role=PATH`。
之前的 `--max_new_tokens 128` 是人为设置的快速检查预算，不是模型上下文上限；
该参数限制每次文本生成的新 token 数，和 `--latent_length` 独立。
Sequential-Light/MATH500 未显式指定时默认使用 1000。128 可能截断推理和最终答案，
因此复测使用 1000 并另存 `canary_1000/`，保留第一次测试的原始输出。
1000 仍是上限，实际生成遇到 EOS 可以提前结束，也仍需检查是否截断。

数学评分现已改为完整答案比较：纯数字和分数做精确有理数比较，其他答案做保留符号和
括号结构的保守 LaTeX 匹配，不再按首个整数或去符号后的数字判对；这不是通用符号代数
等价判定器。嵌套 `\boxed{...}` 使用配对括号提取。修复前的数学准确率需要重新评分，
不能与新结果直接混用。日志模板构造也不再计作实际文本通信。

```bash
CUDA_VISIBLE_DEVICES=0 python inference/run.py \
  --style sequential_light --dataset math500 --num_samples 2 \
  --num_recursive_rounds 1 --latent_length 8 --batch_size 1 \
  --max_new_tokens 1000 --num_rollouts 1 --greedy --no_answer_retry \
  --dtype float16 --outer_dtype float16 --device cuda:0 \
  --profile_output experiments/cost/results/canary_1000/costs.json \
  --result_jsonl experiments/cost/results/canary_1000/predictions.jsonl
```

先预览实验清单，再用 `--execute` 运行。脚本在每个 GPU worker 中限制 `CUDA_VISIBLE_DEVICES`，子进程使用本地 `cuda:0`：

```bash
python experiments/cost/launch_v100.py --greedy
python experiments/cost/launch_v100.py --greedy --execute
python experiments/cost/summarize.py experiments/cost/results/v100_pilot
```

正式三种子版本（去掉 `--greedy`）：

```bash
python experiments/cost/launch_v100.py \
  --samples 500 --seeds 42 43 44 --execute \
  --out experiments/cost/results/v100_math500
python experiments/cost/summarize.py experiments/cost/results/v100_math500
```

建议先完成一次模型/数据下载，再启动四进程，避免并发下载影响 pilot。四张卡的型号、功率和共用 PCIe/磁盘也会影响结果；正式计时应在各卡上轮换配置或固定每卡分组，并做一次单卡隔离复核。

每个配置保留 `run.log`、`predictions.jsonl`、`costs.json` 和 `status.json`；汇总器将失败/缺失任务写入 `incomplete.json`，不会把它们当成零开销或错误率 0。

## 6. 结构感知图：能省什么，如何验证

针对“A4 只需要 A1 和 A3”的假设，分别研究：

1. **剪边**：减少 A4 的入站 latent 位置、映射与搬运；如果 A2 仍执行，它自身的前向不会因此消失。
2. **剪节点**：只有当 A2 既不影响最终答案、也不是其他必要节点的上游时，才可不执行 A2。
3. **并行调度**：独立节点可以并行，但链上后继依赖无法仅靠增加 GPU 消除。修改为全用上一轮状态的同步更新，也可能改变现有轮内顺序更新的语义。

一般展开图的成本应写为：

```text
消息数 = Σ轮 Σ边 1[该边本轮实际触发]
latent载荷 = Σ触发边 m_edge × d_target × bytes_per_element
总计算工作 = Σ实际执行节点 cost(node,input_length,m)
理想延迟下界 = 展开依赖图的最长加权路径
实际延迟 = 受GPU数量、调度、搬运与同步约束的完成时间
```

本次额外运行了一个依赖已知的确定性小实验：100 个整数输入，A2 为不影响输出的干扰节点，A4=A1+A3。完整有向无环图 4 节点/6 边，剪枝后 3 节点/2 边；100/100 输出一致，边数减少 66.7%，节点执行数减少 25%，单位节点耗时下的理想关键路径从 4 降至 2。这是合成 oracle 图实验，不是 LLM 准确率或 GPU 加速实测。

本仓库只实现固定模板，没有任意依赖图执行器。A1→A4 若没有训练过相应 outer link，不能直接套用 A1→A2 的 adapter；即使维度相同也不保证分布对齐。建议先构造任务依赖已知的算术 DAG 或给定证据依赖的多跳 QA，比对 full graph、oracle graph、随机同边数图、学习路由图；统一训练数据、节点模型与预算，计入路由器成本。随后再研究 `L_task + λ·FLOPs_proxy + μ·critical_path` 的训练目标与提前停止。推理时 latent refinement 与训练中的参数更新须分开描述，不能把增加递归轮数本身称为模型参数自进化。

## 7. 本地验证及交付范围

本机未检测到 CUDA、PyTorch 或 Transformers，也没有可用 GPU 服务器连接信息；没有运行模型推理、没有 GPU 时间和真实准确率结果。

已完成：

- `test_cost_accounting.py` 的 CPU 测试：直接从仓库 AST 抽取真实 latent rollout 和 Sequential 调度执行，验证 full-prefix 重算、轮次/阶段数量；验证 EOS/PAD、Mixture 入站长度、计数器包装与恢复。
- NumPy tensor doubles 验证计数，不验证模型数值、缓存数值等价或真实 Transformers 运行兼容性。
- `analytical_sweep.py` 的 15 组精确调度/长度假设扫描及 oracle 图实验，结果在 `results/analytical/analysis.json` 和 `sequential_sweep.csv`。
- `launch_v100.py` 的默认 18 任务清单生成（未执行），汇总脚本与完整服务器命令。

本地重新验证：

```bash
python experiments/cost/test_cost_accounting.py
python experiments/cost/test_answer_utils.py
python experiments/cost/analytical_sweep.py
```

本次没有修改 latent cache 或图拓扑。缓存优化需先在支持的真实模型上，对比每步 hidden state 与输出误差、正确设置 padding/position/cache_position，再测速度。计数器目前只支持单 beam、单返回、非 speculative 的 generation；超出条件应停止测量，避免输出误导统计。
