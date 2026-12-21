# 为 NeMo AutoModel 提供流式 HF 权重导出接口

**设计提案 · 中文评审稿**　本文讨论 AutoModel 如何让 HF checkpoint 和在线权重更新共用一套模型转换规则。

强化学习每轮更新策略后，都要把新权重交给推理引擎，这一步叫作 **refit**。直接传输权重可以省去反复写入和读取 Hugging Face（HF）checkpoint 的开销。难点在于，AutoModel 在保存文件时已经处理了模块内部状态和参数精度，在线更新却需要调用方重新判断这两件事。

## 1. 为什么需要统一导出

### 1.1 多发一个 `_extra_state`，首次 refit 就会失败

在一次 Qwen2.5-Math-1.5B-Instruct 训练中，使用 AutoModel 原生实现（`force_hf=false`）和 Transformer Engine（TE）注意力时，vLLM 在第一次 refit 拒绝了 `layers.0.self_attn.attn_module` 下的状态。训练未能完成第一步。

PyTorch 的 `state_dict()` 除了模型权重，还可能包含模块为恢复训练而保存的内部状态。以同一层注意力为例，两个键的用途不同。

| 训练侧的键（省略层号） | 含义 | HF 导出行为 |
| --- | --- | --- |
| `self_attn.q_proj.weight` | 推理所需的投影权重 | 保留 |
| `self_attn.attn_module._extra_state` | TE 模块内部状态 | 跳过，即使值是张量 |

为什么保存文件能成功，直接更新却会失败？AutoModel [保存 safetensors 时](../nemo_automodel/components/checkpoint/checkpointing.py#L828-L835)会在模型转换后过滤内部状态。旧版在线路径把过滤条件交给了状态字典适配器（`StateDictAdapter`）。这个 Qwen2 实现的权重名称和布局已经符合 HF 要求，没有适配器，过滤也随之跳过。vLLM 在自己的模型里找不到对应的 TE 模块。

这次故障已在调用方修复。AutoModel 需要保证，无论模型是否有适配器，模块内部状态都不会进入 HF 权重流或接收端的元数据表。

### 1.2 训练参数都是 FP32，哪些权重应该按 FP32 导出？

假设推理引擎以 BF16 加载普通投影，路由校正偏置和部分 mHC 参数需要 FP32。不同训练配置下，导出器看到的参数类型可能如下。

| 参数 | FusedAdam 配独立 FP32 主权重 | AdamW 路径 | 两种配置期望发送的类型 |
| --- | --- | --- | --- |
| `q_proj.weight` | BF16 | FP32 | BF16 |
| `e_score_correction_bias` | FP32 | FP32 | FP32 |
| `hc_attn_base` | FP32 | FP32 | FP32 |
| 词表索引 `d2t` | 整数 | 整数 | 原整数类型 |

表中的差别来自加载模型时对参数存储精度的选择。使用带独立 FP32 主权重的 FusedAdam 时，普通模型参数可以按 BF16 存储。示例中的 AdamW 配置直接用 FP32 存储模型参数。AdamW 本身不会强制转换参数类型。

在后一种配置中，仅凭当前 dtype 无法区分前三行。全部发送 FP32 会让普通投影的传输量翻倍。全部转成 BF16 则会让敏感参数丢失精度。例如，FP32 的 `1.0009765625` 经过 BF16 舍入会变成 `1.0`，接收端再转回 FP32 也无法恢复。

[文件导出](../nemo_automodel/components/checkpoint/checkpointing.py#L2379-L2421)可以参考原始 HF 文件头和模型声明的精度要求。在线路径若单独维护参数名白名单，还要跟踪每个模型的重命名规则。例如，AutoModel 会把 [DeepSeek V4 的路由偏置](../nemo_automodel/components/models/deepseek_v4/state_dict_adapter.py#L710-L715)从 `mlp.gate.e_score_correction_bias` 改名为 `ffn.gate.bias`。如果在转换后只匹配最后一段 `e_score_correction_bias`，这项保护就会失效。

**这里描述的是精度风险。** 舍入损失可以直接验证，尚未据此确认某次训练出现了数值回归。

### 1.3 AutoModel 目前如何处理 HF checkpoint 导出与 refit？

AutoModel 的 [`Checkpointer.save_model()`](../nemo_automodel/components/checkpoint/checkpointing.py#L810-L836) 负责收集模型状态、转换权重并写出文件。在线 refit 复用的是适配器的 [`convert_single_tensor_to_hf()`](../nemo_automodel/components/checkpoint/state_dict_adapter.py#L145-L158)。它一次转换一项，Checkpointer 在转换前后执行的步骤不会随之运行。

下表以全量模型导出 HF safetensors 为例，对照 AutoModel 自身提供的两种能力。

| 处理步骤 | HF checkpoint 导出 | refit 使用的单张量转换 |
| --- | --- | --- |
| 选择输入 | `ModelState.state_dict()` 收集当前进程负责的模型状态。适配器还可以补充状态字典之外的张量 | 只处理调用方传入的名称和张量 |
| 转换名称和布局 | [有适配器时调用 `to_hf()`](../nemo_automodel/components/checkpoint/checkpointing.py#L3261-L3270)，可以同时查看多项输入。无适配器时沿用原字典 | 由模型适配器返回零到多个 HF 名称和张量。无适配器时，没有这个转换入口 |
| 过滤 `_extra_state` | 有适配器时传入排除规则。无论有无适配器，写入前都按 `_extra_state` 后缀再过滤一次 | 具体适配器可以处理传入的 `exclude_key_regex`，接口本身没有独立于适配器的过滤步骤 |
| 应用模型特有规则 | `to_hf()` 可以在遍历前后处理整份字典，例如过滤 DeepSeek V4 哈希层的路由偏置 | 能复用专家拆分和重命名逻辑，但会绕过仅在 `to_hf()` 遍历前后执行的检查 |
| 决定输出精度 | [按 HF 名称建表](../nemo_automodel/components/checkpoint/checkpointing.py#L2399-L2421)，结合参考文件头和适配器声明。[合并文件时](../nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L139-L186)，表中标为 FP32 的浮点权重优先保留 FP32 | 返回模型转换后的张量。适配器可以[自行调整部分参数的精度](../nemo_automodel/components/models/nemotron_v3/state_dict_adapter.py#L381-L410)，但此调用不会自动读取参考文件或应用 Checkpointer 的精度表 |
| 准备输出 | 根据转换后的状态字典建立文件分片索引和精度映射 | 只返回本次转换的名称和张量。调用方需据此记录发送顺序、形状和 dtype |

**元数据也要和实际输出一致。** 适配器已有的 [`get_hf_state_dict_keys()`](../nemo_automodel/components/checkpoint/state_dict_adapter.py#L159-L175) 用 `meta` 张量调用 `to_hf()`，只返回键名。如果整表和逐项转换的过滤规则不同，用这份键名列表预告发送内容，就可能漏掉逐项转换实际产出的权重。

**哪些差异应该保留？** 以 Qwen3.8 Flash Next 的冻结 FP8 查找表为例，AutoModel 保存模型时会[补写这张表及其缩放因子](../nemo_automodel/components/models/qwen3_8_flash_next/state_dict_adapter.py#L272-L285)，让 checkpoint 可以独立加载。这张表[不参与训练和 refit](../nemo_automodel/components/models/qwen3_8_flash_next/engram.py#L1112-L1119)，推理端已经加载后，无需每轮重发。两条路径可以选择不同的输入，但对于共同导出的权重，应复用相同的过滤、名称、布局和模型精度要求。

> **备注｜NeMo RL 当前的临时修复**　在主模型的常规全量 refit 路径中，[准备元数据](https://github.com/NVIDIA-NeMo/RL/blob/67bb712110483c35276e0c7183a9e3137e15f12a/nemo_rl/models/policy/workers/automodel_policy_worker.py#L2014-L2039)和[生成待发送权重](https://github.com/NVIDIA-NeMo/RL/blob/67bb712110483c35276e0c7183a9e3137e15f12a/nemo_rl/models/policy/workers/automodel_policy_worker.py#L410-L449)都使用 [`_refit_state_items()`](https://github.com/NVIDIA-NeMo/RL/blob/67bb712110483c35276e0c7183a9e3137e15f12a/nemo_rl/models/policy/workers/automodel_policy_worker.py#L146-L167) 遍历状态字典。它在聚合前跳过名称最后一段恰为 `_extra_state` 的项，因此无适配器的模型也能过滤这些状态。

## 2. AutoModel 如何复用现有的 checkpoint 逻辑

建议由 AutoModel 提供 `export_hf_weights(model, weights)`。它决定哪些状态可以导出、每项对应哪些 HF 权重，以及每个输出应使用的精度。调用方负责按需聚合和发送，接收端按每项声明的 dtype 加载。

保存文件时可以查看整份状态字典，在线更新时则需要按层释放缓冲区。建议保留两种遍历方式，把决定导出内容的规则放回同一处。

```mermaid
flowchart TB
    A["离线 · Checkpointer 选择保存的状态"] --> B["整份状态字典<br/>to_hf"]
    C["在线 · RL 框架选择并聚合本轮权重"] --> D["逐项读取权重流<br/>export_hf_weights"]
    R["AutoModel 共用规则<br/>过滤 · 名称 · 布局 · 模型精度要求"] -.-> B
    R -.-> D
    B --> E["按文件保存策略写入 safetensors"]
    D --> F["按接收端精度生成 HF 权重流"]
    F --> G["RL 框架分桶传输，推理引擎加载"]
    classDef shared fill:#eaf2ff,stroke:#416ca4,color:#153e72
    classDef api fill:#e7f6ee,stroke:#20865b,color:#124c35
    class R shared
    class D api
```

具体改动集中在三个位置。

| 位置 | 建议改动 | 保持不变的行为 |
| --- | --- | --- |
| `components/checkpoint` | 新增流式入口，统一跳过模块内部状态，检查输出名称和类型 | 文件写入、分片索引以及训练恢复继续由 Checkpointer 处理 |
| [`StateDictAdapter`](../nemo_automodel/components/checkpoint/state_dict_adapter.py#L114-L158) 及模型实现 | 让支持流式转换的适配器共用过滤、重命名、拆分和转置逻辑 | 依赖多个输入的模型仍可使用整表 `to_hf()` |
| [精度映射逻辑](../nemo_automodel/components/checkpoint/checkpointing.py#L322-L344) | 抽出按 HF 名称解析模型精度要求的本地逻辑，供文件和在线导出调用 | 文件的最终保存精度与在线传输精度分别配置 |

### 复用现有的专家拆分逻辑

AutoModel 的 DeepSeek V4 适配器[已经支持拆分非量化专家权重](../nemo_automodel/components/models/deepseek_v4/state_dict_adapter.py#L1145-L1162)。这里用它说明为什么要按 **HF 输出** 生成元数据。训练时，多个专家的 gate 和 up 投影合并存放。HF 文件里，每个专家各有一份 `w1.weight` 和 `w3.weight`。下图用两个专家、隐藏维度 4、中间维度 3 演示现有转换。

```mermaid
flowchart TB
    W["训练权重 gate_and_up_projs<br/>形状 2 × 4 × 6"]
    W --> A["专家 0 · 4 × 6"]
    W --> B["专家 1 · 4 × 6"]
    A -->|左半部分转置| A1["0.w1.weight<br/>3 × 4"]
    A -->|右半部分转置| A3["0.w3.weight<br/>3 × 4"]
    B -->|左半部分转置| B1["1.w1.weight<br/>3 × 4"]
    B -->|右半部分转置| B3["1.w3.weight<br/>3 × 4"]
    classDef src fill:#eaf2ff,stroke:#416ca4,color:#153e72
    classDef out fill:#e7f6ee,stroke:#20865b,color:#124c35
    class W src
    class A1,A3,B1,B3 out
```

图中省略了层名前缀。第一个输出的完整名称是 `layers.0.ffn.experts.0.w1.weight`。转换前后都是 48 个元素，但接收端需要四条独立的名称、形状和精度记录。流式入口只需复用这个拆分函数，按输出顺序建表。

### 统一整表与逐项转换的过滤规则

同一适配器还有一处需要调整。DeepSeek V4 纯文本模型的哈希路由层在训练侧有偏置，HF 文件里没有对应项。现有 [`to_hf()`](../nemo_automodel/components/models/deepseek_v4/state_dict_adapter.py#L578-L605) 在遍历前后都执行过滤，单独调用 [`convert_single_tensor_to_hf()`](../nemo_automodel/components/models/deepseek_v4/state_dict_adapter.py#L762-L815) 会绕过这两道检查。

建议把按层号识别偏置的逻辑提取为共用判断，覆盖训练侧和 HF 侧两种名称。整表和逐项转换都应跳过哈希层偏置，保留普通层的同名参数。与通用的 `_extra_state` 过滤不同，这条规则由模型适配器维护。

## 3. 调用方如何使用流式接口

建议在 `nemo_automodel.components.checkpoint` 公开两个函数。以下签名用于评审，尚未实现。

```python
def export_hf_weights(
    model: nn.Module,
    weights: Iterable[tuple[str, object]],
    *,
    dtype_mapping: Mapping[str, torch.dtype] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]: ...


def get_hf_dtype_mapping(
    model: nn.Module,
    hf_state: Mapping[str, torch.Tensor],
    *,
    reference_path: str | None = None,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.dtype]: ...
```

### 权重流如何转换

- **输入。** `model` 提供模型配置和适配器。导出器只遍历一次 `weights`，不会再次读取 `model.state_dict()`。首版要求每一项都是当前转换所需的完整逻辑张量。例如，第 2 节的融合专家张量必须包含该层全部专家，并按全局专家编号排列。调用方负责满足这一前提，导出器对可识别的分片或形状错误明确报错。
- **过滤。** 状态字典可能包含非张量对象，因此输入值声明为 `object`。叶子名恰为 `_extra_state` 的项跳过，其他非张量值报错并标明键名。无适配器且已确认符合 HF 布局的模型直接透传。模型专属过滤由适配器负责。
- **输出。** 按输入顺序及适配器的拆分顺序产出零到多项，重复 HF 键报错。未传精度表时保留转换结果的 dtype。提供精度表时，每个输出按最终 HF 名称查表，缺项或与模型强制要求冲突时直接报错。导出器不修改训练参数，不自行发起通信，也不缓存整份权重。
- **生命周期。** 输出可能与输入共享存储。异步发送时，调用方应先复制输出，或等发送完成后再复用输入缓冲区、撤销 LoRA 合并。

单张量转换由适配器负责。公开接口接收权重流，模型可以自行控制拆分和输出顺序。首版由适配器显式声明支持流式转换，仅有单张量方法不足以证明支持。例如 [ERNIE 5.5](../nemo_automodel/components/models/ernie5_5/state_dict_adapter.py#L573-L589) 需要合并 K/V 投影，应在初始化时报告不支持，保留原有路径。不能等发送到一半再回退到整表转换。

### 初始化和每轮更新分别做什么

需要预先声明接收缓冲区的框架，可以在已有的元数据遍历中使用同一个导出入口。示例中的 `metadata_inputs` 和 `current_weights` 是两次独立的输入，`send` 代表下游传输。

```python
# 初始化时只保存每个 HF 输出的形状和类型。
hf_state = {}
for name, tensor in export_hf_weights(model, metadata_inputs):
    hf_state[name] = torch.empty_like(tensor, device="meta")

dtypes = get_hf_dtype_mapping(
    model, hf_state, reference_path=base_path, target_dtype=torch.bfloat16
)
expected = [(k, v.shape, dtypes[k]) for k, v in hf_state.items()]

# 每轮 refit 都读取当前训练权重，逐项核对发送内容。
outputs = export_hf_weights(model, current_weights, dtype_mapping=dtypes)
for spec, (name, tensor) in zip(expected, outputs, strict=True):
    if (name, tensor.shape, tensor.dtype) != spec:
        raise ValueError(f"Unexpected HF weight: {name}, expected {spec}")
    send(name, tensor)
```

`meta` 张量只占用元数据空间，创建它之前仍可能需要聚合真实张量。接入时应复用已有遍历，避免专门为建表再聚合一次模型。支持随权重发送元数据、且无需转换精度的调用方，可以直接消费 `export_hf_weights(model, weights)`。

缓存只保存名称、形状、顺序和 dtype。模型布局、权重集合、源精度、参考文件或接收端要求变化时需要重建。分布式调用方负责在发送前核对各参与方的收发约定，并在任一进程出错时协调终止本轮更新。

## 4. 如何为每个 HF 输出确定精度

对于第 1 节的路由偏置，适配器应将 FP32 要求关联到完整的 HF 输出名，如 `layers.3.ffn.gate.bias`。若现有规则使用训练侧名称，就先用相同的重命名规则转换它，再与输出键匹配。仅凭最后一段 `bias` 无法可靠识别路由偏置。

`get_hf_dtype_mapping()` 的输入是转换后的 HF 元数据。首版建议按以下顺序决定每一项的传输精度。

1. 整数和布尔张量保持原类型。模型明确要求 FP32 的浮点项保留 FP32。若源值已经被降精度，转换回 FP32 无法恢复原值，初始化检查应指出风险。
2. 对已核实敏感参数清单的模型，其余普通浮点项使用 `target_dtype`。未指定目标时，优先参考原始 HF 文件头，缺少记录则保留源类型。
3. 对尚未核实清单的模型，保留源精度，继续沿用下游已有保护。若接收端无法满足模型的精度要求，开始同步前报告冲突。

[现有 Checkpointer](../nemo_automodel/components/checkpoint/checkpointing.py#L2379-L2421) 已能读取参考文件并应用适配器覆盖项。可以复用其中的本地映射逻辑，跨进程汇总仍由调用方负责。[Nemotron V3](../nemo_automodel/components/models/nemotron_v3/state_dict_adapter.py#L402-L410) 按参数名声明敏感项，[DeepSeek V4.1](../nemo_automodel/components/models/deepseek_v41/state_dict_adapter.py#L639-L654) 则根据当前 FP32 存储生成覆盖项。后者在全 FP32 训练时会覆盖普通权重，首版保留这些覆盖，待模型提供更精确的规则后再优化传输量。[离线文件合并的精度策略](../nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L139-L186)维持原状。

**接收端也要验证数值。** 调用方在分桶、传输和加载时都应保留每项声明的 dtype。验收时用第 1 节的舍入样例对照发送前后的值，才能发现中途降精度又转回 FP32 的情况。

## 5. 首版范围与验收

首版面向**非量化、完整逻辑张量的在线更新**。先接入原生布局已符合 HF 要求的模型，再用一个有融合专家的适配器验证转换。训练 checkpoint 的保存和恢复流程保持不变。

| 场景 | 接入方式 |
| --- | --- |
| 全量训练、已合并 LoRA | 下游选择并聚合权重，合并状态保持到最后一次读取完成，共用基础权重流 |
| 独立 LoRA | 继续由下游选择 base 和 A/B 的同步时机，沿用 PEFT 的命名、布局和配置。保留独立导出路径 |
| 独立 draft 模型 | 主模型与 draft 各自导出、各自建表。查表后由下游添加 `draft.` 前缀并路由到对应模型 |
| 量化、分片与增量更新 | 沿用现有路径。分片还需要全局位置，增量还需要变更索引，完整权重流不包含这些信息 |

建议按三个阶段验收，每个阶段通过后再替换对应的下游逻辑。

1. **AutoModel 验证模型语义。** 对相同权重集合、布局和精度，比较流式输出与 HF 文件中每个键的形状、类型和数值。分别验证带适配器和不带适配器的模型均跳过根级及嵌套的 `_extra_state`，并保留合法键 `keep_extra_state`。用第 2 节的例子逐项检查四个输出的转置、专家编号和顺序。验证哈希层偏置被过滤、正常层偏置保留。覆盖重复键、缺失映射和不支持的模型。
2. **下游验证在线更新。** 用 Qwen3-0.6B 运行两步 GRPO，检查首次同步和再次更新。另用混合精度样例验证两种训练存储方式，在接收端直接比较敏感项的值，确认未发生中途舍入。LoRA 和 draft 各自验证后再启用。
3. **验证流式行为与开销。** 证实消费首个输出时无需读取下一层，第二轮能读到更新后的参数。对比接入前后的聚合次数、峰值显存、传输字节数和 refit 耗时，检查是否多做了一轮聚合或保留了整份模型副本。

本文以 [AutoModel `e18280fa`](https://github.com/NVIDIA-NeMo/Automodel/commit/e18280fa86854235eb764b12eff32bfba7d31294) 为源码基线。上述验收项是实施计划，尚无训练或性能测试结果。

## 6. 扩展阅读

以下实现可供对照，AutoModel 无需引入这些项目作为新依赖。

- [VeOmni 的权重生成器](https://github.com/ByteDance-Seed/VeOmni/blob/963ca2bfdd6ca46db36f6640b040baba6bce2400/veomni/models/checkpoint/convert.py#L460-L525)展示了如何在一次遍历中聚合分片、广播专家权重并逐项拆分。
- Megatron-Bridge 的 [HF 权重导出](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/src/megatron/bridge/models/conversion/auto_bridge.py#L864-L892)支持传入预先构建的转换任务，并提供[独立的 LoRA 导出入口](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/src/megatron/bridge/models/conversion/auto_bridge.py#L1112-L1127)。
- [TorchTitan 的 MoE 适配器](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/models/common/moe/state_dict_adapter.py#L109-L178)展示了如何根据分片布局确定本地专家的全局编号。
- [PyTorch FSDP 的状态字典选项](https://github.com/pytorch/pytorch/blob/010e007f61122d407d7b65a91e5018bde694ec51/torch/distributed/checkpoint/state_dict.py#L94-L110)说明了聚合完整张量和卸载到 CPU 对各进程持有的权重有何影响。
- NeMo RL 的[旧版转换入口](https://github.com/NVIDIA-NeMo/RL/blob/8532444a5e916f1a6af7ded3a3b59e123a3e4133/nemo_rl/models/policy/workers/automodel_policy_worker.py#L597-L618)和[修复 #5855](https://github.com/NVIDIA-NeMo/RL/pull/5855)记录了模块状态进入 refit 的原因及修复方式。[两步 GRPO 测试](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/tests/functional/L1_Functional_Tests_AutoModel.sh#L39-L44)可用于回归验证。
- NeMo RL 的[模型加载配置](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/nemo_rl/models/automodel/setup.py#L794-L812)和[在线精度选择](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/nemo_rl/models/policy/workers/automodel_policy_worker.py#L252-L285)分别展示了第 1 节中的参数存储选择和按名称保留 FP32 的做法。
