# 让 HF checkpoint 和在线 refit 共享权重导出规则

**NeMo AutoModel 设计提案 · 中文评审稿**

模型训练完成后，通常会把模型权重保存为 Hugging Face（HF）格式的 safetensors 文件，再交给 vLLM 等推理引擎加载。

在强化学习中，NeMo RL 每轮训练后都要让推理引擎用上新权重。为了省去反复写盘和读盘的开销，它直接把权重发给运行中的推理引擎。这个过程叫作 **refit**。

**为什么同一份模型能保存、能加载，直接更新权重却会失败？** AutoModel 保存文件时会剔除训练模块的内部状态，NeMo RL 在线更新时却曾把这些状态也发给 vLLM。两条路径还会分别判断哪些参数需要保留 FP32。

建议由 AutoModel 统一回答三个问题。**这个键要不要导出？它在 HF 模型里叫什么、怎么排列？它需要保留什么精度？** NeMo RL 继续负责收集和发送权重。

## 1. 从两个例子看问题

### 多传一个键，就可能让 vLLM 停下来

用 Qwen2 训练时，如果设置 `force_hf=false`，并使用 Transformer Engine（TE）注意力，PyTorch 的 `state_dict()` 中可能同时出现下面两项。

| 键名，省略层号 | 用途 | 应该发给 vLLM 吗？ |
| --- | --- | --- |
| `self_attn.q_proj.weight` | 计算注意力的投影权重 | 是 |
| `self_attn.attn_module._extra_state` | TE 模块自己的内部状态 | 否，即使值是空张量 |

```mermaid
flowchart TD
    S["同一个 _extra_state 键"] --> A["AutoModel 保存 HF 文件"]
    S --> B["旧版 NeMo RL 在线更新"]
    A -->|保存前过滤| C["vLLM 只读到模型权重"]
    B -->|没有适配器时按原名发送| D["vLLM 查找 attn_module 失败"]
    classDef fail fill:#fff1ed,stroke:#c2410c,color:#7c2d12
    classDef safe fill:#e7f6ee,stroke:#20865b,color:#124c35
    class D fail
    class C safe
```

有些模型在训练和推理时使用不同的参数名或布局，AutoModel 用 **状态字典适配器**（`StateDictAdapter`）做转换。这个 Qwen2 模型的权重名和布局已经符合 HF 要求，因此没有适配器。

[保存文件时](../nemo_automodel/components/checkpoint/checkpointing.py#L810-L836)，AutoModel 在转换后还会过滤模块状态。[旧版 refit](https://github.com/NVIDIA-NeMo/RL/blob/8532444a5e916f1a6af7ded3a3b59e123a3e4133/nemo_rl/models/policy/workers/automodel_policy_worker.py#L597-L618) 把过滤条件交给了适配器。没有适配器，过滤也就被跳过了。vLLM 在解析键名时找不到 `attn_module`，第一次更新就会失败。

[NeMo RL #5855](https://github.com/NVIDIA-NeMo/RL/pull/5855) 在发送前补了这道检查。把判断规则放回 AutoModel，其他下游也能复用。

### 权重名正确，数值也可能变

假设推理时普通投影权重用 BF16，路由校正偏置和部分 mHC 参数需要 FP32。下表展示同一份模型在两种训练配置下的情况。

| 权重 | FusedAdam 有独立 FP32 主权重时 | AdamW 路径 | 期望发送 |
| --- | --- | --- | --- |
| 投影 `q_proj.weight` | BF16 | FP32 | **BF16** |
| 路由偏置 `e_score_correction_bias` | FP32 | FP32 | **FP32** |
| mHC `hc_attn_base` | FP32 | FP32 | **FP32** |

中间两列反映 [NeMo RL 加载模型时的选择](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/nemo_rl/models/automodel/setup.py#L794-L812)。AdamW 本身不会强制改变参数类型。当模型参数全部存成 FP32 时，单看当前 dtype 已经分不清这三行。

全部传 FP32 会让普通投影权重的传输字节数翻倍。全部转成 BF16 则可能丢失精度。例如，FP32 的 `1.0009765625` 经过 BF16 舍入后变成 `1.0`，接收端再转回 FP32 也无法恢复。

[NeMo RL 目前按参数名的最后一段匹配白名单](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/nemo_rl/models/policy/workers/automodel_policy_worker.py#L252-L285)。但 [DeepSeek V4 的适配器](../nemo_automodel/components/models/deepseek_v4/state_dict_adapter.py#L710-L715) 会把路由偏置从 `mlp.gate.e_score_correction_bias` 改名为 `ffn.gate.bias`。只看最后的 `bias`，已经无法判断它是否要保留 FP32。这是一个精度风险，尚未据此确认某次训练出现了数值回归。

## 2. 让两条路径共用规则，保留各自的执行方式

保存文件时，[适配器](../nemo_automodel/components/checkpoint/state_dict_adapter.py#L114-L175) 可以同时查看多项参数。在线更新时，NeMo RL 需要处理完一项就发送一项，否则可能要在显存里同时保留整份模型和转换结果。

```mermaid
flowchart TB
    A["离线 · ModelState 选择参数"] --> B["按状态字典转换<br/>to_hf"]
    D["在线 · 下游选择参数并按需聚合"] --> E["按张量转换<br/>convert_tensor_to_hf"]
    R["AutoModel<br/>模块状态过滤规则"] -.-> B
    R -.-> E
    B --> C["分片保存，合并时转换精度"]
    E --> F["声明元数据，按顺序发送权重"]
    P["AutoModel<br/>按 HF 名称解析精度"] -.-> C
    P -.-> F
    classDef shared fill:#eaf2ff,stroke:#416ca4,color:#153e72
    class R,P shared
```

蓝色节点表示共用的规则。实线表示权重的流向。例如，NeMo RL 先选出本轮需要更新的参数，AutoModel 把一个训练张量转换为一个或多个 HF 张量，NeMo RL 再按约定顺序发送。

这也解释了为什么公共接口可以保持简单。

- **LoRA**　保存 [PEFT 文件](../nemo_automodel/components/checkpoint/stateful_wrappers.py#L138-L171) 时可能需要额外的可训练参数和缓冲区。在线更新时，NeMo RL 仍可选择只发送 A/B，或先合并再发送。[离线合并工具](../nemo_automodel/_transformers/peft_export.py#L109-L185) 会原地修改基础权重，在线训练不能直接调用。
- **Draft 模型**　AutoModel 的[推测解码训练流程](../nemo_automodel/recipes/speculative_decoding/_spec_recipe_base.py#L231-L240)会把 draft 当作普通模型保存。在线更新也可以给主模型和 draft 各建一张精度表，查表后再由 NeMo RL 给 draft 加上 `draft.` 前缀。词表索引 `d2t` 始终保留整数类型。
- **优化器**　导出时只关心模型要求和接收端能接受的精度。公共接口无需判断使用了哪种优化器。

## 3. 两个函数怎么用

建议在 `nemo_automodel.components.checkpoint` 中提供以下函数。签名用于讨论，尚未实现。

```python
def get_hf_dtype_mapping(
    model: nn.Module,
    hf_state: Mapping[str, torch.Tensor],
    *,
    reference_path: str | None = None,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.dtype]: ...

def convert_tensor_to_hf(
    model: nn.Module,
    name: str,
    value: object,
    *,
    dtype_mapping: Mapping[str, torch.dtype] | None = None,
    **adapter_kwargs: Any,
) -> list[tuple[str, torch.Tensor]]: ...
```

**`convert_tensor_to_hf()` 处理一项状态。** 叶子名恰好为 `_extra_state` 时返回空列表，其他非张量值报错并指出键名。原名和布局已符合 HF 要求的张量可以直接返回。有适配器时沿用其单张量转换和输出顺序。一个输入拆成多个输出时，每个输出都用自己的 HF 名称查表。

**`get_hf_dtype_mapping()` 生成精度表。** 它复用 [Checkpointer 的映射逻辑](../nemo_automodel/components/checkpoint/checkpointing.py#L2379-L2421)，从[参考模型的文件头](../nemo_automodel/components/checkpoint/_backports/hf_storage.py#L588-L622)读取原始 dtype，再结合模型的 `forced_hf_dtype_mapping()` 和调用方的目标精度。原始文件的记录与模型强制要求可能不同，如何取舍见第 4 节。

初始化时先调用转换函数，暂不传精度表，记录输出的名称、形状和 dtype。建好表后，每轮 refit 只更新张量值。下例省略了分布式聚合和错误处理。

```python
# 初始化时沿用现有元数据遍历，只保留形状和类型。
hf_state = {}
for name, value in metadata_inputs:
    for key, view in convert_tensor_to_hf(model, name, value):
        hf_state[key] = torch.empty_like(view, device="meta")

dtypes = get_hf_dtype_mapping(
    model, hf_state, reference_path=base_path, target_dtype=torch.bfloat16
)
metadata = [(key, view.shape, dtypes[key]) for key, view in hf_state.items()]

# 每轮 refit 使用新权重，复用同一张精度表。
for name, value in current_weights:
    for key, tensor in convert_tensor_to_hf(model, name, value, dtype_mapping=dtypes):
        send(key, tensor)
```

这里的 `meta` 张量只保存形状和类型。创建它之前可能已经发生了跨设备聚合，因此首版要复用现有元数据遍历，避免为建表再收集一次权重。

两个函数只处理本地输入，不修改训练参数，也不发起通信。布局、源 dtype、参考模型或目标精度变化时，调用方应重建映射。已经提供映射却找不到某个键时，应报错并指出该键。

## 4. 哪些情况还不能直接迁移

### 能逐个转换，不代表输出一定相同

[DeepSeek V4 的纯文本哈希路由层](../nemo_automodel/components/models/deepseek_v4/state_dict_adapter.py#L578-L605)就是一个反例。整份字典经过 `to_hf()` 时会额外过滤这些层的 `gate.bias`，逐张量转换却会输出该键。两条路径应共用模型自己的过滤规则。必须同时读取多个输入才能完成的转换，应在传输前明确报告不支持，避免临时聚合整个模型。

### 原文件存成 FP32，推理时就必须传 FP32 吗？

仅凭文件无法判断。[现有文件合并逻辑](../nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L139-L186)优先保留映射中的 FP32。在线更新还要区分模型明确要求的 FP32 和文件碰巧使用的 FP32。

例如，[Nemotron V3](../nemo_automodel/components/models/nemotron_v3/state_dict_adapter.py#L402-L410) 按名称声明敏感参数，[DeepSeek V4.1](../nemo_automodel/components/models/deepseek_v41/state_dict_adapter.py#L639-L654) 则根据当前张量类型生成覆盖项。后者在全 FP32 存储下可能把普通权重也标记为 FP32。

**建议先保留现有文件导出行为。** 在线更新时，模型明确要求的 FP32 应优先保留，普通浮点权重按接收端目标精度传输。如何可靠地区分两类 FP32 仍需评审。信息不足或缺少参考文件时，先保留下游已有的精度保护。FP8 和 FP4 等量化格式继续使用现有路径。

## 5. 如何验证和上线

只有在选择了相同参数、HF 布局和目标精度时，才能直接比较离线与在线结果。建议按以下顺序接入。

1. **验证导出内容。** 在 AutoModel 中先验证键名和布局。根级、嵌套的 `_extra_state` 都要排除，合法的 `keep_extra_state` 要保留。旧路径按后缀或正则过滤，需要逐个检查。在线路径还应在聚合前排除模块状态。
2. **验证精度。** 对照[精度映射测试](../tests/unit_tests/checkpoint/test_checkpointing.py#L1015-L1130)和[文件合并测试](../tests/unit_tests/checkpoint/test_consolidate_safetensors.py#L280-L319)，覆盖两种训练存储方式、缺少参考文件和一拆多的情况。除键名、形状和 dtype 外，直接比较张量值，用 `1.0009765625` 检测中途舍入。
3. **接入 NeMo RL。** 用 [Qwen3-0.6B 两步 GRPO 用例](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/tests/functional/L1_Functional_Tests_AutoModel.sh#L39-L44)验证初次加载和训练更新后的再次生成。发送前各进程先确认元数据一致，发送时逐项核对名称、形状、dtype 和顺序。发现冲突要让相关进程共同退出，避免部分进程一直等待通信。

首批先接入原生布局与 HF 一致的模型。带适配器的模型、LoRA 和 draft 分别通过对照后，再移除对应的下游兼容逻辑。已有训练 checkpoint 和恢复流程保持不变。

---

本文源码基线为 [AutoModel `e18280fa`](https://github.com/NVIDIA-NeMo/Automodel/commit/e18280fa86854235eb764b12eff32bfba7d31294) 和 [NeMo RL `5899dfc`](https://github.com/NVIDIA-NeMo/RL/commit/5899dfc7cd213815b155b1615b5215094f9b9943)。提案中的新 API 尚未实施，也未运行训练或性能测试。
