# 让 HF checkpoint 和在线 refit 共享权重导出规则

**NeMo AutoModel 设计提案**　·　中文评审稿　·　首个接入场景为 NeMo RL

训练完成后，用户可以把权重保存为 Hugging Face（HF）checkpoint，再交给推理引擎加载。强化学习还需要一条更短的路径。每轮训练更新后，NeMo RL 直接把新权重传给正在运行的推理引擎。这个过程叫作 **refit**。

为什么一个能正常保存为 HF checkpoint 的模型，会在第一次 refit 就报错？两条路径分别决定哪些状态可以导出、每个参数应该以什么精度交付。这些决定一旦不一致，推理引擎就可能收到无法识别的键，或收到已经损失精度的权重。

> **建议**　在 AutoModel 中复用已有的 HF 名称转换、模块状态过滤和逐权重精度规则，为流式调用提供两个函数。Checkpoint 继续按状态字典导出，NeMo RL 继续按张量聚合和传输。
>
> **验收标准**　给定同一组待更新参数、HF 布局和目标精度，两条路径输出的键、形状、dtype 和数值应当一致。

| 本次希望评审者决定 | 建议 |
| --- | --- |
| 哪一层解释模型的权重名称和精度要求？ | 由 AutoModel 解释。下游声明需要的浮点精度和支持的输入格式。 |
| 怎样限制首版范围？ | 先覆盖原生布局与 HF 一致的无适配器模型，以及已有单张量转换能力的模型。保留现有 LoRA、draft 和分布式执行流程。 |
| 什么时候能移除 NeMo RL 的兼容逻辑？ | 对应模型通过离线与在线对照测试后，按模型迁移。 |

## 1. 一个已知故障和一个精度风险

### 1.1 多传一个键，首次 refit 就失败

以使用 Transformer Engine（TE）注意力的稠密 Qwen2 为例。在 NeMo RL 中显式指定 `force_hf=false` 后，AutoModel 实现中的注意力模块可以在 PyTorch 的 `state_dict()` 里登记 `_extra_state`。它记录模块的内部状态，哪怕值是一个空张量，也会占用一个键。

```mermaid
flowchart TD
    S["同一份训练状态"] --> W["self_attn.q_proj.weight"]
    S --> E["self_attn.attn_module._extra_state"]
    W --> H["HF safetensors"]
    W --> R["旧版无适配器 refit"]
    E -->|保存前过滤| F["不写入文件"]
    E -->|按原名透传| R
    R --> V["vLLM 查找 attn_module 失败"]
    classDef fail fill:#fff1ed,stroke:#c2410c,color:#7c2d12
    classDef safe fill:#e7f6ee,stroke:#20865b,color:#124c35
    class V fail
    class H,F safe
```

[AutoModel 的保存路径](../nemo_automodel/components/checkpoint/checkpointing.py#L810-L836)在适配器转换后还会过滤模块状态。[旧版在线路径](https://github.com/NVIDIA-NeMo/RL/blob/8532444a5e916f1a6af7ded3a3b59e123a3e4133/nemo_rl/models/policy/workers/automodel_policy_worker.py#L597-L618)只在调用适配器时提供过滤条件。没有适配器时，所有键都按原名透传。vLLM 找不到 `attn_module` 时就停止解析，因此报错可能只显示到这个中间节点。

[NeMo RL #5855](https://github.com/NVIDIA-NeMo/RL/pull/5855) 已提出下游修复，在生成 refit 元数据和实际权重之前排除模块状态。这个修复可以独立保留。若每个下游都要重写同一条规则，新接入的模型或推理框架仍可能遇到同样的问题。

### 1.2 键名都正确，精度仍然可能丢失

假设一个模型的普通投影权重使用 BF16，路由校正偏置和部分 mHC 参数要求 FP32。[NeMo RL 的加载逻辑](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/nemo_rl/models/automodel/setup.py#L794-L812)会根据优化器是否持有独立的 FP32 主权重，决定训练参数的加载精度。下面是同一 BF16 训练配置下的示例。

| 参数示例 | FusedAdam 持有 FP32 主权重时的模型存储 | AdamW 路径的模型存储 | 本例期望传输 |
| --- | --- | --- | --- |
| 普通投影 `q_proj.weight` | BF16 | FP32 | BF16 |
| 路由 `e_score_correction_bias` | FP32 | FP32 | **FP32** |
| mHC `hc_attn_base` | FP32 | FP32 | **FP32** |

这是训练框架的加载选择，AdamW 本身不会强制转换整个模型。当模型参数全部存成 FP32 时，单看当前 dtype 已无法区分表中三类权重。全部传 FP32 会增加普通权重的通信量，统一转 BF16 又会损失敏感参数的有效位。接收端再转回 FP32 也无法恢复。

[NeMo RL 目前按参数名末尾匹配白名单](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/nemo_rl/models/policy/workers/automodel_policy_worker.py#L252-L285)，也有漏判的风险。例如 [DeepSeek V4 的名称转换](../nemo_automodel/components/models/deepseek_v4/state_dict_adapter.py#L710-L715)把 `model.layers.0.mlp.gate.e_score_correction_bias` 改成 `layers.0.ffn.gate.bias`。转换后只看 `bias` 无法判断它的用途。这个例子说明了精度误判的可能性，尚未据此判定某次训练发生了数值回归。

## 2. 现有实现已经解决了哪些问题

AutoModel 已有两种转换粒度。[StateDictAdapter](../nemo_automodel/components/checkpoint/state_dict_adapter.py#L114-L175) 的 `to_hf()` 可以处理整个状态字典，`convert_single_tensor_to_hf()` 可以将一个输入拆成多个 HF 张量。保留两者，就能让需要跨参数转换的模型继续保存，同时避免在线 refit 为一次更新收集整份模型。

| 场景 | AutoModel 现有做法 | 本提案保留的边界 |
| --- | --- | --- |
| 全量 HF checkpoint | [Checkpointer](../nemo_automodel/components/checkpoint/checkpointing.py#L810-L836) 取得状态字典、转换布局、补齐模型额外提供的张量，最后准备分片和精度映射。 | 文件组织、全量保存和断点恢复仍由 Checkpointer 负责。 |
| LoRA 单独保存 | [ModelState](../nemo_automodel/components/checkpoint/stateful_wrappers.py#L138-L171) 选择 LoRA 参数、其他可训练参数和完整保存模块所需的 buffer。 | PEFT 文件允许的内容比 vLLM 原生 LoRA 的 A/B 权重更广，接收端限制仍由下游检查。 |
| 合并 LoRA | [离线合并工具](../nemo_automodel/_transformers/peft_export.py#L109-L185) 在完整模型上原地合并，再转换为 HF 布局。 | 在线训练保留现有逐张量合并，避免改写正在训练的基础权重。 |
| Draft 模型 | [推测解码 recipe](../nemo_automodel/recipes/speculative_decoding/_spec_recipe_base.py#L231-L240) 直接调用 `save_model(draft_model, ...)`。[EAGLE-3](../nemo_automodel/recipes/speculative_decoding/train_eagle3.py#L1770-L1779) 在最终保存时额外合并 LoRA。 | 每次只转换一个模型。NeMo RL 负责组合主模型与 draft 的输出、添加 `draft.` 前缀。 |

**边界由调用顺序决定。** 调用方先选好要导出的张量，AutoModel 再解释这些张量对应的 HF 名称、布局和精度。这样，公共 API 无需接收优化器类型、LoRA 模式或 draft 标志。

### 为什么选择共享规则

- **继续在 NeMo RL 维护过滤和精度白名单**，短期改动最小。但每当模型修改导出键名，下游都需要跟进，路由偏置重命名就是一例。
- **每次 refit 都调用完整的 `to_hf()`**，能复用更多现有代码。但部分转换会同时持有原权重和转换结果，在线更新期间可能显存不足。给它逐次传入只含一个键的字典，也无法满足需要多个输入的转换。
- **保留两种转换粒度，共享规则**，可以维持当前的内存使用方式。代价是要为每个支持流式导出的适配器验证两种转换的等价性。第 4 节列出了验收方法。

## 3. 建议的改动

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

*实线表示权重的流向。蓝色节点通过虚线标出两条路径共用的规则。每条路径仍然控制自己的内存和通信。*

### 3.1 两个函数

建议将公共函数放在 `nemo_automodel.components.checkpoint` 下。下面的签名用于讨论，尚未实现。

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

#### 准备精度映射

`get_hf_dtype_mapping()` 接受 HF 布局的张量，返回每个输出键的最终 dtype。调用方只在这里指定一次目标精度。离线保存已经持有转换后的字典。在线调用方可以在现有元数据遍历中，先不传映射，按转换结果的形状和 dtype 建立不占用权重存储的 meta 张量。依赖真实数值的适配器暂不启用该优化。函数只处理本地键，跨 rank 汇总由现有分布式代码负责。

#### 转换一项状态

输入允许包含 PyTorch 模块附加状态。首先识别叶子名恰好等于 `_extra_state` 的键并返回空列表。其他非张量值应报告包含键名的错误。无适配器且原生布局与 HF 一致时，普通张量保留原名和布局。有适配器时沿用其单张量转换和输出顺序。对拆分出的每一项，分别按最终 HF 名称查找精度。未传映射时保留转换后的 dtype。已传映射却遇到未知键，说明准备阶段与传输阶段不一致，应报错并指出键名。

#### 资源约束

函数不执行通信、不修改输入，也不在每步读取 checkpoint。返回的张量可以是输入的视图，发送方负责在异步传输完成前保持其存储有效。流式路径不支持的多张量转换应在传输开始前报告，禁止静默改为聚合整个模型。

### 3.2 精度如何决定

从 [Checkpointer 的精度映射](../nemo_automodel/components/checkpoint/checkpointing.py#L2379-L2421) 提取本地计算逻辑。能读取参考模型时，从 [safetensors 文件头](../nemo_automodel/components/checkpoint/_backports/hf_storage.py#L588-L622) 获取逐键 dtype，完成键名对齐，再叠加模型适配器的 `forced_hf_dtype_mapping()`。没有参考文件时也要保留模型声明。Checkpointer 继续保存原始映射和覆盖项，文件合并时才应用用户指定的目标精度。在线调用则在准备阶段直接得到最终 dtype。这样可以共用解析函数，同时保留离线用户稍后选择导出精度的能力。

对普通浮点权重，沿用 [consolidation 的优先级](../nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L139-L186)。这张表按从上到下的顺序匹配。

| 条件 | 输出 | 例子 |
| --- | --- | --- |
| 整数或布尔 buffer | 保持输入类型 | draft 的词表索引 `d2t` |
| 映射要求 FP32 | FP32，优先于显式降精度 | 路由校正偏置 |
| 调用方指定普通浮点目标类型 | 使用目标类型 | refit 请求 BF16 |
| 有普通浮点映射 | 使用映射类型 | 全量导出恢复原始 BF16 |
| 其余普通浮点权重 | 保持输入类型 | 从配置初始化，且没有映射或显式目标 |

FP8、FP4 等量化权重及其打包格式继续走原有路径。推理后端若无法接收要求保留的 FP32，接入方应在发送前报告冲突。权重在训练或合并过程中已损失的精度，导出接口无法恢复。

```mermaid
flowchart LR
    X["FP32 输入<br/>1.0009765625"] -->|保留 FP32| A["接收值<br/>1.0009765625"]
    X -->|中途转 BF16| B["舍入为 1.0"] -->|写入 FP32| C["接收值<br/>1.0"]
    classDef ok fill:#e7f6ee,stroke:#20865b,color:#124c35
    classDef loss fill:#fff1ed,stroke:#c2410c,color:#7c2d12
    class A ok
    class C loss
```

*一个可直接用于回归测试的数值。两条路径最终都显示 FP32，因此只检查 dtype 会漏掉中间舍入。*

有一个迁移风险需要逐模型检查。[Nemotron V3](../nemo_automodel/components/models/nemotron_v3/state_dict_adapter.py#L402-L410) 按名称声明必须保留的 FP32 张量，而 [DeepSeek V4.1](../nemo_automodel/components/models/deepseek_v41/state_dict_adapter.py#L639-L654) 根据当前张量是否为 FP32 生成覆盖项。后者在全 FP32 存储下可能覆盖普通权重的 BF16 映射。首版保留现有 checkpoint 行为，只对通过混合精度对照的模型启用新的 refit 精度路径。

### 3.3 元数据与实际传输如何保持一致

NeMo RL 在发送前先告诉接收端有哪些权重。对于一个输入拆成多个输出、模型参数重命名或附加状态被跳过的场景，接收端必须看到与发送端相同的有序列表。

以下伪代码展示单个模型如何复用一张精度表。输入已由调用方选好并完成必要的聚合。为突出数据流，省略重复键检查和分布式错误处理。

```python
# 初始化时，沿用现有的元数据遍历，只留下形状和类型。
hf_state = {}
for name, value in metadata_inputs:
    for key, view in convert_tensor_to_hf(model, name, value):
        hf_state[key] = torch.empty_like(view, device="meta")

dtypes = get_hf_dtype_mapping(
    model, hf_state, reference_path=base_path, target_dtype=torch.bfloat16
)
metadata = [(key, view.shape, dtypes[key]) for key, view in hf_state.items()]

# 每次 refit 时，传入本轮更新后的权重。
for name, value in current_weights:
    for key, tensor in convert_tensor_to_hf(model, name, value, dtype_mapping=dtypes):
        send(key, tensor)
```

1. **准备一次。** 主模型与 draft 分开建表。先按各自的 HF 名称查表，再添加通信前缀。若适配器需要特定的布局选项，两次遍历必须使用相同选项。
2. **每步传输。** 发送端逐项核对有序的 `(name, shape, dtype)` 列表，拒绝重复名称、缺项或多出的项。需要分布式协商的检查在现有通信组中完成，避免单个 rank 提前退出而其他 rank 继续等待。
3. **按需重建。** 模型或适配器布局、参考权重、目标精度或源 dtype 变化时重新准备。常规更新只改变参数值，无需重复读取文件头。

### 3.4 兼容性决策

- **模块状态的匹配范围。** 现有 safetensors 路径用 `endswith("_extra_state")`，有些适配器还使用更宽的正则。它们可能误删合法的 `keep_extra_state`。建议公共判断按完整叶子名匹配，覆盖根级和嵌套键。先审计适配器已有排除规则，再单独评审旧文件路径的行为变化。在线调用方在聚合前保留早期过滤，防止非张量状态进入分布式操作。
- **参考信息不足。** 当下游知道模型需要保留 FP32，却无法从参考文件或模型声明识别这些键时，保留现有精度保护。只有验证过映射后，才移除对应白名单。对未知模型不承诺切换优化器后自动得到相同的混合精度。
- **导出集合不同。** 文件可能需要额外保存推理进程已持有的冻结权重，原生 LoRA 可能只传 A/B。比较前要固定同一组待更新参数和布局。训练恢复所需的优化器状态、随机数状态和原生 checkpoint 格式均不变。

## 4. 怎样验证这项设计

以已支持的离线 HF 输出为参照，在相同布局和目标精度下，对照流式结果。以同一批张量为输入，先比较转换后的键集合，再对每个张量检查形状、dtype 和值。离线文件按键比对，不依赖分片顺序。在线元数据和实际发送顺序则必须完全相同。

| 验证场景 | 通过条件 |
| --- | --- |
| 无适配器 + TE | 根级与嵌套的 `_extra_state` 均被排除，覆盖空张量和非张量值。`keep_extra_state` 仍在。 |
| 适配器重命名、一拆多 | 输出键与 `to_hf()` 一致，每个子张量单独查表，值、形状和 dtype 与参照一致。 |
| AdamW 与 FusedAdam | 从同一组可表示的权重构造两种存储布局，普通权重导出 BF16，指定的 mHC 和路由参数保留 FP32。用上图数值检测中间舍入。 |
| 没有参考文件 | 有模型声明时仍执行覆盖，缺少声明时验证显式目标和默认回退。 |
| LoRA 与 draft | 分别验证合并后基础参数未被改写、原生 A/B 成对、draft 前缀只加一次、整数索引逐位相同。无需启用下游不支持的组合。 |
| 流式与分布式 | 键名、顺序、形状、dtype 与元数据一致。跨 rank 映射冲突或不支持的转换在传输前可诊断。每步无额外文件头读取、全模型聚合或新增集体通信。 |

下游回归可以沿用 [Qwen3-0.6B 的两步 GRPO 用例](https://github.com/NVIDIA-NeMo/RL/blob/5899dfc7cd213815b155b1615b5215094f9b9943/tests/functional/L1_Functional_Tests_AutoModel.sh#L39-L44)。显式启用 AutoModel 和 TE，确认首次加载成功、第一次训练更新后再次 refit 并完成生成。保留默认 HF 对照和原有 KL 检查。两步测试能发现加载失败，敏感权重的精度仍需直接比较张量值。

## 5. 交付顺序

| 阶段 | 改动 | 进入下一阶段的条件 |
| --- | --- | --- |
| ① AutoModel | 提取公共过滤与单张量转换，沿用既有适配器。补无适配器、重命名和一拆多测试。 | 既有 HF 文件和 PEFT 加载测试通过，过滤差异逐项确认。 |
| ② AutoModel | 提取本地精度映射与解析规则。现有文件合并逻辑复用相同优先级。 | 对照 [已有映射测试](../tests/unit_tests/checkpoint/test_checkpointing.py#L1015-L1130) 和 [文件合并测试](../tests/unit_tests/checkpoint/test_consolidate_safetensors.py#L280-L319)，新增两种训练存储布局的验证。 |
| ③ NeMo RL | 升级依赖，先迁移已验证的全量 refit 路径，再验证 LoRA、draft 和并行场景。 | 对照通过后逐项删除重复规则。若发现差异，可独立回退下游接入，继续使用原路径。 |

### 评审时最值得讨论的两个问题

1. **是否在第一阶段同时收窄旧的后缀过滤？** 建议先统一模块状态的定义，把可能改变导出键集合的适配器调整放到独立变更中。
2. **缺少可靠的逐键精度信息时，谁决定回退？** 建议 AutoModel 提供已知映射并保留文件导出的默认语义，由下游决定是否继续沿用该模型的旧 refit 路径。

---

源码基线为 [AutoModel `e18280fa`](https://github.com/NVIDIA-NeMo/Automodel/commit/e18280fa86854235eb764b12eff32bfba7d31294) 和 [NeMo RL `5899dfc`](https://github.com/NVIDIA-NeMo/RL/commit/5899dfc7cd213815b155b1615b5215094f9b9943)。本文只提议接口和验证方法，未对新接口执行训练或性能测试。
