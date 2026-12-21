# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Experimental streaming export of complete HF tensors for online weight updates."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from nemo_automodel.shared.parameter_names import is_module_extra_state

_Weight = tuple[str, Tensor]
_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@dataclass(frozen=True)
class _ExportRules:
    convert: Callable[[str, Tensor], Iterable[_Weight]] = lambda key, value: ((key, value),)
    drop: Callable[[str], bool] = lambda key: False
    requires_fp32: Callable[[str], bool] = lambda key: False


def _prepare_hf_weights(model: nn.Module, dtype: torch.dtype | None) -> tuple[_ExportRules, list[_Weight]]:
    """Validate all local inputs before starting any DTensor collective."""
    if dtype is not None and dtype not in _FLOAT_DTYPES:
        raise ValueError(f"Unsupported HF export dtype: {dtype}")
    capabilities = getattr(type(model), "ModelCapabilities", None)
    layout = getattr(capabilities, "hf_export_layout", None)
    adapter = getattr(model, "state_dict_adapter", None)
    if layout == "identity" and adapter is None:
        rules = _ExportRules()
    elif layout == "adapter" and adapter is not None:
        rules = adapter._hf_export_rules()
    else:
        raise ValueError(f"Unsupported HF export model or missing adapter: {type(model).__name__}")

    if getattr(model, "mtp", None) is not None:
        raise ValueError("Streaming HF export does not support MTP")
    if hasattr(model, "lm_head") and (
        model.lm_head is None
        or model.model.embed_tokens is None
        or len(model.model.layers) != model.config.num_hidden_layers
    ):
        raise ValueError("Streaming HF export requires a complete model, not a pipeline stage")

    # OSFT state-dict hooks can gather factors before the first exported weight.
    if any(name.rpartition(".")[2].startswith("osft_") for name, _ in model.named_parameters()):
        raise ValueError("Streaming HF export does not support OSFT")

    sources: list[_Weight] = []
    for name, value in model.state_dict(keep_vars=True).items():
        if is_module_extra_state(name) or rules.drop(name):
            continue
        if not isinstance(value, Tensor):
            raise TypeError(f"Expected a tensor for {name}, got {type(value).__name__}")
        if getattr(value, "_nemo_model_owned_grad_divisor", None) is not None or any(
            part.startswith("lora_") for part in name.split(".")
        ):
            raise ValueError(f"Unsupported model-owned or LoRA weight: {name}")
        if (
            value.layout != torch.strided
            or value.is_meta
            or value.is_quantized
            or value.is_complex()
            or (value.is_floating_point() and value.dtype not in _FLOAT_DTYPES)
        ):
            raise ValueError(f"Unsupported HF source {name}: {value.device}, {value.dtype}")
        if value.dtype != torch.float32 and rules.requires_fp32(name):
            raise ValueError(f"{name} requires FP32, got {value.dtype}")
        sources.append((name, value))
    if not sources:
        raise ValueError("HF export requires a nonempty model")
    return rules, sources


def inspect_hf_export_sources(model: nn.Module, *, dtype: torch.dtype | None = None) -> tuple[str, list[_Weight]]:
    """Return the validated layout and ordered local sources before DTensor materialization.

    Callers can compare source metadata across workers before iterating the export.
    The returned tensors reference live model state and must stay local.
    """
    _, sources = _prepare_hf_weights(model, dtype)
    return model.ModelCapabilities.hf_export_layout, sources


def _convert_one(name: str, source: Tensor, rules: _ExportRules, dtype: torch.dtype | None) -> Iterator[_Weight]:
    value = source.detach()
    full = value.full_tensor() if isinstance(value, DTensor) else value
    for key, tensor in rules.convert(name, full):
        if is_module_extra_state(key) or rules.drop(key):
            continue
        if isinstance(tensor, DTensor) or not isinstance(tensor, Tensor):
            raise TypeError(f"Expected a complete tensor for {key}")
        if rules.requires_fp32(key):
            if tensor.dtype != torch.float32:
                raise ValueError(f"{name} -> {key} requires FP32, got {tensor.dtype}")
        elif dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        yield key, tensor.detach().contiguous()


@torch.no_grad()
def _iter_hf_weights(rules: _ExportRules, sources: list[_Weight], dtype: torch.dtype | None) -> Iterator[_Weight]:
    seen = set()
    for name, source in sources:
        for key, tensor in _convert_one(name, source, rules, dtype):
            if key in seen:
                raise ValueError(f"Duplicate HF key {key} from {name}")
            seen.add(key)
            yield key, tensor
            del tensor


def export_hf_weights(model: nn.Module, *, dtype: torch.dtype | None = None) -> Iterator[tuple[str, Tensor]]:
    """Stream borrowed, contiguous HF weights from a stationary native model.

    All ranks in each source mesh must exhaust the stream in the same order.
    Keep the model unchanged until asynchronous consumers finish reading.

    Args:
        model: Complete model explicitly supporting streaming HF export.
        dtype: Target for ordinary floating weights. None preserves source precision.

    Returns:
        An ordered iterator of unique names and detached, full tensors.
    """
    rules, sources = _prepare_hf_weights(model, dtype)
    return _iter_hf_weights(rules, sources, dtype)
