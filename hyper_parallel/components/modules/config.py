# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Configuration for the ``optimized_modules`` dictionary on the model config."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, Optional


@dataclass
class OptimizedModulesConfig:
    """Defaults for the dictionary on the Transformers model config."""

    # Shared by SwiGLUMLPModule, SharedExpertModule, and GroupedExpertsModule
    swiglu_activation_dtype: Optional[Literal["input", "float32"]] = None  # Unset uses the module's policy.

    # SharedExpertModule
    shared_expert_preserve_source_layout: Optional[bool] = None  # Keep separate gate/up/down projections.
    shared_expert_swiglu_limit: Optional[float] = None  # Unset follows the source; nonpositive disables clipping.
    shared_expert_swiglu_activation_dtype: Optional[Literal["input", "float32"]] = None

    # Gate
    gate_implementation: Literal["local", "mega"] = "local"

    # ScoreCorrectedTopKRouter
    score_corrected_router_source_contract: Literal["ids_weights", "logits_weights_ids"] = "ids_weights"

    # PipelinedMhc
    mhc_shifted: bool = False
    pipelined_mhc_megakernel: bool = False  # Requires mhc_shifted.
    mhc_token_tile: int = 32  # Positive number of token rows per tile.

    # MegaMhc
    mega_mhc_backend: Literal["torch", "fused"] = "torch"


_OPTIMIZED_MODULE_FIELDS = tuple(field.name for field in fields(OptimizedModulesConfig))


def resolve_optimized_modules(*model_configs: Any) -> dict[str, Any]:
    """Apply the configuration defaults after merging nearest-first model overrides.

    Args:
        model_configs: Model configurations ordered from the current layer to the root.

    Returns:
        The effective settings without modifying the supplied model configs.
    """
    overrides = {}
    for config in model_configs:
        options = config.get("optimized_modules") if isinstance(config, Mapping) else getattr(
            config, "optimized_modules", None,
        )
        if options is None:
            continue
        for name in _OPTIMIZED_MODULE_FIELDS:
            value = options.get(name) if isinstance(options, Mapping) else getattr(options, name, None)
            if value is not None:
                overrides.setdefault(name, value)
    return asdict(OptimizedModulesConfig(**overrides))
