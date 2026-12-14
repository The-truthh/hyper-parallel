# 高性能模块配置

`optimized_modules` 是原 Transformers 模型 config 上的字典。YAML 中的字段平铺在这个字典下，分类用于查阅。模块构建时由对应的工厂、适配器或模块实例读取。

## YAML 位置

- DeepSeek V4.1 的裁剪构建入口接收 `model.optimized_modules`。[V4.1 YAML](../../examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml)

## 字段参考

字段的类型和默认值由 `OptimizedModulesConfig` 管理。构建时优先读取当前层的配置，缺省值由上层模型配置和配置类依次补齐。 [配置解析](../../hyper_parallel/components/modules/config.py#L47)

| 字段 | 取值 | 缺省行为 | 作用与读取位置 |
| --- | --- | --- | --- |
| `swiglu_activation_dtype` | `input`、`float32` | 省略时沿用各模块的规则。 | 设置 SwiGLU 的计算精度。普通 GroupedExperts 启用裁剪时使用 FP32。 [SwiGLU MLP 和 SharedExpert](../../hyper_parallel/components/modules/mlp/swiglu_mlp.py#L51) · [GroupedExperts](../../hyper_parallel/components/modules/moe/grouped_experts/grouped_experts_family.py#L75) |
| `shared_expert_preserve_source_layout` | `true`、`false`、`null` | 省略或填 `null` 时沿用模块原有布局策略。 | 控制 SharedExpert 是否保留独立的 gate/up/down 投影。DeepSeek V4.1 的 checkpoint 映射要求独立投影。 [V4.1 配置](../../hyper_parallel/models/deepseek_v41/configuration.py#L25) |
| `shared_expert_swiglu_limit` | 有限数值、`null` | 省略或填 `null` 时沿用模型原有的裁剪值。 | 设置 SharedExpert 的 SwiGLU 裁剪值，非正值关闭裁剪。 [SharedExpert](../../hyper_parallel/components/modules/moe/shared_expert.py#L424) |
| `shared_expert_swiglu_activation_dtype` | `input`、`float32`、`null` | V4.1 缺省使用 `float32`，其他模型沿用原有的激活精度。 | 设置替换后 SharedExpert 的 SwiGLU 精度。结果进入下投影前转回输入 dtype。 [SharedExpert](../../hyper_parallel/components/modules/moe/shared_expert.py#L424) |
| `gate_implementation` | `local`、`mega` | `local` | 选择普通 Gate 或 MegaGate。 [Gate](../../hyper_parallel/components/modules/moe/router.py#L625) |
| `mhc_shifted` | `true`、`false` | `false` | 启用 Pipelined mHC 的 shifted 系数接口。 [PipelinedMhc](../../hyper_parallel/components/modules/mhc/mhc_family.py#L75) |
| `pipelined_mhc_megakernel` | `true`、`false` | `false` | 启用 NPU 融合的 shifted mHC 实现，要求 `mhc_shifted: true`。 [PipelinedMhc](../../hyper_parallel/components/modules/mhc/mhc_family.py#L75) |
| `mega_mhc_backend` | `torch`、`fused` | `torch` | 选择完整 mHC 边界的 Torch 或融合后端。 [MegaMhc](../../hyper_parallel/components/modules/mhc/mhc_family.py#L206) |
| `mhc_token_tile` | 正整数 | `32` | 设置 NPU 融合 Pipelined mHC 内核中每个 tile 的 token 行数。 [PipelinedMhc](../../hyper_parallel/components/modules/mhc/mhc_family.py#L75) |

SwiGLU 精度设为 `input` 时沿用输入 dtype，设为 `float32` 时在 FP32 下计算激活。
