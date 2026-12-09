# HyperParallel 昇腾超节点训练体验

## 1.实验介绍

HyperParallel 是面向昇腾超节点的分布式并行加速库，旨在彻底简化分布式训练编程。与lamaFactory 的深度联动，进一步扩展了 FSDP 后端能力，能够在不侵入用户代码的前提下，通过自定义通信融合与显存复用等核心技术，保持易用性的同时提升效率。本次在单机 4 卡上完成 Qwen3-0.6B 的 FSDP2 全参微调，只需修改一行 LlamaFactory 训练配置，即可启用 HyperParallel 后端。

## 2.实验内容

本实验环境最低要求为**单机4卡**

### 2.1 环境安装

```bash
# 安装 HyperParallel
git clone https://gitcode.com/mindspore/hyper-parallel
cd hyper-parallel && pip install -e .

pip install "hatchling>=1.18.0" editables modelscope transformers==5.16.0
# 安装 LlamaFactory
cd /workspace && git clone https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory && pip install -e ".[torch,metrics]" --no-build-isolation

# 安装 PyTorch
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1

# 安装 torch-npu 以支持昇腾 NPU
pip install torch-npu==2.7.1.post10
```

### 2.2 训练配置

在 LlamaFactory 中使用 HyperParallel 作为 FSDP2 后端进行训练，需准备两个配置文件：**Accelerate FSDP2 配置**和 **LlamaFactory 训练配置**。

#### 2.2.1 Accelerate FSDP2 配置

编辑 `examples/accelerate/fsdp2_config.yaml`  配置文件使用 <span style="color:#ff0000">**4卡**</span> 进行微调训练

```yaml
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: FSDP
downcast_bf16: 'no'
fsdp_config:
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_cpu_ram_efficient_loading: true
  fsdp_offload_params: false
  fsdp_reshard_after_forward: true
  fsdp_state_dict_type: FULL_STATE_DICT
  fsdp_version: 2
machine_rank: 0
main_training_function: main
mixed_precision: bf16  # or fp16
num_machines: 1  # the number of nodes
num_processes: 4  # the number of GPUs in all nodes
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

#### 2.2.2 LlamaFactory 训练配置

编辑`examples/ascend/qwen3_full_sft_fsdp2.yaml`使用**HyperParallel**进行训练加速

```yaml
# Start FSDP2 fine-tuning
# accelerate launch \
#     --config_file examples/accelerate/fsdp2_config.yaml \
#     src/train.py examples/ascend/qwen3_full_sft_fsdp2.yaml
# Change `num_processes` in fsdp2_config.yaml to 16 in A3

### model
model_name_or_path: /workspace/LlamaFactory/models/Qwen3-0.6B
trust_remote_code: true
use_v1_kernels: true
flash_attn: fa2

### method
stage: sft
do_train: true
finetuning_type: full

### HyperParallel
use_hyper_parallel: true

### dataset
dataset: alpaca_en_demo
template: qwen3
cutoff_len: 2048
max_samples: 100
overwrite_cache: true
preprocessing_num_workers: 16
dataloader_num_workers: 4

### output
output_dir: saves/Qwen3-0.6B/full/sft
logging_steps: 1
save_steps: 500
max_steps: 15
plot_loss: true
overwrite_output_dir: true
save_only_model: false
report_to: none  # choices: [none, wandb, tensorboard, swanlab, mlflow]

### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 1
learning_rate: 1.0e-5
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 1800
resume_from_checkpoint: null
```

### 2.3 下载模型权重

```
cd /workspace/LlamaFactory && mkdir -p models/Qwen3-0.6B
cd models/Qwen3-0.6B
modelscope download --model Qwen/Qwen3-0.6B --local_dir .
```

### 2.4 启动训练

**执行命令**

```bash
cd /workspace/LlamaFactory
accelerate launch \
    --config_file examples/accelerate/fsdp2_config.yaml \
    src/train.py examples/ascend/qwen3_full_sft_fsdp2.yaml
```

**结果片段参考**

```bash
...
{'loss': '1.666', 'grad_norm': '14.38', 'learning_rate': '0', 'epoch': '0.07692'}
{'loss': '1.6', 'grad_norm': '11.13', 'learning_rate': '5e-06', 'epoch': '0.1538'}
{'loss': '1.447', 'grad_norm': '10.89', 'learning_rate': '1e-05', 'epoch': '0.2308'}
{'loss': '1.478', 'grad_norm': '10.9', 'learning_rate': '9.855e-06', 'epoch': '0.3077'}
{'loss': '1.141', 'grad_norm': '6.988', 'learning_rate': '9.427e-06', 'epoch': '0.3846'}
{'loss': '1.326', 'grad_norm': '5.542', 'learning_rate': '8.743e-06', 'epoch': '0.4615'}
{'loss': '1.595', 'grad_norm': '6.628', 'learning_rate': '7.84e-06', 'epoch': '0.5385'}
{'loss': '1.672', 'grad_norm': '6.174', 'learning_rate': '6.773e-06', 'epoch': '0.6154'}
{'loss': '1.103', 'grad_norm': '4.318', 'learning_rate': '5.603e-06', 'epoch': '0.6923'}
{'loss': '1.201', 'grad_norm': '8.005', 'learning_rate': '4.397e-06', 'epoch': '0.7692'}
{'loss': '1.377', 'grad_norm': '5.245', 'learning_rate': '3.227e-06', 'epoch': '0.8462'}
{'loss': '1.332', 'grad_norm': '4.751', 'learning_rate': '2.16e-06', 'epoch': '0.9231'}
{'loss': '0.8845', 'grad_norm': '5.217', 'learning_rate': '1.257e-06', 'epoch': '1'}
{'loss': '1.133', 'grad_norm': '6.742', 'learning_rate': '5.727e-07', 'epoch': '1.077'}
{'loss': '1.196', 'grad_norm': '4.817', 'learning_rate': '1.453e-07', 'epoch': '1.154'}
...
***** train metrics *****
  epoch                    =     1.1538
  total_flos               =    78013GF
  train_loss               =     1.3434
  train_runtime            = 0:00:14.29
  train_samples_per_second =      8.392
  train_steps_per_second   =      1.049
Figure saved at: saves/Qwen3-0.6B/full/sft/training_loss.png
...
```
