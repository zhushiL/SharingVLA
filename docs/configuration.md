# 配置参考

| 阶段 | 配置文件 |
| --- | --- |
| Action Policy 预训练 | `configs/policy_action/pretrain.yaml` |
| Action Policy 后训练 | `configs/policy_action/post_train.yaml` |
| 完整 VLA 预训练 | `configs/policy_vla/mid_train.yaml` |
| 完整 VLA 后训练 | `configs/policy_vla/post_train.yaml` |

单数据集和多数据集共用这四份配置，通过 `data.data_name`、`data.train_path` 和 `data.norm_stats_file` 切换。配置分为 `model`、`data`、`train`，可直接编辑，也可用命令行覆盖单个字段：

```bash
bash train.sh tasks/train_vla.py configs/policy_vla/mid_train.yaml \
  --train.micro_batch_size 1 --train.vlm_lr 1e-6
```

## 权重来源

| 参数 | 含义 |
| --- | --- |
| `model.spatial_encoder_path` | DA3-LARGE 权重目录，用于初始化 `spatial_encoder` 的 Transformer 主干 |
| `model.vlm_path` | 首次组装 VLA 时使用的 Qwen3.5-2B 目录 |
| `model.action_policy_path` | 独立策略导出的 `hf_ckpt/action_policy/`；独立预训练可不填，独立后训练和 mid_train 需填写 |
| `model.model_path` | 完整 VLA 的 `hf_ckpt/`；与 `vlm_path`、`action_policy_path` 互斥 |

模型类型由训练入口决定。部署包包含 `config.json`、模型权重、`vla_cli.yaml` 和 `runtime_assets/`。完整 VLA 另含 Qwen 的 `vlm_backbone/`。

## 数据与动作

| 参数 | 含义 |
| --- | --- |
| `data.train_path` | 单数据集目录，或多数据集清单 |
| `data.data_name` | 机器人映射名，或 `multi` |
| `data.norm_stats_file` | 训练使用的归一化统计 |
| `data.cameras` | 独立策略为左腕、右腕；VLA 为头部、左腕、右腕 |
| `wrist_image_size` / `head_image_size` | 保存在模型配置中，腕部固定 224、头部固定 256 |
| `data.video_backend` | `torchcodec` 或 `pyav` |
| `train.action_dim` | 实际动作维度 |
| `train.max_action_dim` / `train.max_state_dim` | 动作 / 数据管线中的状态维度，包含预留 padding |
| `train.chunk_size` | 每次生成的动作步数，示例为 50 |
| `train.num_steps` | 动作去噪步数，示例为 5 |

相机与原生数据字段映射、统计计算见 [数据指南](data.md)。

动作与状态均按 `data.joints` 顺序拼接，每项在末尾补零至预留宽度。训练动作和 RTC 前缀继续补零至 `train.max_action_dim`。

双腕 DA3 将最后一对局部层和全局层输出沿通道拼接为 2048 维。双腕各自通过共享的 2×2 卷积和 RMSNorm 生成 64 个 patch token，相机 token 通过共享的线性投影和 RMSNorm 映射；同时每腕从 `observation.state` 提取 7D 状态（`minmax` 归一化夹爪开合 + 未归一化的绝对 6D 旋转，`observation.state.end.position` 保持 `identity` 不做归一化），经共享两层 MLP 和 RMSNorm 生成 1 个状态 token。每腕按 `[state, cam, 64 patches]` 排列，加上该腕的 `view_embed` 后按左、右腕顺序拼接，共 132 个观测 token。

## 学习率、冻结与监督

| 参数 | 含义 |
| --- | --- |
| `train.lr` | 基础学习率，也是模块学习率的回退值 |
| `train.spatial_encoder_lr` | 独立预训练时，`spatial_encoder` 中预训练 Transformer 主干的学习率。默认为 `train.lr` 的 0.1 倍。下采样卷积、相机投影、状态投影和视角嵌入使用 `train.lr` |
| `train.state_dropout` | 训练时按样本将每腕 7D 状态 token 替换为可学习 mask token 的概率，范围 `[0.0, 1.0]`，代码默认 `0.0`（四份示例 YAML 默认 `0.2`；设为 `1.0` 时训练与推理均完全屏蔽状态） |
| `train.vlm_lr` | 完整 VLA 的 Qwen 语言模型和头部视觉塔共用的学习率 |
| `train.freeze_action_policy` | 完整 VLA 默认 true，冻结动作策略主干 |
| `train.unfreeze_mot_layers` | 代码默认 false；`mid_train.yaml` 默认 true，配合 `freeze_action_policy=true` 解冻动作侧 6 个 MoT 耦合 block（第 3/6/9/12/15/18 层） |
| `train.use_subtask_loss` | 仅完整 VLA；**mid_train 示例默认 true**，后训练示例默认 false |
| `train.language_loss_weight` / `train.action_loss_weight` | 两个损失的权重，示例均为 1.0 |
| `train.history_memory` | 头部历史帧数，默认 3，设为 0 时只看当前帧 |
| `train.history_stride` | 相邻历史帧的间隔，单位为数据帧或控制步，默认 30，必须为正 |
| `train.tokenizer_max_length` / `train.subtask_max_length` | 当前固定为 72 / 100 |

## 训练资源与保存

| 参数 | 含义 |
| --- | --- |
| `train.micro_batch_size` | 每张 GPU 每次前向的样本数 |
| `train.gradient_accumulation_steps` | 梯度累积次数 |
| `train.parameter_dtype` | 默认 `float32`；可显式选 `bfloat16` 以减少存储显存 |
| `train.enable_gradient_checkpointing` | 通过重计算减少激活显存，示例开启 |
| `data.num_workers` | 每进程的数据加载 worker 数 |
| `train.output_dir` | 训练输出目录 |
| `train.max_steps` / `train.save_steps` | 总优化步数 / checkpoint 保存间隔 |
| `train.enable_resume` | 从输出目录恢复 DCP 训练状态 |
| `train.use_wandb` | 是否上传训练日志（代码默认 true，示例 YAML 设为 false） |

## RTC

`train.rtc_training.enabled` 控制是否启用 RTC。`start_ratio` 是 `[0.0, 1.0)` 内的浮点数，默认 `0.0`。RTC 关闭时，`start_ratio` 和 `max_delay_steps` 均归零。独立策略预训练示例（`pretrain.yaml`）将 `start_ratio` 设为 `0.7`，从第 `int(total_train_steps * 0.7) + 1` 步开始采样；其余三份配置（`policy_action/post_train.yaml`、`mid_train.yaml`、`policy_vla/post_train.yaml`）设为 `0.0`，从第一步开始采样。

`delay_sampling` 固定为 `uniform`。每个样本在 0 到允许上限间均匀采样整数 delay，并至少保留一个有效目标步。示例上限为：`pretrain.yaml` / `mid_train.yaml` / `policy_vla/post_train.yaml` 为 6，`policy_action/post_train.yaml` 为 4。启用时 `max_delay_steps` 必须在 `[1, chunk_size)` 内。

RTC、子任务监督和冻结参数各自独立。导出配置保留 RTC 日程供断点恢复，部署握手按 `enabled` 宣告前缀能力。在达到开启步之前保存的 checkpoint 在本阶段尚未执行 RTC 训练，`mid_train` 可能已继承独立策略的 RTC 训练。训练命令和保存恢复方式见 [训练指南](training.md)。
