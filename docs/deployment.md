# 部署指南

默认部署形态为**同一局域网内双机协作**：
- **GPU 推理机（Server）**：运行本仓库的策略服务或离线网页控制台（需要 CUDA GPU）。
- **机器人主机（Client）**：运行机器人控制客户端（例如 `robot_client`），通过局域网 `ws://<SERVER_IP>:8006` 连接推理机。

> 服务端默认监听 `127.0.0.1`，局域网部署时启动命令**必须显式传 `--host 0.0.0.0`**（或绑定指定网卡 IP，如 `10.142.1.1`）；需要鉴权时两边同时设置 `--api-key` 或环境变量 `POLICY_API_KEY`。每个服务实例仅允许一个活动客户端，健康检查地址为 `http://<SERVER_IP>:8006/healthz`。

---

## 1. 准备部署包

使用训练导出的完整 `global_step_N/hf_ckpt/` 目录（复制时保持目录结构完整）：

```text
hf_ckpt/
  config.json
  model*.safetensors
  vla_cli.yaml
  vlm_backbone/          # 仅完整 VLA 需要
  runtime_assets/
    norm_stats.json
    robot_configs/*.yaml
```

独立 Action Policy 也可直接使用导出目录中的 `hf_ckpt/action_policy/`。所有资源均本地离线加载，不访问外网。

---

## 2. 方式一：命令行启动服务（`deploy.serve_policy`）

### GPU 推理机（Server）

在仓库根目录执行：

```bash
# 独立 Action Policy（默认端口 8006）
python -m deploy.serve_policy \
  --policy action_policy \
  --model_path outputs/action_posttrain/checkpoints/global_step_640/hf_ckpt \
  --host 0.0.0.0 \
  --port 8006

# 完整 VLA（需要显式指定或从 manifest 读取 robot_name）
python -m deploy.serve_policy \
  --policy vla \
  --model_path outputs/post_train/checkpoints/global_step_50000/hf_ckpt \
  --host 0.0.0.0 \
  --port 8006
```

- 多机器人权重需额外指定 `--robot_name <name>`。
- 默认返回完整动作 chunk（`--chunk_ret true --use_length -1`）；按需可传 `--dtype bfloat16|float32`、`--use_compile`。

### 机器人主机（Client）

使用独立客户端 `robot_client` 连接（将 `<SERVER_IP>` 替换为 GPU 机局域网 IP）：

```bash
# 查看各机器人平台的内置 recipe 与字段/相机布局
robot-client --list-platforms

# 1) 无硬件 dry-run 联调（默认 BiFlexiv forward-04 + TacCap，30 Hz 原生 RTC）
robot-client --host <SERVER_IP> --port 8006 --dry-run --max-steps 90

# 2) 真机推理（按平台切换 --recipe：forward-04-taccap / diagonal-02-taccap / dm-taccap00-09 / diagonal-08-taccap）
robot-client --host <SERVER_IP> --port 8006 --recipe forward-04-taccap

# 3) 独立完整 VLA 服务需传入任务文本
robot-client --host <SERVER_IP> --port 8006 --recipe forward-04-taccap --task "将物体放入容器"
```

---

## 离线网页控制台

适合需要随时切换权重、在页面实时查看观测图像与状态、或在线修改 VLA 任务文本的场景。启动阶段不加载模型、不占显存。

### GPU 推理机启动

```bash
python -m deploy.serve_console \
  --checkpoint-root outputs \
  --host 0.0.0.0 \
  --web-port 8080 \
  --port 8006
```

- 页面地址：`http://<SERVER_IP>:8080`（局域网内任意设备浏览器可打开；页面右上角可查看并复制本机各网卡的网页与 WebSocket 地址）。
- 推理端口：`ws://<SERVER_IP>:8006`，**仅在页面加载模型成功后开放**。
- 默认只允许浏览 `--checkpoint-root` 目录内的权重（可重复传多个；如需放开任意目录，显式传 `--no-restrict-checkpoints`）。

### 使用步骤

1. 浏览器打开 `http://<SERVER_IP>:8080`，选择 `hf_ckpt/` 目录并检查自动识别的策略类型、chunk 长度与 RTC 能力。
2. 选择对应的机器人配置与精度（`bfloat16`/`float32`），点击**加载**。
3. 若为完整 VLA，在页面填写并应用 `task`（控制台模式下 `metadata["task_source"] == "server"`，客户端无需传 `--task`；未设置任务前服务端返回 `{"action": None, "status": "task_required"}`，客户端自动等待；运行中更新任务不触发 reset、不清空头部历史与 RTC 前缀）。
4. 机器人主机启动客户端连接 `ws://<SERVER_IP>:8006`；更换权重前先断开客户端，再在页面点击**卸载**。

---

## 3. 观测与动作协议简述

客户端按当前机器人平台发送原生字段，服务端统一负责缩放、归一化及反归一化（返回原生绝对动作，客户端无需再叠加 `state`）：

| 字段 | 格式 | 适用策略 |
| --- | --- | --- |
| 腕部图像（如 `observation.images.left_wrist` / `right_wrist`） | RGB `uint8 [H, W, 3]` | 两种 |
| `observation.state` | `float32 [action_dim]`，按对应机器人原生字段顺序 | 两种 |
| `observation.images.head` | 按时间从旧到新排列的 RGB `uint8 [T, H, W, 3]`，`T = history_memory + 1` | 仅 VLA |
| `task` | 全局任务字符串（控制台模式下由页面提供） | 仅 VLA |

- 新连接或新 episode 的首个请求必须为 `{"reset": True, "robo_name": metadata["robot_name"]}`。
- 完整 VLA 默认 `history_memory=3`、`history_stride=30`（按 30 Hz 控制步采 `t-90, t-60, t-30, t` 四帧，episode 开头以首帧补齐），客户端应按控制步持续缓存并在推理时发送完整序列。
- 腕部与头部相机键名以 checkpoint 的机器人配置（或控制台 `metadata["observation_schema"]`）为准。

---

## RTC 与 delay 测试

RTC（Real-Time Chunking）能力由 checkpoint 决定，可通过握手 `metadata` 中的 `prefix_conditioned` 和 `rtc_training_max_delay_steps` 判断。客户端在请求中附带当前已承诺执行的原生动作前缀即可：

```python
request = {
    **observation,
    "rtc_action_prefix": committed_actions,      # float32 [delay, action_dim]
    "rtc_prefix_length": len(committed_actions), # 1 <= delay <= rtc_training_max_delay_steps
}
```

服务端返回的动作块前 `delay` 步保留原前缀，客户端按实际执行进度接续（`robot_client` 默认已内置完整的异步 RTC 队列与过期丢弃逻辑）。

### 延迟压测与离线轨迹评估

在服务启动后，可直接用录制数据测量局域网端到端延迟与 RTC 前缀一致性（不会驱动真机）：

```bash
python scripts/test_delay.py \
  --host <SERVER_IP> \
  --port 8006 \
  --data-path ../data/<dataset_dir> \
  --control-hz 30 \
  --output outputs/delay/report.json
```

离线开环误差评估（不依赖实时服务）：

```bash
python scripts/open_loop_eval.py \
  --model_path outputs/action_posttrain/checkpoints/global_step_640/hf_ckpt \
  --robo_name robot1 \
  --data_path ../data/<dataset_dir> \
  --traj_ids 0 1 --use_bf16 --video-backend pyav \
  --save_plot_path outputs/open_loop
```
