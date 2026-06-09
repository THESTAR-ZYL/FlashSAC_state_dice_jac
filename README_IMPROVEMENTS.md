# FlashSAC 改进说明

本文档总结在官方 [FlashSAC](README.md) 基础上所做的算法、训练流程与实验基础设施改进。适用于 Humanoid Bench、Isaac Lab 等环境的 DICE 对比实验。

---

## 概览

| 模块 | 改进内容 |
|------|----------|
| 算法 | DICE 状态密度比分类器 + Q Jacobian 正则 |
| 训练循环 | 分类器与 Actor/Critic 解耦更新 |
| 配置 | 新增 20+ 超参，支持 Hydra 覆盖 |
| 日志 | W&B 自定义 run 名称 |
| 脚本 | 多 GPU 并行启动、DICE/baseline 一键对比 |
| Checkpoint | 分类器权重与优化器可保存/恢复 |

---

## 1. DICE 状态密度比分类器

### 动机

Off-policy RL 中 replay buffer 混合了不同策略的数据，分布偏移会导致 Critic/Actor 更新偏差。借鉴 DICE 思路，用**仅依赖状态**的二分类器估计占用密度比 \(\omega(s) = d^\pi(s) / d^D(s)\)，并对 batch 样本加权。

### 新增文件

```
flash_rl/agents/flashSAC/
  state_classifier.py   # StateDensityRatioNetwork
  dice.py               # 分类器训练 + 权重计算
```

### 工作流程

```
环境交互
    ├── 主 replay buffer（历史混合数据，负样本）
    └── recent buffer（当前策略近期数据，正样本）
              ↓
    训练 StateDensityRatioNetwork（BCE，label smoothing）
              ↓
    对 batch 计算 k(s) = ω / (1 + ω) ∈ (0, 1)
              ↓
    加权 Critic TD loss / Actor policy loss
```

### 核心实现

**分类器**（`state_classifier.py`）：

- 3 层 MLP，输入为 critic 观测维度
- 训练：正样本来自 `recent_buffer`，负样本来自主 `replay_buffer`
- 推理：`logit → raw ω`（由 `dice_edit` 决定）→ `ω / (1 + ω)` 映射到 (0, 1)

**权重映射**（`dice_edit`）：

| 值 | raw ω 计算 |
|----|------------|
| `sigmoid_odds`（默认） | `p / (1 - p)`，`p = sigmoid(logit)` |
| `softplus` | `softplus(logit)` |
| `exp` | `exp(logit)` |

raw ω 上限为 30.0，再经 `ω / (1 + ω)` 压缩到 (0, 1)。

**损失加权**（`update.py`）：

- Critic：`L_Q = E[k(s) · L_TD]`（分类 distributional TD）
- Actor：`J_π = E[k(s) · (α log π - Q)]`

### 训练时机（与 Actor/Critic 解耦）

| 阶段 | 触发条件 | 行为 |
|------|----------|------|
| 分类器训练 | 每个 interaction step；recent + replay 均 ≥ `dice_batch_size` | `train.py` 调用 `maybe_train_state_classifier()` |
| 权重应用 | 每次 `agent.update()`（主 buffer 满足 `buffer_min_length` 后） | `compute_density_weights()` 加权 Actor/Critic |

分类器可在 RL 尚未开始更新前就开始训练；权重仅在 Critic/Actor 更新时使用。

### Recent Buffer 容量

`recent_buffer_max_length: 0` 时自动设为：

```
max_episode_steps × num_train_envs
```

由 `resolve_recent_buffer_max_length()` 在 agent 初始化时解析。Humanoid Bench（单 env、约 1000 步/episode）下约为 **1000 条** transition。

---

## 2. Q Jacobian 正则

在 Critic 更新中增加 \(\|\nabla_a Q(s,a)\|^2\) 惩罚，抑制 Q 对动作的过度敏感。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `q_jac_lambda` | `0.001` | 正则系数 |
| `q_jac_steps` | `200000` | 线性衰减步数；0 表示不衰减 |
| `q_jac_use_policy_action` | `false` | `false`：在 buffer 动作处求导；`true`：在 \(\pi(s)\) 处求导 |

实现上使用 `critic.eager_network()` 做前向（`torch.compile` 与 `create_graph=True` 不兼容）。可与 DICE 权重叠加：`jac_loss = mean(k(s) · ||∇_a Q||²)`。

日志指标：`critic/jac_loss`、`critic/jac_grad_norm_mean`、`critic/jac_lambda_eff`。

---

## 3. Fused Forward（性能选项）

| 参数 | 默认 | 说明 |
|------|------|------|
| `fused_critic_forward` | `true` | 合并 (s,a) 与 (s',a') 一次 critic 前向，省显存/提速 |
| `fused_actor_forward` | `true` | 合并 s 与 s' 一次 actor 前向 |

设为 `false` 可回退传统分离前向，峰值显存更低。

---

## 4. 配置与开关层级

### 总开关

```yaml
use_state_classifier: True   # False 时等同原始 FlashSAC，DICE 相关参数无效
```

### DICE 子开关

```yaml
dice_apply_to_critic: true   # 权重是否用于 Critic
dice_apply_to_actor: true    # 权重是否用于 Actor
```

### 完整 DICE 配置（`configs/agent/flashSAC.yaml`）

```yaml
use_state_classifier: True
recent_buffer_max_length: 0          # 0 = 自动
recent_buffer_min_length: 256
state_classifier_hidden_dim: 256
state_classifier_learning_rate: 1e-4
state_classifier_update_period: 1    # 每 N 个 interaction step 训练一次分类器
dice_batch_size: 256
dice_edit: 'sigmoid_odds'
dice_pos_label: 0.9                  # label smoothing 正样本标签
dice_neg_label: 0.1
dice_min_weight: 0
dice_max_weight: 1.0
dice_apply_to_critic: true
dice_apply_to_actor: true
```

### 命令行覆盖示例

```bash
# 开启 DICE
--overrides agent.use_state_classifier=true

# 关闭 DICE（baseline）
--overrides agent.use_state_classifier=false

# 只加权 Critic
--overrides agent.dice_apply_to_actor=false
```

---

## 5. W&B 日志改进

### 自定义 Run 名称

`configs/flashSAC_base.yaml`：

```yaml
run_name: '${env.env_name}_seed${seed}'
logger_type: 'wandb'
```

`flash_rl/common/logger.py` 将 `run_name` 传入 `wandb.init(name=...)`。

### 字段说明

| 配置项 | W&B 字段 | 用途 |
|--------|----------|------|
| `project_name` | Project | 项目 |
| `entity_name` | Entity | 用户/团队 |
| `group_name` | Group | 实验分组 |
| `run_name` | **Run 名称** | 单次 run 显示名 |

### DICE 相关日志指标

| 指标 | 含义 |
|------|------|
| `dice/loss` | 分类器 BCE loss |
| `dice/pos_acc` / `dice/neg_acc` | 正/负样本分类准确率 |
| `dice/weights_mean` / `std` / `min` / `max` | batch 权重统计 |
| `dice/ess` | 有效样本量（Effective Sample Size） |

---

## 6. 多 GPU 并行实验脚本

### Humanoid Bench — `scripts/run_humanoid_bench.sh`

- **多卡负载均衡**：自动检测 GPU，按 `JOBS_PER_GPU` 限制每卡并行任务数
- **DICE 对比**：`USE_STATE_CLASSIFIER_FLAGS="true false"` 同一 grid 跑 baseline + DICE
- **独立 venv**：自动使用 `.venv-hbench`（与 Isaac Lab 环境隔离）
- **日志**：`logs/humanoid_bench/{env}_seed{seed}_{dice|nodice}_gpu{id}.log`
- **W&B 分组**：`humanoid_bench_dice` / `humanoid_bench_nodice`

```bash
# 默认：全部 GPU，每卡 1 任务，DICE + baseline 各跑一遍
bash scripts/run_humanoid_bench.sh

# 指定 GPU，只跑 DICE
GPU_IDS="0 1 2" USE_STATE_CLASSIFIER_FLAGS="true" bash scripts/run_humanoid_bench.sh

# 每卡 2 个并行任务（显存允许时）
GPU_IDS="0 1" JOBS_PER_GPU=2 bash scripts/run_humanoid_bench.sh
```

Humanoid Bench 推荐 CPU 仿真 + GPU 网络配置（脚本内已设置）：

| 参数 | 值 |
|------|-----|
| `num_train_envs` | 1 |
| `agent.sample_batch_size` | 512 |
| `agent.use_amp` | false |
| `agent.buffer_device_type` | cpu |
| `agent.device_type` | cuda |

### Isaac Lab — `scripts/run_isaaclab.sh`

结构同上，默认 `NUM_TRAIN_ENVS=1024`，使用 `.venv-isaac`，日志目录 `logs/isaaclab/`。

---

## 7. Checkpoint 扩展

保存 checkpoint 时新增：

```
step{N}/
  state_classifier.pt
  state_classifier_optimizer.pt
  agent_state.pt          # 含 state_classifier_step
```

`load()` 时若存在 `state_classifier.pt` 且 `use_state_classifier=True`，会自动恢复分类器与优化器状态。

---

## 8. 修改文件清单

| 文件 | 改动 |
|------|------|
| `flash_rl/agents/flashSAC/state_classifier.py` | **新增** 状态密度比网络 |
| `flash_rl/agents/flashSAC/dice.py` | **新增** 分类器训练与权重计算 |
| `flash_rl/agents/flashSAC/agent.py` | DICE 集成、recent buffer、解耦训练、save/load |
| `flash_rl/agents/flashSAC/update.py` | 密度权重、Q Jacobian、fused forward |
| `configs/agent/flashSAC.yaml` | DICE / Q-Jac / fused 超参 |
| `configs/flashSAC_base.yaml` | `run_name`、W&B 默认配置 |
| `flash_rl/common/logger.py` | W&B `name` 支持 |
| `train.py` | 每 step 调用 `maybe_train_state_classifier()` |
| `scripts/run_humanoid_bench.sh` | 多 GPU 并行 + DICE 对比 |
| `scripts/run_isaaclab.sh` | 多 GPU 并行 + DICE 对比 |

参考实现（未接入主训练路径，保留作对照）：

- `flash_rl/agents/train_net.py` — 原始分类器网络定义
- `flash_rl/agents/train_dice_final.py` — 独立 DICE 训练脚本

---

## 9. 快速开始

### 单次训练（Humanoid Bench + DICE）

```bash
# 安装 Humanoid Bench 环境
UV_PROJECT_ENVIRONMENT=.venv-hbench uv sync --extra humanoid-bench

# 训练
CUDA_VISIBLE_DEVICES=0 uv run python train.py \
  --config_name flashSAC_base \
  --overrides env=humanoid_bench \
  --overrides env.env_name=h1-walk-v0 \
  --overrides seed=0 \
  --overrides run_name=h1-walk-v0_seed0_dice \
  --overrides group_name=humanoid_bench_dice \
  --overrides agent.use_state_classifier=true \
  --overrides agent.buffer_device_type=cpu \
  --overrides agent.sample_batch_size=512 \
  --overrides agent.use_amp=false \
  --overrides logger_type=wandb
```

### Baseline 对比

```bash
--overrides agent.use_state_classifier=false \
--overrides run_name=h1-walk-v0_seed0_nodice \
--overrides group_name=humanoid_bench_nodice
```

### 批量实验

```bash
GPU_IDS="0 1 2 3" USE_STATE_CLASSIFIER_FLAGS="true false" \
  bash scripts/run_humanoid_bench.sh
```

---

## 10. 架构示意

```mermaid
flowchart TB
    subgraph interaction [每个 Interaction Step]
        ENV[环境 step] --> RB[Replay Buffer]
        ENV --> REC[Recent Buffer]
        REC --> SC_TRAIN[训练 State Classifier]
        RB --> SC_TRAIN
    end

    subgraph update [每次 agent.update]
        RB --> SAMPLE[采样 batch]
        SC[State Classifier] --> WEIGHT[k s 权重]
        SAMPLE --> WEIGHT
        WEIGHT --> CRIT[Critic 加权 TD + Q-Jac]
        WEIGHT --> ACT[Actor 加权 SAC]
    end

    interaction --> update
```

---

## 11. 与原始 FlashSAC 的差异

| 方面 | 原始 FlashSAC | 当前改进版 |
|------|---------------|------------|
| Off-policy 修正 | 无 | DICE 状态密度比加权 |
| Critic 正则 | 无 | Q Jacobian（可选衰减） |
| 分类器训练 | — | 与 RL 更新解耦，按 env step 训练 |
| Recent buffer | — | 自动容量 = episode 长度 × env 数 |
| 实验脚本 | 串行单卡 | 多 GPU 并行 + DICE/baseline 网格 |
| W&B | 随机 run 名 | 可配置 `run_name` |
| Checkpoint | Actor/Critic/Temp | + State Classifier |

关闭 `use_state_classifier: false` 且 `q_jac_lambda: 0` 时，行为接近原始 FlashSAC（仍保留 fused forward 等性能选项）。

---

## 参考

- 原始 FlashSAC 论文与安装说明：[README.md](README.md)
- FlashSAC 项目页：https://holiday-robot.github.io/FlashSAC/
- DICE 相关参考实现：`flash_rl/agents/train_dice_final.py`
