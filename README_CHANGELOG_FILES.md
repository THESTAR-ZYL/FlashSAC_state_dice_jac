# 文件改动说明

本文档按文件标注相对官方 FlashSAC 的改动内容，便于 code review 与复现实验。算法与用法概览见 [README_IMPROVEMENTS.md](README_IMPROVEMENTS.md)。

**图例**

| 标记 | 含义 |
|------|------|
| 🆕 | 新增文件 |
| ✏️ | 修改文件 |
| 📎 | 参考文件（未接入主训练路径） |
| ➖ | 未改动（相对上游） |

---

## 一、改动总览

```
FlashSAC-main/
├── 🆕 README_IMPROVEMENTS.md          # 改进功能说明
├── 🆕 CHANGELOG_FILES.md              # 本文件
├── ✏️ configs/
│   ├── flashSAC_base.yaml
│   └── agent/flashSAC.yaml
├── ✏️ train.py
├── ✏️ scripts/
│   ├── run_humanoid_bench.sh          # 重写：多 GPU + DICE 对比
│   └── run_isaaclab.sh                # 重写：多 GPU + DICE 对比
├── ✏️ flash_rl/
│   ├── common/logger.py
│   ├── agents/
│   │   ├── 🆕 flashSAC/state_classifier.py
│   │   ├── 🆕 flashSAC/dice.py
│   │   ├── ✏️ flashSAC/agent.py
│   │   ├── ✏️ flashSAC/update.py
│   │   ├── ✏️ utils/network.py
│   │   ├── 📎 train_net.py
│   │   └── 📎 train_dice_final.py
│   └── envs/__init__.py               # ➖ extract_max_episode_steps 已存在，train.py 新调用
└── scripts/run_{mujoco,dmc,...}.sh    # ➖ 仍为上游串行脚本
```

---

## 二、新增文件

### `flash_rl/agents/flashSAC/state_classifier.py` 🆕

| 项 | 内容 |
|----|------|
| 来源 | 从 `train_net.py` 中 `StateDensityRatioNetwork` 抽取并改写 |
| 职责 | 仅状态的密度比分类器 MLP（3 层 ReLU + 线性头） |

**主要符号与接口**

| 符号/方法 | 说明 |
|-----------|------|
| `forward(obs)` | 输出 BCE 用 logit，clamp 到 [-10, 10] |
| `_raw_density_ratio(logit)` | 按 `edit` 映射 raw ω：`sigmoid_odds` / `softplus` / `exp`，上限 30 |
| `get_density_ratio(obs)` | `ω / (1 + ω)`，输出 (0, 1) 区间的重要性权重 |

---

### `flash_rl/agents/flashSAC/dice.py` 🆕

| 项 | 内容 |
|----|------|
| 来源 | 从 `train_dice_final.py` 抽取训练与加权逻辑 |
| 职责 | 分类器一步训练 + batch 权重计算 |

**函数**

| 函数 | 输入 | 输出/行为 |
|------|------|-----------|
| `train_state_classifier(...)` | recent buffer（正）、replay buffer（负） | BCE loss；指标 `dice/loss`, `dice/pos_acc`, `dice/neg_acc` |
| `compute_density_weights(...)` | batch 观测 | 调用 `get_density_ratio`，再 clamp 到 `[dice_min_weight, dice_max_weight]` |

**采样细节**：正负样本各随机索引 `dice_batch_size` 条，非整 batch 采样。

---

### `README_IMPROVEMENTS.md` 🆕

改进版功能说明、配置表、快速开始与架构图（中文）。

---

### `CHANGELOG_FILES.md` 🆕

本文件，逐文件改动索引。

---

## 三、核心算法文件

### `flash_rl/agents/flashSAC/agent.py` ✏️

**新增 import**

- `dice.compute_density_weights`, `dice.train_state_classifier`
- `state_classifier.StateDensityRatioNetwork`

**新增工具函数**

| 函数 | 行号约 | 作用 |
|------|--------|------|
| `resolve_recent_buffer_max_length(...)` | 32–43 | `recent_buffer_max_length <= 0` 时返回 `max_episode_steps × num_train_envs` |

**`FlashSACConfig` 新增字段**

```
use_state_classifier, recent_buffer_max_length, recent_buffer_min_length,
state_classifier_hidden_dim, state_classifier_learning_rate,
state_classifier_warmup_updates, state_classifier_update_period,
dice_batch_size, dice_edit, dice_pos_label, dice_neg_label,
dice_min_weight, dice_max_weight, dice_apply_to_critic, dice_apply_to_actor,
q_jac_lambda, q_jac_steps, q_jac_use_policy_action,
fused_critic_forward, fused_actor_forward
```

**`FlashSACAgent.__init__` 改动**

| 改动 | 说明 |
|------|------|
| `self._state_classifier_step = 0` | 分类器独立步计数 |
| `use_state_classifier=True` 时 | 创建分类器、Adam 优化器、recent buffer |
| recent buffer 容量 | 调用 `resolve_recent_buffer_max_length`，自动时打印日志 |

**`process_transition` 改动**

- 每条 transition 同时写入 `_recent_buffer`（若启用 DICE）

**新增方法**

| 方法 | 调用时机 | 行为 |
|------|----------|------|
| `_state_classifier_buffers_ready()` | 内部 | 两 buffer 长度均 ≥ `dice_batch_size` |
| `maybe_train_state_classifier()` | `train.py` 每 interaction step | 与 RL update 解耦；按 `state_classifier_update_period` 训练分类器 |

**`update()` 改动**

| 阶段 | 行为 |
|------|------|
| 权重计算 | 对 batch `observation` 计算 critic/actor 的 `density_weights`（当前实现两者同源） |
| 监控指标 | `dice/weights_*`, `dice/ess` |
| 网络更新 | 传入 `_update_networks(..., critic_density_weights, actor_density_weights, update_step=...)` |
| 不再在 update 内训练分类器 | 训练已移至 `maybe_train_state_classifier` |

**`_update_networks` 改动**

- 新增参数 `critic_density_weights`, `actor_density_weights`, `update_step`
- 传给 `update_actor` / `update_critic` 时受 `dice_apply_to_*` 控制
- 传入 Q-Jac 与 fused forward 相关参数

**`save()` / `load()` 改动**

| 新增 checkpoint 文件 | 内容 |
|---------------------|------|
| `state_classifier.pt` | 分类器 `state_dict` |
| `state_classifier_optimizer.pt` | 分类器优化器 |
| `agent_state.pt` 扩展 | 增加 `state_classifier_step` |

---

### `flash_rl/agents/flashSAC/update.py` ✏️

**新增函数**

| 函数 | 说明 |
|------|------|
| `_effective_jac_lambda(...)` | Q-Jac 系数线性衰减 |
| `_compute_q_jacobian_loss(...)` | `||∇_a Q||²`；用 `critic.eager_network` 避免 compile+create_graph 冲突 |

**`update_actor` 改动**

| 项 | 改动 |
|----|------|
| 新参数 | `density_weights`, `fused_forward` |
| fused 模式 | 拼接 `actor_observation` 与 `actor_next_observation` 一次前向 |
| 损失 | `E[k(s) · (α log π - Q)]`；`density_weights` 非空时逐样本加权 |
| 损失符号 | 统一为 `temp_value * log_probs - q`（SAC 标准形式） |

**`update_critic` 改动**

| 项 | 改动 |
|----|------|
| 新参数 | `density_weights`, `q_jac_lambda`, `q_jac_steps`, `q_jac_use_policy_action`, `update_step`, `fused_forward` |
| fused 模式 | 合并 (s,a) 与 (s',a') 的 target/pred critic 前向 |
| TD loss | CE loss 按 `density_weights` 加权 |
| 总 loss | `td_loss + effective_jac_lambda * jac_loss` |
| 监控 | `critic/td_loss`, `critic/bellman_mse`, `critic/jac_*`, `critic/jac_lambda_eff` |

**`update_temperature`**

- 未改；注释标明不做 occupancy 加权。

---

### `flash_rl/agents/utils/network.py` ✏️

| 改动 | 说明 |
|------|------|
| `self.eager_network = network` | 保存 compile 前的原始 module |
| 用途 | Q-Jacobian 中 `autograd.grad(..., create_graph=True)` 必须走 eager 前向 |

---

## 四、训练入口与配置

### `train.py` ✏️

| 位置 | 改动 |
|------|------|
| import | `extract_max_episode_steps` |
| agent 初始化前 | 构建 `env_info`：注入 `num_train_envs`、`max_episode_steps`（供 recent buffer 自动容量） |
| 训练循环 | 在 `process_transition` 之后、`agent.update()` 之前调用 `maybe_train_state_classifier()` 并写日志 |

```python
# 约 160–161 行
if hasattr(agent, "maybe_train_state_classifier"):
    logger.update_metric(**agent.maybe_train_state_classifier())
```

---

### `configs/agent/flashSAC.yaml` ✏️

**新增 / 变更的配置块**

| 配置块 | 当前默认值 | 说明 |
|--------|------------|------|
| `use_state_classifier` | `True` | DICE 总开关 |
| `recent_buffer_max_length` | `0` | 0 = 自动 |
| `recent_buffer_min_length` | `256` | 传给 buffer（DICE 训练实际看 `dice_batch_size`） |
| `state_classifier_*` | 见 yaml | 分类器结构与训练频率 |
| `dice_*` | 见 yaml | 映射、label smoothing、权重 clamp、apply 开关 |
| `q_jac_*` | λ=0.001, steps=200000 | Q Jacobian 正则 |
| `fused_*_forward` | `true` | Actor/Critic 合并前向 |

---

### `configs/flashSAC_base.yaml` ✏️

| 字段 | 改动 |
|------|------|
| `run_name` | 🆕 `'${env.env_name}_seed${seed}'`，供 W&B 显示名 |
| `project_name` | 改为 `'FlashSAC_FlashSAC'`（用户项目名） |
| `entity_name` | 用户 W&B entity |
| `logger_type` | 默认 `'wandb'`（上游多为 tensorboard） |

---

### `flash_rl/common/logger.py` ✏️

**`WandbTrainerLogger.__init__`**

| 改动 | 说明 |
|------|------|
| 读取 `cfg.run_name` | 非空时 `wandb.init(..., name=run_name)` |
| 设为 `null` | 回退 W&B 随机名 |

`TensorboardTrainerLogger` 未改。

---

## 五、批量运行脚本

### 对比：新脚本 vs 上游脚本

| 特性 | `run_mujoco.sh` 等（➖ 未改） | `run_humanoid_bench.sh` / `run_isaaclab.sh`（✏️ 重写） |
|------|------------------------------|------------------------------------------------------|
| 执行方式 | 串行 `for` 循环 | 后台并行 + 槽位调度 |
| GPU 分配 | 无，默认 cuda:0 | `CUDA_VISIBLE_DEVICES` 按卡分配 |
| 多任务上限 | 1 | `NUM_GPUS × JOBS_PER_GPU` |
| DICE 对比 | 无 | `USE_STATE_CLASSIFIER_FLAGS` 网格 |
| 独立 venv | 无 | `.venv-hbench` / `.venv-isaac` 自动检测 |
| 日志 | 终端输出 | `logs/{humanoid_bench,isaaclab}/*.log` |
| W&B 命名 | 无 | `run_name`, `group_name` 带 dice/nodice 后缀 |

---

### `scripts/run_humanoid_bench.sh` ✏️

**用途**：Humanoid Bench（CPU 仿真 + GPU 网络）多 GPU 批量实验。

**环境变量（均可覆盖）**

| 变量 | 默认 | 说明 |
|------|------|------|
| `GPU_IDS` | 空 → 全部 GPU | 空格分隔物理 GPU 编号 |
| `JOBS_PER_GPU` | `1` | 每卡最大并行 train.py 进程数 |
| `NUM_TRAIN_ENVS` | `1` | 传给 `num_train_envs` |
| `LOG_DIR` | `logs/humanoid_bench` | 任务日志目录 |
| `USE_STATE_CLASSIFIER_FLAGS` | `true false` | DICE / baseline 网格 |
| `UV_PROJECT_ENVIRONMENT` | 自动 `.venv-hbench` | Humanoid Bench 专用 venv |

**实验网格（脚本内可编辑）**

```bash
env_names=( "h1-walk-v0" "h1-balance_simple-v0" "h1-stair-v0" "h1-slide-v0" )
seeds=( 0 1000 2000 3000 4000 )
```

**单任务 `train.py` overrides（`launch_job` 内）**

| 类别 | 关键 overrides |
|------|----------------|
| 实验标识 | `run_name=${env}_seed${seed}_{dice\|nodice}`, `group_name=humanoid_bench_{dice\|nodice}` |
| DICE | `agent.use_state_classifier=${true\|false}` |
| 环境 | `env=humanoid_bench`, `env.env_name`, `num_env_steps=1_000_000` |
| CPU 仿真推荐 | `num_train_envs=1`, `agent.buffer_device_type=cpu`, `sample_batch_size=512`, `use_amp=false` |
| GPU 网络 | `agent.device_type=cuda` |

**调度逻辑**

```
pick_gpu_with_free_slot()  → 选负载最低且未满的 GPU
wait_for_slot()            → 维持 running ≤ MAX_PARALLEL
launch_job()               → 子 shell 后台启动，重定向日志
```

**子进程环境**

```bash
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${gpu_id}"
```

**用法示例**

```bash
bash scripts/run_humanoid_bench.sh
GPU_IDS="0 1 2" JOBS_PER_GPU=1 USE_STATE_CLASSIFIER_FLAGS="true" bash scripts/run_humanoid_bench.sh
```

---

### `scripts/run_isaaclab.sh` ✏️

**用途**：Isaac Lab（GPU 仿真）多 GPU 批量实验。结构与 Humanoid Bench 脚本相同，差异如下：

| 项 | Humanoid Bench | Isaac Lab |
|----|----------------|-----------|
| venv | `.venv-hbench` | `.venv-isaac` |
| 依赖检查 | `humanoid_bench` | `isaaclab` |
| 额外 env | `MUJOCO_*` | `OMNI_KIT_ACCEPT_EULA=YES` |
| 默认 `NUM_TRAIN_ENVS` | 1 | **1024** |
| 默认 `USE_STATE_CLASSIFIER_FLAGS` | `true false` | **`true`** |
| `LOG_DIR` | `logs/humanoid_bench` | `logs/isaaclab` |
| W&B group | `humanoid_bench_{dice\|nodice}` | `isaaclab_{dice\|nodice}` |

**实验网格（脚本内）**

```bash
env_names=( "Isaac-Repose-Cube-Shadow-Direct-v0" )
seeds=( 0 1000 2000 3000 4000 )
```

**单任务 overrides 要点（GPU 仿真推荐）**

| 参数 | 值 |
|------|-----|
| `num_env_steps` | `50_000_896` |
| `num_train_envs` | `${NUM_TRAIN_ENVS}`（默认 1024） |
| `agent.buffer_device_type` | `cuda` |
| `agent.sample_batch_size` | `2048` |
| `agent.use_amp` | `true` |
| `agent.compile_mode` | `max-autotune-no-cudagraphs` |
| `updates_per_interaction_step` | `2` |
| `n_step` | `3` |
| `agent.buffer_max_length` | `10_000_000` |
| `agent.buffer_min_length` | `100_000` |

**用法示例**

```bash
bash scripts/run_isaaclab.sh
GPU_IDS="0" USE_STATE_CLASSIFIER_FLAGS="true false" bash scripts/run_isaaclab.sh
```

---

### 未改动的批量脚本 ➖

以下脚本仍为上游**串行**风格，无多 GPU / DICE 网格：

| 文件 | 环境 |
|------|------|
| `scripts/run_mujoco.sh` | MuJoCo |
| `scripts/run_dmc.sh` | DMC |
| `scripts/run_maniskill.sh` | ManiSkill |
| `scripts/run_mujoco_playground.sh` | MuJoCo Playground |
| `scripts/run_genesis.sh` | Genesis |
| `scripts/run_myosuite.sh` | MyoSuite |

如需 DICE 对比，可参照 `run_humanoid_bench.sh` 的 `launch_job` 模板自行扩展。

---

## 六、参考文件（未接入主路径）

### `flash_rl/agents/train_net.py` 📎

独立实验脚本中的 `StateDensityRatioNetwork` 原始定义与训练循环。逻辑已迁移至 `state_classifier.py` + `dice.py` + `agent.py`；**`train.py` 不调用此文件**。

### `flash_rl/agents/train_dice_final.py` 📎

独立 DICE 训练流程参考（含完整 buffer、分类器、RL 更新）。主训练路径已集成至 FlashSAC agent；保留作对照与超参参考。

---

## 七、未改动但相关的上游文件 ➖

| 文件 | 说明 |
|------|------|
| `flash_rl/agents/__init__.py` | 仍通过 `FlashSACConfig(**cfg_dict)` 注入新字段，本身无逻辑改动 |
| `flash_rl/agents/flashSAC/network.py` | Actor/Critic 结构未改 |
| `flash_rl/agents/flashSAC/layer.py` | 仍使用 `UnitBatchNorm` |
| `flash_rl/buffers/torch_buffer.py` | 无改动；DICE 复用现有 `sample(idxs)` |
| `flash_rl/envs/__init__.py` | `extract_max_episode_steps` 为上游已有函数 |
| `README.md` | 官方 FlashSAC 说明，未改 |

---

## 八、Checkpoint 文件变化

训练 save 目录在 upstream 基础上可能多出：

```
step{N}/
├── actor.pt / critic.pt / target_critic.pt / temperature.pt   # 原有
├── reward_normalizer.pt                                       # 原有（若启用）
├── agent_state.pt                                             # 扩展：state_classifier_step
├── state_classifier.pt                                        # 🆕
└── state_classifier_optimizer.pt                                # 🆕
```

`use_state_classifier=false` 时不会创建分类器相关文件。

---

## 九、日志指标变化

| 前缀 | 新增指标 | 产生位置 |
|------|----------|----------|
| `dice/` | `loss`, `pos_acc`, `neg_acc` | `maybe_train_state_classifier` → `dice.py` |
| `dice/` | `weights_mean/std/min/max`, `weights_min/max_actor`, `ess` | `agent.update()` |
| `critic/` | `td_loss`, `bellman_mse`, `jac_loss`, `jac_grad_norm_mean`, `jac_lambda_eff` | `update.py` |

---

## 十、快速定位：想改 X 该看哪个文件

| 目标 | 文件 |
|------|------|
| 开关 DICE | `configs/agent/flashSAC.yaml` → `use_state_classifier` |
| 改密度比映射 | `state_classifier.py` + `dice_edit` |
| 改分类器训练频率 | `state_classifier_update_period`, `dice_batch_size` |
| 改 recent buffer 大小 | `recent_buffer_max_length`（0=自动） |
| 改 Actor/Critic 加权方式 | `update.py` + `dice_apply_to_*` |
| 改 Q-Jac 强度 | `q_jac_lambda`, `q_jac_steps` |
| 改 W&B run 名 | `flashSAC_base.yaml` → `run_name` 或脚本 `--overrides run_name=...` |
| 批量跑 Humanoid Bench | `scripts/run_humanoid_bench.sh` |
| 批量跑 Isaac Lab | `scripts/run_isaaclab.sh` |
| 改 GPU 并行度 | 脚本环境变量 `GPU_IDS`, `JOBS_PER_GPU` |
