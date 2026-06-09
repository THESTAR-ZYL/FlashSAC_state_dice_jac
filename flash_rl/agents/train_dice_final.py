import os
import sys

# 添加项目根目录到 Python 路径，确保能找到 environments 模块
# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（fast_td3_dice 的父目录）
project_root = os.path.dirname(current_dir)
# 将项目根目录添加到 sys.path（如果还没有）
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import warnings

# humanoid_bench 部分资产仍 `import gym`，会在多次 import 时刷 Gym→Gymnasium 弃用横幅；在此按模块与文案抑制，避免淹没训练日志。
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"gym(\.|$).*")
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"gym(\.|$).*",
    message=r".*Gym has been unmaintained.*",
)

os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
if sys.platform != "darwin":
    os.environ["MUJOCO_GL"] = "egl"
else:
    os.environ["MUJOCO_GL"] = "glfw"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
# os.environ["WANDB_MODE"] = "offline"

import random
import time

import tqdm
import wandb
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler

from tensordict import TensorDict, from_module

from fast_td3_utils import EmpiricalNormalization, SimpleReplayBuffer, save_params
from train_ratio_params import get_args
from train_net import Actor, Critic, DensityRatioNetwork, StateDensityRatioNetwork
from dormant_neuron_tracker import DormantNeuronTracker
from plastictiy_tracker import PlasticityTracker

torch.set_float32_matmul_precision("high")


try:
    import jax.numpy as jnp
except ImportError:
    pass

def embedding_variance_simple(emb):
    return emb.var(dim=0).sum().item()
    



def main():
    args = get_args()
    print(args)
    
    # 默认的run_name
    run_name = f"{args.env_name}__seed={args.seed}__utd={args.utd}__decoupled={args.abla_decoupled}__use_dice={args.use_dice}"
    
    # # 如果设置了replay_ratio_schedule，打印调度信息
    # if args.replay_ratio_schedule is not None and args.replay_ratio_schedule_steps is not None and args.mode != "rr-adaptive":
    #     print(f"使用replay_ratio调度: {args.replay_ratio_schedule}")
    #     print(f"步数边界: {args.replay_ratio_schedule_steps}")
    #     print(f"调度说明: [0, {args.replay_ratio_schedule_steps[0]}) -> rr={args.replay_ratio_schedule[0]}")
    #     for i in range(1, len(args.replay_ratio_schedule_steps)):
    #         print(f"  [{args.replay_ratio_schedule_steps[i-1]}, {args.replay_ratio_schedule_steps[i]}) -> rr={args.replay_ratio_schedule[i]}")
    #     print(f"  [{args.replay_ratio_schedule_steps[-1]}, +∞) -> rr={args.replay_ratio_schedule[-1]}")
    #     # 如果需要，可以在这里覆盖run_name
    #     run_name = f"{args.env_name}__seed={args.seed}__{args.replay_ratio_schedule}"  
    if args.abla_decoupled == False and args.use_dice == False:
        run_name = f"{args.env_name}__seed={args.seed}__utd={args.utd}__orignial_fasttd3"
    amp_enabled = args.amp and args.cuda and torch.cuda.is_available()
    amp_device_type = (
        "cuda"
        if args.cuda and torch.cuda.is_available()
        else "mps" if args.cuda and torch.backends.mps.is_available() else "cpu"
    )
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    scaler = GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)

    if args.use_wandb:
        wandb.init(
            project=args.project,
            name=run_name,
            config=vars(args),
            save_code=True,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    if not args.cuda:
        device = torch.device("cpu")
    else:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{args.device_rank}")
        elif torch.backends.mps.is_available():
            device = torch.device(f"mps:{args.device_rank}")
        else:
            raise ValueError("No GPU available")
    print(f"Using device: {device}")

    if args.env_name.startswith("h1hand-") or args.env_name.startswith("h1-"):
        from environments.humanoid_bench_env import HumanoidBenchEnv

        env_type = "humanoid_bench"
        envs = HumanoidBenchEnv(args.env_name, args.num_envs, device=device)
        eval_envs = envs
        render_env = HumanoidBenchEnv(
            args.env_name, 1, render_mode="rgb_array", device=device
        )
    elif args.env_name.startswith("Isaac-"):
        from environments.isaaclab_env import IsaacLabEnv

        env_type = "isaaclab"
        envs = IsaacLabEnv(
            args.env_name,
            device.type,
            args.num_envs,
            args.seed,
            action_bounds=args.action_bounds,
        )
        eval_envs = envs
        render_env = envs
    else:
        from environments.mujoco_playground_env import make_env

        # TODO: Check if re-using same envs for eval could reduce memory usage
        env_type = "mujoco_playground"
        envs, eval_envs, render_env = make_env(
            args.env_name,
            args.seed,
            args.num_envs,
            args.num_eval_envs,
            args.device_rank,
            use_tuned_reward=args.use_tuned_reward,
            use_domain_randomization=args.use_domain_randomization,
            use_push_randomization=args.use_push_randomization,
        )

    n_act = envs.num_actions
    n_obs = envs.num_obs if type(envs.num_obs) == int else envs.num_obs[0]
    if envs.asymmetric_obs:
        n_critic_obs = (
            envs.num_privileged_obs
            if type(envs.num_privileged_obs) == int
            else envs.num_privileged_obs[0]
        )
    else:
        n_critic_obs = n_obs
    action_low, action_high = -1.0, 1.0

    if args.obs_normalization:
        obs_normalizer = EmpiricalNormalization(shape=n_obs, device=device)
        critic_obs_normalizer = EmpiricalNormalization(
            shape=n_critic_obs, device=device
        )
    else:
        obs_normalizer = nn.Identity()
        critic_obs_normalizer = nn.Identity()

    actor = Actor(
        n_obs=n_obs,
        n_act=n_act,
        num_envs=args.num_envs,
        device=device,
        init_scale=args.init_scale,
        hidden_dim=args.actor_hidden_dim,
    )
    actor_detach = Actor(
        n_obs=n_obs,
        n_act=n_act,
        num_envs=args.num_envs,
        device=device,
        init_scale=args.init_scale,
        hidden_dim=args.actor_hidden_dim,
    )
    # Copy params to actor_detach without grad
    from_module(actor).data.to_module(actor_detach)
    policy = actor_detach.explore

    qnet = Critic(
        n_obs=n_critic_obs,
        n_act=n_act,
        hidden_dim=args.critic_hidden_dim,
        device=device,
        num_atoms=args.num_atoms,
        v_min=args.v_min,
        v_max=args.v_max,
    )
    qnet_target = Critic(
        n_obs=n_critic_obs,
        n_act=n_act,
        hidden_dim=args.critic_hidden_dim,
        device=device,
        num_atoms=args.num_atoms,
        v_min=args.v_min,
        v_max=args.v_max,
    )
    qnet_target.load_state_dict(qnet.state_dict())

    q_optimizer = optim.AdamW(
        list(qnet.parameters()),
        lr=args.critic_learning_rate,
        weight_decay=args.weight_decay,
    )
    actor_optimizer = optim.AdamW(
        list(actor.parameters()),
        lr=args.actor_learning_rate,
        weight_decay=args.weight_decay,
    )

    rb = SimpleReplayBuffer(
        n_env=args.num_envs,
        buffer_size=args.buffer_size,
        n_obs=n_obs,
        n_act=n_act,
        n_critic_obs=n_critic_obs,
        asymmetric_obs=envs.asymmetric_obs,
        playground_mode=env_type == "mujoco_playground",
        n_steps=args.num_steps,
        gamma=args.gamma,
        device=device,
    )
    if args.use_dice:
        recent_rb = SimpleReplayBuffer(
            n_env=args.num_envs,
            buffer_size=args.recent_buffer_size,
            n_obs=n_obs,
            n_act=n_act,
            n_critic_obs=n_critic_obs,
            asymmetric_obs=envs.asymmetric_obs,
            playground_mode=env_type == "mujoco_playground",
            n_steps=args.num_steps,
            gamma=args.gamma,
            device=device,
        )
        recent_buffer = recent_rb  # 统一变量名

        # 旧版：状态-动作分类器（保留注释，方便回滚）
        # density_ratio_net = DensityRatioNetwork(
        #     n_critic_obs=n_critic_obs,
        #     n_act=n_act,
        #     hidden_dim=args.critic_hidden_dim,
        #     device=device,
        #     edit=args.edit,
        # )

        # 新版：只用状态训练分类器
        density_ratio_net = StateDensityRatioNetwork(
            n_critic_obs=n_critic_obs,
            hidden_dim=args.critic_hidden_dim,
            device=device,
            edit=args.edit,
        )

        dice_optimizer = optim.AdamW(
            density_ratio_net.parameters(),
            lr=args.dice_learning_rate,
            weight_decay=args.weight_decay
        )
        print(f"DICE enabled: recent_buffer_size={args.recent_buffer_size}, dice_batch_size={args.dice_batch_size}")
    else:
        recent_buffer = None
        density_ratio_net = None

    policy_noise = args.policy_noise
    noise_clip = args.noise_clip
    

    # 初始化休眠神经元跟踪器（完全对齐ReDo代码）
    dormant_tracker = DormantNeuronTracker(
        tau=0.1,  # 休眠阈值：相对分数 ≤ 0.1 的神经元被认为是休眠的
        max_recent_passes=1,  # 只保留最近一次forward pass，完全对齐ReDo
    )
    # 注册Actor和Critic网络
    dormant_tracker.register_model(actor, "actor")
    dormant_tracker.register_model(qnet.qnet1, "critic_q1")
    dormant_tracker.register_model(qnet.qnet2, "critic_q2")
    # === 新增：初始化可塑性追踪器 (s-Rank & Feature Norm) ===
    plasticity_tracker = PlasticityTracker(s_rank_threshold=1e-3)

    def evaluate():
        obs_normalizer.eval()
        num_eval_envs = eval_envs.num_envs
        episode_returns = torch.zeros(num_eval_envs, device=device)
        episode_lengths = torch.zeros(num_eval_envs, device=device)
        done_masks = torch.zeros(num_eval_envs, dtype=torch.bool, device=device)

        if env_type == "isaaclab":
            obs = eval_envs.reset(random_start_init=False)
        else:
            obs = eval_envs.reset()

        # Run for a fixed number of steps
        for _ in range(eval_envs.max_episode_steps):
            with torch.no_grad(), autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
            ):
                obs = normalize_obs(obs)
                actions = actor(obs)

            next_obs, rewards, dones, _ = eval_envs.step(actions.float())
            episode_returns = torch.where(
                ~done_masks, episode_returns + rewards, episode_returns
            )
            episode_lengths = torch.where(
                ~done_masks, episode_lengths + 1, episode_lengths
            )
            done_masks = torch.logical_or(done_masks, dones)
            if done_masks.all():
                break
            obs = next_obs

        obs_normalizer.train()
        return episode_returns.mean().item(), episode_lengths.mean().item()

    def render_with_rollout():
        obs_normalizer.eval()

        # Quick rollout for rendering
        if env_type == "humanoid_bench":
            obs = render_env.reset()
            renders = [render_env.render()]
        elif env_type == "isaaclab":
            raise NotImplementedError(
                "We don't support rendering for IsaacLab environments"
            )
        else:
            obs = render_env.reset()
            render_env.state.info["command"] = jnp.array([[1.0, 0.0, 0.0]])
            renders = [render_env.state]
        for i in range(render_env.max_episode_steps):
            with torch.no_grad(), autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
            ):
                obs = normalize_obs(obs)
                actions = actor(obs)
            next_obs, _, done, _ = render_env.step(actions.float())
            if env_type == "mujoco_playground":
                render_env.state.info["command"] = jnp.array([[1.0, 0.0, 0.0]])
            if i % 2 == 0:
                if env_type == "humanoid_bench":
                    renders.append(render_env.render())
                else:
                    renders.append(render_env.state)
            if done.any():
                break
            obs = next_obs

        if env_type == "mujoco_playground":
            renders = render_env.render_trajectory(renders)

        obs_normalizer.train()
        return renders

    def update_main(data, logs_dict, density_weights=None):
        """
        更新Critic网络
        
        Args:
            data: 采样得到的batch数据
            logs_dict: 用于记录日志的字典
            density_weights: DICE density ratio权重，如果为None则不使用加权
        """
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            if envs.asymmetric_obs:
                critic_observations = data["critic_observations"]
                next_critic_observations = data["next"]["critic_observations"]
            else:
                critic_observations = observations
                next_critic_observations = next_observations
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            if args.disable_bootstrap:
                bootstrap = (~dones).float()
            else:
                bootstrap = (truncations | ~dones).float()

            clipped_noise = torch.randn_like(actions)
            clipped_noise = clipped_noise.mul(policy_noise).clamp(
                -noise_clip, noise_clip
            )

            next_state_actions = (actor(next_observations) + clipped_noise).clamp(
                action_low, action_high
            )

            with torch.no_grad():
                qf1_next_target_projected, qf2_next_target_projected = (
                    qnet_target.projection(
                        next_critic_observations,
                        next_state_actions,
                        rewards,
                        bootstrap,
                        args.gamma,
                    )
                )
                qf1_next_target_value = qnet_target.get_value(qf1_next_target_projected)
                qf2_next_target_value = qnet_target.get_value(qf2_next_target_projected)
                if args.use_cdq:
                    qf_next_target_dist = torch.where(
                        qf1_next_target_value.unsqueeze(1)
                        < qf2_next_target_value.unsqueeze(1),
                        qf1_next_target_projected,
                        qf2_next_target_projected,
                    )
                    qf1_next_target_dist = qf2_next_target_dist = qf_next_target_dist
                else:
                    qf1_next_target_dist, qf2_next_target_dist = (
                        qf1_next_target_projected,
                        qf2_next_target_projected,
                    )

            qf1, qf2 = qnet(critic_observations, actions)
            
            # 计算loss
            qf1_loss_per_sample = -torch.sum(
                qf1_next_target_dist * F.log_softmax(qf1, dim=1), dim=1
            )
            qf2_loss_per_sample = -torch.sum(
                qf2_next_target_dist * F.log_softmax(qf2, dim=1), dim=1
            )
            
            # 如果提供了density weights，使用权重进行加权
            if density_weights is not None:
                qf1_loss = (qf1_loss_per_sample * density_weights).mean()
                qf2_loss = (qf2_loss_per_sample * density_weights).mean()
            else:
                qf1_loss = qf1_loss_per_sample.mean()
                qf2_loss = qf2_loss_per_sample.mean()
            
            qf_loss = qf1_loss + qf2_loss

        q_optimizer.zero_grad(set_to_none=True)
        scaler.scale(qf_loss).backward()
        scaler.unscale_(q_optimizer)

        critic_grad_norm = torch.nn.utils.clip_grad_norm_(
            qnet.parameters(),
            max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
        )
        
        
        scaler.step(q_optimizer)
        scaler.update()

        logs_dict["buffer_rewards"] = rewards.mean()
        logs_dict["critic_grad_norm"] = critic_grad_norm.detach()
        logs_dict["qf_loss"] = qf_loss.detach()
        logs_dict["qf_max"] = qf1_next_target_value.max().detach()
        logs_dict["qf_min"] = qf1_next_target_value.min().detach()
        return logs_dict

    def update_pol(data, logs_dict,density_weights=None):
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            critic_observations = (
                data["critic_observations"]
                if envs.asymmetric_obs
                else data["observations"]
            )

            qf1, qf2 = qnet(critic_observations, actor(data["observations"]))
            qf1_value = qnet.get_value(F.softmax(qf1, dim=1))
            qf2_value = qnet.get_value(F.softmax(qf2, dim=1))
            if args.use_cdq:
                qf_value = torch.minimum(qf1_value, qf2_value)
            else:
                qf_value = (qf1_value + qf2_value) / 2.0
            if density_weights is not None:
                actor_loss = -(qf_value.squeeze(-1) * density_weights).mean()
            else:
                actor_loss = -qf_value.mean()

        actor_optimizer.zero_grad(set_to_none=True)
        scaler.scale(actor_loss).backward()
        scaler.unscale_(actor_optimizer)
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(
            actor.parameters(),
            max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
        )
        scaler.step(actor_optimizer)
        scaler.update()
        logs_dict["actor_grad_norm"] = actor_grad_norm.detach()
        logs_dict["actor_loss"] = actor_loss.detach()
        return logs_dict

    if args.compile:
        mode = None
        update_main = torch.compile(update_main, mode=mode)
        update_pol = torch.compile(update_pol, mode=mode)
        policy = torch.compile(policy, mode=mode)
        normalize_obs = torch.compile(obs_normalizer.forward, mode=mode)
        normalize_critic_obs = torch.compile(critic_obs_normalizer.forward, mode=mode)
    else:
        normalize_obs = obs_normalizer.forward
        normalize_critic_obs = critic_obs_normalizer.forward

    if envs.asymmetric_obs:
        obs, critic_obs = envs.reset_with_critic_obs()
        critic_obs = torch.as_tensor(critic_obs, device=device, dtype=torch.float)
    else:
        obs = envs.reset()
    if args.checkpoint_path:
        # Load checkpoint if specified
        torch_checkpoint = torch.load(
            f"{args.checkpoint_path}", map_location=device, weights_only=False
        )
        actor.load_state_dict(torch_checkpoint["actor_state_dict"])
        obs_normalizer.load_state_dict(torch_checkpoint["obs_normalizer_state"])
        critic_obs_normalizer.load_state_dict(
            torch_checkpoint["critic_obs_normalizer_state"]
        )
        qnet.load_state_dict(torch_checkpoint["qnet_state_dict"])
        qnet_target.load_state_dict(torch_checkpoint["qnet_target_state_dict"])
        global_step = torch_checkpoint["global_step"]
    else:
        global_step = 0

    dones = None
    pbar = tqdm.tqdm(total=args.total_timesteps, initial=global_step)
    start_time = None
    desc = ""

    # 第 0 步评估：主循环里的 eval 写在「global_step % 100 == 0 and start_time is not None」内，
    # 且第 0 步往往尚未满足 learning_starts，因此永远进不去。此处在首次交互前做一次 baseline。
    if args.eval_interval > 0 and global_step == 0:
        print(f"Evaluating at global step {global_step}")
        eval_avg_return, eval_avg_length = evaluate()
        if env_type in ["humanoid_bench", "isaaclab"]:
            if envs.asymmetric_obs:
                obs, critic_obs = envs.reset_with_critic_obs()
                critic_obs = torch.as_tensor(critic_obs, device=device, dtype=torch.float)
            else:
                obs = envs.reset()
        if args.use_wandb:
            wandb.log(
                {
                    "eval_avg_return": eval_avg_return,
                    "eval_avg_length": eval_avg_length,
                    "frame": global_step * args.num_envs,
                },
                step=global_step,
            )

    while global_step < args.total_timesteps:
        logs_dict = TensorDict()
        if (
            start_time is None
            and global_step >= args.measure_burnin + args.learning_starts
        ):
            start_time = time.time()
            measure_burnin = global_step

        with torch.no_grad(), autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            norm_obs = normalize_obs(obs)
            actions = policy(obs=norm_obs, dones=dones)

        next_obs, rewards, dones, infos = envs.step(actions.float())
        truncations = infos["time_outs"]

        if envs.asymmetric_obs:
            next_critic_obs = infos["observations"]["critic"]

        # Compute 'true' next_obs and next_critic_obs for saving
        true_next_obs = torch.where(
            dones[:, None] > 0, infos["observations"]["raw"]["obs"], next_obs
        )
        if envs.asymmetric_obs:
            true_next_critic_obs = torch.where(
                dones[:, None] > 0,
                infos["observations"]["raw"]["critic_obs"],
                next_critic_obs,
            )
        transition = TensorDict(
            {
                "observations": obs,
                "actions": torch.as_tensor(actions, device=device, dtype=torch.float),
                "next": {
                    "observations": true_next_obs,
                    "rewards": torch.as_tensor(
                        rewards, device=device, dtype=torch.float
                    ),
                    "truncations": truncations.long(),
                    "dones": dones.long(),
                },
            },
            batch_size=(envs.num_envs,),
            device=device,
        )
        if envs.asymmetric_obs:
            transition["critic_observations"] = critic_obs
            transition["next"]["critic_observations"] = true_next_critic_obs

        obs = next_obs
        if envs.asymmetric_obs:
            critic_obs = next_critic_obs

        # 将数据添加到replay buffer（所有数据都添加，用于训练）
        rb.extend(transition)
        
        # 同时将当前策略产生的数据添加到正样本池（recent_buffer），用于DICE训练
        # 注意：使用完整的transition，包括critic_observations（如果存在）
        if args.use_dice and recent_buffer is not None:
            recent_buffer.extend(transition)

        batch_size = args.batch_size // args.num_envs
        dice_size = args.dice_batch_size // args.num_envs
        if global_step > args.learning_starts:

            # 训练DICE density ratio网络
            if args.use_dice and density_ratio_net is not None and recent_buffer is not None:
                if (global_step >= args.dice_warmup_steps and 
                    global_step % args.dice_update_frequency == 0):
                    # 采样正样本（recent buffer，当前策略）
                    pos_data = recent_buffer.sample(dice_size)
                    if pos_data is not None:
                        # 获取正样本状态（state-only 分类器不再使用 action）
                        if envs.asymmetric_obs:
                            pos_critic_obs = normalize_critic_obs(pos_data["critic_observations"])
                        else:
                            pos_critic_obs = normalize_obs(pos_data["observations"])
                        
                        # 采样负样本（replay buffer，历史策略）
                        neg_data = rb.sample(dice_size)
                        if envs.asymmetric_obs:
                            neg_critic_obs = normalize_critic_obs(neg_data["critic_observations"])
                        else:
                            neg_critic_obs = normalize_obs(neg_data["observations"])
                        
                        # 合并正负样本状态
                        all_critic_obs = torch.cat([pos_critic_obs, neg_critic_obs], dim=0)
                        # all_actions = torch.cat([pos_actions, neg_actions], dim=0)  # 旧版 state-action 输入
                        pos_count = pos_critic_obs.shape[0]
                        neg_count = neg_critic_obs.shape[0]
                        labels = torch.cat([
                            torch.full((pos_count, 1), 0.9, device=device),  # 近期数据 -> 高信度 (0.9)
                            torch.full((neg_count, 1), 0.1, device=device),  # 全局数据 -> 低信度 (0.1)
                        ], dim=0)
                        
                        # 训练density ratio网络
                        dice_optimizer.zero_grad(set_to_none=True)
                        with autocast(
                            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
                        ):
                            logits = density_ratio_net(all_critic_obs)
                            dice_loss = F.binary_cross_entropy_with_logits(logits, labels)
                        scaler.scale(dice_loss).backward()
                        scaler.step(dice_optimizer)
                        scaler.update()
                        
                        # 记录DICE相关指标
                        logs_dict["dice/dice_loss"] = dice_loss.detach()    
            # 采样计算dice权重
            utd = args.utd
            logs_dict["current_replay_ratio"] = utd
            density_weights_policy = None
            density_weights_q = None
            # 每次迭代都采样新的batch并计算权重
            # UTD 子循环内：累加各 batch 的 DICE 重要性权重 ESS；每步训练完成后若累计
            # ESS >= args.batch_size（与 replay 总 batch 条数对齐）则提前结束 UTD。
            cumulative_ess_utd = 0.0
            utd_steps_executed = 0

            for i in range(utd):
                batch_ess = None
                data = rb.sample(batch_size)
                data["observations"] = normalize_obs(data["observations"])
                data["next"]["observations"] = normalize_obs(
                    data["next"]["observations"]
                )
                if envs.asymmetric_obs:
                    data["critic_observations"] = normalize_critic_obs(
                        data["critic_observations"]
                    )
                    data["next"]["critic_observations"] = normalize_critic_obs(
                        data["next"]["critic_observations"]
                        )
                # replay buffer 仅在 asymmetric_obs 下包含 critic_*；对称环境与 update_main 一致用 policy obs
                critic_obs_for_dice = (
                    data["critic_observations"]
                    if envs.asymmetric_obs
                    else data["observations"]
                )
                next_critic_obs_for_dice = (
                    data["next"]["critic_observations"]
                    if envs.asymmetric_obs
                    else data["next"]["observations"]
                )

                # 计算当前batch的DICE权重
                if args.use_dice and density_ratio_net is not None:
                    with torch.no_grad():
                        # state-only 分类器：权重不再显式依赖 action
                        # actions = actor(critic_obs_for_dice)  # 旧版 action-conditioned 权重

                        # 获取 raw ratio
                        
                        raw_weights_q = density_ratio_net.get_density_ratio(
                            next_critic_obs_for_dice
                        ).squeeze(-1)
                        # state-only 版本中 policy/buffer 权重一致

                    # 第一层强保护（非常重要！）
                    raw_weights_q = torch.clamp(raw_weights_q, min=1e-6, max=30.0)
                    

                    # LFIW 自归一化 + 温度
                    # powered = torch.pow(raw_weights, 1.0 / args.temperature)
                    # powered_policy = torch.pow(raw_weights_policy, 1.0 / args.temperature)
                    # normalized_weights = powered / (powered.mean() + 1e-8)
                    # normalized_weights_policy = powered_policy / (powered_policy.mean() + 1e-8)
                    # 最终截断（humanoid 推荐范围）
                    density_weights_q = torch.clamp(raw_weights_q, min=args.min_density_weight, max=args.max_density_weight)
                    # if args.dice_type == "policy" or args.dice_type == "all" or args.dice_type == "null":
                    
                
                    ess = (density_weights_q.sum()**2) / (density_weights_q.pow(2).sum() + 1e-8)
                    batch_ess = ess.item()
                    logs_dict["dice/ess"] = batch_ess
                    logs_dict["dice/ess_utd_step"] = batch_ess
                    

                    if i == 0:
                        logs_dict["dice/weights_mean_q"] = density_weights_q.mean().item()
                        logs_dict["dice/weights_std_q"] = density_weights_q.std().item()
                        logs_dict["dice/weights_min_q"] = density_weights_q.min().item()
                        logs_dict["dice/weights_max_q"] = density_weights_q.max().item()
                        high_weight_mask_q = (density_weights_q >= 1.0).sum().item()
                        low_weight_mask_q = (density_weights_q < 1.0).sum().item()
                        total_weight_q = high_weight_mask_q + low_weight_mask_q
                        high_weight_ratio_q = high_weight_mask_q / (total_weight_q + 1e-8)
                        low_weight_ratio_q = low_weight_mask_q / (total_weight_q + 1e-8)
                        logs_dict["dice/high_weight_ratio_q"] = high_weight_ratio_q
                        logs_dict["dice/low_weight_ratio_q"] = low_weight_ratio_q
                        


                    if global_step % 1000 == 0:
                        print(f"Density weights q: {density_weights_q}")


                
                # 更新utd次critic网络
                logs_dict = update_main(data, logs_dict, density_weights=density_weights_q)


                for param, target_param in zip(
                    qnet.parameters(), qnet_target.parameters()
                ):
                    target_param.data.copy_(
                        args.tau * param.data + (1 - args.tau) * target_param.data
                    )


                if not args.abla_decoupled:
                    if utd > 1:
                        if i % args.policy_frequency == 1:
                            if args.use_dice:
                                raw_weights_policy = density_ratio_net.get_density_ratio(
                                    critic_obs_for_dice
                                ).squeeze(-1)
                                raw_weights_policy = torch.clamp(raw_weights_policy, min=1e-6, max=30.0)
                                density_weights_policy = torch.clamp(raw_weights_policy, min=args.min_density_weight, max=args.max_density_weight)
                            
                            logs_dict = update_pol(
                                data, logs_dict, density_weights=density_weights_policy
                            )
                    else:
                        if global_step % args.policy_frequency == 0 :
                            if args.use_dice:
                                raw_weights_policy = density_ratio_net.get_density_ratio(
                                    critic_obs_for_dice
                                ).squeeze(-1)
                                raw_weights_policy = torch.clamp(raw_weights_policy, min=1e-6, max=30.0)
                                density_weights_policy = torch.clamp(raw_weights_policy, min=args.min_density_weight, max=args.max_density_weight)
                            logs_dict = update_pol(
                                data, logs_dict, density_weights=density_weights_policy
                            )

                    # 仅在本步实际计算了 policy 权重时记录（否则为 None 或未做策略更新）
                    if density_weights_policy is not None:
                        ess_policy = (density_weights_policy.sum() ** 2) / (
                            density_weights_policy.pow(2).sum() + 1e-8
                        )
                        logs_dict["dice/ess_policy"] = ess_policy.item()

                utd_steps_executed = i + 1
                if batch_ess is not None:
                    cumulative_ess_utd += batch_ess
                    logs_dict["dice/ess_cumulative_utd"] = cumulative_ess_utd
                    if cumulative_ess_utd >= float(args.batch_size):
                        break

            logs_dict["utd_steps_executed"] = utd_steps_executed
            if args.use_dice and density_ratio_net is not None:
                logs_dict["dice/utd_ess_early_stopped"] = float(utd_steps_executed < utd)

            if args.abla_decoupled:
                # 只更新一次策略网络      
                data2 = rb.sample(batch_size)
                data2["observations"] = normalize_obs(data2["observations"])
                data2["next"]["observations"] = normalize_obs(
                    data2["next"]["observations"]
                )
                if envs.asymmetric_obs:
                    data2["critic_observations"] = normalize_critic_obs(
                        data2["critic_observations"]
                    )
                    data2["next"]["critic_observations"] = normalize_critic_obs(
                        data2["next"]["critic_observations"]
                    )
                logs_dict = update_pol(data2, logs_dict, density_weights=density_weights_policy)

            if global_step % 100 == 0 and start_time is not None:
                speed = (global_step - measure_burnin) / (time.time() - start_time)
                pbar.set_description(f"{speed: 4.4f} sps, " + desc)
                with torch.no_grad():
                    logs = {
                        "qf_loss": logs_dict["qf_loss"].mean(),
                        "qf_max": logs_dict["qf_max"].mean(),
                        "qf_min": logs_dict["qf_min"].mean(),
                        "critic_grad_norm": logs_dict["critic_grad_norm"].mean(),
                        "buffer_rewards": logs_dict["buffer_rewards"].mean(),
                        "env_rewards": rewards.mean(),
                        "current_replay_ratio": logs_dict.get("current_replay_ratio", 1),
                    }
                    if "utd_steps_executed" in logs_dict:
                        logs["utd_steps_executed"] = logs_dict["utd_steps_executed"]
                    # actor_loss and actor_grad_norm may not exist if update_pol wasn't called this step
                    if "actor_loss" in logs_dict:
                        logs["actor_loss"] = logs_dict["actor_loss"].mean()
                    if "actor_grad_norm" in logs_dict:
                        logs["actor_grad_norm"] = logs_dict["actor_grad_norm"].mean()
                    # 添加 DICE 相关指标：合并 logs_dict 中所有 dice/ 前缀键（含 weights_mean_q 等）
                    if args.use_dice:
                        for _key in list(logs_dict.keys()):
                            key_str = str(_key)
                            if not key_str.startswith("dice/"):
                                continue
                            val = logs_dict[key_str]
                            if isinstance(val, (int, float)):
                                logs[key_str] = val
                            elif hasattr(val, "item"):
                                logs[key_str] = val.item()
                            else:
                                logs[key_str] = val



                    if args.eval_interval > 0 and global_step % args.eval_interval == 0:
                        print(f"Evaluating at global step {global_step}")
                        eval_avg_return, eval_avg_length = evaluate()
                        if env_type in ["humanoid_bench", "isaaclab"]:
                            # NOTE: Hacky way of evaluating performance, but just works
                            obs = envs.reset()
                        logs["eval_avg_return"] = eval_avg_return
                        logs["eval_avg_length"] = eval_avg_length

                    if (
                        args.render_interval > 0
                        and global_step % args.render_interval == 0
                    ):
                        renders = render_with_rollout()
                        if args.use_wandb:
                            wandb.log(
                                {
                                    "render_video": wandb.Video(
                                        np.array(renders).transpose(
                                            0, 3, 1, 2
                                        ),  # Convert to (T, C, H, W) format
                                        fps=30,
                                        format="gif",
                                    )
                                },
                                step=global_step,
                            )

                    
                    # 休眠神经元统计（每5000步输出一次详细统计）
                    # 完全对齐ReDo：基于最近forward pass的激活值计算，然后清空
                    if global_step % 5000 == 0 and global_step > args.learning_starts:
                        dormant_tracker.print_statistics(step=global_step)
                        dormant_tracker.reset_statistics()
                    
                    if global_step > args.learning_starts:
                        dormant_logs = dormant_tracker.get_wandb_logs()
                        logs.update(dormant_logs)

                        # === 新增：计算可塑性指标 (s-Rank, Feature Norm) ===
                        # 1. 专门采样一个 batch 用于分析 (使用 args.batch_size 或固定值)
                        analysis_batch_size = 1024 
                        
                        plast_data = rb.sample(analysis_batch_size)
                        
                        # 数据预处理 (归一化)
                        if envs.asymmetric_obs:
                            plast_critic_obs = normalize_critic_obs(plast_data["critic_observations"])
                        else:
                            plast_critic_obs = normalize_obs(plast_data["observations"])
                        
                        plast_actions = plast_data["actions"]

                        # 计算并记录
                        plasticity_logs = plasticity_tracker.get_wandb_logs(
                            qnet, 
                            plast_critic_obs, 
                            plast_actions
                        )
                        logs.update(plasticity_logs)
                        # =======================================================

                if args.use_wandb:
                    wandb.log(
                        {
                            "speed": speed,
                            "frame": global_step * args.num_envs,
                            **logs,
                        },
                        step=global_step,
                    )

            if (
                args.save_interval > 0
                and global_step > 0
                and global_step % args.save_interval == 0
            ):
                print(f"Saving model at global step {global_step}")
                save_params(
                    global_step,
                    actor,
                    qnet,
                    qnet_target,
                    obs_normalizer,
                    critic_obs_normalizer,
                    args,
                    f"models/{run_name}_{global_step}.pt",
                )

        global_step += 1
        pbar.update(1)

    # save_params(
    #     global_step,
    #     actor,
    #     qnet,
    #     qnet_target,
    #     obs_normalizer,
    #     critic_obs_normalizer,
    #     args,
    #     f"models/{run_name}_final.pt",
    # )


if __name__ == "__main__":
    main()
