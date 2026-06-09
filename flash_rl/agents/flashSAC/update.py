from typing import Any, Optional

import torch
from torch.amp.grad_scaler import GradScaler

from flash_rl.agents.utils.network import Network
from flash_rl.buffers import Batch


def add_prefix_to_keys(d: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}/{k}": v for k, v in d.items()}


@torch.compile
def _select_min_q_log_probs(
    next_qs: torch.Tensor,  # (2, B)
    next_q_log_probs: torch.Tensor,  # (2, B, num_bins)
) -> torch.Tensor:
    """Select log-probs from the min-Q critic and return the next-obs half (batch, num_bins)."""
    num_bins = next_q_log_probs.shape[-1]
    min_indices = next_qs.argmin(dim=0)  # (B,)
    selected = torch.gather(
        next_q_log_probs,
        dim=0,
        index=min_indices[None, :, None].expand(1, -1, num_bins),
    )[
        0
    ]  # (B, num_bins)
    return selected


@torch.compile
def _compute_categorical_td_target(
    target_log_probs: torch.Tensor,  # (B, num_bins)
    reward: torch.Tensor,  # (B,)
    done: torch.Tensor,  # (B,)
    actor_entropy: torch.Tensor,  # (B,)
    gamma: float,
    num_bins: int,
    min_v: float,
    max_v: float,
) -> torch.Tensor:
    batch_size = reward.shape[0]

    reward = reward.reshape(-1, 1)
    done = done.reshape(-1, 1)
    actor_entropy = actor_entropy.reshape(-1, 1)

    # Compute target value buckets
    bin_width = (max_v - min_v) / (num_bins - 1)
    bin_values = torch.linspace(
        min_v, max_v, num_bins, device=target_log_probs.device, dtype=target_log_probs.dtype
    ).view(1, -1)

    # target_bin_values
    target_bin_values = reward + gamma * (bin_values - actor_entropy) * (1.0 - done)
    target_bin_values = torch.clamp(target_bin_values, min_v, max_v)

    # update indices
    b = (target_bin_values - min_v) / bin_width
    lower = torch.floor(b).long()
    upper = torch.clamp(lower + 1, 0, num_bins - 1)

    frac = b - lower.float()

    # Compute target probabilities using exp
    target_probs_exp = target_log_probs.exp()
    m_l = target_probs_exp * (1.0 - frac)
    m_u = target_probs_exp * frac

    # Allocate output tensor
    target_probs = torch.zeros(batch_size, num_bins, dtype=target_probs_exp.dtype, device=target_probs_exp.device)

    # Scatter operations
    target_probs.scatter_add_(1, lower, m_l)
    target_probs.scatter_add_(1, upper, m_u)

    return target_probs


def _effective_jac_lambda(
    lambda_val: float,
    decay_steps: int,
    update_step: int,
) -> float:
    if lambda_val <= 0.0:
        return 0.0
    if decay_steps <= 0:
        return lambda_val
    decay_coef = max(0.0, 1.0 - update_step / float(decay_steps))
    return lambda_val * decay_coef


def _compute_q_jacobian_loss(
    actor: Network,
    critic: Network,
    batch: Batch,
    use_policy_action: bool,
    density_weights: Optional[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Penalize ||nabla_a Q(s, a)||^2 via autograd.grad(..., create_graph=True).
    Uses the expected scalar Q from the categorical twin critics.
    """
    observations = batch["observation"].detach()  # type: ignore
    if use_policy_action:
        with torch.no_grad():
            center_actions, _ = actor(
                observations=batch["actor_observation"],  # type: ignore
                training=False,
            )
        a_jac = center_actions.detach().requires_grad_(True)
    else:
        a_jac = batch["action"].detach().requires_grad_(True)  # type: ignore

    # torch.compile + create_graph=True is unsupported; use eager forward for Jacobian.
    qs, _ = critic.eager_network(
        observations=observations,
        actions=a_jac,
        training=True,
    )
    grad_a = torch.autograd.grad(qs.sum(), a_jac, create_graph=True)[0]
    jac_per_sample = grad_a.pow(2).sum(dim=1)
    if density_weights is not None:
        jac_loss = (jac_per_sample * density_weights).mean()
    else:
        jac_loss = jac_per_sample.mean()

    info = {
        "jac_loss": jac_loss.detach(),
        "jac_grad_norm_mean": grad_a.norm(dim=1).mean().detach(),
    }
    return jac_loss, info


def update_actor(
    actor: Network,
    critic: Network,
    temperature: Network,
    batch: Batch,
    bc_alpha: float,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[GradScaler],
    density_weights: Optional[torch.Tensor] = None,
    fused_forward: bool = True,
) -> dict[str, torch.Tensor]:
    """Update actor network.

    Args:
        actor: Actor network.
        critic: Critic network.
        temperature: Temperature network.
        batch: Batch of transitions.
        bc_alpha: BC regularization coefficient.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        if fused_forward:
            actor_obs_all = torch.cat([batch["actor_observation"], batch["actor_next_observation"]], dim=0)  # type: ignore
            actions_all, info = actor(
                observations=actor_obs_all,
                training=True,
            )
            log_probs_all = info["log_prob"]
            actions = torch.chunk(actions_all, 2, dim=0)[0]
            log_probs = torch.chunk(log_probs_all, 2, dim=0)[0]
        else:
            actions, info = actor(
                observations=batch["actor_observation"],  # type: ignore[literal-required]
                training=True,
            )
            log_probs = info["log_prob"]

        # Disable critic gradients to prevent CUDA graph overwriting
        critic.network.requires_grad_(False)
        qs, q_infos = critic(
            observations=batch["observation"],  # type: ignore[literal-required]
            actions=actions,
            training=False,
        )
        q = torch.minimum(qs[0], qs[1])
        critic.network.requires_grad_(True)

        temp_value = temperature().detach()
        # J_pi = E[k(s) * (alpha * log pi - Q)]
        actor_loss_per_sample = temp_value * log_probs - q
        if density_weights is not None:
            actor_loss = (density_weights * actor_loss_per_sample).mean()
        else:
            actor_loss = actor_loss_per_sample.mean()

        if bc_alpha > 0:
            # https://arxiv.org/abs/2306.02451
            q_abs = torch.abs(q).mean().detach()
            bc_loss = ((actions - batch["action"]) ** 2).mean()  # type: ignore[literal-required]
            actor_loss = actor_loss + bc_alpha * q_abs * bc_loss

        entropy = -log_probs.mean()
        mean_action = actions.mean()

    # Gradient step
    assert actor.optimizer is not None
    actor.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(actor_loss).backward()
        grad_scaler.step(actor.optimizer)
        grad_scaler.update()
    else:
        actor_loss.backward()
        actor.optimizer.step()

    # LR scheduler
    if actor.scheduler is not None:
        actor.scheduler.step()

    # Weight Normalization
    # NOTE: Make sure you finish all computation before this (e.g., computing info values)
    actor.normalize_parameters()

    update_info = {
        "loss": actor_loss,
        "entropy": entropy,
        "mean_action": mean_action,
    }
    update_info = add_prefix_to_keys(update_info, "actor")

    return update_info


def update_critic(
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    batch: Batch,
    min_v: float,
    max_v: float,
    num_bins: int,
    gamma: float,
    n_step: int,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[GradScaler],
    density_weights: Optional[torch.Tensor] = None,
    q_jac_lambda: float = 0.0,
    q_jac_steps: int = 0,
    q_jac_use_policy_action: bool = False,
    update_step: int = 0,
    fused_forward: bool = True,
) -> dict[str, torch.Tensor]:
    """Update critic network.

    Args:
        actor: Actor network.
        critic: Critic network.
        target_critic: Target critic network.
        temperature: Temperature network.
        batch: Batch of transitions.
        min_v: Minimum value for categorical distribution.
        max_v: Maximum value for categorical distribution.
        num_bins: Number of bins for categorical distribution.
        gamma: Discount factor.
        n_step: N-step return.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        # L_Q = E[k(s) * L_TD]; L_TD is categorical cross-entropy (FlashSAC distributional critic).
        with torch.no_grad():
            next_actions, info = actor(
                observations=batch["actor_next_observation"],  # type: ignore[literal-required]
                training=False,
            )
            next_actions = next_actions.clone()
            next_actor_log_probs = info["log_prob"].clone()

            temp_value = temperature()
            next_actor_entropy = temp_value * next_actor_log_probs

            if fused_forward:
                obs_all = torch.cat([batch["observation"], batch["next_observation"]], dim=0)  # type: ignore
                act_all = torch.cat([batch["action"], next_actions], dim=0)  # type: ignore
                qs_all, q_infos_all = target_critic(
                    observations=obs_all,
                    actions=act_all,
                    training=True,
                )
                next_qs = qs_all.chunk(2, dim=1)[1]
                next_q_log_probs = q_infos_all["log_prob"].chunk(2, dim=1)[1]
            else:
                next_qs, next_q_infos = target_critic(
                    observations=batch["next_observation"],  # type: ignore[literal-required]
                    actions=next_actions,
                    training=True,
                )
                next_q_log_probs = next_q_infos["log_prob"]
            next_q_log_probs = _select_min_q_log_probs(next_qs, next_q_log_probs)

            done = torch.logical_or(batch["terminated"], batch["truncated"]).to(  # type: ignore
                dtype=next_actor_entropy.dtype
            )
            target_probs = _compute_categorical_td_target(
                target_log_probs=next_q_log_probs,
                reward=batch["reward"],  # type: ignore
                done=done,
                actor_entropy=next_actor_entropy,
                gamma=gamma**n_step,
                num_bins=num_bins,
                min_v=min_v,
                max_v=max_v,
            )
            max_entropy_bonus = next_actor_entropy.max()

            min_next_q = torch.min(next_qs, dim=0).values
            bellman_y = batch["reward"] + (gamma**n_step) * (min_next_q - next_actor_entropy) * (  # type: ignore
                1.0 - done
            )

        if fused_forward:
            pred_qs_all, pred_q_infos = critic(
                observations=obs_all,
                actions=act_all,
                training=True,
            )
            pred_qs = pred_qs_all.chunk(2, dim=1)[0]
            pred_log_probs = torch.chunk(pred_q_infos["log_prob"], 2, dim=1)[0]
        else:
            pred_qs, pred_q_infos = critic(
                observations=batch["observation"],  # type: ignore[literal-required]
                actions=batch["action"],  # type: ignore[literal-required]
                training=True,
            )
            pred_log_probs = pred_q_infos["log_prob"]

        ce_loss = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1)  # (2, B)
        if density_weights is not None:
            td_loss = (ce_loss * density_weights.unsqueeze(0)).mean()
        else:
            td_loss = ce_loss.mean()

        with torch.no_grad():
            # Scalar Bellman residual for monitoring (not the training loss).
            bellman_mse = (pred_qs - bellman_y.unsqueeze(0)).pow(2).mean()

    effective_jac_lambda = _effective_jac_lambda(q_jac_lambda, q_jac_steps, update_step)
    jac_loss = torch.zeros((), device=device)
    jac_info: dict[str, torch.Tensor] = {}
    if effective_jac_lambda > 0.0:
        jac_loss, jac_info = _compute_q_jacobian_loss(
            actor=actor,
            critic=critic,
            batch=batch,
            use_policy_action=q_jac_use_policy_action,
            density_weights=density_weights,
        )

    critic_loss = td_loss + effective_jac_lambda * jac_loss

    # Gradient step
    assert critic.optimizer is not None
    critic.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(critic_loss).backward()  # type: ignore
        grad_scaler.step(critic.optimizer)
        grad_scaler.update()
    else:
        critic_loss.backward()  # type: ignore
        critic.optimizer.step()

    # LR scheduler
    if critic.scheduler is not None:
        critic.scheduler.step()

    # Weight Normalization
    critic.normalize_parameters()

    update_info = {
        "loss": critic_loss,
        "td_loss": td_loss.detach(),
        "bellman_mse": bellman_mse,
        "max_entropy_bonus": max_entropy_bonus,
        "jac_lambda_eff": torch.tensor(effective_jac_lambda, device=device),
        **jac_info,
    }
    update_info = add_prefix_to_keys(update_info, "critic")

    return update_info


@torch.no_grad()
def update_target_network(
    target_network: Network,
) -> dict[str, torch.Tensor]:
    # Use prepared/compiled EMA function for update
    target_network.ema_update_parameters()
    info: dict[str, torch.Tensor] = {}
    return info


def update_temperature(
    temperature: Network,
    entropy: torch.Tensor,
    target_entropy: float,
) -> dict[str, torch.Tensor]:
    """Update temperature network (standard SAC, no occupancy weighting).

    L_alpha = alpha * (H - H_target), with H the batch-mean policy entropy.
    """

    temperature_value = temperature().clone()
    temperature_loss = temperature_value * (entropy.detach() - target_entropy)

    assert temperature.optimizer is not None
    temperature.optimizer.zero_grad(set_to_none=True)
    temperature_loss.backward()
    temperature.optimizer.step()
    if temperature.scheduler is not None:
        temperature.scheduler.step()

    update_info = {
        "value": temperature_value,
        "loss": temperature_loss,
    }
    update_info = add_prefix_to_keys(update_info, "temperature")

    return update_info
