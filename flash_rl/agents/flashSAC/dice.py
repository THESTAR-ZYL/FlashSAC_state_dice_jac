from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from flash_rl.agents.flashSAC.state_classifier import StateDensityRatioNetwork
from flash_rl.buffers.torch_buffer import TorchUniformBuffer


def train_state_classifier(
    classifier: StateDensityRatioNetwork,
    optimizer: torch.optim.Optimizer,
    recent_buffer: TorchUniformBuffer,
    replay_buffer: TorchUniformBuffer,
    dice_batch_size: int,
    pos_label: float,
    neg_label: float,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[torch.amp.grad_scaler.GradScaler],
) -> dict[str, torch.Tensor]:
    """Train state classifier: positive=recent buffer, negative=replay buffer."""
    if len(recent_buffer) < dice_batch_size or len(replay_buffer) < dice_batch_size:
        return {}

    pos_idxs = np.random.randint(0, len(recent_buffer), size=dice_batch_size)
    neg_idxs = np.random.randint(0, len(replay_buffer), size=dice_batch_size)
    pos_batch = recent_buffer.sample(pos_idxs)
    neg_batch = replay_buffer.sample(neg_idxs)

    pos_obs = pos_batch["observation"].to(device, non_blocking=True)
    neg_obs = neg_batch["observation"].to(device, non_blocking=True)

    all_obs = torch.cat([pos_obs, neg_obs], dim=0)
    pos_count = pos_obs.shape[0]
    neg_count = neg_obs.shape[0]
    labels = torch.cat(
        [
            torch.full((pos_count, 1), pos_label, device=device),
            torch.full((neg_count, 1), neg_label, device=device),
        ],
        dim=0,
    )

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits = classifier(all_obs)
        dice_loss = F.binary_cross_entropy_with_logits(logits, labels)

    if use_amp and grad_scaler is not None:
        grad_scaler.scale(dice_loss).backward()
        grad_scaler.step(optimizer)
        grad_scaler.update()
    else:
        dice_loss.backward()
        optimizer.step()

    with torch.no_grad():
        pos_acc = (logits[:pos_count] > 0).float().mean()
        neg_acc = (logits[pos_count:] < 0).float().mean()

    return {
        "dice/loss": dice_loss.detach(),
        "dice/pos_acc": pos_acc,
        "dice/neg_acc": neg_acc,
    }


@torch.no_grad()
def compute_density_weights(
    classifier: StateDensityRatioNetwork,
    observations: torch.Tensor,
    min_weight: float,
    max_weight: float,
) -> torch.Tensor:
    """Compute per-sample importance weights from state classifier."""
    weights = classifier.get_density_ratio(observations).squeeze(-1)
    return torch.clamp(weights, min=min_weight, max=max_weight)