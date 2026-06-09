import torch
import torch.nn as nn
import torch.nn.functional as F

_RAW_ODDS_CAP = 30.0


class StateDensityRatioNetwork(nn.Module):
    """
    State-only density ratio classifier for DICE-style off-policy correction.
    Estimates omega(s) = d^pi(s) / d^D(s) using only states (no actions).

    Trained as binary classification (recent policy vs replay buffer).
    At inference: logits -> raw density ratio omega -> omega / (1 + omega) in (0, 1).
    """

    def __init__(
        self,
        n_obs: int,
        hidden_dim: int,
        device: torch.device,
        edit: str = "softplus",
    ):
        super().__init__()
        self.fc1 = nn.Linear(n_obs, hidden_dim, device=device)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, device=device)
        self.fc3 = nn.Linear(hidden_dim, 1, device=device)
        nn.init.zeros_(self.fc3.bias)
        self.edit = edit

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Binary classification logits for BCEWithLogitsLoss."""
        h = F.relu(self.fc1(obs))
        h = F.relu(self.fc2(h))
        return self.fc3(h).clamp(-10.0, 10.0)

    def _raw_density_ratio(self, logit: torch.Tensor) -> torch.Tensor:
        """Map logits to non-negative raw density ratio before (0, 1) compression."""
        if self.edit == "sigmoid_odds":
            p = torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)
            return (p / (1 - p)).clamp(max=_RAW_ODDS_CAP)
        if self.edit == "exp":
            return torch.exp(logit).clamp(max=_RAW_ODDS_CAP)
        # softplus (default fallback)
        return F.softplus(logit) + 1e-8

    def get_density_ratio(self, obs: torch.Tensor) -> torch.Tensor:
        """Map logits to importance weights in (0, 1) via omega / (1 + omega)."""
        logit = self.forward(obs)
        raw_ratio = self._raw_density_ratio(logit)
        return raw_ratio / (1.0 + raw_ratio)
