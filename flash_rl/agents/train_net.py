import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DistributionalQNetwork(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs + n_act, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_atoms, device=device),
        )
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, actions], 1)
        x = self.net(x)
        return x

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        gamma: float,
        q_support: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        delta_z = (self.v_max - self.v_min) / (self.num_atoms - 1)
        batch_size = rewards.shape[0]

        target_z = rewards.unsqueeze(1) + bootstrap.unsqueeze(1) * gamma * q_support
        target_z = target_z.clamp(self.v_min, self.v_max)
        b = (target_z - self.v_min) / delta_z
        l = torch.floor(b).long()
        u = torch.ceil(b).long()

        l_mask = torch.logical_and((u > 0), (l == u))
        u_mask = torch.logical_and((l < (self.num_atoms - 1)), (l == u))

        l = torch.where(l_mask, l - 1, l)
        u = torch.where(u_mask, u + 1, u)

        next_dist = F.softmax(self.forward(obs, actions), dim=1)
        proj_dist = torch.zeros_like(next_dist)
        offset = (
            torch.linspace(
                0, (batch_size - 1) * self.num_atoms, batch_size, device=device
            )
            .unsqueeze(1)
            .expand(batch_size, self.num_atoms)
            .long()
        )
        proj_dist.view(-1).index_add_(
            0, (l + offset).view(-1), (next_dist * (u.float() - b)).view(-1)
        )
        proj_dist.view(-1).index_add_(
            0, (u + offset).view(-1), (next_dist * (b - l.float())).view(-1)
        )
        return proj_dist

    def get_q_value(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Get Q value without distributional output"""
        logits = self.forward(obs, actions)
        probs = F.softmax(logits, dim=1)
        return torch.sum(probs * self.q_support, dim=1)
    def get_embedding(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, actions], 1)

        h1 = F.relu(self.net[0](x))
        h2 = F.relu(self.net[2](h1))
        h3 = F.relu(self.net[4](h2))

        # 使用方法A：只用 h3 作为 embedding
        # return h3

        # 使用方法B：所有激活拼接（推荐用于 dead neuron 分析）
        return torch.cat([h1, h2, h3], dim=1)


class Critic(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
        hidden_dim: int,
        device: torch.device = None,
    ):
        super().__init__()
        self.qnet1 = DistributionalQNetwork(
            n_obs=n_obs,
            n_act=n_act,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=hidden_dim,
            device=device,
        )
        self.qnet2 = DistributionalQNetwork(
            n_obs=n_obs,
            n_act=n_act,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=hidden_dim,
            device=device,
        )

        self.register_buffer(
            "q_support", torch.linspace(v_min, v_max, num_atoms, device=device)
        )

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.qnet1(obs, actions), self.qnet2(obs, actions)

    def projection(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        gamma: float,
    ) -> torch.Tensor:
        """Projection operation that includes q_support directly"""
        q1_proj = self.qnet1.projection(
            obs,
            actions,
            rewards,
            bootstrap,
            gamma,
            self.q_support,
            self.q_support.device,
        )
        q2_proj = self.qnet2.projection(
            obs,
            actions,
            rewards,
            bootstrap,
            gamma,
            self.q_support,
            self.q_support.device,
        )
        return q1_proj, q2_proj

    def get_value(self, probs: torch.Tensor) -> torch.Tensor:
        """Calculate value from logits using support"""
        return torch.sum(probs * self.q_support, dim=1)

    def get_q_values(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get Q values from both networks"""
        q1_logits, q2_logits = self.forward(obs, actions)
        q1_probs = F.softmax(q1_logits, dim=1)
        q2_probs = F.softmax(q2_logits, dim=1)
        q1 = torch.sum(q1_probs * self.q_support, dim=1)
        q2 = torch.sum(q2_probs * self.q_support, dim=1)
        return q1, q2
        
    @torch.no_grad()
    def get_embeddings(self, obs, actions):
        emb1 = self.qnet1.get_embedding(obs, actions)
        emb2 = self.qnet2.get_embedding(obs, actions)
        return emb1, emb2


class Actor(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        init_scale: float,
        hidden_dim: int,
        std_min: float = 0.05,
        std_max: float = 0.8,
        device: torch.device = None,
    ):
        super().__init__()
        self.n_act = n_act
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
        )
        self.fc_mu = nn.Sequential(
            nn.Linear(hidden_dim // 4, n_act, device=device),
            nn.Tanh(),
        )
        nn.init.normal_(self.fc_mu[0].weight, 0.0, init_scale)
        nn.init.constant_(self.fc_mu[0].bias, 0.0)

        noise_scales = (
            torch.rand(num_envs, 1, device=device) * (std_max - std_min) + std_min
        )
        self.register_buffer("noise_scales", noise_scales)

        self.register_buffer("std_min", torch.as_tensor(std_min, device=device))
        self.register_buffer("std_max", torch.as_tensor(std_max, device=device))
        self.n_envs = num_envs

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
        x = self.net(x)
        action = self.fc_mu(x)
        return action

    def explore(
        self, obs: torch.Tensor, dones: torch.Tensor = None, deterministic: bool = False
    ) -> torch.Tensor:
        # If dones is provided, resample noise for environments that are done
        if dones is not None and dones.sum() > 0:
            # Generate new noise scales for done environments (one per environment)
            new_scales = (
                torch.rand(self.n_envs, 1, device=obs.device)
                * (self.std_max - self.std_min)
                + self.std_min
            )

            # Update only the noise scales for environments that are done
            dones_view = dones.view(-1, 1) > 0
            self.noise_scales = torch.where(dones_view, new_scales, self.noise_scales)

        act = self(obs)
        if deterministic:
            return act

        noise = torch.randn_like(act) * self.noise_scales
        return act + noise




class DensityRatioNetwork(nn.Module):
    """
    Density Ratio Network for DICE-style off-policy correction.
    估计 ω(s,a) = d^π(s,a) / d^D(s,a)，其中：
    - d^π(s,a): 当前策略的分布（正样本）
    - d^D(s,a): replay buffer的分布（负样本）
    
    通过二分类任务训练：正样本=1，负样本=0
    密度比计算公式：ω(s,a) = exp(f(s,a))，其中 f(s,a) 是分类器的logit输出
    
    注意：使用 critic_observations 维度，与 Critic 网络保持一致
    
    @param n_critic_obs: Critic观察空间维度（可能包含特权信息）
    @param n_act: 动作空间维度
    @param hidden_dim: 隐藏层维度
    """
    def __init__(self, n_critic_obs, n_act, hidden_dim, device, edit="softplus"):
        super().__init__()
        input_dim = n_critic_obs + n_act
        
        self.fc1 = nn.Linear(input_dim, hidden_dim, device=device)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, device=device)
        self.fc3 = nn.Linear(hidden_dim, 1, device=device)  # 输出logit
        
        # 将输出层bias初始化为0
        nn.init.zeros_(self.fc3.bias)
        self.edit = edit
    def forward(self, x, a):
        """
        前向传播
        
        @param x: 状态 critic_observations [batch_size, critic_obs_dim]
        @param a: 动作 actions [batch_size, action_dim]
        @returns: logit [batch_size, 1]
        """
        
        x = torch.cat([x, a], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logit = self.fc3(x)
        logit = logit.clamp(-10.0, 10.0)
        if self.edit == "softplus":
            return F.softplus(logit)+1e-8          # 强制非负
        elif self.edit == "exp":
            return torch.exp(logit)       # 强制非负
        # return torch.exp(logit)       # 强制非负
    
    def get_density_ratio(self, obs, act):
        return self.forward(obs, act)
    
    # def get_density_ratio(self, x, a):
    #     """
    #     获取density ratio ω(s,a) = d^π(s,a) / d^D(s,a)
        
    #     根据DICE理论：
    #     - 二分类器输出 p = σ(f(s,a))，其中正样本=1，负样本=0
    #     - 密度比应为：ω(s,a) = p/(1-p) = exp(f(s,a))
        
    #     @param x: 状态 critic_observations [batch_size, critic_obs_dim]
    #     @param a: 动作 actions [batch_size, action_dim]
    #     @returns: density ratio [batch_size, 1]
    #     """
    #     # logit = self.forward(x, a)
    #     # # 使用 exp(logit) 计算密度比，等价于 p/(1-p)，其中 p = sigmoid(logit)
    #     # ratio = torch.sigmoid(logit)
    #     # score = 0.3 + (2.0-0.3) * ratio
    #     # # ratio = ratio / (ratio.mean() + 1e-6)
    #     logit = self.forward(x, a)
    #     ratio = torch.exp(logit * self.alpha)
    #     return ratio
    #     # return score


class StateDensityRatioNetwork(nn.Module):
    """
    @description State-only density ratio classifier for DICE-style correction.
    估计 ω(s) = d^pi(s) / d^D(s)，仅使用状态输入，不依赖动作。

    训练时输出 logits 做二分类；推理时可转换为正权重用于重加权。

    @param n_critic_obs int Critic状态维度（含特权信息时使用 critic_observations）
    @param hidden_dim int 隐藏层维度
    @param device torch.device 设备
    @param edit str 权重映射方式，可选 softplus / exp / sigmoid_odds
    """

    def __init__(self, n_critic_obs, hidden_dim, device, edit="softplus"):
        """
        @description 初始化 state-only 分类器
        @param n_critic_obs int 状态维度
        @param hidden_dim int 隐藏层宽度
        @param device torch.device 设备
        @param edit str 权重映射方式
        @returns None
        """
        super().__init__()
        self.fc1 = nn.Linear(n_critic_obs, hidden_dim, device=device)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, device=device)
        self.fc3 = nn.Linear(hidden_dim, 1, device=device)
        nn.init.zeros_(self.fc3.bias)
        self.edit = edit

    def forward(self, x):
        """
        @description 输出二分类 logits（用于 BCEWithLogitsLoss）
        @param x torch.Tensor 状态输入 [batch_size, n_critic_obs]
        @returns torch.Tensor logits [batch_size, 1]
        """
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h).clamp(-10.0, 10.0)

    def get_density_ratio(self, obs):
        """
        @description 将 logits 映射为非负密度权重
        @param obs torch.Tensor 状态输入 [batch_size, n_critic_obs]
        @returns torch.Tensor density ratio [batch_size, 1]
        """
        logit = self.forward(obs)
        if self.edit == "softplus":
            return F.softplus(logit) + 1e-8
        if self.edit == "exp":
            return torch.exp(logit).clamp(max=30.0)
        if self.edit == "sigmoid_odds":
            p = torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)
            return (p / (1 - p)).clamp(max=30.0)
        return F.softplus(logit) + 1e-8