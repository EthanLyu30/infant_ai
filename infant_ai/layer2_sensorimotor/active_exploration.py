"""
主动探索引擎 (Active Exploration)
=================================
好奇心驱动的探索策略:
  - 内在好奇心 (预测误差)
  - 认知不确定性 (贝叶斯)
  - 新奇性检测
  - 信息增益行动选择
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class PredictiveWorldModel(nn.Module):
    """
    预测式世界模型: 给定 (state, action) 预测下一个 state。
    预测误差是好奇心信号的基础。
    """

    def __init__(self, state_dim: int = 64, action_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.predictor = nn.Linear(hidden_dim, state_dim)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([state, action], dim=-1)
        h = self.encoder(combined)
        return self.predictor(h)


class EnsembleWorldModel(nn.Module):
    """
    集成世界模型: 多个预测器，用于估计认知不确定性。
    预测的分歧 = 模型的不确定性 (epistemic uncertainty)。
    """

    def __init__(
        self,
        state_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
        num_models: int = 5,
    ):
        super().__init__()
        self.models = nn.ModuleList([
            PredictiveWorldModel(state_dim, action_dim, hidden_dim)
            for _ in range(num_models)
        ])
        self.num_models = num_models

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            mean_prediction: (B, D)  平均预测
            uncertainty:     (B,)    预测分歧 (不确定性)
        """
        predictions = torch.stack(
            [model(state, action) for model in self.models], dim=0
        )  # (E, B, D)
        mean_pred = predictions.mean(dim=0)
        variance = predictions.var(dim=0).mean(dim=-1)  # (B,)
        return mean_pred, variance


class NoveltyDetector(nn.Module):
    """
    新奇性检测: 用缓冲区记录见过的状态, 评估新状态的新奇程度。
    使用 RND (Random Network Distillation) 风格:
      - 随机固定网络 + 可训练预测网络
      - 预测网络的误差 = 新奇性 (没见过的状态误差更大)
    """

    def __init__(self, state_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        # 固定的随机目标网络
        self.target = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # 冻结目标网络
        for p in self.target.parameters():
            p.requires_grad = False

        # 可训练的预测网络
        self.predictor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (B, D)
        Returns:
            novelty: (B,) 新奇性分数
        """
        with torch.no_grad():
            target_features = self.target(state)
        predicted_features = self.predictor(state)
        novelty = F.mse_loss(predicted_features, target_features, reduction="none").mean(dim=-1)
        return novelty

    def training_loss(self, state: torch.Tensor) -> torch.Tensor:
        """训练预测网络去逼近目标网络 (降低已见状态的新奇性)"""
        with torch.no_grad():
            target_features = self.target(state)
        predicted_features = self.predictor(state)
        return F.mse_loss(predicted_features, target_features)


class ActiveExploration(nn.Module):
    """
    好奇心驱动的主动探索。
    内在动机 = α * 惊讶 + β * 不确定性 + γ * 新奇性
    """

    def __init__(
        self,
        state_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
        num_ensemble: int = 5,
        alpha: float = 0.5,   # 惊讶权重
        beta: float = 0.3,    # 不确定性权重
        gamma: float = 0.2,   # 新奇性权重
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.world_model = EnsembleWorldModel(
            state_dim, action_dim, hidden_dim, num_ensemble
        )
        self.novelty_detector = NoveltyDetector(state_dim, hidden_dim)

    def curiosity_reward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        计算综合内在奖励。

        Returns:
            intrinsic_reward: (B,) 内在奖励
            info: dict 各分量
        """
        # 1. 预测误差 (惊讶)
        mean_pred, uncertainty = self.world_model(state, action)
        surprise = F.mse_loss(mean_pred, next_state, reduction="none").mean(dim=-1)

        # 2. 认知不确定性
        epistemic = uncertainty

        # 3. 新奇性
        novelty = self.novelty_detector(next_state)

        # 综合内在奖励
        intrinsic_reward = (
            self.alpha * surprise
            + self.beta * epistemic
            + self.gamma * novelty
        )

        info = {
            "surprise": surprise.detach(),
            "epistemic_uncertainty": epistemic.detach(),
            "novelty": novelty.detach(),
        }
        return intrinsic_reward, info

    def expected_information_gain(
        self,
        state: torch.Tensor,
        candidate_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        为每个候选行动估计期望信息增益, 选择学习潜力最大的行动。

        Args:
            state:             (B, D)
            candidate_actions: (B, A, D_a) A 个候选行动
        Returns:
            info_gain: (B, A) 每个行动的期望信息增益
        """
        B, A, D_a = candidate_actions.shape
        state_expanded = state.unsqueeze(1).expand(-1, A, -1)  # (B, A, D)

        state_flat = state_expanded.reshape(B * A, -1)
        action_flat = candidate_actions.reshape(B * A, -1)

        _, uncertainty = self.world_model(state_flat, action_flat)
        info_gain = uncertainty.reshape(B, A)
        return info_gain

    def select_action(
        self,
        state: torch.Tensor,
        candidate_actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        选择信息增益最大的行动。

        Returns:
            best_action: (B, D_a)
            best_index:  (B,)
        """
        info_gain = self.expected_information_gain(state, candidate_actions)
        best_idx = info_gain.argmax(dim=-1)  # (B,)
        best_action = candidate_actions[
            torch.arange(state.shape[0]), best_idx
        ]
        return best_action, best_idx
