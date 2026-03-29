"""
感知-运动循环 (Sensorimotor Loop)
=================================
行动 → 感知 → 预测 → 行动 的闭环交互。
将感知、预测模型和行动策略整合为一个连续循环。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any

from .multimodal_perception import MultimodalPerception
from .active_exploration import ActiveExploration


class ForwardModel(nn.Module):
    """前向模型: 给定 (感知, 行动) → 预测下一时刻感知"""

    def __init__(self, percept_dim: int = 32, action_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(percept_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, percept_dim),
        )

    def forward(self, percept: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([percept, action], dim=-1))


class InverseModel(nn.Module):
    """逆向模型: 给定 (当前感知, 下一感知) → 推断所需行动"""

    def __init__(self, percept_dim: int = 32, action_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(percept_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, current: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([current, target], dim=-1))


class MotorController(nn.Module):
    """运动控制器: 将高层行动意图转换为低层运动命令"""

    def __init__(self, action_dim: int = 32, motor_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.controller = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, motor_dim),
            nn.Tanh(),  # 输出在 [-1, 1] 范围
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.controller(action)


class ActionPolicy(nn.Module):
    """行动策略: 基于感知状态选择行动 (Actor)"""

    def __init__(self, state_dim: int = 32, action_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.action_mean = nn.Linear(hidden_dim, action_dim)
        self.action_log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            action: (B, D_a)  采样的行动
            log_prob: (B,)    对数概率
        """
        h = self.actor(state)
        mean = self.action_mean(h)
        std = self.action_log_std.exp()

        # 重新参数化采样
        noise = torch.randn_like(mean)
        action = mean + std * noise

        # 计算对数概率
        log_prob = -0.5 * (
            ((action - mean) / std) ** 2 + 2 * self.action_log_std + torch.log(torch.tensor(2 * 3.14159))
        ).sum(dim=-1)

        return action, log_prob


class SensorimotorLoop(nn.Module):
    """
    感知-运动闭环: 感知 → 预测 → 决策 → 执行 → 观察 → 更新。
    """

    def __init__(
        self,
        percept_dim: int = 32,
        action_dim: int = 32,
        motor_dim: int = 16,
        hidden_dim: int = 128,
        state_dim: int = 64,
    ):
        super().__init__()
        self.forward_model = ForwardModel(percept_dim, action_dim, hidden_dim)
        self.inverse_model = InverseModel(percept_dim, action_dim, hidden_dim)
        self.motor_controller = MotorController(action_dim, motor_dim)
        self.policy = ActionPolicy(percept_dim, action_dim, hidden_dim)
        self.exploration = ActiveExploration(
            state_dim=percept_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        )

        # 状态汇总 (从空间特征到向量)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, percept_dim),
        )

    def interaction_step(
        self,
        percept: torch.Tensor,
        goal: Optional[torch.Tensor] = None,
        explore: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        单步感知-行动循环。

        Args:
            percept: (B, D) 当前感知状态
            goal:    (B, D) 目标状态 (可选, 有则目标导向)
            explore: bool   是否用好奇心探索

        Returns:
            dict: action, motor_command, predicted_next, etc.
        """
        # 1. 选择行动
        if goal is not None:
            # 目标导向: 用逆向模型推断所需行动
            action = self.inverse_model(percept, goal)
        else:
            # 策略采样
            action, log_prob = self.policy(percept)

        # 2. 预测行动后果
        predicted_next = self.forward_model(percept, action)

        # 3. 转换为运动命令
        motor_command = self.motor_controller(action)

        result = {
            "action": action,
            "motor_command": motor_command,
            "predicted_next_state": predicted_next,
        }

        if goal is not None:
            result["goal"] = goal
        if not (goal is not None):
            result["log_prob"] = log_prob

        return result

    def update_models(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        根据实际观察更新内部模型。

        Returns:
            losses: dict 各模型的损失
        """
        # 前向模型损失
        pred_next = self.forward_model(state, action)
        forward_loss = F.mse_loss(pred_next, next_state)

        # 逆向模型损失
        pred_action = self.inverse_model(state, next_state)
        inverse_loss = F.mse_loss(pred_action, action)

        # 好奇心奖励 (用于策略更新)
        intrinsic_reward, curiosity_info = self.exploration.curiosity_reward(
            state, action, next_state
        )

        return {
            "forward_loss": forward_loss,
            "inverse_loss": inverse_loss,
            "intrinsic_reward": intrinsic_reward,
            **curiosity_info,
        }
