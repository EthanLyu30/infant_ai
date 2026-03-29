"""
整合学习系统 (Integrated Learning)
===================================
整合多种学习范式:
  - 自监督学习 (预测未来、跨模态预测、对比学习)
  - 强化学习 (内在+外在奖励)
  - 模仿学习 (行为克隆 + 逆向强化学习)
  - 元学习 (学会如何学习)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import deque
import random
import math


class ReplayBuffer:
    """经验回放缓冲区"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, experience: dict):
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> List[dict]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


class SelfSupervisedLearner(nn.Module):
    """
    自监督学习: 无需标签, 从原始经验中提取结构。
    """

    def __init__(self, state_dim: int = 64, action_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        # 1. 前向预测: 给定 (s_t, a_t) → 预测 s_{t+1}
        self.forward_predictor = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, state_dim),
        )

        # 2. 跨模态预测
        self.cross_modal_predictor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, state_dim),
        )

        # 3. 时间对比学习 (temporally close → similar)
        self.temporal_projector = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, state_dim // 2),
        )
        self.temperature = 0.1

    def forward_prediction_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> torch.Tensor:
        """预测未来损失"""
        pred = self.forward_predictor(torch.cat([state, action], dim=-1))
        return F.mse_loss(pred, next_state)

    def cross_modal_loss(
        self,
        modality_a: torch.Tensor,
        modality_b: torch.Tensor,
    ) -> torch.Tensor:
        """跨模态预测损失"""
        pred_b = self.cross_modal_predictor(modality_a)
        return F.mse_loss(pred_b, modality_b)

    def temporal_contrastive_loss(
        self,
        state_t: torch.Tensor,
        state_t_plus_1: torch.Tensor,
    ) -> torch.Tensor:
        """时间对比损失: 时间相近的状态应有相似表征"""
        z_t = F.normalize(self.temporal_projector(state_t), dim=-1)
        z_tp1 = F.normalize(self.temporal_projector(state_t_plus_1), dim=-1)

        # InfoNCE
        logits = torch.mm(z_t, z_tp1.t()) / self.temperature
        labels = torch.arange(z_t.shape[0], device=z_t.device)
        loss = F.cross_entropy(logits, labels)
        return loss


class ReinforcementLearner(nn.Module):
    """
    强化学习: 内在奖励 (好奇心) + 外在奖励。
    使用 PPO 风格的策略优化。
    """

    def __init__(
        self,
        state_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
        gamma: float = 0.99,
        clip_eps: float = 0.2,
    ):
        super().__init__()
        self.gamma = gamma
        self.clip_eps = clip_eps

        # Actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.action_mean = nn.Linear(hidden_dim, action_dim)
        self.action_log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def get_action(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """采样动作"""
        h = self.actor(state)
        mean = self.action_mean(h)
        std = self.action_log_std.exp()
        noise = torch.randn_like(mean)
        action = mean + std * noise
        log_prob = -0.5 * (
            ((action - mean) / std) ** 2 + 2 * self.action_log_std + math.log(2 * math.pi)
        ).sum(dim=-1)
        return action, log_prob

    def evaluate(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """评估动作"""
        h = self.actor(state)
        mean = self.action_mean(h)
        std = self.action_log_std.exp()
        log_prob = -0.5 * (
            ((action - mean) / std) ** 2 + 2 * self.action_log_std + math.log(2 * math.pi)
        ).sum(dim=-1)
        value = self.critic(state).squeeze(-1)
        return log_prob, value

    def ppo_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """PPO 损失"""
        new_log_probs, values = self.evaluate(states, actions)

        # 策略损失
        ratio = (new_log_probs - old_log_probs).exp()
        surr1 = ratio * advantages
        surr2 = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # 价值损失
        value_loss = F.mse_loss(values, returns)

        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "total_loss": policy_loss + 0.5 * value_loss,
        }


class ImitationLearner(nn.Module):
    """
    模仿学习: 从老师的示范中学习行为和目标。
    """

    def __init__(self, state_dim: int = 64, action_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        # 行为克隆网络
        self.behavior_cloner = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

        # 逆向 RL: 从示范推断奖励函数
        self.reward_estimator = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def behavior_cloning_loss(
        self,
        demo_states: torch.Tensor,
        demo_actions: torch.Tensor,
    ) -> torch.Tensor:
        """行为克隆损失"""
        predicted = self.behavior_cloner(demo_states)
        return F.mse_loss(predicted, demo_actions)

    def infer_reward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """推断老师的隐式奖励"""
        return self.reward_estimator(
            torch.cat([state, action], dim=-1)
        ).squeeze(-1)


class MetaLearner(nn.Module):
    """
    元学习: 学会如何学习。MAML 风格: 快速适应新任务。
    """

    def __init__(
        self,
        state_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
        inner_lr: float = 0.01,
        num_inner_steps: int = 5,
    ):
        super().__init__()
        self.inner_lr = inner_lr
        self.num_inner_steps = num_inner_steps

        self.task_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def inner_loop(
        self,
        support_states: torch.Tensor,
        support_actions: torch.Tensor,
    ) -> nn.Module:
        """
        内循环: 在支持集上快速适应。

        Returns:
            adapted_network: 适应后的网络 (函数式前向)
        """
        # 创建参数副本
        params = {n: p.clone() for n, p in self.task_network.named_parameters()}

        for _ in range(self.num_inner_steps):
            # 前向
            pred = self._functional_forward(support_states, params)
            loss = F.mse_loss(pred, support_actions)
            # 计算梯度
            grads = torch.autograd.grad(loss, params.values(), create_graph=True)
            # 更新参数
            params = {
                n: p - self.inner_lr * g
                for (n, p), g in zip(params.items(), grads)
            }

        return params

    def _functional_forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """用指定参数做前向传播"""
        keys = list(params.keys())
        # Layer 0
        x = F.linear(x, params[keys[0]], params[keys[1]])
        x = F.relu(x)
        # Layer 1
        x = F.linear(x, params[keys[2]], params[keys[3]])
        return x

    def meta_loss(
        self,
        support_states: torch.Tensor,
        support_actions: torch.Tensor,
        query_states: torch.Tensor,
        query_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        元学习损失: 在查询集上评估适应后的表现。
        """
        adapted_params = self.inner_loop(support_states, support_actions)
        query_pred = self._functional_forward(query_states, adapted_params)
        return F.mse_loss(query_pred, query_actions)


class IntegratedLearning(nn.Module):
    """整合所有学习机制"""

    def __init__(
        self,
        state_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.ssl = SelfSupervisedLearner(state_dim, action_dim, hidden_dim)
        self.rl = ReinforcementLearner(state_dim, action_dim, hidden_dim)
        self.il = ImitationLearner(state_dim, action_dim, hidden_dim)
        self.meta = MetaLearner(state_dim, action_dim, hidden_dim)
        self.replay_buffer = ReplayBuffer()

    def learn_from_experience(self, experience: dict) -> Dict[str, torch.Tensor]:
        """从一条经验中执行所有适用的学习"""
        losses = {}

        state = experience["state"]
        action = experience["action"]
        next_state = experience["next_state"]

        # 自监督
        losses["forward_pred"] = self.ssl.forward_prediction_loss(state, action, next_state)
        losses["temporal_contrast"] = self.ssl.temporal_contrastive_loss(state, next_state)

        # 存入回放缓冲
        self.replay_buffer.push(experience)

        return losses
