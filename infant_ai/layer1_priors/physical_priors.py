"""
物理先验模块 (Physical Priors)
==============================
编码关于物理世界的先天直觉:
  - 对象中心表征 (Slot Attention)
  - 直觉物理引擎
  - 预测误差驱动的学习信号
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Slot Attention: 对象中心表征
# ---------------------------------------------------------------------------

class SlotAttention(nn.Module):
    """
    Slot Attention 机制 (Locatello et al., 2020).
    将连续的感知输入分解为离散的对象 slot 表征。
    每个 slot 竞争性地绑定到输入中的一个"对象"。
    """

    def __init__(
        self,
        input_dim: int = 64,
        slot_dim: int = 64,
        num_slots: int = 7,
        num_iterations: int = 3,
        hidden_dim: int = 128,
        epsilon: float = 1e-8,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.slot_dim = slot_dim
        self.epsilon = epsilon

        # 可学习的 slot 初始化参数
        self.slot_mu = nn.Parameter(torch.randn(1, 1, slot_dim))
        self.slot_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))

        # 输入和 slot 的归一化
        self.norm_input = nn.LayerNorm(input_dim)
        self.norm_slot = nn.LayerNorm(slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)

        # 注意力投影
        self.project_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.project_k = nn.Linear(input_dim, slot_dim, bias=False)
        self.project_v = nn.Linear(input_dim, slot_dim, bias=False)

        # GRU 更新
        self.gru = nn.GRUCell(slot_dim, slot_dim)

        # MLP 残差
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, slot_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (B, N, D_in) 感知特征 (N 个空间位置)
        Returns:
            slots: (B, K, D_slot) K 个对象 slot
        """
        B, N, _ = inputs.shape

        # 初始化 slots (从学习到的高斯分布采样)
        mu = self.slot_mu.expand(B, self.num_slots, -1)
        sigma = self.slot_log_sigma.exp().expand(B, self.num_slots, -1)
        slots = mu + sigma * torch.randn_like(mu)

        inputs = self.norm_input(inputs)
        k = self.project_k(inputs)  # (B, N, D)
        v = self.project_v(inputs)  # (B, N, D)

        for _ in range(self.num_iterations):
            slots_prev = slots
            slots = self.norm_slot(slots)
            q = self.project_q(slots)  # (B, K, D)

            # 注意力: softmax over slots (竞争)
            scale = self.slot_dim ** -0.5
            attn_logits = torch.bmm(k, q.transpose(1, 2)) * scale  # (B, N, K)
            attn = F.softmax(attn_logits, dim=-1)  # softmax over slots

            # 加权求和 (归一化)
            attn_weights = attn / (attn.sum(dim=1, keepdim=True) + self.epsilon)
            updates = torch.bmm(attn_weights.transpose(1, 2), v)  # (B, K, D)

            # GRU + 残差 MLP
            slots = self.gru(
                updates.reshape(-1, self.slot_dim),
                slots_prev.reshape(-1, self.slot_dim),
            ).reshape(B, self.num_slots, self.slot_dim)

            slots = slots + self.mlp(self.norm_mlp(slots))

        return slots


# ---------------------------------------------------------------------------
# 直觉物理引擎
# ---------------------------------------------------------------------------

@dataclass
class PhysicsState:
    """简单的物理状态表征"""
    position: torch.Tensor       # (N, 3)
    velocity: torch.Tensor       # (N, 3)
    mass: torch.Tensor           # (N,)
    radius: torch.Tensor         # (N,)
    is_static: torch.Tensor      # (N,) bool


class IntuitivePhysicsEngine(nn.Module):
    """
    内置的简化牛顿力学模拟器 —— 编码先天物理直觉。
    不依赖学习, 而是硬编码的物理偏置。
    """

    def __init__(
        self,
        gravity: float = -9.81,
        enable_gravity: bool = True,
        enable_solidity: bool = True,
        enable_inertia: bool = True,
        enable_support: bool = True,
        dt: float = 0.01,
        ground_level: float = 0.0,
        restitution: float = 0.6,
    ):
        super().__init__()
        self.gravity = gravity
        self.enable_gravity = enable_gravity
        self.enable_solidity = enable_solidity
        self.enable_inertia = enable_inertia
        self.enable_support = enable_support
        self.dt = dt
        self.ground_level = ground_level
        self.restitution = restitution

    @torch.no_grad()
    def step(self, state: PhysicsState) -> PhysicsState:
        """前向模拟一步"""
        pos = state.position.clone()
        vel = state.velocity.clone()
        mask = ~state.is_static

        # 1) 重力
        if self.enable_gravity:
            gravity_accel = torch.zeros_like(vel)
            gravity_accel[:, 2] = self.gravity  # z 轴向下
            vel[mask] = vel[mask] + gravity_accel[mask] * self.dt

        # 2) 惯性 (速度保持)
        if self.enable_inertia:
            pos[mask] = pos[mask] + vel[mask] * self.dt

        # 3) 支撑 / 地面碰撞
        if self.enable_support:
            below_ground = pos[:, 2] < self.ground_level + state.radius
            hit = mask & below_ground
            pos[hit, 2] = self.ground_level + state.radius[hit]
            vel[hit, 2] = -vel[hit, 2] * self.restitution

        # 4) 固体性：球-球碰撞
        if self.enable_solidity:
            pos, vel = self._resolve_collisions(pos, vel, state.radius, state.mass, mask)

        return PhysicsState(
            position=pos,
            velocity=vel,
            mass=state.mass,
            radius=state.radius,
            is_static=state.is_static,
        )

    def _resolve_collisions(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        radius: torch.Tensor,
        mass: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """简单弹性碰撞处理"""
        N = pos.shape[0]
        for i in range(N):
            for j in range(i + 1, N):
                diff = pos[i] - pos[j]
                dist = diff.norm()
                min_dist = radius[i] + radius[j]
                if dist < min_dist and dist > 1e-6:
                    # 分离
                    normal = diff / dist
                    overlap = min_dist - dist
                    if mask[i]:
                        pos[i] = pos[i] + normal * overlap * 0.5
                    if mask[j]:
                        pos[j] = pos[j] - normal * overlap * 0.5
                    # 弹性碰撞速度更新
                    rel_vel = vel[i] - vel[j]
                    vn = (rel_vel * normal).sum()
                    if vn < 0:
                        impulse = (1 + self.restitution) * vn / (1 / mass[i] + 1 / mass[j])
                        if mask[i]:
                            vel[i] = vel[i] - impulse / mass[i] * normal
                        if mask[j]:
                            vel[j] = vel[j] + impulse / mass[j] * normal
        return pos, vel

    def predict(self, state: PhysicsState, steps: int = 10) -> List[PhysicsState]:
        """多步预测 (心理模拟)"""
        trajectory = [state]
        current = state
        for _ in range(steps):
            current = self.step(current)
            trajectory.append(current)
        return trajectory


# ---------------------------------------------------------------------------
# 预测误差与惊讶信号
# ---------------------------------------------------------------------------

class PredictionErrorModule(nn.Module):
    """
    预测误差驱动的学习信号。
    当观察违反物理预期时, 产生强烈的"惊讶"信号, 推动模型更新。
    """

    def __init__(self, state_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            state:      (B, D)  当前状态表征
            action:     (B, D)  行动编码
            next_state: (B, D)  实际下一状态

        Returns:
            prediction_error: (B,)  预测误差的大小
            surprise:         (B,)  经 sigmoid 转换后的惊讶度
        """
        combined = torch.cat([state, action], dim=-1)
        predicted_next = self.predictor(combined)
        prediction_error = F.mse_loss(predicted_next, next_state, reduction="none").mean(dim=-1)
        surprise = torch.sigmoid(prediction_error)
        return prediction_error, surprise


# ---------------------------------------------------------------------------
# 组合: 物理先验总模块
# ---------------------------------------------------------------------------

class PhysicalPriors(nn.Module):
    """
    物理先验模块: 整合对象分割、直觉物理和预测误差。
    """

    def __init__(
        self,
        input_dim: int = 64,
        slot_dim: int = 64,
        num_slots: int = 7,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.slot_attention = SlotAttention(
            input_dim=input_dim,
            slot_dim=slot_dim,
            num_slots=num_slots,
            hidden_dim=hidden_dim,
        )
        self.physics_engine = IntuitivePhysicsEngine()
        self.prediction_error = PredictionErrorModule(
            state_dim=slot_dim,
            hidden_dim=hidden_dim,
        )

    def segment_objects(self, sensory_input: torch.Tensor) -> torch.Tensor:
        """将感知输入分解为对象 slot"""
        return self.slot_attention(sensory_input)

    def simulate(self, state: PhysicsState, steps: int = 10) -> List[PhysicsState]:
        """用直觉物理引擎预测未来"""
        return self.physics_engine.predict(state, steps)

    def compute_surprise(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算预测误差 / 惊讶信号"""
        return self.prediction_error(state, action, next_state)
