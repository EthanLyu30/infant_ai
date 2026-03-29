"""
情感调制系统 (Affective Modulation System - AMS)
=================================================
IAF 独创的元认知情感架构。

核心创新: 现有 AI 系统中, "情感"要么被忽略, 要么被简化为标量奖励。
AMS 提出情感是一种**元认知调制信号**, 它不直接参与决策,
而是调制整个认知系统的运作参数 (学习率、注意力宽度、探索倍率、
记忆巩固速率等), 类似于生物神经系统中神经调质 (多巴胺、血清素等)
的角色。

五种核心情感状态:
1. **好奇 (Curiosity)**: 扩大注意力范围, 增加探索随机性, 提升学习率
2. **谨慎 (Caution)**: 缩小注意力聚焦, 减少探索, 启动回避学习
3. **满足 (Satisfaction)**: 触发记忆巩固, 降低探索, 稳定当前策略
4. **挫折 (Frustration)**: 触发策略切换, 增加行为随机性, 重新分配注意力
5. **惊讶 (Surprise)**: 全局提升学习信号, 短暂冻结行动进行观察

创新的突触调制模型:
  每种情感状态产生一个"调制向量" m ∈ R^K, K 是可调参数的数量。
  认知系统的有效参数 θ_eff = θ * (1 + m)  (逐元素调制)
  这类似于条件计算 (Conditional Computation) + 超网络 (HyperNetwork),
  但动态由情感状态驱动而非任务条件。

情感动力学:
  情感状态不是瞬时的, 遵循一阶动力学:
    de/dt = -αe + f(observation, internal_state)
  其中 α 是衰减率, f 是各情感的驱动函数。
  不同情感之间有抑制性耦合 (如好奇抑制谨慎, 惊讶抑制满足)。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from enum import IntEnum
import math


class AffectType(IntEnum):
    """五种核心情感"""
    CURIOSITY = 0      # 好奇
    CAUTION = 1        # 谨慎
    SATISFACTION = 2   # 满足
    FRUSTRATION = 3    # 挫折
    SURPRISE = 4       # 惊讶


@dataclass
class AffectiveState:
    """情感状态快照"""
    intensities: torch.Tensor    # (5,) 各情感强度 [0, 1]
    dominant: AffectType         # 当前主导情感
    modulation_vector: torch.Tensor  # 输出的调制向量
    valence: float               # 情感效价 (-1 负性, +1 正性)
    arousal: float               # 唤醒度 (0 低, 1 高)


class AffectiveDynamics(nn.Module):
    """
    情感动力学: 基于一阶微分方程的情感状态演化。

    创新: 情感之间存在竞争性抑制 (类似神经元侧抑制),
    确保同一时刻只有 1-2 种情感主导, 避免"情感混乱"。

    抑制矩阵 W 定义了情感间的竞争关系:
    W[i,j] < 0 表示情感 i 抑制情感 j
    例如: 好奇抑制谨慎 (探索 vs 回避)
          满足抑制挫折 (满足时不会挫折)
          惊讶抑制满足 (意外打破满足)
    """

    def __init__(
        self,
        num_affects: int = 5,
        state_dim: int = 64,
        hidden_dim: int = 128,
        decay_rate: float = 0.1,
    ):
        super().__init__()
        self.num_affects = num_affects
        self.decay_rate = decay_rate

        # 情感驱动网络: 从观察和内部状态计算各情感的驱动信号
        self.drive_networks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(state_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid(),
            )
            for _ in range(num_affects)
        ])

        # 情感间抑制矩阵 (可学习, 但初始化有先验结构)
        inhibition_init = torch.tensor([
            # CUR  CAU  SAT  FRU  SUR
            [ 0.0, -0.5, 0.0, -0.3,  0.0],  # 好奇 抑制 谨慎, 挫折
            [-0.5,  0.0, 0.0,  0.0, -0.3],  # 谨慎 抑制 好奇, 惊讶
            [ 0.0,  0.0, 0.0, -0.7,  0.0],  # 满足 抑制 挫折
            [-0.3,  0.0, -0.7, 0.0,  0.0],  # 挫折 抑制 好奇, 满足
            [ 0.2, -0.2, -0.5, 0.0,  0.0],  # 惊讶 促进好奇, 抑制谨慎和满足
        ], dtype=torch.float32)
        self.inhibition_matrix = nn.Parameter(inhibition_init)

        # 当前情感状态 (通过 register_buffer 持久化)
        self.register_buffer(
            "current_intensities",
            torch.zeros(num_affects),
        )

    def compute_drives(
        self,
        observation: torch.Tensor,
        internal_state: torch.Tensor,
    ) -> torch.Tensor:
        """计算各情感的驱动信号"""
        combined = torch.cat([observation, internal_state], dim=-1)
        # 取 batch 均值
        if combined.dim() > 1:
            combined = combined.mean(dim=0)

        drives = torch.stack([
            net(combined.unsqueeze(0)).squeeze()
            for net in self.drive_networks
        ])
        return drives  # (num_affects,)

    def step(
        self,
        observation: torch.Tensor,
        internal_state: torch.Tensor,
        prediction_error: float = 0.0,
        reward: float = 0.0,
        learning_progress: float = 0.0,
        dt: float = 1.0,
    ) -> torch.Tensor:
        """
        执行一步情感动力学。

        额外的先验驱动 (补充神经网络驱动):
        - 惊讶: 与预测误差正相关
        - 满足: 与奖励和学习进展正相关
        - 挫折: 与持续低奖励和无学习进展正相关
        - 好奇: 与中等新奇度正相关
        - 谨慎: 与大的负面预测误差正相关

        Returns:
            updated_intensities: (num_affects,) 更新后的情感强度
        """
        # 1. 神经网络驱动
        neural_drives = self.compute_drives(observation, internal_state)

        # 2. 先验驱动 (硬编码的心理学启发规则)
        prior_drives = torch.zeros(self.num_affects)
        prior_drives[AffectType.SURPRISE] = min(1.0, prediction_error * 2)
        prior_drives[AffectType.SATISFACTION] = max(0.0, reward) + max(0.0, learning_progress)
        prior_drives[AffectType.FRUSTRATION] = max(0.0, -reward) + max(0.0, -learning_progress + 0.1)
        prior_drives[AffectType.CURIOSITY] = 0.3 + 0.4 * min(1.0, prediction_error)  # 中等预测误差 → 最好奇
        prior_drives[AffectType.CAUTION] = max(0.0, prediction_error - 1.0)  # 极大误差 → 谨慎

        prior_drives = prior_drives.to(neural_drives.device)

        # 3. 综合驱动 = 加权和
        combined_drives = 0.6 * neural_drives + 0.4 * prior_drives

        # 4. 动力学更新 (带竞争抑制)
        # de/dt = -α*e + drive + W * e  (W 含抑制耦合)
        inhibition = torch.mv(self.inhibition_matrix, self.current_intensities)
        delta = -self.decay_rate * self.current_intensities + combined_drives + inhibition

        self.current_intensities = (
            self.current_intensities + dt * delta
        ).clamp(0.0, 1.0)

        return self.current_intensities


class ModulationGenerator(nn.Module):
    """
    调制向量生成器: 将情感状态转化为认知参数的调制信号。

    创新: 不是给每个参数单独的情感调制, 而是学习一个从
    情感空间到参数调制空间的低秩映射, 这确保了情感的
    "整体性"效应 (一种情感一致地影响多个认知参数)。
    """

    def __init__(
        self,
        num_affects: int = 5,
        num_modulated_params: int = 8,
        rank: int = 3,
    ):
        """
        Args:
            num_affects: 情感维度
            num_modulated_params: 被调制的认知参数数量
                0: learning_rate_scale     学习率缩放
                1: exploration_noise       探索噪声
                2: attention_breadth       注意力宽度
                3: memory_consolidation    记忆巩固速率
                4: strategy_persistence    策略持续性
                5: action_inhibition       行动抑制
                6: prediction_weight       预测权重
                7: social_attention        社交注意力权重
            rank: 映射的秩 (控制情感效应的自由度)
        """
        super().__init__()
        self.num_params = num_modulated_params

        # 低秩映射: affect → modulation
        # m = B * σ(A * e)
        self.A = nn.Parameter(torch.randn(rank, num_affects) * 0.1)
        self.B = nn.Parameter(torch.randn(num_modulated_params, rank) * 0.1)

        # 基础调制偏置 (无情感时的默认值)
        self.base_modulation = nn.Parameter(torch.zeros(num_modulated_params))

        # 每种情感的先验调制方向 (初始化编码心理学知识)
        prior_modulation = torch.tensor([
            # lr    explore  attn   memory  persist  inhibit  predict  social
            [ 0.3,   0.5,    0.4,  -0.2,   -0.2,    -0.3,    -0.1,    0.1],  # 好奇
            [-0.1,  -0.5,   -0.3,   0.1,    0.3,     0.5,     0.3,    0.1],  # 谨慎
            [-0.2,  -0.3,   -0.1,   0.5,    0.4,     0.0,     0.1,    0.2],  # 满足
            [ 0.1,   0.4,    0.1,  -0.1,   -0.5,    -0.2,    -0.2,   -0.1],  # 挫折
            [ 0.5,   0.0,    0.5,   0.3,    0.0,     0.3,     0.4,    0.3],  # 惊讶
        ], dtype=torch.float32)
        self.register_buffer("prior_modulation", prior_modulation)

    def forward(self, affect_intensities: torch.Tensor) -> torch.Tensor:
        """
        从情感强度生成调制向量。

        Args:
            affect_intensities: (5,) 情感强度
        Returns:
            modulation: (num_params,) 调制向量, 中心在 0 附近
        """
        # 低秩变换
        hidden = torch.tanh(self.A @ affect_intensities)   # (rank,)
        learned_mod = self.B @ hidden                        # (num_params,)

        # 先验调制 (加权求和)
        prior_mod = (self.prior_modulation.T @ affect_intensities)  # (num_params,)

        # 融合: 可学习部分 + 先验部分
        modulation = self.base_modulation + 0.5 * learned_mod + 0.5 * prior_mod

        return modulation


class AffectiveModulationSystem(nn.Module):
    """
    情感调制系统 (AMS) — IAF 独创。

    核心功能:
    1. 从环境信号和内部状态计算情感状态
    2. 通过情感间竞争动力实现自然的情感切换
    3. 输出调制向量, 调制整个认知系统的运作参数

    用法:
    ```python
    ams = AffectiveModulationSystem(state_dim=64)
    affect_state = ams.update(observation, internal_state,
                              prediction_error=0.5, reward=0.1)

    # 使用调制向量调整认知参数
    effective_lr = base_lr * (1 + affect_state.modulation_vector[0])
    exploration_noise = base_noise * (1 + affect_state.modulation_vector[1])
    ```
    """

    def __init__(
        self,
        state_dim: int = 64,
        hidden_dim: int = 128,
        num_modulated_params: int = 8,
        decay_rate: float = 0.1,
    ):
        super().__init__()

        self.dynamics = AffectiveDynamics(
            num_affects=5,
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            decay_rate=decay_rate,
        )

        self.modulation_gen = ModulationGenerator(
            num_affects=5,
            num_modulated_params=num_modulated_params,
        )

        # 情感效价和唤醒度的先验编码
        self.register_buffer("valence_weights", torch.tensor(
            [0.3, -0.5, 0.8, -0.7, 0.0]  # 好奇+, 谨慎-, 满足++, 挫折--, 惊讶中性
        ))
        self.register_buffer("arousal_weights", torch.tensor(
            [0.6, 0.4, 0.2, 0.7, 0.9]    # 惊讶高唤醒, 满足低唤醒
        ))

    def update(
        self,
        observation: torch.Tensor,
        internal_state: torch.Tensor,
        prediction_error: float = 0.0,
        reward: float = 0.0,
        learning_progress: float = 0.0,
    ) -> AffectiveState:
        """
        更新情感状态并生成调制信号。

        Returns:
            AffectiveState 包含:
            - intensities: 五种情感的强度
            - dominant: 主导情感
            - modulation_vector: 认知参数调制向量
            - valence: 情感效价
            - arousal: 唤醒度
        """
        # 1. 更新情感动力学
        intensities = self.dynamics.step(
            observation, internal_state,
            prediction_error, reward, learning_progress,
        )

        # 2. 生成调制向量
        modulation = self.modulation_gen(intensities)

        # 3. 计算综合指标
        dominant = AffectType(intensities.argmax().item())
        valence = (self.valence_weights * intensities).sum().item()
        arousal = (self.arousal_weights * intensities).sum().item()

        return AffectiveState(
            intensities=intensities.detach(),
            dominant=dominant,
            modulation_vector=modulation,
            valence=valence,
            arousal=arousal,
        )

    def get_readable_state(self, state: AffectiveState) -> Dict[str, float]:
        """返回人类可读的情感状态"""
        names = ["Curiosity", "Caution", "Satisfaction", "Frustration", "Surprise"]
        param_names = [
            "learning_rate", "exploration", "attention_breadth",
            "memory_consolidation", "strategy_persistence",
            "action_inhibition", "prediction_weight", "social_attention"
        ]
        result = {
            f"affect_{names[i]}": state.intensities[i].item()
            for i in range(5)
        }
        result["dominant"] = names[state.dominant]
        result["valence"] = state.valence
        result["arousal"] = state.arousal
        for i, name in enumerate(param_names):
            if i < len(state.modulation_vector):
                result[f"mod_{name}"] = state.modulation_vector[i].item()
        return result
