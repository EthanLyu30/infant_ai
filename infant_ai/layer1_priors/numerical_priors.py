"""
数量先验模块 (Numerical Priors)
===============================
编码天生的数量感:
  - 近似数量系统 (ANS) — Weber-Fechner 定律
  - Subitizing (小数量精确感知)
  - 基本算术期望
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple


class ApproximateNumberSystem(nn.Module):
    """
    近似数量系统 (ANS).
    模拟人类天生的数量感知能力:
      - 1-4 精确 (subitizing)
      - 更大数量遵循 Weber-Fechner 定律 (辨别力按比例下降)
    """

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 128,
        max_numerosity: int = 20,
        subitizing_limit: int = 4,
        weber_fraction: float = 0.15,
    ):
        super().__init__()
        self.subitizing_limit = subitizing_limit
        self.weber_fraction = weber_fraction
        self.max_numerosity = max_numerosity

        # 从 slot 表征中提取数量信息
        self.numerosity_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # "心理数轴": 连续的对数标度表征
        # 使用高斯调谐曲线，模拟大脑中的数量神经元
        self.tuning_centers = nn.Parameter(
            torch.log(torch.arange(1, max_numerosity + 1).float()),
            requires_grad=False,
        )
        self.tuning_readout = nn.Linear(hidden_dim, max_numerosity)

    def forward(self, object_slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从对象 slot 表征感知数量。

        Args:
            object_slots: (B, K, D) K 个对象 slot

        Returns:
            numerosity_estimate: (B,)   估计的数量 (连续值)
            confidence:          (B,)   置信度
        """
        B, K, D = object_slots.shape

        # 对每个 slot 计算"存在度"
        slot_presence = object_slots.norm(dim=-1)  # (B, K)
        slot_presence = torch.sigmoid(slot_presence - slot_presence.mean(dim=-1, keepdim=True))

        # 汇总 slot 特征
        pooled = (object_slots * slot_presence.unsqueeze(-1)).sum(dim=1)  # (B, D)
        encoded = self.numerosity_encoder(pooled)

        # 读出到心理数轴 (log-scale tuning curves)
        logits = self.tuning_readout(encoded)  # (B, max_numerosity)
        probs = F.softmax(logits, dim=-1)

        # 数量估计 = 期望值
        numbers = torch.arange(1, self.max_numerosity + 1, device=probs.device).float()
        numerosity_estimate = (probs * numbers).sum(dim=-1)

        # 置信度: subitizing 范围内更高
        confidence = self._compute_confidence(numerosity_estimate)

        return numerosity_estimate, confidence

    def _compute_confidence(self, estimate: torch.Tensor) -> torch.Tensor:
        """
        根据 Weber-Fechner 定律计算置信度。
        小数量 → 高置信; 大数量 → 低置信。
        """
        # subitizing 范围: 基本精确
        subitizing_conf = torch.sigmoid(
            (self.subitizing_limit - estimate) * 3.0
        )
        # Weber 定律: 置信正比于 1 / (w * n)
        weber_conf = 1.0 / (1.0 + self.weber_fraction * estimate)

        confidence = torch.maximum(subitizing_conf, weber_conf)
        return confidence

    def discriminate(self, n1: torch.Tensor, n2: torch.Tensor) -> torch.Tensor:
        """
        判断两个数量是否"明显不同"。
        遵循 Weber 定律: ratio = |n1 - n2| / max(n1, n2)
        """
        ratio = torch.abs(n1 - n2) / torch.maximum(n1, n2)
        can_discriminate = (ratio > self.weber_fraction).float()
        return can_discriminate


class ArithmeticExpectation(nn.Module):
    """
    基本算术期望。
    即使未经训练，也对简单加减有直觉预期:
      1 + 1 应该 ≈ 2, 3 - 1 应该 ≈ 2
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        # 硬编码的加减期望 (先验)
        self.addition_bias = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.subtraction_bias = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

        # 用先验知识初始化 (近似 a+b 和 a-b)
        self._init_with_prior()

    def _init_with_prior(self):
        """用简单的先验初始化权重, 使网络近似加减法"""
        with torch.no_grad():
            # 粗略初始化使得输出接近 a+b
            self.addition_bias[0].weight.data = torch.tensor([[1.0, 1.0]] + [[0.0, 0.0]] * (self.addition_bias[0].weight.shape[0] - 1))
            self.subtraction_bias[0].weight.data = torch.tensor([[1.0, -1.0]] + [[0.0, 0.0]] * (self.subtraction_bias[0].weight.shape[0] - 1))

    def expect_addition(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """期望 a + b 的结果"""
        inputs = torch.stack([a, b], dim=-1)
        return self.addition_bias(inputs).squeeze(-1)

    def expect_subtraction(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """期望 a - b 的结果"""
        inputs = torch.stack([a, b], dim=-1)
        return self.subtraction_bias(inputs).squeeze(-1)

    def violation_signal(
        self, a: torch.Tensor, b: torch.Tensor, observed: torch.Tensor, op: str = "add"
    ) -> torch.Tensor:
        """
        当观察到的算术结果违反期望时产生信号。
        例如: 看到 1个球 + 1个球 = 1个球 → 强烈惊讶。
        """
        if op == "add":
            expected = self.expect_addition(a, b)
        else:
            expected = self.expect_subtraction(a, b)
        violation = torch.abs(expected - observed)
        return torch.sigmoid(violation * 5.0)  # 放大惊讶


class NumericalPriors(nn.Module):
    """数量先验: 整合 ANS 和算术期望"""

    def __init__(self, input_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.ans = ApproximateNumberSystem(input_dim=input_dim, hidden_dim=hidden_dim)
        self.arithmetic = ArithmeticExpectation(hidden_dim=hidden_dim)

    def perceive_numerosity(self, object_slots: torch.Tensor):
        return self.ans(object_slots)

    def check_arithmetic(self, a, b, observed, op="add"):
        return self.arithmetic.violation_signal(a, b, observed, op)
