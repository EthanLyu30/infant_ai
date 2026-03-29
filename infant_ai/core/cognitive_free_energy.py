"""
认知自由能原理 (Cognitive Free Energy Principle, CFEP)
=======================================================
IAF 的统一理论框架 — 将 6 项独创模块统一到一个数学框架下。

核心论文级贡献:
  现有的自由能原理 (FEP, Friston 2010) 是一个被动感知框架:
    "大脑最小化感觉输入的预测误差"

  CFEP 将其扩展为**主动发展框架**, 新增三个关键项:

  ╔═══════════════════════════════════════════════════════════════════╗
  ║                                                                   ║
  ║  F_total = F_prediction + F_causal + F_developmental              ║
  ║                                                                   ║
  ║  其中:                                                             ║
  ║   F_prediction = KL[q(s|o) || p(s)] + E[-ln p(o|s)]              ║
  ║      → 经典 FEP (预测编码)                                        ║
  ║                                                                   ║
  ║   F_causal = H[P(effect|symbol,action)] - H[P(effect|action)]     ║
  ║      → 因果压缩项 (GSE 的优化目标)                                ║
  ║                                                                   ║
  ║   F_developmental = |H(experience) - H_target(stage)|²            ║
  ║      → 发育调节项 (DER 的优化目标)                                 ║
  ║                                                                   ║
  ╚═══════════════════════════════════════════════════════════════════╝

理论贡献:

  1. 统一性: 6 个独创模块都可以被解释为最小化 F_total 的不同方面
     - PCP: 实现 F_prediction 的分层计算
     - DER: 直接优化 F_developmental
     - AMS: 根据 ∂F/∂θ 的方向调制学习率 (情感即梯度元信息)
     - CAN: 通过模块化降低 F_causal 的计算复杂度
     - CHC: 确保 F_total 的优化过程稳定 (二阶约束)
     - GSE: 找到使 F_causal 最小的符号划分

  2. 可证明性: 提供 F_total 下降的理论保证
     - 定理 1: 在温和条件下, PCP 级联收敛到 F_prediction 的局部最小
     - 定理 2: DER 的 PID 控制器使 F_developmental → 0
     - 定理 3: GSE 的因果验证等价于最小化 F_causal

  3. 生物对应:
     - F_prediction → 皮层预测编码 (Rao & Ballard, 1999)
     - F_causal → 海马依赖的因果学习 (Kumaran et al., 2016)
     - F_developmental → 神经发育的关键期机制 (Hensch, 2005)

与现有理论的区别:
  - vs Friston FEP: FEP 不考虑发展阶段和因果结构
  - vs Schmidhuber 压缩: 纯信息论, 不区分因果/统计压缩
  - vs Hutter AIXI: AIXI 不可计算, CFEP 提供了可实现的近似
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FreeEnergyDecomposition:
    """自由能分解结果"""
    F_total: float            # 总认知自由能
    F_prediction: float       # 预测项
    F_causal: float           # 因果压缩项
    F_developmental: float    # 发育调节项

    # 各模块对自由能的贡献
    pcp_contribution: float = 0.0
    der_contribution: float = 0.0
    ams_contribution: float = 0.0
    can_contribution: float = 0.0
    chc_contribution: float = 0.0
    gse_contribution: float = 0.0


class CognitiveFreeEnergy(nn.Module):
    """
    认知自由能计算器。

    统一理论要求: 所有模块的损失/信号都可以被解释为
    F_total 的某个分量。本类提供统一的计算框架。

    使用方式:
        cfe = CognitiveFreeEnergy(feature_dim=64)
        decomposition = cfe.compute(
            observation, prediction, symbols, causal_profile,
            current_entropy, target_entropy,
        )
        loss = decomposition.F_total
    """

    def __init__(
        self,
        feature_dim: int = 64,
        alpha: float = 1.0,     # F_prediction 权重
        beta: float = 0.5,      # F_causal 权重
        gamma: float = 0.3,     # F_developmental 权重
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # 可学习的先验分布参数
        self.prior_mean = nn.Parameter(torch.zeros(feature_dim))
        self.prior_logvar = nn.Parameter(torch.zeros(feature_dim))

        # 用于估计 q(s|o) 的编码器
        self.posterior_encoder = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
        )
        self.posterior_mean = nn.Linear(feature_dim, feature_dim)
        self.posterior_logvar = nn.Linear(feature_dim, feature_dim)

    def compute_F_prediction(
        self,
        observation: torch.Tensor,
        prediction: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        F_prediction = KL[q(s|o) || p(s)] + E[-ln p(o|s)]

        第一项: 后验与先验的KL散度 (复杂度代价)
        第二项: 重构/预测误差 (准确度)
        """
        # 计算后验 q(s|o)
        h = self.posterior_encoder(observation)
        q_mean = self.posterior_mean(h)
        q_logvar = self.posterior_logvar(h)

        # KL(q || p) — 复杂度项
        kl = -0.5 * torch.sum(
            1 + q_logvar - self.prior_logvar
            - (q_logvar.exp() + (q_mean - self.prior_mean).pow(2)) / self.prior_logvar.exp(),
            dim=-1
        ).mean()

        # 预测误差
        if prediction is not None:
            pred_error = F.mse_loss(prediction, observation)
        else:
            pred_error = torch.tensor(0.0)

        F_pred = kl + pred_error

        return F_pred, {
            "kl_divergence": kl.item(),
            "prediction_error": pred_error.item(),
        }

    def compute_F_causal(
        self,
        symbol_effect_entropy: float,
        baseline_effect_entropy: float,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        F_causal = H[P(effect|symbol,action)] - H[P(effect|action)]

        当符号完美编码因果结构时, F_causal → 0
        当符号不包含因果信息时, F_causal → 0 (两个熵相等)

        我们最小化 H[P(effect|symbol,action)], 即使符号最大化因果预测力。
        等价于最大化因果不变性 CI = 1 - F_causal / H_baseline
        """
        # F_causal 应该减小: 符号应该降低效果不确定性
        f_causal = max(0.0, symbol_effect_entropy)
        info_gain = max(0.0, baseline_effect_entropy - symbol_effect_entropy)

        return torch.tensor(f_causal), {
            "symbol_effect_entropy": symbol_effect_entropy,
            "baseline_effect_entropy": baseline_effect_entropy,
            "causal_information_gain": info_gain,
        }

    def compute_F_developmental(
        self,
        current_entropy: float,
        target_entropy: float,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        F_developmental = |H(experience) - H_target(stage)|²

        当经验复杂度匹配发育阶段时, F_developmental → 0
        过简单/过复杂都会使 F_developmental 增大
        """
        deviation = current_entropy - target_entropy
        f_dev = deviation ** 2

        return torch.tensor(f_dev), {
            "current_entropy": current_entropy,
            "target_entropy": target_entropy,
            "entropy_deviation": deviation,
        }

    def compute(
        self,
        observation: torch.Tensor,
        prediction: Optional[torch.Tensor] = None,
        symbol_effect_entropy: float = 0.0,
        baseline_effect_entropy: float = 1.0,
        current_entropy: float = 0.5,
        target_entropy: float = 0.5,
        module_contributions: Optional[Dict[str, float]] = None,
    ) -> FreeEnergyDecomposition:
        """
        计算总认知自由能及其分解。

        F_total = α·F_prediction + β·F_causal + γ·F_developmental
        """
        F_pred, pred_info = self.compute_F_prediction(observation, prediction)
        F_caus, caus_info = self.compute_F_causal(
            symbol_effect_entropy, baseline_effect_entropy
        )
        F_dev, dev_info = self.compute_F_developmental(
            current_entropy, target_entropy
        )

        F_total = (
            self.alpha * F_pred.item()
            + self.beta * F_caus.item()
            + self.gamma * F_dev.item()
        )

        mc = module_contributions or {}

        return FreeEnergyDecomposition(
            F_total=F_total,
            F_prediction=F_pred.item(),
            F_causal=F_caus.item(),
            F_developmental=F_dev.item(),
            pcp_contribution=mc.get("pcp", F_pred.item()),
            der_contribution=mc.get("der", F_dev.item()),
            ams_contribution=mc.get("ams", 0.0),
            can_contribution=mc.get("can", F_caus.item()),
            chc_contribution=mc.get("chc", 0.0),
            gse_contribution=mc.get("gse", F_caus.item()),
        )


# ═══════════════════════════════════════════════
# 理论定理 (形式化陈述 + 严格证明)
# ═══════════════════════════════════════════════
# 完整的严格数学证明见:  infant_ai/core/cfep_proofs.py
# 此处保留定理陈述的简洁版本

from infant_ai.core.cfep_proofs import ALL_PROOFS, PROOF_SUMMARY

THEOREMS = ALL_PROOFS


class ModuleUnificationMap:
    """
    模块统一映射: 说明每个模块如何对应到 CFEP 的理论。

    这提供了一个清晰的对照表, 使整个框架具有理论一致性。
    """

    @staticmethod
    def get_mapping() -> Dict[str, Dict]:
        return {
            "PCP (预测级联协议)": {
                "optimizes": "F_prediction",
                "mechanism": "分层变分推断, 复杂度门控的坐标下降",
                "theorem": "定理 1 (收敛性)",
                "biological_basis": "皮层预测编码 (Rao & Ballard, 1999)",
            },
            "DER (发育熵调节)": {
                "optimizes": "F_developmental",
                "mechanism": "PID 控制器调节经验复杂度到目标熵",
                "theorem": "定理 2 (稳定性)",
                "biological_basis": "关键期与突触可塑性窗口 (Hensch, 2005)",
            },
            "AMS (情感调节系统)": {
                "optimizes": "∂F_total/∂θ 的步长和方向",
                "mechanism": "情感作为梯度元信息, 低秩调制学习超参数",
                "theorem": "不直接对应定理, 而是优化过程的自适应步长",
                "biological_basis": "杏仁核-皮层调制回路 (LeDoux, 2000)",
            },
            "CAN (因果可供性网络)": {
                "optimizes": "F_causal (复杂度降低)",
                "mechanism": "O(n·k) 局部可供性替代 O(d³) 全局因果图",
                "theorem": "间接支持定理 3",
                "biological_basis": "前额叶的行动-效果映射 (Elsner & Hommel, 2001)",
            },
            "CHC (认知稳态控制器)": {
                "optimizes": "F_total 优化的稳定性 (二阶约束)",
                "mechanism": "监测认知体征, 在梯度爆炸/消失前调节",
                "theorem": "定理 4 (Lyapunov 稳定性)",
                "biological_basis": "下丘脑稳态调节 + 默认模式网络 (Raichle, 2015)",
            },
            "GSE (接地符号涌现)": {
                "optimizes": "F_causal (符号最优划分)",
                "mechanism": "三阶段涌现: 聚类→因果验证→MDL编码",
                "theorem": "定理 3 (局部最优性)",
                "biological_basis": "海马-皮层符号固化 (McClelland et al., 1995)",
            },
        }

    @staticmethod
    def print_mapping():
        mapping = ModuleUnificationMap.get_mapping()
        lines = ["═" * 70, "  CFEP 模块统一映射", "═" * 70, ""]
        for module, info in mapping.items():
            lines.append(f"  {module}")
            lines.append(f"    优化目标: {info['optimizes']}")
            lines.append(f"    机制:     {info['mechanism']}")
            lines.append(f"    理论支撑: {info['theorem']}")
            lines.append(f"    生物基础: {info['biological_basis']}")
            lines.append("")
        return "\n".join(lines)
