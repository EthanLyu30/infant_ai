"""
发展熵调节 (Developmental Entropy Regulation - DER)
====================================================
IAF 独创的内在动机模型。

核心创新: 传统好奇心模型（ICM/RND）简单地最大化信息增益或新奇性,
但人类婴儿的注意力呈现"金发女孩效应"(Goldilocks Effect)——
既不关注太简单的，也不关注太复杂的，而是寻求"刚好"的复杂度。

DER 形式化了这一观察:

1. **目标熵曲线 (Target Entropy Trajectory)**:
   - 定义一条随发展阶段变化的"理想体验熵"曲线: H*(t)
   - 初期 H* 较低 (婴儿只能处理简单刺激)
   - 随发展升高 (能处理更复杂的体验)
   - 但在每个发展跃迁期会有一个短暂的"回退"(巩固期)

2. **熵控制器 (Entropy Controller)**:
   - 根据当前体验熵 H(t) 与目标 H*(t) 的偏差调整探索策略
   - H(t) < H*(t): 增加探索随机性, 寻求更复杂的体验
   - H(t) > H*(t): 减少随机性, 在已知领域深化理解
   - 使用 PID 控制器的思想确保稳定调节

3. **自动阶段检测 (Automatic Stage Detection)**:
   - 当智能体持续低于目标熵 (环境太可预测) → 信号发展阶段就绪
   - 当持续高于目标熵 (环境太混乱) → 可能过早进入新阶段, 需回退

数学框架:
  H(t) = -Σ p(s) log p(s)          # 当前体验的状态分布熵
  H*(t) = H_base + sigmoid(stage) * H_range * (1 - cos(2π * phase(t)))
  ε(t) = H(t) - H*(t)              # 熵偏差
  u(t) = K_p * ε + K_i * ∫ε + K_d * dε/dt  # PID 控制信号
  exploration_noise(t) = σ_base * exp(u(t))  # 探索噪声
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
from collections import deque
import math


class TargetEntropyScheduler:
    """
    目标熵调度器: 定义理想的体验复杂度随发展阶段的变化曲线。

    创新: 不同于固定的课程学习进度, DER 通过监控体验熵来
    自动发现最优学习节奏。每个阶段内部还有"探索-巩固"的振荡周期。
    """

    def __init__(
        self,
        h_base: float = 0.5,        # 基础熵 (最简单体验)
        h_range: float = 3.0,       # 熵范围
        oscillation_period: int = 500,  # 探索-巩固振荡周期
        consolidation_depth: float = 0.3,  # 巩固期的熵下降幅度
    ):
        self.h_base = h_base
        self.h_range = h_range
        self.oscillation_period = oscillation_period
        self.consolidation_depth = consolidation_depth

    def target_entropy(
        self, developmental_stage: int, step: int, max_stage: int = 4
    ) -> float:
        """
        计算当前步的目标熵。

        目标熵 = 阶段基线 + 振荡项
        阶段基线: sigmoid 增长
        振荡项: 周期性的探索-巩固循环
        """
        # 阶段基线 (S 形增长)
        stage_progress = developmental_stage / max(max_stage, 1)
        stage_baseline = self.h_base + self.h_range * self._sigmoid(
            6 * (stage_progress - 0.5)
        )

        # 探索-巩固振荡 (余弦)
        phase = 2 * math.pi * step / self.oscillation_period
        oscillation = self.consolidation_depth * (1 - math.cos(phase)) / 2

        # 在阶段转换时增加巩固深度
        transition_factor = 1.0 + 0.5 * math.exp(
            -((step % self.oscillation_period) / (self.oscillation_period * 0.1)) ** 2
        )

        target = stage_baseline - oscillation * transition_factor
        return max(self.h_base * 0.5, target)  # 下限保护

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))


class ExperienceEntropyEstimator(nn.Module):
    """
    体验熵估计器: 实时估计智能体当前体验的信息熵。

    创新: 使用滑动窗口内的状态分布来估计熵, 而非逐状态计算。
    引入可学习的状态量化器, 将连续状态映射到离散"体验类别"上。
    """

    def __init__(
        self,
        state_dim: int,
        num_categories: int = 64,
        window_size: int = 100,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_categories = num_categories
        self.window_size = window_size

        # 状态量化器: 将连续状态映射到离散类别
        # (类似 VQ-VAE 的 codebook, 但用于熵估计)
        self.codebook = nn.Parameter(
            torch.randn(num_categories, state_dim) * 0.1
        )

        # 温度参数 (控制量化的"软硬"程度)
        self.temperature = nn.Parameter(torch.tensor(1.0))

        # 历史分布滑动窗口
        self._category_counts = torch.zeros(num_categories)
        self._total_count = 0
        self._history = deque(maxlen=window_size)

    def quantize(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将状态软量化到体验类别。

        Returns:
            soft_assignment: (B, K) 每个类别的概率
            category_idx: (B,) 最可能的类别
        """
        # 计算状态到每个 codebook 向量的距离
        dists = torch.cdist(state.unsqueeze(0), self.codebook.unsqueeze(0)).squeeze(0)
        # (B, K)

        # 软分配 (Gumbel-Softmax 风格)
        temp = F.softplus(self.temperature) + 0.01
        soft_assignment = F.softmax(-dists / temp, dim=-1)

        category_idx = soft_assignment.argmax(dim=-1)
        return soft_assignment, category_idx

    def update_and_estimate(self, state: torch.Tensor) -> float:
        """
        更新历史并估计当前体验熵。

        Returns:
            entropy: 当前体验的估计熵
        """
        with torch.no_grad():
            soft_assign, cat_idx = self.quantize(state)

        # 更新分布
        for idx in cat_idx.tolist():
            self._history.append(idx)
            self._category_counts[idx] += 1
            self._total_count += 1

        # 移除过期的
        while len(self._history) > self.window_size:
            old_idx = self._history.popleft()
            self._category_counts[old_idx] -= 1
            self._total_count -= 1

        # 估计熵
        if self._total_count == 0:
            return 0.0

        probs = self._category_counts / max(self._total_count, 1)
        probs = probs.clamp(min=1e-10)
        entropy = -(probs * probs.log()).sum().item()

        # 归一化到 [0, log(K)]
        max_entropy = math.log(self.num_categories)
        return entropy / max_entropy if max_entropy > 0 else 0.0

    def codebook_loss(self, state: torch.Tensor) -> torch.Tensor:
        """
        训练 codebook 使其良好覆盖状态空间。
        两项损失:
        1. 覆盖损失: codebook 向量应靠近实际状态
        2. 分散损失: codebook 向量之间应分散
        """
        soft_assign, _ = self.quantize(state)

        # 覆盖: 每个状态应有一个近的 codebook 向量
        dists = torch.cdist(state, self.codebook)
        min_dists = dists.min(dim=-1).values
        coverage_loss = min_dists.mean()

        # 分散: codebook 向量两两距离应尽量大
        codebook_dists = torch.cdist(self.codebook, self.codebook)
        # 取上三角, 排除自身距离
        mask = torch.triu(torch.ones_like(codebook_dists), diagonal=1).bool()
        pairwise = codebook_dists[mask]
        # 最大化距离 → 最小化负距离
        diversity_loss = -pairwise.mean() if pairwise.numel() > 0 else torch.tensor(0.0)

        return coverage_loss + 0.1 * diversity_loss


class EntropyPIDController:
    """
    PID 控制器: 将熵偏差转化为探索策略调制信号。

    创新: 经典 PID 控制用于工业过程控制, 这里首次将其应用于
    认知发展中的体验复杂度调节, 赋予其认知科学的解释。
    """

    def __init__(
        self,
        kp: float = 1.0,   # 比例增益
        ki: float = 0.01,  # 积分增益
        kd: float = 0.1,   # 微分增益
        output_limit: float = 3.0,  # 输出限幅
        integral_limit: float = 10.0,  # 积分限幅 (防积分饱和)
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit

        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_output = 0.0

    def update(self, error: float, dt: float = 1.0) -> float:
        """
        根据熵偏差计算控制信号。

        Args:
            error: H(t) - H*(t), 正 = 太复杂, 负 = 太简单
            dt: 时间步长
        Returns:
            control_signal: 正 = 减少探索, 负 = 增加探索
        """
        # 比例项
        p_term = self.kp * error

        # 积分项 (带限幅)
        self._integral += error * dt
        self._integral = max(-self.integral_limit,
                            min(self.integral_limit, self._integral))
        i_term = self.ki * self._integral

        # 微分项
        d_term = self.kd * (error - self._prev_error) / max(dt, 1e-6)
        self._prev_error = error

        # 总输出 (带限幅)
        output = p_term + i_term + d_term
        output = max(-self.output_limit, min(self.output_limit, output))

        self._prev_output = output
        return output

    def reset(self):
        """重置控制器状态 (新阶段开始时调用)"""
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_output = 0.0


class DevelopmentalEntropyRegulation(nn.Module):
    """
    发展熵调节 (DER) — IAF 独创的内在动机模型。

    核心理念: 智能体不应简单地最大化信息增益, 而应追求与
    其发展阶段匹配的体验复杂度。

    输出:
    - exploration_modulation: 调制探索噪声的倍率
    - stage_readiness: 是否准备好进入下一阶段
    - consolidation_signal: 是否应进入巩固模式
    """

    def __init__(
        self,
        state_dim: int,
        num_categories: int = 64,
        window_size: int = 200,
        hidden_dim: int = 128,
        base_exploration_noise: float = 0.3,
    ):
        super().__init__()

        self.entropy_estimator = ExperienceEntropyEstimator(
            state_dim, num_categories, window_size, hidden_dim,
        )
        self.target_scheduler = TargetEntropyScheduler()
        self.pid_controller = EntropyPIDController()
        self.base_noise = base_exploration_noise

        # 连续低熵计数 (用于阶段就绪检测)
        self._low_entropy_streak = 0
        self._high_entropy_streak = 0
        self.stage_ready_threshold = 50  # 连续50步低于目标 → 就绪

        # 历史记录 (用于分析)
        self.entropy_history: List[float] = []
        self.target_history: List[float] = []
        self.modulation_history: List[float] = []

    def step(
        self,
        state: torch.Tensor,
        developmental_stage: int,
        global_step: int,
    ) -> Dict[str, float]:
        """
        执行一步熵调节。

        Returns:
            dict with:
            - exploration_modulation: 探索噪声倍率 (> 1 增加探索, < 1 减少)
            - current_entropy: 当前体验熵
            - target_entropy: 目标体验熵
            - entropy_error: 偏差
            - stage_readiness: 阶段就绪分数 [0, 1]
            - consolidation_signal: 巩固信号强度 [0, 1]
        """
        # 估计当前体验熵
        current_h = self.entropy_estimator.update_and_estimate(state)

        # 获取目标熵
        target_h = self.target_scheduler.target_entropy(
            developmental_stage, global_step
        )

        # 计算偏差和控制信号
        error = current_h - target_h
        control_signal = self.pid_controller.update(error)

        # 转化为探索调制: 负信号 (太简单) → 增加探索
        exploration_mod = math.exp(-control_signal) * self.base_noise

        # 阶段就绪检测
        if error < -0.1:  # 持续低于目标
            self._low_entropy_streak += 1
            self._high_entropy_streak = 0
        elif error > 0.1:  # 持续高于目标
            self._high_entropy_streak += 1
            self._low_entropy_streak = 0
        else:
            self._low_entropy_streak = max(0, self._low_entropy_streak - 1)
            self._high_entropy_streak = max(0, self._high_entropy_streak - 1)

        stage_readiness = min(1.0, self._low_entropy_streak / self.stage_ready_threshold)

        # 巩固信号: 在控制信号高 (需要减少探索) 时增强
        consolidation = max(0.0, min(1.0, control_signal / 2.0))

        # 记录历史
        self.entropy_history.append(current_h)
        self.target_history.append(target_h)
        self.modulation_history.append(exploration_mod)

        return {
            "exploration_modulation": exploration_mod,
            "current_entropy": current_h,
            "target_entropy": target_h,
            "entropy_error": error,
            "stage_readiness": stage_readiness,
            "consolidation_signal": consolidation,
        }

    def get_codebook_loss(self, state: torch.Tensor) -> torch.Tensor:
        """获取 codebook 训练损失"""
        return self.entropy_estimator.codebook_loss(state)

    def on_stage_transition(self):
        """阶段转换时调用"""
        self.pid_controller.reset()
        self._low_entropy_streak = 0
        self._high_entropy_streak = 0
