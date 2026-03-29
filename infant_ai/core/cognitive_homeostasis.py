"""
认知稳态调节 (Cognitive Homeostasis Controller - CHC)
=====================================================
IAF 独创的自我调节机制。

核心创新: 生物体通过稳态机制 (homeostasis) 维持内部环境的稳定,
如体温、血糖、pH值。CHC 将这一原理推广到认知过程:
学习系统本身需要"内环境调节"来维持最优学习条件。

CHC 监控和调节的"认知生命体征":
1. **学习温度 (Learning Temperature)**: 损失变化率
   - 震荡 → 学习率太高, 降温
   - 平台 → 学习率太低或陷入局部最优, 升温或换策略
   
2. **记忆压力 (Memory Pressure)**: 工作记忆使用率
   - 高压 → 触发记忆巩固 (情节→语义转化)
   - 低压 → 可以接收更多新信息

3. **探索-利用平衡 (Explore-Exploit Balance)**: 
   - 通过监控最近的奖励方差来动态调整
   - 高方差 → 还在探索期, 保持
   - 低方差 + 低奖励 → 利用失败, 增加探索
   - 低方差 + 高奖励 → 找到好策略, 减少探索

4. **认知负载 (Cognitive Load)**:
   - 同时处理的任务/对象数量
   - 超载 → 自动简化处理 (注意力收缩, 忽略低优先级)
   - 空闲 → 主动寻找新刺激

5. **表征漂移 (Representation Drift)**:
   - 监控关键概念表征的变化速度
   - 漂移过快 → 可能灾难性遗忘, 加强 EWC
   - 漂移过慢 → 可能没有学到新东西, 调整学习目标

数学框架:
  CHC 维护一个"认知状态向量" s ∈ R^K (K 个生命体征)
  每个体征有一个目标区间 [lo_k, hi_k] (稳态区间)
  偏离目标时产生"调节误差" δ_k = max(0, s_k - hi_k) + max(0, lo_k - s_k)
  总失衡度 Ω = Σ w_k * δ_k
  调节动作 = f(Ω, 各 δ_k 的模式)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import deque
from dataclasses import dataclass
import math


@dataclass
class VitalSign:
    """认知生命体征"""
    name: str
    current_value: float = 0.5
    target_low: float = 0.3
    target_high: float = 0.7
    history: List[float] = None
    
    def __post_init__(self):
        if self.history is None:
            self.history = []

    @property
    def deviation(self) -> float:
        """与稳态区间的偏差"""
        if self.current_value < self.target_low:
            return self.target_low - self.current_value
        elif self.current_value > self.target_high:
            return self.current_value - self.target_high
        return 0.0

    @property
    def in_range(self) -> bool:
        return self.target_low <= self.current_value <= self.target_high

    def update(self, new_value: float):
        self.current_value = max(0.0, min(1.0, new_value))
        self.history.append(self.current_value)
        if len(self.history) > 200:
            self.history = self.history[-200:]


class LearningTemperatureMonitor:
    """
    学习温度监控: 通过损失变化率判断学习状态。
    """

    def __init__(self, window_size: int = 50):
        self.loss_history = deque(maxlen=window_size)
        self.window_size = window_size

    def update(self, loss: float) -> float:
        """
        更新损失历史, 返回"学习温度" [0, 1]。
        0 = 平台 (平稳), 1 = 剧烈震荡
        """
        self.loss_history.append(loss)
        
        if len(self.loss_history) < 5:
            return 0.5  # 初始中间值

        recent = list(self.loss_history)
        
        # 计算变化率 (一阶导数的绝对值均值)
        diffs = [abs(recent[i] - recent[i-1]) for i in range(1, len(recent))]
        avg_change = sum(diffs) / len(diffs) if diffs else 0
        
        # 方差 (二阶稳定性)
        mean = sum(recent) / len(recent)
        variance = sum((x - mean) ** 2 for x in recent) / len(recent)
        
        # 综合温度: 高变化率 + 高方差 = 高温
        temperature = min(1.0, math.sqrt(avg_change ** 2 + variance))
        return temperature


class MemoryPressureMonitor:
    """
    记忆压力监控: 评估工作记忆的使用率和信息流入速度。
    """

    def __init__(self, capacity: int = 7):  # Miller's number
        self.capacity = capacity
        self.current_load = 0
        self.recent_additions = deque(maxlen=20)

    def update(self, working_memory_items: int, new_items_this_step: int) -> float:
        """
        返回记忆压力 [0, 1]。
        """
        self.current_load = working_memory_items
        self.recent_additions.append(new_items_this_step)

        # 使用率
        utilization = min(1.0, working_memory_items / self.capacity)

        # 流入速率
        if len(self.recent_additions) > 0:
            inflow_rate = sum(self.recent_additions) / len(self.recent_additions)
        else:
            inflow_rate = 0

        # 压力 = 使用率 * (1 + 超额流入)
        pressure = utilization * (1 + max(0, inflow_rate - 1) * 0.5)
        return min(1.0, pressure)


class ExploreExploitMonitor:
    """
    探索-利用平衡监控。
    """

    def __init__(self, window_size: int = 50):
        self.reward_history = deque(maxlen=window_size)
        self.action_diversity = deque(maxlen=window_size)

    def update(self, reward: float, action_entropy: float = 0.5) -> float:
        """
        返回探索-利用倾向 [0, 1]。
        0 = 强利用 (低方差高奖励), 1 = 强探索 (高方差或低奖励)
        """
        self.reward_history.append(reward)
        self.action_diversity.append(action_entropy)

        if len(self.reward_history) < 5:
            return 0.5

        rewards = list(self.reward_history)
        mean_reward = sum(rewards) / len(rewards)
        reward_var = sum((r - mean_reward) ** 2 for r in rewards) / len(rewards)

        # 高方差 → 还在探索
        # 低方差 + 低奖励 → 应增加探索
        # 低方差 + 高奖励 → 利用成功
        if reward_var > 0.1:
            return 0.7  # 正在探索
        elif mean_reward < 0.3:
            return 0.9  # 需要更多探索
        else:
            return 0.3  # 利用成功


class RepresentationDriftMonitor:
    """
    表征漂移监控: 监控核心概念表征的变化速度。
    
    创新: 不同于直接对比参数变化 (EWC), 监控的是
    **语义空间中的漂移**, 即概念之间的相对关系是否保持稳定。
    """

    def __init__(self, num_anchor_concepts: int = 10, feature_dim: int = 64):
        self.num_anchors = num_anchor_concepts
        self.anchor_embeddings: Optional[torch.Tensor] = None
        self.anchor_distances: Optional[torch.Tensor] = None

    def set_anchors(self, embeddings: torch.Tensor):
        """设置锚点概念 (在阶段转换时调用)"""
        self.anchor_embeddings = embeddings.detach().clone()
        # 计算锚点间的距离矩阵
        self.anchor_distances = torch.cdist(embeddings, embeddings)

    def compute_drift(self, current_embeddings: torch.Tensor) -> float:
        """
        计算当前表征相对于锚点的漂移。
        
        关注相对距离的变化而非绝对位置, 因为表征旋转是无害的,
        只有相对结构的改变才意味着语义漂移。
        """
        if self.anchor_distances is None or current_embeddings.shape[0] < 2:
            return 0.0

        n = min(current_embeddings.shape[0], self.anchor_distances.shape[0])
        current_distances = torch.cdist(
            current_embeddings[:n], current_embeddings[:n]
        )
        ref_distances = self.anchor_distances[:n, :n]

        # 相对距离变化 (Procrustes-like)
        drift = F.mse_loss(
            current_distances / (current_distances.max() + 1e-8),
            ref_distances / (ref_distances.max() + 1e-8),
        ).item()

        return min(1.0, drift * 10)  # 缩放到 [0, 1]


class RegulationAction:
    """调节动作的数据类"""
    
    def __init__(self):
        self.learning_rate_scale: float = 1.0
        self.exploration_scale: float = 1.0
        self.consolidation_trigger: bool = False
        self.attention_width_scale: float = 1.0
        self.ewc_strength_scale: float = 1.0
        self.strategy_reset: bool = False
        self.seek_stimulation: bool = False


class CognitiveHomeostasisController(nn.Module):
    """
    认知稳态调节器 (CHC) — IAF 独创。

    核心理念: 把认知系统看作一个需要"内环境调节"的生命体。
    通过监控 5 个"认知生命体征", 产生调节动作来维持
    最优学习条件。

    与 AMS (情感系统) 的关系:
    - AMS 是快速的情绪反应 (毫秒级, 应激响应)
    - CHC 是慢速的稳态调节 (秒/分钟级, 背景调控)
    - 两者互补: AMS 对突发事件做出快速响应,
      CHC 在背景中维持长期的认知健康
    """

    def __init__(
        self,
        state_dim: int = 64,
        working_memory_capacity: int = 7,
        num_anchor_concepts: int = 10,
    ):
        super().__init__()
        self.state_dim = state_dim

        # 五大认知生命体征
        self.vital_signs = {
            "learning_temperature": VitalSign(
                "learning_temperature", target_low=0.1, target_high=0.5
            ),
            "memory_pressure": VitalSign(
                "memory_pressure", target_low=0.2, target_high=0.7
            ),
            "explore_exploit": VitalSign(
                "explore_exploit", target_low=0.3, target_high=0.7
            ),
            "cognitive_load": VitalSign(
                "cognitive_load", target_low=0.2, target_high=0.6
            ),
            "representation_drift": VitalSign(
                "representation_drift", target_low=0.0, target_high=0.3
            ),
        }

        # 专项监控器
        self.temp_monitor = LearningTemperatureMonitor()
        self.memory_monitor = MemoryPressureMonitor(working_memory_capacity)
        self.ee_monitor = ExploreExploitMonitor()
        self.drift_monitor = RepresentationDriftMonitor(
            num_anchor_concepts, state_dim
        )

        # 失衡权重 (不同体征的重要性)
        self.imbalance_weights = nn.Parameter(
            torch.tensor([1.0, 0.8, 0.7, 0.6, 1.2])
        )

    def update(
        self,
        loss: float = 0.0,
        reward: float = 0.0,
        working_memory_items: int = 0,
        new_items: int = 0,
        action_entropy: float = 0.5,
        active_objects: int = 0,
        concept_embeddings: Optional[torch.Tensor] = None,
    ) -> RegulationAction:
        """
        更新所有生命体征并生成调节动作。

        Returns:
            RegulationAction: 包含所有调节参数
        """
        # 1. 更新各监控器
        temp = self.temp_monitor.update(loss)
        pressure = self.memory_monitor.update(working_memory_items, new_items)
        ee = self.ee_monitor.update(reward, action_entropy)
        load = min(1.0, active_objects / 10.0)
        
        drift = 0.0
        if concept_embeddings is not None and concept_embeddings.shape[0] >= 2:
            drift = self.drift_monitor.compute_drift(concept_embeddings)

        # 2. 更新生命体征
        self.vital_signs["learning_temperature"].update(temp)
        self.vital_signs["memory_pressure"].update(pressure)
        self.vital_signs["explore_exploit"].update(ee)
        self.vital_signs["cognitive_load"].update(load)
        self.vital_signs["representation_drift"].update(drift)

        # 3. 计算总失衡度
        deviations = torch.tensor([
            vs.deviation for vs in self.vital_signs.values()
        ])
        weights = F.softmax(self.imbalance_weights, dim=0)
        total_imbalance = (weights * deviations).sum().item()

        # 4. 生成调节动作 (基于规则 + 偏差模式)
        action = RegulationAction()
        
        # 学习温度调节
        if temp > 0.5:
            action.learning_rate_scale = 0.5  # 降温: 减小学习率
        elif temp < 0.1:
            action.learning_rate_scale = 1.5  # 升温: 增大学习率
            
        # 记忆压力调节
        if pressure > 0.7:
            action.consolidation_trigger = True  # 高压: 触发巩固
            action.attention_width_scale = 0.7   # 缩小注意力, 减少新输入
        elif pressure < 0.2:
            action.seek_stimulation = True       # 低压: 寻找新刺激

        # 探索-利用调节
        if ee > 0.8:
            action.exploration_scale = 0.7   # 减少探索, 开始利用
        elif ee < 0.3:
            action.exploration_scale = 1.3   # 增加探索

        # 表征漂移调节  
        if drift > 0.3:
            action.ewc_strength_scale = 2.0  # 加强 EWC 防遗忘
        elif drift < 0.05:
            action.ewc_strength_scale = 0.5  # 降低 EWC 允许更多学习

        # 认知负载调节
        if load > 0.6:
            action.attention_width_scale = min(
                action.attention_width_scale, 0.8
            )

        # 极端失衡: 策略重置
        if total_imbalance > 0.8:
            action.strategy_reset = True

        return action

    def set_concept_anchors(self, embeddings: torch.Tensor):
        """设置表征漂移的锚点"""
        self.drift_monitor.set_anchors(embeddings)

    def get_status(self) -> Dict[str, Dict]:
        """获取所有生命体征的状态"""
        return {
            name: {
                "value": vs.current_value,
                "target": f"[{vs.target_low:.1f}, {vs.target_high:.1f}]",
                "in_range": vs.in_range,
                "deviation": vs.deviation,
            }
            for name, vs in self.vital_signs.items()
        }
