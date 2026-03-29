"""
预测级联协议 (Predictive Cascade Protocol - PCP)
=================================================
IAF 独创的层间通信模型。

核心创新: 不同于标准 Predictive Coding 对所有预测误差的一视同仁处理,
PCP 引入三个新机制:

1. **复杂度门控升级 (Complexity-Gated Escalation)**:
   - 预测误差仅在当前层无法在 K 步内解决时才上传到更高层
   - 每层有一个可学习的"解决容量"参数, 决定什么级别的误差需要升级
   - 这模拟了人类认知中"反射—习惯—深思"的分级响应

2. **置信加权传播 (Confidence-Weighted Propagation)**:
   - 自顶向下的预测携带置信分数, 低层可"拒绝"低置信预测
   - 避免高层不确定的推断干扰低层已确定的感知
   - 数学上: 有效预测 = σ(confidence) * prediction + (1 - σ(confidence)) * local_belief

3. **惊讶旁路 (Surprise Bypass Channel)**:
   - 超大预测误差通过跳跃连接直达高层 (类似于脊髓反射弧)
   - 无需逐层传播, 实现对异常事件的快速响应
   - 阈值由发展阶段动态调整: 越成熟, 阈值越高 (因为更多事件已可预期)

理论基础: 扩展自由能原理 (Friston, 2010), 但在工程层面引入了
生物学上有对应的层级控制策略, 而非仅使用统一的变分推断。

数学框架:
  层间消息传递的形式化:
    μ_up[l→l+1] = gate(l) * PE(l)                           (上行误差)
    μ_dn[l→l-1] = σ(c_l) * pred(l) + (1-σ(c_l)) * μ_local  (下行预测)
    μ_bypass[l→L] = I(PE > τ_l) * PE(l)                     (旁路通道)
  其中:
    gate(l) = σ(W_gate * [PE, local_state, resolution_attempts])
    c_l 是层 l 的预测置信度
    τ_l 是发展阶段相关的惊讶阈值
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import IntEnum
import math


class LayerID(IntEnum):
    """五层架构的层标识"""
    PRIORS = 0
    SENSORIMOTOR = 1
    CONCEPTS = 2
    CAUSAL = 3
    SYMBOL = 4


@dataclass
class LayerMessage:
    """层间传递的消息"""
    source_layer: LayerID
    target_layer: LayerID
    content: torch.Tensor          # 消息内容 (预测/误差)
    confidence: float = 1.0        # 消息置信度
    message_type: str = "prediction"  # "prediction" | "error" | "bypass"
    resolution_attempts: int = 0   # 尝试本地解决的次数
    surprise_magnitude: float = 0.0


class PredictionUnit(nn.Module):
    """
    单层的预测单元: 负责生成预测和计算误差。
    每层拥有独立的预测单元。
    """

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.dim = dim

        # 预测网络: 从本层状态生成对下层的预测
        self.predictor = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        # 置信度估计器: 评估预测的可靠性
        self.confidence_estimator = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        # 误差编码器: 将预测误差编码为可传递的表征
        self.error_encoder = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def predict(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成预测和置信度。
        Returns: (prediction, confidence)
        """
        prediction = self.predictor(state)
        # 置信度基于状态和预测的一致性
        confidence = self.confidence_estimator(
            torch.cat([state, prediction], dim=-1)
        )
        return prediction, confidence

    def compute_error(
        self, prediction: torch.Tensor, observation: torch.Tensor
    ) -> torch.Tensor:
        """计算并编码预测误差"""
        raw_error = observation - prediction
        encoded_error = self.error_encoder(raw_error)
        return encoded_error


class ComplexityGate(nn.Module):
    """
    复杂度门控: 决定预测误差是在本层解决还是升级到上层。

    创新点: 门控信号不仅依赖误差大小, 还依赖:
    - 本层的当前状态 (解决能力)
    - 已尝试的解决次数 (是否陷入困境)
    - 发展阶段 (成熟层有更强的本地解决能力)
    """

    def __init__(self, dim: int, hidden_dim: int, max_local_attempts: int = 5):
        super().__init__()
        self.max_local_attempts = max_local_attempts

        self.gate_network = nn.Sequential(
            nn.Linear(dim * 2 + 2, hidden_dim),  # [error, state, attempt_ratio, stage_ratio]
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

        # 可学习的解决容量参数 (每层独立)
        self.resolution_capacity = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        error: torch.Tensor,
        local_state: torch.Tensor,
        resolution_attempts: int,
        developmental_progress: float = 0.0,
    ) -> Tuple[torch.Tensor, bool]:
        """
        决定是否将误差升级到上层。

        Returns:
            gate_value: 升级概率 (0 = 本地处理, 1 = 升级)
            should_escalate: 二值决策
        """
        batch_size = error.shape[0]
        attempt_ratio = torch.full(
            (batch_size, 1), resolution_attempts / self.max_local_attempts,
            device=error.device
        )
        stage_ratio = torch.full(
            (batch_size, 1), developmental_progress, device=error.device
        )

        gate_input = torch.cat([
            error, local_state, attempt_ratio, stage_ratio
        ], dim=-1)

        gate_value = self.gate_network(gate_input)

        # 发展阶段调制: 越成熟, 本地解决能力越强
        maturity_bonus = torch.sigmoid(self.resolution_capacity) * developmental_progress
        adjusted_gate = gate_value * (1 - maturity_bonus)

        should_escalate = adjusted_gate.mean().item() > 0.5

        return adjusted_gate, should_escalate


class SurpriseBypass(nn.Module):
    """
    惊讶旁路通道: 超大预测误差跳过中间层直达高层。

    创新点: 阈值随发展动态变化:
    - 新生期 (Stage 0): 低阈值, 几乎所有新事件都触发旁路
    - 成熟期 (Stage 4): 高阈值, 只有真正异常的事件触发

    这模拟了婴儿从"一切都新奇"到"选择性注意"的发展轨迹。
    """

    def __init__(self, dim: int, num_layers: int = 5):
        super().__init__()
        self.num_layers = num_layers

        # 每层的基础惊讶阈值 (可学习)
        self.base_thresholds = nn.Parameter(torch.ones(num_layers) * 0.5)

        # 惊讶信号的压缩器 (防止梯度爆炸)
        self.compressor = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
        )

        # 发展阶段到阈值调制的映射
        self.stage_to_threshold_scale = nn.Parameter(
            torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0])  # 5个阶段的缩放因子
        )

    def compute_threshold(self, layer: int, developmental_stage: int) -> float:
        """计算当前层的有效惊讶阈值"""
        base = torch.sigmoid(self.base_thresholds[layer])
        scale = self.stage_to_threshold_scale[min(developmental_stage, 4)]
        return (base * scale).item()

    def check_bypass(
        self,
        error: torch.Tensor,
        source_layer: int,
        developmental_stage: int,
    ) -> Tuple[bool, Optional[torch.Tensor]]:
        """
        检查误差是否触发旁路通道。

        Returns:
            triggered: 是否触发
            compressed_signal: 压缩后的旁路信号 (如触发)
        """
        error_magnitude = error.norm(dim=-1).mean().item()
        threshold = self.compute_threshold(source_layer, developmental_stage)

        if error_magnitude > threshold:
            compressed = self.compressor(error)
            return True, compressed
        return False, None


class PredictiveCascadeProtocol(nn.Module):
    """
    预测级联协议 (PCP) — IAF独创的跨层通信核心。

    整合三大机制:
    1. 自下而上: 预测误差 + 复杂度门控升级
    2. 自顶向下: 置信加权预测
    3. 旁路通道: 惊讶事件的快速传递

    每个时间步的信息流:
    ```
    Layer 5  ←── prediction (confidence=c5) ──→  error ──→ [gate] ──↑
    Layer 4  ←── prediction (confidence=c4) ──→  error ──→ [gate] ──↑
    Layer 3  ←── prediction (confidence=c3) ──→  error ──→ [gate] ──↑  ←── bypass
    Layer 2  ←── prediction (confidence=c2) ──→  error ──→ [gate] ──↑  ←── bypass
    Layer 1  ←── prediction (confidence=c1) ──→  error ──→ [gate] ──↑  ←── bypass
    ```
    """

    def __init__(
        self,
        layer_dims: List[int],
        hidden_dim: int = 128,
        max_local_attempts: int = 5,
    ):
        """
        Args:
            layer_dims: 每层的表征维度, length = 5
            hidden_dim: 内部网络的隐藏维度
            max_local_attempts: 本地解决的最大尝试次数
        """
        super().__init__()
        assert len(layer_dims) == 5, "IAF has exactly 5 layers"
        self.num_layers = 5
        self.layer_dims = layer_dims

        # 每层的预测单元
        self.prediction_units = nn.ModuleList([
            PredictionUnit(dim, hidden_dim) for dim in layer_dims
        ])

        # 每层的复杂度门控
        self.complexity_gates = nn.ModuleList([
            ComplexityGate(dim, hidden_dim, max_local_attempts)
            for dim in layer_dims
        ])

        # 跨层维度适配器 (因为各层维度可能不同)
        self.up_adapters = nn.ModuleList([
            nn.Linear(layer_dims[i], layer_dims[i + 1])
            for i in range(4)
        ])
        self.down_adapters = nn.ModuleList([
            nn.Linear(layer_dims[i + 1], layer_dims[i])
            for i in range(4)
        ])

        # 惊讶旁路
        self.surprise_bypass = SurpriseBypass(
            max(layer_dims), self.num_layers
        )

        # 旁路信号的维度适配
        self.bypass_adapters = nn.ModuleList([
            nn.Linear(max(layer_dims), dim) for dim in layer_dims
        ])

        # 层状态的融合器 (将上行、下行、旁路信号合并)
        self.state_fuser = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim * 3, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim),
            )
            for dim in layer_dims
        ])

        # 各层的本地解决尝试计数
        self._resolution_attempts = [0] * 5

        # 消息缓冲区
        self._message_buffer: List[LayerMessage] = []

    def top_down_pass(
        self,
        layer_states: List[torch.Tensor],
        developmental_stage: int = 0,
    ) -> List[torch.Tensor]:
        """
        自顶向下传递: 高层预测 → 低层。
        预测带有置信度, 低层根据置信度决定接受程度。

        Returns:
            top_down_signals: 每层收到的自顶向下信号
        """
        td_signals = [torch.zeros_like(s) for s in layer_states]

        for l in range(self.num_layers - 1, 0, -1):
            # 高层生成对低层的预测
            prediction, confidence = self.prediction_units[l].predict(layer_states[l])

            # 维度适配
            adapted_pred = self.down_adapters[l - 1](prediction)

            # 置信加权: 低层接受程度 = f(confidence)
            # 创新: 低层自己也有"信心", 两者博弈
            local_belief = layer_states[l - 1]
            effective_confidence = confidence.squeeze(-1).unsqueeze(-1)  # (B, 1)

            # 加权融合: 高置信预测覆盖本地信念, 低置信保留本地信念
            td_signals[l - 1] = (
                effective_confidence * adapted_pred
                + (1 - effective_confidence) * local_belief
            )

        return td_signals

    def bottom_up_pass(
        self,
        layer_states: List[torch.Tensor],
        observations: List[Optional[torch.Tensor]],
        developmental_stage: int = 0,
        developmental_progress: float = 0.0,
    ) -> Tuple[List[torch.Tensor], List[LayerMessage]]:
        """
        自底向上传递: 低层误差 → 高层 (经门控过滤)。

        Returns:
            bu_signals: 每层收到的上行信号
            messages: 产生的消息 (用于追踪和调试)
        """
        bu_signals = [torch.zeros_like(s) for s in layer_states]
        messages = []

        for l in range(self.num_layers - 1):
            if observations[l] is None:
                continue

            # 本层预测 vs 实际观测 → 预测误差
            prediction, confidence = self.prediction_units[l].predict(layer_states[l])
            error = self.prediction_units[l].compute_error(prediction, observations[l])

            error_magnitude = error.norm(dim=-1).mean().item()

            # ── 检查惊讶旁路 ──
            # 先用 max(layer_dims) 维度的 padding
            padded_error = F.pad(error, (0, max(self.layer_dims) - error.shape[-1]))
            bypass_triggered, bypass_signal = self.surprise_bypass.check_bypass(
                padded_error, l, developmental_stage
            )

            if bypass_triggered and bypass_signal is not None:
                # 旁路信号直达最高层
                top_layer = self.num_layers - 1
                adapted_bypass = self.bypass_adapters[top_layer](bypass_signal)
                bu_signals[top_layer] = bu_signals[top_layer] + adapted_bypass

                messages.append(LayerMessage(
                    source_layer=LayerID(l),
                    target_layer=LayerID(top_layer),
                    content=bypass_signal.detach(),
                    message_type="bypass",
                    surprise_magnitude=error_magnitude,
                ))

            # ── 复杂度门控升级 ──
            gate_value, should_escalate = self.complexity_gates[l](
                error, layer_states[l],
                self._resolution_attempts[l],
                developmental_progress,
            )

            if should_escalate:
                # 升级到上层
                adapted_error = self.up_adapters[l](error * gate_value)
                bu_signals[l + 1] = bu_signals[l + 1] + adapted_error
                self._resolution_attempts[l] = 0  # 重置计数

                messages.append(LayerMessage(
                    source_layer=LayerID(l),
                    target_layer=LayerID(l + 1),
                    content=error.detach(),
                    message_type="error",
                    confidence=1.0 - gate_value.mean().item(),
                    resolution_attempts=self._resolution_attempts[l],
                    surprise_magnitude=error_magnitude,
                ))
            else:
                # 本地处理, 增加尝试计数
                self._resolution_attempts[l] += 1

        return bu_signals, messages

    def cascade_step(
        self,
        layer_states: List[torch.Tensor],
        observations: List[Optional[torch.Tensor]],
        developmental_stage: int = 0,
        developmental_progress: float = 0.0,
    ) -> Tuple[List[torch.Tensor], List[LayerMessage]]:
        """
        执行一个完整的级联步骤:
        1. 自顶向下: 生成预测
        2. 自底向上: 传递误差 (经门控和旁路)
        3. 融合: 合并所有信号更新状态

        Args:
            layer_states: 各层当前状态, list of (B, D_l)
            observations: 各层的观测 (如有), list of Optional[(B, D_l)]
            developmental_stage: 当前发展阶段 (0-4)
            developmental_progress: 发展进度 (0.0-1.0)

        Returns:
            updated_states: 更新后的各层状态
            messages: 本步产生的所有层间消息
        """
        # 1. 自顶向下
        td_signals = self.top_down_pass(layer_states, developmental_stage)

        # 2. 自底向上
        bu_signals, messages = self.bottom_up_pass(
            layer_states, observations,
            developmental_stage, developmental_progress,
        )

        # 3. 融合三路信号
        updated_states = []
        for l in range(self.num_layers):
            # 拼接: 自顶向下 + 自底向上 + 当前状态
            fused_input = torch.cat([
                td_signals[l], bu_signals[l], layer_states[l]
            ], dim=-1)
            new_state = self.state_fuser[l](fused_input)
            updated_states.append(new_state)

        return updated_states, messages

    def get_cascade_stats(self) -> Dict[str, any]:
        """获取级联统计信息 (用于监控和调试)"""
        return {
            "resolution_attempts": list(self._resolution_attempts),
            "bypass_thresholds": [
                self.surprise_bypass.compute_threshold(l, 0)
                for l in range(self.num_layers)
            ],
            "gate_capacities": [
                torch.sigmoid(g.resolution_capacity).item()
                for g in self.complexity_gates
            ],
        }

    def reset_step(self):
        """重置每步的临时状态"""
        self._message_buffer.clear()
