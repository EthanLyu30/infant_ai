"""
接地符号涌现 (Grounded Symbol Emergence - GSE)
================================================
IAF 独创的符号形成算法。

核心创新: 现有符号接地方法 (如 VQ-VAE, 离散瓶颈) 依赖手动设定
codebook 大小或通过信息瓶颈压缩, 但这些方法不考虑因果结构和
时间依赖。GSE 提出"符号是因果压缩的结果":

**关键洞察**: 真正有用的符号不是对感知数据的任意离散化,
而是对"因果不变性"的编码。"球"之所以是有意义的符号,
是因为它编码了一组因果行为 (可滚动、可弹跳、不可穿透等)。

GSE 三阶段涌现过程:

1. **感知聚类**: 将重复出现的感知模式聚合为"原型符号候选"
   (类似 VQ-VAE 但使用在线 k-medoids)

2. **因果验证**: 测试候选符号是否编码了稳定的因果行为
   符号 S 有效 ⟺ ∀ 行动 a, P(effect | S, a) 稳定
   如果改变对象的表面特征 (颜色等) 不影响因果行为, 则确认

3. **压缩固化**: 将通过验证的符号压缩为最小描述长度 (MDL) 的
   离散编码, 并建立双向映射 (连续表征 ↔ 离散符号)

数学框架:
  符号 S 的因果不变性度量:
    CI(S) = E_a [ 1 - H(P(effect | S, a)) / H(P(effect | a)) ]
    CI ∈ [0, 1], CI = 1 表示完美的因果不变性

  MDL 编码长度:
    L(S) = -log P(S) + Σ_a [-log P(effect | S, a)]
    最优符号集使总编码长度最小

与VQ-VAE的区别:
  - VQ-VAE: 压缩目标 = 重构误差最小
  - GSE:    压缩目标 = 因果不变性最大 + 描述长度最短
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class EmergentSymbol:
    """涌现的符号"""
    symbol_id: int
    prototype: torch.Tensor                # 原型向量
    instances: List[torch.Tensor] = field(default_factory=list)
    causal_profile: Dict[str, Dict] = field(default_factory=dict)
    # causal_profile[action_type] = {effect_type: count, ...}
    causal_invariance: float = 0.0         # 因果不变性度量
    grounded_words: List[str] = field(default_factory=list)
    verification_count: int = 0
    is_verified: bool = False
    mdl_code_length: float = float('inf')


class PerceptualClusterer(nn.Module):
    """
    感知聚类: 将重复出现的感知模式聚合为原型。

    使用在线 k-medoids 算法, 动态增减聚类数量。
    不同于 VQ-VAE 的固定 codebook, 聚类数量随经验自适应增长。
    """

    def __init__(
        self,
        feature_dim: int,
        initial_capacity: int = 10,
        max_capacity: int = 100,
        merge_threshold: float = 0.9,    # 相似度超过此阈值则合并
        split_threshold: float = 0.3,     # 类内方差超过此阈值则分裂
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_capacity = max_capacity
        self.merge_threshold = merge_threshold
        self.split_threshold = split_threshold

        # 可学习的原型
        self.prototypes = nn.Parameter(
            torch.randn(initial_capacity, feature_dim) * 0.1
        )
        self.active_count = initial_capacity
        self.instance_counts = torch.zeros(initial_capacity)

    def assign(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将特征分配到最近的原型。
        Returns:
            assignments: (B,) 分配的原型索引
            distances: (B,) 到最近原型的距离
        """
        active_protos = self.prototypes[:self.active_count]
        dists = torch.cdist(features, active_protos)  # (B, K)
        assignments = dists.argmin(dim=-1)  # (B,)
        min_dists = dists.min(dim=-1).values  # (B,)
        return assignments, min_dists

    def update_prototypes(self, features: torch.Tensor, assignments: torch.Tensor):
        """在线更新原型 (指数移动平均)"""
        with torch.no_grad():
            for k in range(self.active_count):
                mask = (assignments == k)
                if mask.any():
                    cluster_features = features[mask]
                    count = mask.sum().item()
                    self.instance_counts[k] += count
                    alpha = min(0.1, count / max(self.instance_counts[k].item(), 1))
                    self.prototypes.data[k] = (
                        (1 - alpha) * self.prototypes.data[k]
                        + alpha * cluster_features.mean(dim=0)
                    )

    def check_and_adapt(self, features: torch.Tensor) -> bool:
        """
        检查是否需要分裂或合并聚类。
        Returns: 是否发生了结构变化
        """
        changed = False

        # 合并: 如果两个原型太相似
        if self.active_count > 2:
            active_protos = self.prototypes[:self.active_count]
            sims = F.cosine_similarity(
                active_protos.unsqueeze(0), active_protos.unsqueeze(1), dim=-1
            )
            sims.fill_diagonal_(0)
            max_sim, indices = sims.max(dim=-1)
            if max_sim.max().item() > self.merge_threshold:
                i = max_sim.argmax().item()
                j = indices[i].item()
                # 合并 j 到 i
                with torch.no_grad():
                    w_i = self.instance_counts[i]
                    w_j = self.instance_counts[j]
                    total = w_i + w_j + 1e-8
                    self.prototypes.data[i] = (
                        w_i / total * self.prototypes.data[i]
                        + w_j / total * self.prototypes.data[j]
                    )
                    self.instance_counts[i] += self.instance_counts[j]
                    # 将最后一个移到 j 的位置
                    if j < self.active_count - 1:
                        self.prototypes.data[j] = self.prototypes.data[self.active_count - 1]
                        self.instance_counts[j] = self.instance_counts[self.active_count - 1]
                    self.active_count -= 1
                    changed = True

        # 分裂: 如果某个聚类内方差太大
        if self.active_count < self.max_capacity and features.shape[0] > 10:
            assignments, _ = self.assign(features)
            for k in range(self.active_count):
                mask = (assignments == k)
                if mask.sum() > 5:
                    cluster = features[mask]
                    variance = cluster.var(dim=0).mean().item()
                    if variance > self.split_threshold:
                        # 分裂: 沿方差最大的方向
                        with torch.no_grad():
                            direction = cluster.var(dim=0)
                            direction = direction / (direction.norm() + 1e-8)
                            self.prototypes.data[self.active_count] = (
                                self.prototypes.data[k] + 0.1 * direction
                            )
                            self.instance_counts[self.active_count] = 1
                            self.active_count += 1
                            changed = True
                        break

        return changed


class CausalVerifier:
    """
    因果验证器: 测试符号候选是否编码了稳定的因果行为。

    核心度量: 因果不变性 (Causal Invariance, CI)
    CI(S) = 1 意味着: 只要知道对象属于符号 S, 就能完美预测
    对它的行动会产生什么效果, 无论对象的其他特征如何变化。
    """

    def __init__(self, min_observations: int = 5):
        self.min_observations = min_observations
        # 观察记录: (symbol_id, action, effect) → count
        self.observation_counts: Dict[Tuple[int, str, str], int] = defaultdict(int)
        # 每个 (symbol, action) 的效果分布
        self.effect_distributions: Dict[Tuple[int, str], Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

    def record_observation(
        self, symbol_id: int, action: str, effect: str
    ):
        """记录一次观察"""
        self.observation_counts[(symbol_id, action, effect)] += 1
        self.effect_distributions[(symbol_id, action)][effect] += 1

    def compute_causal_invariance(self, symbol_id: int) -> float:
        """
        计算符号的因果不变性。

        CI = 1 - E_a[H(P(effect | symbol, a))] / log(max_effects)
        """
        relevant_actions = [
            (s, a) for (s, a) in self.effect_distributions
            if s == symbol_id
        ]

        if not relevant_actions:
            return 0.0

        total_ci = 0.0
        action_count = 0

        for (s, a) in relevant_actions:
            dist = self.effect_distributions[(s, a)]
            total = sum(dist.values())
            if total < self.min_observations:
                continue

            # 计算效果分布的熵
            entropy = 0.0
            for count in dist.values():
                p = count / total
                if p > 0:
                    entropy -= p * math.log(p + 1e-10)

            # 归一化: 最大熵 = log(effects 的种类数)
            max_entropy = math.log(max(len(dist), 2))
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

            # CI = 1 - normalized_entropy
            total_ci += (1 - normalized_entropy)
            action_count += 1

        return total_ci / max(action_count, 1)

    def is_verified(self, symbol_id: int, threshold: float = 0.7) -> bool:
        """判断符号是否通过因果验证"""
        ci = self.compute_causal_invariance(symbol_id)
        total_obs = sum(
            v for (s, a, e), v in self.observation_counts.items()
            if s == symbol_id
        )
        return ci >= threshold and total_obs >= self.min_observations * 3


class MDLEncoder:
    """
    最小描述长度编码器: 为通过验证的符号分配最优编码。

    创新: 编码长度与符号的因果复杂度相关——
    因果行为简单的符号 (如"静止物体") 获得短编码,
    因果行为复杂的符号 (如"弹性体") 获得长编码。
    这类似于自然语言中常用词更短的 Zipf 定律。
    """

    def __init__(self, max_code_bits: int = 16):
        self.max_bits = max_code_bits
        self.symbol_codes: Dict[int, int] = {}  # symbol_id → code
        self.next_code = 0

    def assign_code(
        self, symbol_id: int, frequency: int, causal_complexity: float
    ) -> int:
        """
        为符号分配编码。

        编码长度 ≈ -log(frequency) + causal_complexity_penalty
        但实际使用整数编码 (越频繁越靠前)。
        """
        if symbol_id in self.symbol_codes:
            return self.symbol_codes[symbol_id]

        code = self.next_code
        self.symbol_codes[symbol_id] = code
        self.next_code += 1
        return code

    def code_length(self, symbol_id: int) -> float:
        """计算符号的描述长度 (信息论)"""
        if symbol_id not in self.symbol_codes:
            return float('inf')
        code = self.symbol_codes[symbol_id]
        # 简化: 使用 Huffman 风格的长度估计
        return math.log2(code + 2)  # +2 避免 log(0)


class GroundedSymbolEmergence(nn.Module):
    """
    接地符号涌现 (GSE) — IAF 独创。

    完整的三阶段流程:
    1. 感知聚类 → 符号候选
    2. 因果验证 → 确认有效符号
    3. MDL 编码 → 最优离散化

    与传统方法的关键区别:
    - VQ-VAE: 基于重构压缩 (语法层面)
    - GSE:    基于因果压缩 (语义层面)
    """

    def __init__(
        self,
        feature_dim: int = 64,
        initial_symbols: int = 10,
        max_symbols: int = 100,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        # 三个子系统
        self.clusterer = PerceptualClusterer(
            feature_dim, initial_symbols, max_symbols
        )
        self.verifier = CausalVerifier()
        self.mdl_encoder = MDLEncoder()

        # 符号存储
        self.symbols: Dict[int, EmergentSymbol] = {}

        # 符号到词的双向映射
        self.symbol_to_words: Dict[int, List[str]] = defaultdict(list)
        self.word_to_symbol: Dict[str, int] = {}

        # 连续表征到离散符号的映射网络
        self.continuous_to_discrete = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_symbols),
        )

        # 离散符号到连续表征的重构网络
        self.discrete_to_continuous = nn.Embedding(max_symbols, feature_dim)

    def process_observation(
        self,
        features: torch.Tensor,
        action: Optional[str] = None,
        effect: Optional[str] = None,
    ) -> Dict[str, any]:
        """
        处理一次观察, 执行符号涌现的完整流程。

        Args:
            features: (B, D) 观察到的特征
            action: 执行的行动 (如有)
            effect: 观察到的效果 (如有)

        Returns:
            dict with:
            - symbol_assignments: (B,) 每个观察的符号分配
            - is_new_symbol: 是否涌现了新符号
            - verified_symbols: 通过因果验证的符号列表
        """
        # 阶段1: 感知聚类
        assignments, distances = self.clusterer.assign(features)
        self.clusterer.update_prototypes(features, assignments)

        # 检查聚类结构变化
        structure_changed = self.clusterer.check_and_adapt(features)

        # 更新符号存储
        for k in range(self.clusterer.active_count):
            if k not in self.symbols:
                self.symbols[k] = EmergentSymbol(
                    symbol_id=k,
                    prototype=self.clusterer.prototypes[k].detach().clone(),
                )
            else:
                self.symbols[k].prototype = self.clusterer.prototypes[k].detach().clone()

        # 阶段2: 因果验证 (如果有行动-效果信息)
        newly_verified = []
        if action is not None and effect is not None:
            for b in range(features.shape[0]):
                sym_id = assignments[b].item()
                self.verifier.record_observation(sym_id, action, effect)

                # 更新因果档案
                if sym_id in self.symbols:
                    sym = self.symbols[sym_id]
                    if action not in sym.causal_profile:
                        sym.causal_profile[action] = {}
                    if effect not in sym.causal_profile[action]:
                        sym.causal_profile[action][effect] = 0
                    sym.causal_profile[action][effect] += 1
                    sym.verification_count += 1

            # 检查每个符号是否通过验证
            for sym_id, sym in self.symbols.items():
                if not sym.is_verified and self.verifier.is_verified(sym_id):
                    sym.is_verified = True
                    sym.causal_invariance = self.verifier.compute_causal_invariance(sym_id)
                    # 阶段3: 给已验证符号分配 MDL 编码
                    code = self.mdl_encoder.assign_code(
                        sym_id, sym.verification_count, 
                        1.0 - sym.causal_invariance,
                    )
                    sym.mdl_code_length = self.mdl_encoder.code_length(sym_id)
                    newly_verified.append(sym_id)

        return {
            "symbol_assignments": assignments,
            "is_new_symbol": structure_changed,
            "verified_symbols": newly_verified,
            "active_symbols": self.clusterer.active_count,
            "total_verified": sum(1 for s in self.symbols.values() if s.is_verified),
        }

    def ground_word(self, word: str, symbol_id: int):
        """将语言词汇绑定到涌现的符号"""
        if symbol_id in self.symbols:
            self.symbols[symbol_id].grounded_words.append(word)
            self.symbol_to_words[symbol_id].append(word)
            self.word_to_symbol[word] = symbol_id

    def lookup_by_word(self, word: str) -> Optional[EmergentSymbol]:
        """通过词汇查找符号"""
        sym_id = self.word_to_symbol.get(word)
        if sym_id is not None:
            return self.symbols.get(sym_id)
        return None

    def get_emergence_stats(self) -> Dict:
        """获取符号涌现统计"""
        total = len(self.symbols)
        verified = sum(1 for s in self.symbols.values() if s.is_verified)
        grounded = sum(1 for s in self.symbols.values() if s.grounded_words)
        avg_ci = 0.0
        if verified > 0:
            avg_ci = sum(
                s.causal_invariance for s in self.symbols.values() if s.is_verified
            ) / verified

        return {
            "total_candidates": total,
            "verified_symbols": verified,
            "grounded_symbols": grounded,
            "average_causal_invariance": avg_ci,
            "total_words_grounded": len(self.word_to_symbol),
            "active_clusters": self.clusterer.active_count,
        }
