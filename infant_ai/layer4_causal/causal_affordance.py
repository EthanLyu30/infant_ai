"""
因果可供性网络 (Causal Affordance Network - CAN)
=================================================
IAF 独创的模块化因果学习模型。

核心创新: 传统因果发现 (NOTEARS, PC等) 试图学习所有变量的全局因果图,
这在变量数增大时计算复杂度急剧上升 (O(d³)), 且对非线性因果处理能力有限。

CAN 提出一种完全不同的因果学习范式:**因果可供性 (Causal Affordance)**。

灵感来源: Gibson (1979) 的可供性理论——环境对个体"提供"的行动可能性。
CAN 将因果推理重构为:

  "给定对象 O, 我能做什么 (action A)?
   做了之后会发生什么 (effect E)?
   在什么条件下 (context C)?"

形式化:
  因果可供性 = (Object, Action, Effect, Context, Confidence)
  因果可供性图: G = {(o, a, e, c, p) | ...}

三大创新机制:

1. **对象-行动-效果三元组 (OAE Triples)**:
   - 不学习变量之间的抽象因果关系
   - 而是学习具体的"如果我对X做Y, Z会发生"
   - 这更接近婴儿的因果认知: 不知道"动量守恒", 但知道"推球→球滚"

2. **组合可供性推理 (Compositional Affordance Reasoning)**:
   - 将复杂因果链分解为基础可供性的组合
   - "推球→球滚→球撞杯子→杯子倒" = chain(push, roll, collide, fall)
   - 新情境下通过组合已知可供性来预测未知结果

3. **主动因果实验 (Active Causal Experimentation)**:
   - 智能体主动设计"最有信息量"的干预实验
   - 选择最能消除因果不确定性的行动来验证假说
   - 这模拟了婴儿的"小科学家"行为 (Gopnik, 2012)

计算复杂度优势:
  传统: O(d³) 全局因果图 (d = 变量数)
  CAN:  O(|O| × |A| × k) 局部可供性 (k = 平均效果数, 通常 k << d)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class CausalAffordance:
    """因果可供性: 一个对象-行动-效果三元组"""
    object_type: str              # 对象类型 (如 "ball", "cup")
    action_type: str              # 行动类型 (如 "push", "lift")
    effect_type: str              # 效果类型 (如 "roll", "fall")
    context: Optional[str] = None # 条件上下文 (如 "on_surface", "in_air")
    confidence: float = 0.0       # 因果确信度
    evidence_count: int = 0       # 观察/干预次数
    from_intervention: bool = False  # 是否来自主动实验
    effect_embedding: Optional[torch.Tensor] = None  # 效果的向量表征

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.object_type, self.action_type, self.effect_type)


class AffordanceMemory:
    """
    可供性记忆: 存储和检索已发现的因果可供性。

    组织结构:
    - 按对象索引: object → [(action, effect, confidence), ...]
    - 按行动索引: action → [(object, effect, confidence), ...]
    - 按效果索引: effect → [(object, action, confidence), ...]
    """

    def __init__(self):
        self.affordances: Dict[Tuple[str, str, str], CausalAffordance] = {}
        self._by_object: Dict[str, List[CausalAffordance]] = defaultdict(list)
        self._by_action: Dict[str, List[CausalAffordance]] = defaultdict(list)
        self._by_effect: Dict[str, List[CausalAffordance]] = defaultdict(list)

    def add_or_update(
        self,
        object_type: str,
        action_type: str,
        effect_type: str,
        context: Optional[str] = None,
        from_intervention: bool = False,
        effect_embedding: Optional[torch.Tensor] = None,
    ):
        """添加或更新一条因果可供性"""
        key = (object_type, action_type, effect_type)

        if key in self.affordances:
            aff = self.affordances[key]
            aff.evidence_count += 1
            # 干预证据权重更大
            weight = 3.0 if from_intervention else 1.0
            alpha = weight / (aff.evidence_count + weight)
            aff.confidence = (1 - alpha) * aff.confidence + alpha * 1.0
            if from_intervention:
                aff.from_intervention = True
            if effect_embedding is not None:
                if aff.effect_embedding is not None:
                    aff.effect_embedding = (1 - alpha) * aff.effect_embedding + alpha * effect_embedding
                else:
                    aff.effect_embedding = effect_embedding
        else:
            aff = CausalAffordance(
                object_type=object_type,
                action_type=action_type,
                effect_type=effect_type,
                context=context,
                confidence=0.5 if not from_intervention else 0.8,
                evidence_count=1,
                from_intervention=from_intervention,
                effect_embedding=effect_embedding,
            )
            self.affordances[key] = aff
            self._by_object[object_type].append(aff)
            self._by_action[action_type].append(aff)
            self._by_effect[effect_type].append(aff)

    def query_by_object(self, object_type: str) -> List[CausalAffordance]:
        """查询一个对象的所有可供性: "我能对球做什么?"""
        return sorted(
            self._by_object.get(object_type, []),
            key=lambda a: -a.confidence
        )

    def query_by_action(self, action_type: str) -> List[CausalAffordance]:
        """查询一个行动的所有效果: "推会有什么效果?"""
        return sorted(
            self._by_action.get(action_type, []),
            key=lambda a: -a.confidence
        )

    def query_by_effect(self, effect_type: str) -> List[CausalAffordance]:
        """逆向查询: "怎样才能让球滚?" → 反向寻找行动"""
        return sorted(
            self._by_effect.get(effect_type, []),
            key=lambda a: -a.confidence
        )

    def predict_effect(
        self, object_type: str, action_type: str
    ) -> Optional[CausalAffordance]:
        """预测行动效果: "如果我推球, 会怎样?"""
        candidates = [
            a for a in self._by_object.get(object_type, [])
            if a.action_type == action_type
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda a: a.confidence)


class AffordanceEncoder(nn.Module):
    """
    可供性编码器: 将感知到的 (对象, 行动, 效果) 编码为向量表征。
    """

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.feature_dim = feature_dim

        # 各元素的编码器
        self.object_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.effect_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )

        # 三元组融合: 学习 (O, A, E) 之间的交互
        self.triple_fusion = nn.Sequential(
            nn.Linear(feature_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )

        # 效果预测器: 从 (O, A) 预测 E
        self.effect_predictor = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def encode_triple(
        self,
        object_feat: torch.Tensor,
        action_feat: torch.Tensor,
        effect_feat: torch.Tensor,
    ) -> torch.Tensor:
        """编码一个完整的 OAE 三元组"""
        o = self.object_encoder(object_feat)
        a = self.action_encoder(action_feat)
        e = self.effect_encoder(effect_feat)
        return self.triple_fusion(torch.cat([o, a, e], dim=-1))

    def predict_effect(
        self,
        object_feat: torch.Tensor,
        action_feat: torch.Tensor,
    ) -> torch.Tensor:
        """从 (O, A) 预测效果 E 的向量"""
        o = self.object_encoder(object_feat)
        a = self.action_encoder(action_feat)
        return self.effect_predictor(torch.cat([o, a], dim=-1))


class CompositionalAffordanceReasoner(nn.Module):
    """
    组合可供性推理: 将基础可供性链接成因果链。

    创新: 使用"因果注意力"机制——前一步的效果作为下一步的
    "对象状态", 自回归地预测因果链的展开。

    例如: push(ball) → roll(ball) → collide(ball, cup) → fall(cup)
    分解为: (ball, push, roll) → (roll_ball, collide, cup_hit) → (cup, hit, fall)
    """

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128, max_chain_length: int = 5):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_chain = max_chain_length

        # 因果转移网络: effect → next_object_state
        self.effect_to_state = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )

        # 链选择器: 给定当前状态, 选择最可能触发的下一个可供性
        self.chain_scorer = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # 终止判断: 因果链是否到此结束
        self.termination_predictor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def chain_forward(
        self,
        initial_effect: torch.Tensor,
        candidate_affordances: List[torch.Tensor],
    ) -> List[Tuple[int, torch.Tensor]]:
        """
        从初始效果出发, 自回归地展开因果链。

        Args:
            initial_effect: (D,) 初始效果的向量
            candidate_affordances: List of (D,) 候选可供性的向量

        Returns:
            chain: [(affordance_idx, effect_vector), ...] 因果链
        """
        chain = []
        current_state = self.effect_to_state(initial_effect)

        for step in range(self.max_chain):
            # 检查是否终止
            term_prob = self.termination_predictor(current_state)
            if term_prob.item() > 0.5 and step > 0:
                break

            # 评估每个候选可供性
            if not candidate_affordances:
                break

            scores = []
            for aff_vec in candidate_affordances:
                score = self.chain_scorer(
                    torch.cat([current_state, aff_vec], dim=-1)
                )
                scores.append(score)

            scores = torch.stack(scores).squeeze(-1)
            best_idx = scores.argmax().item()

            # 添加到链
            next_effect = candidate_affordances[best_idx]  # 简化: 使用可供性向量作为效果
            chain.append((best_idx, next_effect))

            # 更新状态
            current_state = self.effect_to_state(next_effect)

        return chain


class ActiveCausalExperimenter(nn.Module):
    """
    主动因果实验: 设计能最大化因果信息增益的干预实验。

    创新: 基于"假设消除"的实验设计——
    维护一组关于因果关系的竞争假设, 选择能最快排除错误假设的实验。

    例如:
      假设1: "推红球 → 滚" (因为红色?)
      假设2: "推球 → 滚" (因为圆形?)
      最优实验: "推红色方块" → 如果不滚, 排除假设1
    """

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128, max_hypotheses: int = 10):
        super().__init__()
        self.max_hypotheses = max_hypotheses

        # 假设编码器
        self.hypothesis_encoder = nn.Sequential(
            nn.Linear(feature_dim * 3, hidden_dim),  # (object, action, expected_effect)
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )

        # 实验信息增益估计器
        self.info_gain_estimator = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),  # (experiment, hypothesis_set)
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # 假设存储
        self.hypotheses: List[Dict] = []

    def add_hypothesis(
        self,
        object_type: str,
        action_type: str,
        expected_effect: str,
        cause_attribute: str,
        confidence: float = 0.5,
    ):
        """
        添加一个因果假设。

        例如: "推(object=ball, attr=round) → roll, 因为 round"
        """
        if len(self.hypotheses) >= self.max_hypotheses:
            # 移除最低置信的假设
            self.hypotheses.sort(key=lambda h: h["confidence"])
            self.hypotheses.pop(0)

        self.hypotheses.append({
            "object_type": object_type,
            "action_type": action_type,
            "expected_effect": expected_effect,
            "cause_attribute": cause_attribute,
            "confidence": confidence,
            "tests_count": 0,
        })

    def design_experiment(
        self,
        available_objects: List[Dict[str, str]],
        available_actions: List[str],
    ) -> Optional[Dict]:
        """
        设计最有信息量的实验。

        策略: 找到能同时验证/排除最多假设的 (对象, 行动) 组合。

        Returns:
            experiment: {"object": ..., "action": ..., "target_hypotheses": [...]}
        """
        if not self.hypotheses or not available_objects:
            return None

        best_experiment = None
        best_info_gain = 0.0

        for obj in available_objects:
            for action in available_actions:
                # 计算这个实验能区分多少假设
                discriminating = 0
                target_hyps = []

                for i, hyp in enumerate(self.hypotheses):
                    if hyp["action_type"] == action:
                        # 这个实验与假设相关
                        # 检查对象是否能区分属性
                        if hyp["cause_attribute"] in obj:
                            # 如果对象有/没有假设的关键属性, 实验有信息量
                            discriminating += 1
                            target_hyps.append(i)

                if discriminating > best_info_gain:
                    best_info_gain = discriminating
                    best_experiment = {
                        "object": obj,
                        "action": action,
                        "target_hypotheses": target_hyps,
                        "expected_info_gain": discriminating,
                    }

        return best_experiment

    def update_hypotheses(
        self,
        experiment: Dict,
        observed_effect: str,
    ):
        """根据实验结果更新假设"""
        for hyp_idx in experiment.get("target_hypotheses", []):
            if hyp_idx >= len(self.hypotheses):
                continue
            hyp = self.hypotheses[hyp_idx]
            hyp["tests_count"] += 1

            if hyp["expected_effect"] == observed_effect:
                # 假设得到支持
                hyp["confidence"] = min(1.0, hyp["confidence"] + 0.1)
            else:
                # 假设被削弱
                hyp["confidence"] = max(0.0, hyp["confidence"] - 0.2)

        # 移除低置信假设
        self.hypotheses = [
            h for h in self.hypotheses if h["confidence"] > 0.1
        ]


class CausalAffordanceNetwork(nn.Module):
    """
    因果可供性网络 (CAN) — IAF 独创。

    整合:
    1. AffordanceMemory: 存储已发现的因果可供性
    2. AffordanceEncoder: 对感知到的可供性进行向量化编码
    3. CompositionalAffordanceReasoner: 组合推理因果链
    4. ActiveCausalExperimenter: 设计最优因果实验
    """

    def __init__(
        self,
        feature_dim: int = 64,
        hidden_dim: int = 128,
        max_chain_length: int = 5,
        max_hypotheses: int = 10,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        self.memory = AffordanceMemory()
        self.encoder = AffordanceEncoder(feature_dim, hidden_dim)
        self.chain_reasoner = CompositionalAffordanceReasoner(
            feature_dim, hidden_dim, max_chain_length
        )
        self.experimenter = ActiveCausalExperimenter(
            feature_dim, hidden_dim, max_hypotheses
        )

    def observe_interaction(
        self,
        object_type: str,
        action_type: str,
        effect_type: str,
        object_feat: Optional[torch.Tensor] = None,
        action_feat: Optional[torch.Tensor] = None,
        effect_feat: Optional[torch.Tensor] = None,
        from_intervention: bool = False,
    ):
        """
        观察一次交互, 记录因果可供性。
        """
        effect_embedding = None
        if object_feat is not None and action_feat is not None and effect_feat is not None:
            effect_embedding = self.encoder.encode_triple(
                object_feat, action_feat, effect_feat
            ).detach()

        self.memory.add_or_update(
            object_type, action_type, effect_type,
            from_intervention=from_intervention,
            effect_embedding=effect_embedding,
        )

    def predict_interaction(
        self,
        object_type: str,
        action_type: str,
    ) -> Optional[str]:
        """预测交互结果"""
        result = self.memory.predict_effect(object_type, action_type)
        return result.effect_type if result else None

    def plan_for_effect(
        self,
        desired_effect: str,
    ) -> List[CausalAffordance]:
        """逆向规划: 想要某个效果, 应该怎么做?"""
        return self.memory.query_by_effect(desired_effect)

    def get_affordance_stats(self) -> Dict:
        """获取统计信息"""
        total = len(self.memory.affordances)
        from_intervention = sum(
            1 for a in self.memory.affordances.values() if a.from_intervention
        )
        high_confidence = sum(
            1 for a in self.memory.affordances.values() if a.confidence > 0.7
        )
        return {
            "total_affordances": total,
            "from_intervention": from_intervention,
            "high_confidence": high_confidence,
            "unique_objects": len(self.memory._by_object),
            "unique_actions": len(self.memory._by_action),
            "unique_effects": len(self.memory._by_effect),
        }
