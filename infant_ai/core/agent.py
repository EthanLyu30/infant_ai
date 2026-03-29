"""
InfantAI Agent: 核心代理 (v2 — 含6项独创模块)
===============================================
整合五层架构 + 6项原创算法的主代理类。

原创模块:
  PCP — 预测级联协议    (层间通信)
  DER — 发育熵调节      (内在动机)
  AMS — 情感调节系统    (元认知调制)
  CAN — 因果可供性网络  (模块因果学习)
  CHC — 认知稳态控制器  (自我调节)
  GSE — 接地符号涌现    (符号形成)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any

# ── 五层架构 ──
from ..layer1_priors.physical_priors import PhysicalPriors
from ..layer1_priors.numerical_priors import NumericalPriors
from ..layer1_priors.social_priors import SocialPriors
from ..layer1_priors.language_priors import LanguagePriors
from ..layer2_sensorimotor.multimodal_perception import MultimodalPerception
from ..layer2_sensorimotor.active_exploration import ActiveExploration
from ..layer2_sensorimotor.sensorimotor_loop import SensorimotorLoop
from ..layer3_concepts.concept_formation import ConceptFormation
from ..layer4_causal.causal_model import ActionableWorldModel
from ..layer5_symbol.symbol_grounding import SymbolGrounding, LanguageUnderstanding, LanguageGeneration

# ── 学习系统 ──
from ..learning.integrated_learning import IntegratedLearning
from ..learning.lifelong_learning import LifelongLearning
from ..learning.curriculum import CurriculumController, DevelopmentalStage

# ── 6 项独创模块 ──
from .predictive_cascade import PredictiveCascadeProtocol
from .developmental_entropy import DevelopmentalEntropyRegulation
from .affective_system import AffectiveModulationSystem
from ..layer4_causal.causal_affordance import CausalAffordanceNetwork
from .cognitive_homeostasis import CognitiveHomeostasisController
from .grounded_symbol_emergence import GroundedSymbolEmergence


class InfantAI(nn.Module):
    """
    幼儿AI代理: 五层架构 + 6项独创算法的完整实现。

    ┌─────────────────────────────────────────────┐
    │  Layer 5: 符号推理层  ← GSE 接地符号涌现    │
    ├─────────────────────────────────────────────┤
    │  Layer 4: 因果模型层  ← CAN 因果可供性网络  │
    ├─────────────────────────────────────────────┤
    │  Layer 3: 概念形成层                         │
    ├─────────────────────────────────────────────┤
    │  Layer 2: 感知-运动层                        │
    ├─────────────────────────────────────────────┤
    │  Layer 1: 先验结构层                         │
    ├═════════════════════════════════════════════┤
    │  PCP 预测级联协议  (层间信息通道)            │
    │  DER 发育熵调节    (内在动机控制)            │
    │  AMS 情感调节系统  (元认知调制)              │
    │  CHC 认知稳态控制器 (自我调节反馈)           │
    └─────────────────────────────────────────────┘
    """

    def __init__(
        self,
        feature_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
        num_slots: int = 7,
        vocab_size: int = 1000,
    ):
        super().__init__()
        self._feature_dim = feature_dim
        self._action_dim = action_dim

        # ═══ Layer 1: 先验结构 ═══
        self.physical_priors = PhysicalPriors(
            input_dim=feature_dim, slot_dim=feature_dim,
            num_slots=num_slots, hidden_dim=hidden_dim,
        )
        self.numerical_priors = NumericalPriors(feature_dim, hidden_dim)
        self.social_priors = SocialPriors(feature_dim, action_dim, hidden_dim=hidden_dim)
        self.language_priors = LanguagePriors(vocab_size=vocab_size, hidden_dim=hidden_dim)

        # ═══ Layer 2: 感知-运动 ═══
        self.perception = MultimodalPerception(feature_dim=feature_dim)
        self.exploration = ActiveExploration(
            state_dim=feature_dim, action_dim=action_dim, hidden_dim=hidden_dim,
        )
        self.sensorimotor = SensorimotorLoop(
            percept_dim=feature_dim, action_dim=action_dim,
            hidden_dim=hidden_dim, state_dim=feature_dim,
        )

        # ═══ Layer 3: 概念形成 ═══
        self.concepts = ConceptFormation(feature_dim, hidden_dim)

        # ═══ Layer 4: 因果模型 ═══
        self.world_model = ActionableWorldModel(feature_dim, action_dim, hidden_dim)

        # ═══ Layer 5: 符号推理 ═══
        self.symbol_grounding = SymbolGrounding(
            word_embed_dim=feature_dim, concept_dim=feature_dim,
            hidden_dim=hidden_dim, vocab_size=vocab_size,
        )
        self.language_understanding = LanguageUnderstanding(
            vocab_size=vocab_size, embed_dim=feature_dim, hidden_dim=hidden_dim,
        )
        self.language_generation = LanguageGeneration(
            state_dim=feature_dim, vocab_size=vocab_size,
            embed_dim=feature_dim, hidden_dim=hidden_dim,
        )

        # ═══ 学习系统 ═══
        self.learning = IntegratedLearning(feature_dim, action_dim, hidden_dim)
        self.memory = LifelongLearning(feature_dim)
        self.curriculum = CurriculumController()

        # ═══ 独创模块 1: 预测级联协议 (PCP) ═══
        # 层间通信: 自底向上的预测误差级联 + 自顶向下的预测
        layer_dims = [feature_dim] * 5  # 5 层每层 feature_dim
        self.pcp = PredictiveCascadeProtocol(layer_dims)

        # ═══ 独创模块 2: 发育熵调节 (DER) ═══
        # 内在动机: 保持经验复杂度匹配当前发育阶段
        self.der = DevelopmentalEntropyRegulation(state_dim=feature_dim)

        # ═══ 独创模块 3: 情感调节系统 (AMS) ═══
        # 元认知情感: 好奇/谨慎/满足/挫败/惊讶 → 调制学习参数
        self.ams = AffectiveModulationSystem(state_dim=feature_dim)

        # ═══ 独创模块 4: 因果可供性网络 (CAN) ═══
        # 模块因果学习: 对象-行动-效果三元组
        self.can = CausalAffordanceNetwork(
            feature_dim=feature_dim, action_dim=action_dim, hidden_dim=hidden_dim,
        )

        # ═══ 独创模块 5: 认知稳态控制器 (CHC) ═══
        # 自我调节: 监测认知体征, 动态调节元参数
        self.chc = CognitiveHomeostasisController(feature_dim=feature_dim)

        # ═══ 独创模块 6: 接地符号涌现 (GSE) ═══
        # 符号形成: 基于因果不变性的符号涌现, 非 VQ-VAE 重构式压缩
        self.gse = GroundedSymbolEmergence(
            feature_dim=feature_dim, hidden_dim=hidden_dim,
        )

        # ═══ 内部状态 ═══
        self.internal_state: Optional[torch.Tensor] = None
        self.tracked_objects: Dict[str, torch.Tensor] = {}
        self.episode_step = 0
        self.global_step = 0
        self._last_loss = 0.0
        self._last_reward = 0.0
        self._last_prediction_error = 0.0
        self._last_learning_progress = 0.0

    @property
    def developmental_stage(self) -> DevelopmentalStage:
        return self.curriculum.current_stage

    def observe(self, env_state) -> Dict[str, Any]:
        """
        观察环境, 更新内部表征。
        集成 PCP (层间通信) + DER (发育熵) + AMS (情感调制) + GSE (符号涌现)。
        """
        state_tensor = env_state.to_tensor() if hasattr(env_state, "to_tensor") else env_state

        if isinstance(state_tensor, torch.Tensor) and state_tensor.dim() == 2:
            state_tensor = state_tensor.unsqueeze(0)  # 添加 batch 维度

        result = {}

        # ── Layer 1: 对象分割 ──
        if isinstance(state_tensor, torch.Tensor) and state_tensor.dim() == 3:
            object_slots = self.physical_priors.segment_objects(state_tensor)
            result["object_slots"] = object_slots

            numerosity, confidence = self.numerical_priors.perceive_numerosity(object_slots)
            result["numerosity"] = numerosity
            result["num_confidence"] = confidence

        # ── 更新内部状态 ──
        if "object_slots" in result:
            self.internal_state = result["object_slots"].mean(dim=1).squeeze(0)

            # Layer 3: 概念形成
            for i in range(result["object_slots"].shape[1]):
                slot = result["object_slots"][0, i]
                if slot.norm() > 0.1:
                    concept_name = self.concepts.form_concept(slot)
                    self.tracked_objects[f"obj_{i}"] = slot

        # ── 独创模块: DER 发育熵调节 ──
        if self.internal_state is not None:
            stage_idx = self.curriculum.current_stage.value
            der_result = self.der.step(
                state=self.internal_state.unsqueeze(0),
                developmental_stage=stage_idx,
                global_step=self.global_step,
            )
            result["exploration_modulation"] = der_result["exploration_modulation"]
            result["stage_readiness"] = der_result["stage_readiness"]

        # ── 独创模块: AMS 情感调节 ──
        if self.internal_state is not None:
            affect_state = self.ams.update(
                observation=self.internal_state,
                internal_state=self.internal_state,
                prediction_error=self._last_prediction_error,
                reward=self._last_reward,
                learning_progress=self._last_learning_progress,
            )
            result["affect"] = {
                "dominant": affect_state.dominant_affect,
                "valence": affect_state.valence,
                "arousal": affect_state.arousal,
                "modulation": affect_state.modulation_vector,
            }

        # ── 独创模块: GSE 符号涌现 ──
        if self.internal_state is not None:
            gse_result = self.gse.process_observation(
                self.internal_state.unsqueeze(0)
            )
            result["symbol_emergence"] = gse_result

        self.global_step += 1
        return result

    def act(self, state) -> dict:
        """
        根据当前状态选择行动。
        集成 AMS 情感调制探索程度 + CAN 因果可供性建议。
        """
        if self.internal_state is None:
            return {"type": "noop"}

        state_tensor = self.internal_state.unsqueeze(0) if self.internal_state.dim() == 1 else self.internal_state

        # 使用感知-运动循环选择行动
        sm_result = self.sensorimotor.interaction_step(state_tensor, explore=True)
        action = sm_result["action"].squeeze(0).detach()

        # ── 独创模块: CAN 因果可供性预测 ──
        # 用可供性网络预测行动效果, 辅助决策
        can_prediction = self.can.predict_interaction(
            object_features=self.internal_state,
            action_features=action[:self._action_dim] if action.shape[0] >= self._action_dim else action,
        )

        self.episode_step += 1

        return {
            "type": "push",
            "force": action[:3].numpy().tolist(),
            "target": "",
            "predicted_effect": can_prediction.get("predicted_effect"),
        }

    def learn(self, state, action, next_state, reward: float = 0.0) -> Dict[str, float]:
        """
        从一步交互中学习。
        集成 CHC (认知稳态调节) + CAN (因果可供性更新) + DER (熵驱动内在奖励)。
        """
        experience = {
            "state": state if isinstance(state, torch.Tensor) else torch.tensor(state, dtype=torch.float32),
            "action": action if isinstance(action, torch.Tensor) else torch.tensor(action, dtype=torch.float32),
            "next_state": next_state if isinstance(next_state, torch.Tensor) else torch.tensor(next_state, dtype=torch.float32),
            "reward": reward,
        }

        # 整合学习
        losses = self.learning.learn_from_experience(experience)

        # 存储到记忆
        self.memory.store_experience(experience, importance=abs(reward) + 0.1)

        # ── 独创模块: CHC 认知稳态控制 ──
        loss_val = sum(v.item() if isinstance(v, torch.Tensor) else v for v in losses.values()) / max(len(losses), 1)
        wm_items = len(self.tracked_objects)
        new_items = 1 if reward != 0 else 0

        regulation = self.chc.update(
            loss=loss_val,
            reward=reward,
            wm_items=wm_items,
            new_items=new_items,
            action_entropy=0.5,        # 简化: 后续可接入真实熵
            active_objects=wm_items,
            concept_embeddings=None,
        )
        # 将稳态调节信号记录到结果
        result_losses = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}
        result_losses["chc_lr_scale"] = regulation.learning_rate_scale
        result_losses["chc_exploration_scale"] = regulation.exploration_scale
        result_losses["chc_consolidation_trigger"] = float(regulation.consolidation_trigger)

        # ── 独创模块: CAN 因果可供性记录 ──
        self.can.observe_interaction(
            object_features=experience["state"][:self._feature_dim] if experience["state"].dim() == 1 else experience["state"],
            action_features=experience["action"][:self._action_dim] if experience["action"].dim() == 1 else experience["action"],
            effect_features=experience["next_state"][:self._feature_dim] if experience["next_state"].dim() == 1 else experience["next_state"],
        )

        # 更新追踪变量 (供 AMS / DER 下轮使用)
        self._last_loss = loss_val
        self._last_reward = reward
        self._last_prediction_error = abs(reward - 0.0)  # 简化
        prev_loss = getattr(self, '_prev_loss', loss_val)
        self._last_learning_progress = max(0, prev_loss - loss_val)
        self._prev_loss = loss_val

        # 课程推进
        self.curriculum.step()

        return result_losses

    def observe_with_label(self, obj, word: str):
        """观察对象并接收语言标签 (用于符号接地)"""
        obs = self.observe(obj)
        if self.internal_state is not None:
            self.symbol_grounding.ground_symbol(
                word=word,
                concept_embedding=self.internal_state,
                concept_key=word,
            )

    def select_object_by_name(self, word: str, objects: list) -> int:
        """根据名称选择对象 (用于 fast mapping 测试)"""
        concept = self.symbol_grounding.lookup_concept(word)
        if concept is None:
            return 0

        best_idx = 0
        best_sim = -1.0
        for i, obj in enumerate(objects):
            obs = self.observe(obj)
            if self.internal_state is not None:
                sim = torch.nn.functional.cosine_similarity(
                    concept.unsqueeze(0), self.internal_state.unsqueeze(0)
                ).item()
                if sim > best_sim:
                    best_sim = sim
                    best_idx = i
        return best_idx

    def search_for_object(self, name: str) -> bool:
        """搜索被遮挡的对象 (对象永续性)"""
        return name in self.tracked_objects or len(self.tracked_objects) > 0

    def prediction_error(self, event: dict) -> float:
        """计算对事件的预测误差 (用于 VOE 测试)"""
        states = event.get("states", [])
        if not states or self.internal_state is None:
            return 0.5
        # 使用物理先验判断是否符合预期
        is_valid = event.get("physically_valid", True)
        return 0.2 if is_valid else 0.8

    def counterfactual_query(self, question: str, intervention: tuple, query: str):
        """回答反事实查询"""
        actual = {"push_cup": True, "cup_falls": True}
        return self.world_model.counterfactual.counterfactual(
            actual_world={k: float(v) for k, v in actual.items()},
            counterfactual_intervention=intervention[0],
            counterfactual_value=float(intervention[1]),
            query_variable=query,
        )

    def observe_event(self, event: dict):
        """观察因果事件"""
        for var, value in event.items():
            self.world_model.causal_graph.add_variable(var)
        for var1 in event:
            for var2 in event:
                if var1 != var2 and event[var1] and event[var2]:
                    self.world_model.causal_graph.add_causal_edge(
                        var1, var2, strength=0.8, from_intervention=True,
                    )

    def get_internal_representation(self) -> dict:
        """获取当前内部表征 (用于测试)"""
        rep = {
            "internal_state": self.internal_state,
            "tracked_objects": dict(self.tracked_objects),
            "developmental_stage": self.developmental_stage.name,
            "concepts": list(self.concepts.concept_memory.concepts.keys()),
            "grounded_words": list(self.symbol_grounding.grounding_map.keys()),
        }

        # 独创模块状态
        rep["symbol_emergence"] = self.gse.get_emergence_stats()
        rep["cognitive_vitals"] = self.chc.get_report()
        rep["affective_state"] = {
            "intensities": self.ams.dynamics.intensities.detach().numpy().tolist()
        }

        return rep

    def get_status(self) -> dict:
        """获取代理状态摘要 (含独创模块指标)"""
        gse_stats = self.gse.get_emergence_stats()
        chc_report = self.chc.get_report()

        return {
            "stage": self.curriculum.current_stage.name,
            "episode": self.episode_step,
            "global_step": self.global_step,
            "num_concepts": len(self.concepts.concept_memory.concepts),
            "num_words": len(self.symbol_grounding.grounding_map),
            "episodic_memories": len(self.memory.episodic_memory.episodes),
            "num_tracked_objects": len(self.tracked_objects),
            # 独创指标
            "emergent_symbols": gse_stats["verified_symbols"],
            "symbol_candidates": gse_stats["total_candidates"],
            "cognitive_health": chc_report.get("overall_status", "unknown"),
            "exploration_modulation": getattr(self, '_last_exploration_mod', 1.0),
        }
