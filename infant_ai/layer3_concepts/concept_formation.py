"""
概念形成层 (Concept Formation)
==============================
从感知经验中自底向上形成抽象概念:
  - 对象概念的涌现 (原型提取)
  - 概念层级构建 (层次聚类)
  - 属性发现 (不变 vs 可变)
  - 空间关系学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import math


@dataclass
class ConceptNode:
    """概念节点: 代表一个抽象概念"""
    name: str = ""
    prototype: Optional[torch.Tensor] = None     # 原型表征
    instances: List[torch.Tensor] = field(default_factory=list)  # 实例集合
    confidence: float = 0.0
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    essential_features: List[int] = field(default_factory=list)   # 定义性特征索引
    accidental_features: List[int] = field(default_factory=list)  # 偶然性特征索引


class PrototypeExtractor(nn.Module):
    """
    原型提取器: 从多个实例中提取不变特征, 形成原型表征。
    """

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        # 注意力加权的原型聚合
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, instances: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从实例集合提取原型。

        Args:
            instances: (N, D) N 个实例的特征
        Returns:
            prototype:       (D,)  原型表征
            feature_variance:(D,)  每个特征维度的方差
        """
        # 注意力加权
        attn_scores = self.attention(instances).squeeze(-1)  # (N,)
        attn_weights = F.softmax(attn_scores, dim=0)

        # 加权平均作为原型
        prototype = (instances * attn_weights.unsqueeze(-1)).sum(dim=0)
        prototype = self.projector(prototype)

        # 特征方差 (区分不变和可变特征)
        feature_variance = instances.var(dim=0)

        return prototype, feature_variance


class ConceptMemory(nn.Module):
    """
    概念记忆: 存储和管理已形成的概念。
    支持概念的增量更新和层级组织。
    """

    def __init__(
        self,
        feature_dim: int = 64,
        max_concepts: int = 100,
        similarity_threshold: float = 0.7,
        variance_threshold: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_concepts = max_concepts
        self.similarity_threshold = similarity_threshold
        self.variance_threshold = variance_threshold

        self.prototype_extractor = PrototypeExtractor(feature_dim)

        # 概念存储
        self.concepts: Dict[str, ConceptNode] = {}
        self.concept_count = 0

        # 可学习的概念嵌入空间
        self.concept_embeddings = nn.Parameter(
            torch.zeros(max_concepts, feature_dim)
        )
        self.concept_active = torch.zeros(max_concepts, dtype=torch.bool)

    def observe_instance(self, features: torch.Tensor, label: Optional[str] = None) -> str:
        """
        观察一个新实例, 决定归类到已有概念或创建新概念。

        Args:
            features: (D,) 实例特征
            label:    可选标签 (来自老师)
        Returns:
            concept_name: 归属的概念名
        """
        # 找最相似的已有概念
        best_match, best_sim = self._find_most_similar(features)

        if best_sim > self.similarity_threshold and label is None:
            # 归类到已有概念, 更新原型
            self.concepts[best_match].instances.append(features.detach())
            self._update_prototype(best_match)
            return best_match
        else:
            # 创建新概念
            name = label if label else f"concept_{self.concept_count}"
            self.concept_count += 1
            node = ConceptNode(
                name=name,
                prototype=features.detach().clone(),
                instances=[features.detach()],
                confidence=0.1,
            )
            self.concepts[name] = node

            # 注册到嵌入空间
            idx = min(self.concept_count - 1, self.max_concepts - 1)
            with torch.no_grad():
                self.concept_embeddings[idx] = features
                self.concept_active[idx] = True

            return name

    def _find_most_similar(self, features: torch.Tensor) -> Tuple[str, float]:
        """在已有概念中找最相似的"""
        best_name = ""
        best_sim = -1.0
        for name, node in self.concepts.items():
            if node.prototype is not None:
                sim = F.cosine_similarity(
                    features.unsqueeze(0),
                    node.prototype.unsqueeze(0),
                ).item()
                if sim > best_sim:
                    best_sim = sim
                    best_name = name
        return best_name, best_sim

    def _update_prototype(self, concept_name: str):
        """增量更新概念原型"""
        node = self.concepts[concept_name]
        if len(node.instances) > 1:
            instances = torch.stack(node.instances[-50:])  # 最近 50 个
            with torch.no_grad():
                proto, variance = self.prototype_extractor(instances)
                node.prototype = proto

                # 区分定义性和偶然性特征
                node.essential_features = (
                    (variance < self.variance_threshold).nonzero(as_tuple=True)[0].tolist()
                )
                node.accidental_features = (
                    (variance >= self.variance_threshold).nonzero(as_tuple=True)[0].tolist()
                )

            node.confidence = min(1.0, len(node.instances) / 20.0)

    def retrieve(self, query: torch.Tensor, top_k: int = 5) -> List[Tuple[str, float]]:
        """根据查询特征检索最相关的概念"""
        similarities = []
        for name, node in self.concepts.items():
            if node.prototype is not None:
                sim = F.cosine_similarity(
                    query.unsqueeze(0), node.prototype.unsqueeze(0)
                ).item()
                similarities.append((name, sim))
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]


class HierarchicalConceptBuilder:
    """
    层级概念构建: 基于相似性自动组织概念层级。
    动物 > 狗 > 拉布拉多
    """

    def __init__(self, merge_threshold: float = 0.6):
        self.merge_threshold = merge_threshold

    def build_hierarchy(
        self, concepts: Dict[str, ConceptNode]
    ) -> Dict[str, ConceptNode]:
        """自底向上构建概念层级"""
        # 计算所有概念对之间的相似度
        names = list(concepts.keys())
        n = len(names)
        if n < 2:
            return concepts

        # 层次聚类
        similarities = {}
        for i in range(n):
            for j in range(i + 1, n):
                if concepts[names[i]].prototype is not None and concepts[names[j]].prototype is not None:
                    sim = F.cosine_similarity(
                        concepts[names[i]].prototype.unsqueeze(0),
                        concepts[names[j]].prototype.unsqueeze(0),
                    ).item()
                    similarities[(names[i], names[j])] = sim

        # 合并相似度高的概念为上级概念
        merged = set()
        for (n1, n2), sim in sorted(similarities.items(), key=lambda x: -x[1]):
            if sim < self.merge_threshold:
                break
            if n1 in merged or n2 in merged:
                continue

            # 创建父概念
            parent_name = f"super_{n1}_{n2}"
            parent_proto = (concepts[n1].prototype + concepts[n2].prototype) / 2
            parent = ConceptNode(
                name=parent_name,
                prototype=parent_proto,
                children=[n1, n2],
                confidence=min(concepts[n1].confidence, concepts[n2].confidence),
            )
            concepts[parent_name] = parent
            concepts[n1].parent = parent_name
            concepts[n2].parent = parent_name
            merged.add(n1)
            merged.add(n2)

        return concepts


class SpatialRelationLearner(nn.Module):
    """
    空间关系学习: 从场景中学习对象间的空间关系。
    如: 上下、里外、旁边、远近
    """

    RELATION_TYPES = ["above", "below", "near", "far", "left_of", "right_of", "inside", "on_top"]

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        # 关系分类器: 给定两个对象特征, 预测关系
        self.relation_classifier = nn.Sequential(
            nn.Linear(feature_dim * 2 + 3, hidden_dim),  # +3 for relative position
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, len(self.RELATION_TYPES)),
        )

    def classify_relation(
        self,
        obj1_features: torch.Tensor,
        obj2_features: torch.Tensor,
        obj1_pos: torch.Tensor,
        obj2_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[str]]:
        """
        预测两个对象之间的空间关系。

        Args:
            obj1_features, obj2_features: (B, D)
            obj1_pos, obj2_pos: (B, 3)
        Returns:
            relation_probs: (B, R) 各关系类型的概率
            top_relations:  最可能的关系
        """
        relative_pos = obj1_pos - obj2_pos
        combined = torch.cat([obj1_features, obj2_features, relative_pos], dim=-1)
        logits = self.relation_classifier(combined)
        probs = torch.sigmoid(logits)  # 多标签 (一对物体可能同时有多种关系)
        return probs, [
            self.RELATION_TYPES[i]
            for i in (probs > 0.5).nonzero(as_tuple=True)[-1].tolist()
        ]

    def compute_geometric_relations(
        self,
        positions: torch.Tensor,
        threshold_near: float = 1.0,
    ) -> List[Tuple[str, int, int]]:
        """
        基于几何规则计算空间关系 (先验 + 硬编码)。

        Args:
            positions: (N, 3) 各对象的 3D 位置
        Returns:
            relations: List of (relation_type, obj_i, obj_j)
        """
        N = positions.shape[0]
        relations = []
        for i in range(N):
            for j in range(i + 1, N):
                diff = positions[i] - positions[j]
                dist = diff.norm().item()
                if diff[2].item() > 0.3:
                    relations.append(("above", i, j))
                    relations.append(("below", j, i))
                if dist < threshold_near:
                    relations.append(("near", i, j))
                else:
                    relations.append(("far", i, j))
                if diff[0].item() > 0.3:
                    relations.append(("right_of", i, j))
                    relations.append(("left_of", j, i))
        return relations


class ConceptFormation(nn.Module):
    """概念形成: 整合原型提取、概念记忆、层级构建和关系学习"""

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128, max_concepts: int = 100):
        super().__init__()
        self.concept_memory = ConceptMemory(feature_dim, max_concepts)
        self.hierarchy_builder = HierarchicalConceptBuilder()
        self.relation_learner = SpatialRelationLearner(feature_dim, hidden_dim)

    def form_concept(self, features: torch.Tensor, label: Optional[str] = None) -> str:
        """从经验中形成或更新概念"""
        return self.concept_memory.observe_instance(features, label)

    def query_concept(self, query: torch.Tensor, top_k: int = 5):
        """检索最相关的概念"""
        return self.concept_memory.retrieve(query, top_k)

    def learn_relations(self, positions: torch.Tensor):
        """从场景中学习空间关系"""
        return self.relation_learner.compute_geometric_relations(positions)

    def build_hierarchy(self):
        """构建概念层级"""
        self.concept_memory.concepts = self.hierarchy_builder.build_hierarchy(
            self.concept_memory.concepts
        )
