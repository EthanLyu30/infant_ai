"""
终身学习 (Lifelong Learning)
============================
持续学习, 避免灾难性遗忘:
  - 情节记忆、语义记忆、工作记忆
  - 记忆巩固 (经验重放)
  - 弹性权重巩固 (EWC)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import deque
import random
import copy


class EpisodicMemory:
    """
    情节记忆: 存储具体经历 (时间、地点、事件)。
    类似人类对特定事件的记忆。
    """

    def __init__(self, capacity: int = 5000):
        self.episodes = deque(maxlen=capacity)
        self.importance_scores = deque(maxlen=capacity)

    def store(self, episode: dict, importance: float = 1.0):
        """存储一段经历"""
        episode["timestamp"] = len(self.episodes)
        self.episodes.append(episode)
        self.importance_scores.append(importance)

    def recall(self, query: torch.Tensor, top_k: int = 5) -> List[dict]:
        """根据查询检索最相关的记忆"""
        if len(self.episodes) == 0:
            return []

        similarities = []
        for i, ep in enumerate(self.episodes):
            if "state" in ep and ep["state"] is not None:
                sim = F.cosine_similarity(
                    query.unsqueeze(0).flatten(1),
                    ep["state"].unsqueeze(0).flatten(1),
                ).item()
                # 加权: 重要性 × 相似度
                weighted_sim = sim * self.importance_scores[i]
                similarities.append((i, weighted_sim))

        similarities.sort(key=lambda x: -x[1])
        return [self.episodes[i] for i, _ in similarities[:top_k]]

    def select_significant(self, top_k: int = 100) -> List[dict]:
        """选择最重要的记忆用于巩固"""
        indexed = list(enumerate(self.importance_scores))
        indexed.sort(key=lambda x: -x[1])
        return [self.episodes[i] for i, _ in indexed[:top_k]]


class SemanticMemory:
    """
    语义记忆: 存储抽象知识和模式 (从情节记忆中提取)。
    类似概念网络和事实知识。
    """

    def __init__(self):
        self.knowledge: Dict[str, dict] = {}

    def store_pattern(self, key: str, pattern: dict):
        """存储抽象模式"""
        if key in self.knowledge:
            # 更新: 增量融合
            existing = self.knowledge[key]
            existing["count"] = existing.get("count", 1) + 1
            if "embedding" in pattern and "embedding" in existing:
                alpha = 1.0 / existing["count"]
                existing["embedding"] = (
                    (1 - alpha) * existing["embedding"] + alpha * pattern["embedding"]
                )
        else:
            pattern["count"] = 1
            self.knowledge[key] = pattern

    def retrieve(self, key: str) -> Optional[dict]:
        return self.knowledge.get(key)


class WorkingMemory(nn.Module):
    """
    工作记忆: 短期、有限容量, 支持当前推理。
    类似注意力缓存。
    """

    def __init__(self, capacity: int = 7, feature_dim: int = 64):
        super().__init__()
        self.capacity = capacity
        self.slots = nn.Parameter(torch.zeros(capacity, feature_dim), requires_grad=False)
        self.occupied = torch.zeros(capacity, dtype=torch.bool)
        self.ages = torch.zeros(capacity)

        # 注意力读取
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)

    def write(self, content: torch.Tensor):
        """写入工作记忆 (替换最旧的 slot)"""
        with torch.no_grad():
            if not self.occupied.all():
                idx = (~self.occupied).nonzero(as_tuple=True)[0][0]
            else:
                idx = self.ages.argmax()
            self.slots[idx] = content
            self.occupied[idx] = True
            self.ages[idx] = 0
            self.ages += 1

    def read(self, query: torch.Tensor) -> torch.Tensor:
        """注意力读取"""
        if not self.occupied.any():
            return torch.zeros_like(query)

        active = self.slots[self.occupied]
        q = self.query_proj(query.unsqueeze(0))
        k = self.key_proj(active)
        attn = F.softmax(torch.mm(q, k.t()) / (q.shape[-1] ** 0.5), dim=-1)
        result = torch.mm(attn, active).squeeze(0)
        return result

    def clear(self):
        """清空工作记忆"""
        with torch.no_grad():
            self.slots.zero_()
            self.occupied.zero_()
            self.ages.zero_()


class ElasticWeightConsolidation:
    """
    弹性权重巩固 (EWC): 保护重要参数不被新学习覆盖。
    通过 Fisher 信息矩阵估计每个参数的重要性。
    """

    def __init__(self, model: nn.Module, lambda_ewc: float = 1000.0):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.saved_params: Dict[str, torch.Tensor] = {}
        self.fisher_info: Dict[str, torch.Tensor] = {}

    def compute_fisher(self, dataloader, loss_fn, num_samples: int = 200):
        """
        计算 Fisher 信息矩阵 (对角近似)。
        Fisher[θ] ≈ E[(∂L/∂θ)²] — 参数的梯度方差。
        """
        self.model.eval()
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}

        count = 0
        for batch in dataloader:
            if count >= num_samples:
                break
            self.model.zero_grad()
            loss = loss_fn(batch)
            loss.backward()

            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data ** 2
            count += 1

        # 平均
        for n in fisher:
            fisher[n] /= max(count, 1)

        self.fisher_info = fisher
        self.saved_params = {
            n: p.data.clone() for n, p in self.model.named_parameters() if p.requires_grad
        }

    def penalty(self) -> torch.Tensor:
        """
        EWC 惩罚: Σ Fisher[i] * (θ[i] - θ*[i])²
        """
        loss = torch.tensor(0.0)
        for n, p in self.model.named_parameters():
            if n in self.fisher_info and p.requires_grad:
                loss = loss + (
                    self.fisher_info[n] * (p - self.saved_params[n]) ** 2
                ).sum()
        return self.lambda_ewc * loss


class MemoryConsolidation:
    """
    记忆巩固: 将情节记忆转化为语义记忆。
    模拟睡眠中的记忆重放与整合。
    """

    def __init__(
        self,
        episodic: EpisodicMemory,
        semantic: SemanticMemory,
        model: nn.Module,
    ):
        self.episodic = episodic
        self.semantic = semantic
        self.model = model

    def consolidate(self, num_replay: int = 50):
        """
        运行一次记忆巩固:
        1. 选择重要的情节记忆
        2. 重放 (更新模型)
        3. 抽取模式 (存入语义记忆)
        """
        # 1. 选择重要情节
        important = self.episodic.select_significant(num_replay)
        if not important:
            return

        # 2. 重放
        for episode in important:
            if "state" in episode and "action" in episode:
                # 用这些经验继续训练模型
                pass  # 具体训练逻辑取决于模型类型

        # 3. 提取抽象模式 (简化: 聚类)
        if len(important) >= 5:
            states = [
                ep["state"]
                for ep in important
                if "state" in ep and ep["state"] is not None
            ]
            if states:
                stacked = torch.stack(states)
                mean_state = stacked.mean(dim=0)
                self.semantic.store_pattern(
                    key=f"pattern_{len(self.semantic.knowledge)}",
                    pattern={"embedding": mean_state, "source": "consolidation"},
                )


class LifelongLearning(nn.Module):
    """终身学习: 整合记忆系统和防遗忘机制"""

    def __init__(
        self,
        feature_dim: int = 64,
        episodic_capacity: int = 5000,
        wm_capacity: int = 7,
        ewc_lambda: float = 1000.0,
    ):
        super().__init__()
        self.episodic_memory = EpisodicMemory(episodic_capacity)
        self.semantic_memory = SemanticMemory()
        self.working_memory = WorkingMemory(wm_capacity, feature_dim)
        self.ewc: Optional[ElasticWeightConsolidation] = None

    def setup_ewc(self, model: nn.Module, lambda_ewc: float = 1000.0):
        """初始化 EWC"""
        self.ewc = ElasticWeightConsolidation(model, lambda_ewc)

    def store_experience(self, episode: dict, importance: float = 1.0):
        """存储经验"""
        self.episodic_memory.store(episode, importance)
        if "state" in episode and episode["state"] is not None:
            self.working_memory.write(episode["state"])

    def recall(self, query: torch.Tensor, top_k: int = 5):
        """回忆相关经验"""
        episodic = self.episodic_memory.recall(query, top_k)
        working = self.working_memory.read(query)
        return {"episodic": episodic, "working_memory": working}
