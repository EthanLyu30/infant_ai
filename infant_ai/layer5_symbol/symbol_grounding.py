"""
符号接地与语言理解 (Symbol Grounding & Language)
=================================================
将内部概念与外部语言符号绑定:
  - 符号接地 (词 ↔ 概念 映射)
  - 组合语义
  - 句子理解 (→ 情境模型)
  - 语言生成 (内部状态 → 描述)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class GroundedSymbol:
    """接地的符号: 词汇与概念的绑定"""
    word: str
    concept_key: str                      # 对应概念的标识
    concept_embedding: Optional[torch.Tensor] = None  # 概念嵌入
    co_occurrence_count: int = 0
    confidence: float = 0.0


class SymbolGrounding(nn.Module):
    """
    符号接地: 在语言符号和感知概念之间建立映射。
    核心思路: 通过共同注意和共现统计, 将听到的词汇
    绑定到视觉/多模态概念上。
    """

    def __init__(
        self,
        word_embed_dim: int = 64,
        concept_dim: int = 64,
        hidden_dim: int = 128,
        vocab_size: int = 1000,
    ):
        super().__init__()
        self.word_embed_dim = word_embed_dim
        self.concept_dim = concept_dim

        # 词嵌入
        self.word_embedding = nn.Embedding(vocab_size, word_embed_dim)

        # 词到概念的映射网络
        self.word_to_concept = nn.Sequential(
            nn.Linear(word_embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, concept_dim),
        )

        # 概念到词的映射网络 (逆向)
        self.concept_to_word = nn.Sequential(
            nn.Linear(concept_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, vocab_size),
        )

        # 接地映射存储
        self.grounding_map: Dict[str, GroundedSymbol] = {}
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: Dict[int, str] = {}
        self.next_id = 0

        # 共现统计
        self.co_occurrence: Dict[Tuple[str, str], int] = defaultdict(int)

    def register_word(self, word: str) -> int:
        """注册新词汇"""
        if word not in self.word_to_id:
            self.word_to_id[word] = self.next_id
            self.id_to_word[self.next_id] = word
            self.next_id += 1
        return self.word_to_id[word]

    def ground_symbol(
        self,
        word: str,
        concept_embedding: torch.Tensor,
        concept_key: str,
        attention_context: Optional[torch.Tensor] = None,
    ):
        """
        将一个词接地到一个概念上。

        场景: 老师指着球说"球"
          → word = "球", concept_embedding = 视觉表征, concept_key = "ball_concept"
        """
        word_id = self.register_word(word)

        if word in self.grounding_map:
            # 已有映射, 更新共现计数
            gs = self.grounding_map[word]
            gs.co_occurrence_count += 1
            gs.confidence = min(1.0, gs.co_occurrence_count / 10.0)
            # 移动平均更新概念嵌入
            alpha = 1.0 / gs.co_occurrence_count
            gs.concept_embedding = (
                (1 - alpha) * gs.concept_embedding + alpha * concept_embedding.detach()
            )
        else:
            # 新映射
            self.grounding_map[word] = GroundedSymbol(
                word=word,
                concept_key=concept_key,
                concept_embedding=concept_embedding.detach().clone(),
                co_occurrence_count=1,
                confidence=0.1,
            )

    def lookup_concept(self, word: str) -> Optional[torch.Tensor]:
        """查询词汇对应的概念嵌入"""
        if word in self.grounding_map:
            return self.grounding_map[word].concept_embedding
        return None

    def reverse_lookup(self, concept_embedding: torch.Tensor, top_k: int = 3) -> List[str]:
        """从概念嵌入找对应的词汇 (用于语言生成)"""
        scores = []
        for word, gs in self.grounding_map.items():
            if gs.concept_embedding is not None:
                sim = F.cosine_similarity(
                    concept_embedding.unsqueeze(0),
                    gs.concept_embedding.unsqueeze(0),
                ).item()
                scores.append((word, sim))
        scores.sort(key=lambda x: -x[1])
        return [w for w, _ in scores[:top_k]]

    def compose(self, *concept_embeddings: torch.Tensor) -> torch.Tensor:
        """
        组合语义: 将多个概念组合为一个复合概念。
        "红色" + "大" + "球" → 红色大球 的概念
        """
        # 使用元素求交 (点积近似) + 平均
        result = concept_embeddings[0]
        for emb in concept_embeddings[1:]:
            result = result * emb  # 元素积 ≈ 语义交叉
        # 归一化
        result = F.normalize(result, dim=-1)
        return result

    def grounding_loss(
        self,
        word_ids: torch.Tensor,
        concept_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        接地损失: 鼓励词嵌入与对应概念嵌入对齐。

        Args:
            word_ids:           (B,) 词汇 ID
            concept_embeddings: (B, D) 对应概念嵌入
        """
        word_embeds = self.word_embedding(word_ids)
        mapped = self.word_to_concept(word_embeds)
        loss = F.mse_loss(mapped, concept_embeddings)
        return loss


class SituationModel:
    """情境模型: 句子理解后的内部表征"""

    def __init__(self):
        self.agent: Optional[str] = None
        self.action: Optional[str] = None
        self.patient: Optional[str] = None
        self.location: Optional[str] = None
        self.properties: Dict[str, str] = {}
        self.causal_structure: Optional[dict] = None

    def __repr__(self):
        parts = []
        if self.agent:
            parts.append(f"Agent={self.agent}")
        if self.action:
            parts.append(f"Action={self.action}")
        if self.patient:
            parts.append(f"Patient={self.patient}")
        if self.location:
            parts.append(f"Location={self.location}")
        return f"SituationModel({', '.join(parts)})"


class LanguageUnderstanding(nn.Module):
    """
    语言理解: 从句子构建情境模型。
    不是模式匹配, 而是映射到内部概念世界, 并可进行心理模拟。
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_roles: int = 6,   # agent, action, patient, location, property, relation
    ):
        super().__init__()
        self.grounding = SymbolGrounding(
            word_embed_dim=embed_dim,
            concept_dim=embed_dim,
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
        )

        # 语义角色标注器 (简化版)
        self.word_embedding = nn.Embedding(vocab_size, embed_dim)
        self.role_encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.role_classifier = nn.Linear(hidden_dim * 2, num_roles)

        # 角色名
        self.role_names = ["agent", "action", "patient", "location", "property", "relation"]

    def understand_sentence(
        self, token_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        解析句子, 标注语义角色。

        Args:
            token_ids: (B, T) 词汇 ID 序列
        Returns:
            role_probs: (B, T, R) 每个词的语义角色概率
            hidden:     (B, H) 句子级表征
        """
        embeds = self.word_embedding(token_ids)  # (B, T, E)
        encoded, h_n = self.role_encoder(embeds)
        role_logits = self.role_classifier(encoded)
        role_probs = F.softmax(role_logits, dim=-1)

        # 句子级表征
        sentence_repr = h_n.permute(1, 0, 2).reshape(token_ids.shape[0], -1)

        return role_probs, sentence_repr


class LanguageGeneration(nn.Module):
    """
    语言生成: 从内部状态生成自然语言描述。
    """

    def __init__(
        self,
        state_dim: int = 64,
        vocab_size: int = 1000,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        max_len: int = 20,
    ):
        super().__init__()
        self.max_len = max_len
        self.vocab_size = vocab_size

        # 状态到初始隐藏
        self.state_to_hidden = nn.Linear(state_dim, hidden_dim)

        # 解码器
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.decoder_rnn = nn.GRUCell(embed_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

        # 特殊 token
        self.bos_token = 0
        self.eos_token = 1

    def generate(
        self,
        internal_state: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        从内部状态自回归生成词序列。

        Args:
            internal_state: (B, D) 内部概念表征
        Returns:
            generated_ids: (B, T) 生成的 token 序列
        """
        B = internal_state.shape[0]
        h = self.state_to_hidden(internal_state)  # (B, H)

        token = torch.full((B,), self.bos_token, dtype=torch.long, device=h.device)
        generated = [token]

        for _ in range(self.max_len):
            emb = self.embedding(token)
            h = self.decoder_rnn(emb, h)
            logits = self.output_proj(h) / temperature
            probs = F.softmax(logits, dim=-1)
            token = torch.multinomial(probs, 1).squeeze(-1)
            generated.append(token)
            # 如果全部生成了 EOS, 停止
            if (token == self.eos_token).all():
                break

        return torch.stack(generated, dim=1)
