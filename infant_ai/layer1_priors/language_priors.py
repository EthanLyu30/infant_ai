"""
语言习得装置 (Language Acquisition Device)
==========================================
编码语言学习的先验结构:
  - 统计分词 (转移概率)
  - 普遍语法约束
  - 音素范畴化 (从通用到母语收缩)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import math


class StatisticalSegmentation(nn.Module):
    """
    统计分词: 利用转移概率从连续语音流中发现词边界。
    婴儿在 8 个月大时已展现此能力 (Saffran et al., 1996)。
    """

    def __init__(self, vocab_size: int = 256, embedding_dim: int = 32):
        super().__init__()
        self.vocab_size = vocab_size

        # 统计二元组的共现频率
        self.bigram_counts = defaultdict(float)
        self.unigram_counts = defaultdict(float)
        self.total_count = 0.0

        # 神经网络版: 学习转移概率
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.transition_predictor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, vocab_size),
        )

    def update_statistics(self, sequence: List[int]):
        """累积统计音素序列的转移概率"""
        for i, token in enumerate(sequence):
            self.unigram_counts[token] += 1
            self.total_count += 1
            if i > 0:
                bigram = (sequence[i - 1], token)
                self.bigram_counts[bigram] += 1

    def transition_probability(self, a: int, b: int) -> float:
        """P(b|a) = count(a,b) / count(a)"""
        if self.unigram_counts[a] == 0:
            return 0.0
        return self.bigram_counts[(a, b)] / self.unigram_counts[a]

    def find_word_boundaries(self, sequence: List[int], threshold: float = 0.5) -> List[int]:
        """
        转移概率的骤降处 = 词边界。
        词内部的转移概率通常高于词之间的。
        """
        boundaries = [0]
        for i in range(1, len(sequence)):
            tp = self.transition_probability(sequence[i - 1], sequence[i])
            if tp < threshold:
                boundaries.append(i)
        boundaries.append(len(sequence))
        return boundaries

    def segment(self, sequence: List[int], threshold: float = 0.5) -> List[List[int]]:
        """将连续序列分割成词"""
        boundaries = self.find_word_boundaries(sequence, threshold)
        words = []
        for i in range(len(boundaries) - 1):
            word = sequence[boundaries[i]: boundaries[i + 1]]
            if word:
                words.append(word)
        return words

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        神经网络版本的转移概率模型

        Args:
            token_ids: (B, T) 音素 token 序列
        Returns:
            predictions: (B, T-1, V) 对下一个 token 的预测分布
            boundary_probs: (B, T-1) 每个位置是词边界的概率
        """
        embeddings = self.embedding(token_ids)  # (B, T, E)
        predictions = self.transition_predictor(embeddings[:, :-1])  # (B, T-1, V)

        # 预测概率 → 转移概率
        probs = F.softmax(predictions, dim=-1)  # (B, T-1, V)
        actual_next = token_ids[:, 1:]  # (B, T-1)

        # 取出实际下一个 token 的概率
        tp = probs.gather(2, actual_next.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

        # 低转移概率 → 高边界概率
        boundary_probs = 1.0 - tp

        return predictions, boundary_probs


class UniversalGrammarConstraints:
    """
    普遍语法约束: 编码人类语言的共同结构特征。
    这些约束限制了语法假设空间, 加速学习。
    """

    def __init__(self):
        self.constraints = {
            "structure_dependence": True,   # 语法规则依赖层次结构
            "recursion": True,              # 可以嵌套 (从句套从句)
            "displacement": True,           # 可以指代不在场的事物
            "compositionality": True,       # 整体意义由部分意义组合
            "head_parameter": None,         # 中心词在前还是在后 (从输入学习)
            "word_order": None,             # SVO/SOV/... (从输入学习)
        }

    def is_valid_structure(self, parse_tree: dict) -> bool:
        """检查解析树是否符合普遍语法约束"""
        # 检查结构依赖性: 规则应用于层级结构
        if self.constraints["structure_dependence"]:
            if not self._check_structure_dependence(parse_tree):
                return False
        # 检查组合性
        if self.constraints["compositionality"]:
            if not self._check_compositionality(parse_tree):
                return False
        return True

    def _check_structure_dependence(self, tree: dict) -> bool:
        """规则基于结构位置 (如名词短语), 而非线性位置 (如第三个词)"""
        # 简化检查: 树结构应该有层级
        if isinstance(tree, dict) and "children" in tree:
            return all(
                self._check_structure_dependence(c)
                for c in tree["children"]
            )
        return True

    def _check_compositionality(self, tree: dict) -> bool:
        """整体语义可从部分推导"""
        return True  # 默认满足


class PhonemeCategorization(nn.Module):
    """
    音素范畴化: 模拟婴儿从 "通用听者" 到 "母语听者" 的转变。
    出生时 → 能区分世界上所有语言的音素对比 (如日语的 r/l)。
    6-12 月 → 收缩到母语的音素范畴。
    """

    def __init__(
        self,
        acoustic_dim: int = 40,     # 声学特征维度 (如 mel spectrogram)
        num_universal_phonemes: int = 100,  # 通用音素数量
        hidden_dim: int = 128,
        initial_temperature: float = 0.1,  # 初始温度 (低 = 精细区分)
    ):
        super().__init__()
        # 声学到音素的映射
        self.encoder = nn.Sequential(
            nn.Linear(acoustic_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.phoneme_classifier = nn.Linear(hidden_dim, num_universal_phonemes)

        # 可调温度: 控制范畴化的粒度
        # 越高 → 越粗糙 (母语收缩); 越低 → 越精细 (通用)
        self.temperature = nn.Parameter(torch.tensor(initial_temperature))

        # 音素分布统计 (用于语言特定收缩)
        self.exposure_counts = torch.zeros(num_universal_phonemes)
        self.total_exposure = 0

    def forward(self, acoustic_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            acoustic_features: (B, T, D_a) 声学特征序列
        Returns:
            phoneme_probs: (B, T, P) 音素分类概率
            categories:    (B, T)    离散音素类别
        """
        encoded = self.encoder(acoustic_features)
        logits = self.phoneme_classifier(encoded)

        # 温度调制的 softmax
        phoneme_probs = F.softmax(logits / self.temperature, dim=-1)
        categories = phoneme_probs.argmax(dim=-1)

        return phoneme_probs, categories

    def perceptual_narrowing(self, exposure_distribution: torch.Tensor, rate: float = 0.01):
        """
        感知窄化: 根据母语暴露调整范畴化。
        高频音素的范畴变强, 低频音素的范畴模糊。
        """
        self.exposure_counts += exposure_distribution
        self.total_exposure += exposure_distribution.sum()

        # 增加温度 → 减少精细区分 → 收缩到母语范畴
        usage_ratio = self.exposure_counts / (self.total_exposure + 1e-8)
        avg_concentration = (usage_ratio ** 2).sum()
        # 语言越集中 → 温度越高 → 范畴越粗
        with torch.no_grad():
            self.temperature.data = torch.tensor(
                0.1 + rate * self.total_exposure * (1.0 - avg_concentration)
            ).clamp(0.1, 5.0)


class LanguagePriors(nn.Module):
    """语言习得装置: 整合统计分词、语法约束和音素分类"""

    def __init__(
        self,
        vocab_size: int = 256,
        acoustic_dim: int = 40,
        embedding_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.segmenter = StatisticalSegmentation(vocab_size, embedding_dim)
        self.grammar = UniversalGrammarConstraints()
        self.phoneme_cat = PhonemeCategorization(
            acoustic_dim=acoustic_dim,
            hidden_dim=hidden_dim,
        )

    def segment_speech(self, token_ids: torch.Tensor):
        return self.segmenter(token_ids)

    def categorize_phonemes(self, acoustic_features: torch.Tensor):
        return self.phoneme_cat(acoustic_features)
