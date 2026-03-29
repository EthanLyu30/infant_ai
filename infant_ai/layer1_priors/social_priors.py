"""
社交认知先验模块 (Social Cognition Priors)
==========================================
编码理解他者的先天倾向:
  - 面孔检测偏置
  - 注视跟随 (共同注意)
  - 目标推断 (逆向规划)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class FaceDetectionBias(nn.Module):
    """
    面孔检测偏置: 优先关注类似面孔的模式。
    新生儿天生偏好面孔配置 (两眼+嘴的倒三角)。
    """

    def __init__(self, input_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.face_scorer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 面孔样模板先验 (top-heavy 偏好)
        # 模拟新生儿对倒三角配置的偏好
        self.face_template = nn.Parameter(
            torch.tensor([
                [0.0, 1.0, 0.0],  # 额头
                [1.0, 0.0, 1.0],  # 眼睛
                [0.0, 1.0, 0.0],  # 鼻/嘴
            ]),
            requires_grad=False,
        )

    def forward(self, visual_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            visual_features: (B, N, D) N 个空间位置的视觉特征
        Returns:
            face_scores:     (B, N)  每个位置的面孔相似度
            attention_weights:(B, N)  面孔偏置的注意力权重
        """
        face_scores = self.face_scorer(visual_features).squeeze(-1)  # (B, N)
        # 面孔区域获得更高注意力
        attention_weights = F.softmax(face_scores * 3.0, dim=-1)
        return face_scores, attention_weights


class GazeFollowing(nn.Module):
    """
    注视跟随: 共同注意机制。
    倾向于跟随他人的视线方向，关注对方正在看的东西。
    """

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        # 从面部特征推断注视方向
        self.gaze_estimator = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),  # 3D 注视方向向量
        )
        # 将注视方向映射到场景中的位置
        self.target_predictor = nn.Sequential(
            nn.Linear(feature_dim + 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),  # 被注视的 3D 位置
        )

    def forward(
        self,
        agent_face_features: torch.Tensor,
        scene_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            agent_face_features: (B, D) 他人的面部特征
            scene_features:      (B, N, D) 场景中各对象的特征
        Returns:
            gaze_direction: (B, 3)  推断的注视方向
            gaze_target:    (B, 3)  推断的注视目标位置
        """
        gaze_dir = self.gaze_estimator(agent_face_features)
        gaze_dir = F.normalize(gaze_dir, dim=-1)

        combined = torch.cat([agent_face_features, gaze_dir], dim=-1)
        gaze_target = self.target_predictor(combined)

        return gaze_dir, gaze_target

    def compute_joint_attention(
        self,
        gaze_target: torch.Tensor,
        object_positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算共同注意: 哪些对象在注视目标附近？

        Args:
            gaze_target:      (B, 3)
            object_positions: (B, N, 3)
        Returns:
            attention_to_objects: (B, N) 每个对象被共同注意的程度
        """
        # 距离越近 → 注意力越高
        distances = torch.norm(
            object_positions - gaze_target.unsqueeze(1), dim=-1
        )
        attention = F.softmax(-distances, dim=-1)
        return attention


class GoalInference(nn.Module):
    """
    目标推断: 贝叶斯逆向规划。
    假设他人的行为是目标导向的，从动作序列推断意图。
    """

    def __init__(
        self,
        state_dim: int = 64,
        action_dim: int = 32,
        goal_dim: int = 32,
        hidden_dim: int = 128,
        num_goal_hypotheses: int = 8,
    ):
        super().__init__()
        self.num_goals = num_goal_hypotheses
        self.goal_dim = goal_dim

        # 动作序列编码器
        self.action_encoder = nn.GRU(
            input_size=state_dim + action_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # 目标后验推断
        self.goal_posterior = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_goal_hypotheses),
        )

        # 可学习的目标嵌入
        self.goal_embeddings = nn.Embedding(num_goal_hypotheses, goal_dim)

    def forward(
        self,
        observed_states: torch.Tensor,
        observed_actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从观察到的状态-动作序列推断目标。

        Args:
            observed_states:  (B, T, D_s) 观察到的状态序列
            observed_actions: (B, T, D_a) 观察到的动作序列
        Returns:
            goal_probs:    (B, G)  目标假设的后验概率
            inferred_goal: (B, D_g) 加权目标表征
        """
        combined = torch.cat([observed_states, observed_actions], dim=-1)
        _, h_n = self.action_encoder(combined)
        h_n = h_n.squeeze(0)  # (B, H)

        goal_logits = self.goal_posterior(h_n)
        goal_probs = F.softmax(goal_logits, dim=-1)  # (B, G)

        # 加权组合目标嵌入
        goal_embeds = self.goal_embeddings.weight  # (G, D_g)
        inferred_goal = torch.mm(goal_probs, goal_embeds)  # (B, D_g)

        return goal_probs, inferred_goal

    def rationality_score(
        self,
        observed_actions: torch.Tensor,
        optimal_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        评估行动的理性程度 (接近最优 = 高理性)
        用于判断行为是否是有意的。
        """
        deviation = F.mse_loss(observed_actions, optimal_actions, reduction="none")
        rationality = torch.exp(-deviation.mean(dim=-1))
        return rationality


class SocialPriors(nn.Module):
    """社交认知先验: 整合面孔检测、注视跟随和目标推断"""

    def __init__(
        self,
        feature_dim: int = 64,
        action_dim: int = 32,
        goal_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.face_detector = FaceDetectionBias(feature_dim, hidden_dim)
        self.gaze_follower = GazeFollowing(feature_dim, hidden_dim)
        self.goal_inferrer = GoalInference(
            state_dim=feature_dim,
            action_dim=action_dim,
            goal_dim=goal_dim,
            hidden_dim=hidden_dim,
        )

    def detect_social_agents(self, visual_features):
        return self.face_detector(visual_features)

    def follow_gaze(self, face_features, scene_features):
        return self.gaze_follower(face_features, scene_features)

    def infer_goal(self, states, actions):
        return self.goal_inferrer(states, actions)
