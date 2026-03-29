"""
多模态感知整合 (Multimodal Perception)
======================================
同时处理多种感官输入 (视觉、听觉、触觉) 并对齐:
  - 各模态专用编码器
  - 跨模态对比学习对齐
  - 跨模态预测 (看到敲击 → 预测声音)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class VisionEncoder(nn.Module):
    """视觉编码器: CNN + Transformer"""

    def __init__(self, in_channels: int = 3, feature_dim: int = 64, grid_size: int = 7):
        super().__init__()
        self.grid_size = grid_size
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(grid_size),
        )
        self.project = nn.Linear(128, feature_dim)
        self.pos_embed = nn.Parameter(
            torch.randn(1, grid_size * grid_size, feature_dim) * 0.02
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: (B, C, H, W)
        Returns:
            features: (B, N, D)  N = grid_size^2 个空间位置的特征
        """
        x = self.cnn(image)  # (B, 128, G, G)
        B = x.shape[0]
        x = x.flatten(2).transpose(1, 2)  # (B, N, 128)
        x = self.project(x) + self.pos_embed
        return x


class AudioEncoder(nn.Module):
    """听觉编码器: 1D CNN 处理声学特征"""

    def __init__(self, in_channels: int = 1, feature_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(16),
        )
        self.project = nn.Linear(128, feature_dim)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: (B, 1, T) or (B, T)
        Returns:
            features: (B, 16, D) 16 个时间位置的特征
        """
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        x = self.encoder(audio)  # (B, 128, 16)
        x = x.transpose(1, 2)   # (B, 16, 128)
        x = self.project(x)     # (B, 16, D)
        return x


class TactileEncoder(nn.Module):
    """触觉/本体感受编码器"""

    def __init__(self, input_dim: int = 32, feature_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, feature_dim),
        )

    def forward(self, tactile: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tactile: (B, D_in) 或 (B, T, D_in) 触觉信号
        Returns:
            features: (B, ..., D)
        """
        return self.encoder(tactile)


class CrossModalAligner(nn.Module):
    """
    跨模态对比学习对齐 (CLIP-style)。
    同一对象/事件的不同模态表征应该相似。
    """

    def __init__(self, feature_dim: int = 64, projection_dim: int = 32):
        super().__init__()
        self.visual_projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        self.audio_projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        self.tactile_projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        # 可学习温度
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(
        self,
        visual: torch.Tensor,
        audio: torch.Tensor,
        tactile: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对比学习对齐多模态表征。

        Args:
            visual:  (B, D) 视觉汇总特征
            audio:   (B, D) 听觉汇总特征
            tactile: (B, D) 触觉汇总特征 (可选)
        Returns:
            fused:        (B, D_proj) 融合后的表征
            contrastive_loss: ()      对比学习损失
        """
        v_proj = self.visual_projection(visual)
        a_proj = self.audio_projection(audio)

        # 归一化
        v_norm = F.normalize(v_proj, dim=-1)
        a_norm = F.normalize(a_proj, dim=-1)

        # 对比损失 (InfoNCE)
        logits = torch.mm(v_norm, a_norm.t()) / self.temperature
        B = logits.shape[0]
        labels = torch.arange(B, device=logits.device)
        loss_va = (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.t(), labels)
        ) / 2

        # 融合: 平均
        fused = v_proj + a_proj
        if tactile is not None:
            t_proj = self.tactile_projection(tactile)
            fused = fused + t_proj

        fused = fused / (3.0 if tactile is not None else 2.0)
        return fused, loss_va


class CrossModalPredictor(nn.Module):
    """
    跨模态预测: 从一个模态预测另一个模态。
    例如: 看到敲击动作 → 预测会产生什么声音。
    """

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.v_to_a = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.a_to_v = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )

    def predict_audio_from_visual(self, visual: torch.Tensor) -> torch.Tensor:
        return self.v_to_a(visual)

    def predict_visual_from_audio(self, audio: torch.Tensor) -> torch.Tensor:
        return self.a_to_v(audio)

    def prediction_loss(
        self, visual: torch.Tensor, audio: torch.Tensor
    ) -> torch.Tensor:
        pred_a = self.predict_audio_from_visual(visual)
        pred_v = self.predict_visual_from_audio(audio)
        loss = F.mse_loss(pred_a, audio) + F.mse_loss(pred_v, visual)
        return loss / 2


class MultimodalPerception(nn.Module):
    """
    多模态感知整合: 同时处理多种感官输入, 对齐和融合。
    """

    def __init__(
        self,
        visual_channels: int = 3,
        audio_channels: int = 1,
        tactile_dim: int = 32,
        feature_dim: int = 64,
        projection_dim: int = 32,
    ):
        super().__init__()
        self.vision_encoder = VisionEncoder(visual_channels, feature_dim)
        self.audio_encoder = AudioEncoder(audio_channels, feature_dim)
        self.tactile_encoder = TactileEncoder(tactile_dim, feature_dim)
        self.aligner = CrossModalAligner(feature_dim, projection_dim)
        self.cross_predictor = CrossModalPredictor(feature_dim)

    def perceive(
        self,
        image: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        tactile: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        处理多模态输入, 返回各模态特征和融合表征。
        """
        result = {}

        if image is not None:
            visual_features = self.vision_encoder(image)
            result["visual"] = visual_features
            result["visual_pooled"] = visual_features.mean(dim=1)

        if audio is not None:
            audio_features = self.audio_encoder(audio)
            result["audio"] = audio_features
            result["audio_pooled"] = audio_features.mean(dim=1)

        if tactile is not None:
            tactile_features = self.tactile_encoder(tactile)
            result["tactile"] = tactile_features

        # 跨模态对齐与融合
        if "visual_pooled" in result and "audio_pooled" in result:
            fused, align_loss = self.aligner(
                result["visual_pooled"],
                result["audio_pooled"],
                result.get("tactile"),
            )
            result["fused"] = fused
            result["alignment_loss"] = align_loss

            # 跨模态预测损失
            predict_loss = self.cross_predictor.prediction_loss(
                result["visual_pooled"], result["audio_pooled"]
            )
            result["cross_modal_prediction_loss"] = predict_loss

        return result
