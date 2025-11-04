import torch
import torch.nn as nn
import timm
from typing import List
from config import BACKBONE, HIDDEN_DIM, DROPOUT, TABULAR_FEATURES, CATEGORICAL_FEATURES

class CrossAttentionFusion(nn.Module):
    """Cross-attention mechanism for fusing image and tabular features"""
    def __init__(self, img_dim: int, tab_dim: int, hidden_dim: int):
        super(CrossAttentionFusion, self).__init__()
        self.query_proj = nn.Linear(tab_dim, hidden_dim)
        self.key_proj = nn.Linear(img_dim, hidden_dim)
        self.value_proj = nn.Linear(img_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, img_features: torch.Tensor, tab_features: torch.Tensor) -> torch.Tensor:
        query = self.query_proj(tab_features).unsqueeze(1)  # (batch, 1, hidden)
        key = self.key_proj(img_features).unsqueeze(1)  # (batch, 1, hidden)
        value = self.value_proj(img_features).unsqueeze(1)  # (batch, 1, hidden)
        attn_output, _ = self.attention(query, key, value)
        fused = self.norm(attn_output.squeeze(1) + query.squeeze(1))
        return fused

class BiomassModel(nn.Module):
    """Multi-target regression model combining CNN and tabular features with cross-attention"""

    def __init__(self, num_tabular_features: int, num_targets: int = 5, backbone: str = BACKBONE, hidden_dim: int = HIDDEN_DIM, dropout: float = DROPOUT) -> None:
        super(BiomassModel, self).__init__()

        # Image backbone
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        self.backbone_dim: int = self.backbone.num_features

        # Tabular feature processing
        self.tabular_encoder = nn.Sequential(
            nn.Linear(num_tabular_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Cross-attention fusion
        self.fusion = CrossAttentionFusion(self.backbone_dim, hidden_dim // 2, hidden_dim)

        # Combined features
        combined_dim: int = self.backbone_dim + hidden_dim

        # Multi-target regression head
        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_targets)
        )

    def forward(self, images: torch.Tensor, tabular_features: torch.Tensor) -> torch.Tensor:
        # Extract image features
        img_features = self.backbone(images)

        # Process tabular features
        tab_features = self.tabular_encoder(tabular_features)

        # Fuse with cross-attention
        fused_features = self.fusion(img_features, tab_features)

        # Concatenate features
        combined = torch.cat([img_features, fused_features], dim=1)

        # Predict targets
        outputs = self.regression_head(combined)
        return outputs

class BiomassModelV2(nn.Module):
    """Enhanced model with attention mechanism"""

    def __init__(self, num_tabular_features: int, num_targets: int = 5) -> None:
        super(BiomassModelV2, self).__init__()

        # Image backbone with frozen early layers for faster training
        self.backbone = timm.create_model(BACKBONE, pretrained=True, num_classes=0)
        self.backbone_dim: int = self.backbone.num_features

        # Freeze first few layers to speed up training
        for param in list(self.backbone.parameters())[:20]:  # Freeze ~20% of parameters
            param.requires_grad = False

        # Tabular feature processing
        self.tabular_encoder = nn.Sequential(
            nn.Linear(num_tabular_features, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.LayerNorm(HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(DROPOUT)
        )

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(self.backbone_dim + HIDDEN_DIM // 2, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, 1),
            nn.Sigmoid()
        )

        # Combined features
        combined_dim: int = self.backbone_dim + HIDDEN_DIM // 2

        # Multi-target regression head
        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.LayerNorm(HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM // 2, num_targets)
        )

    def forward(self, images: torch.Tensor, tabular_features: torch.Tensor) -> torch.Tensor:
        # Extract image features
        img_features = self.backbone(images)

        # Process tabular features
        tab_features = self.tabular_encoder(tabular_features)

        # Concatenate features
        combined = torch.cat([img_features, tab_features], dim=1)

        # Apply attention
        attention_weights = self.attention(combined)
        combined = combined * attention_weights

        # Predict targets
        outputs = self.regression_head(combined)
        return outputs