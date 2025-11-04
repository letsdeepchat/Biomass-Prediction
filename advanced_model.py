"""
Advanced cross-modal fusion architecture for biomass prediction.
Includes attention mechanisms, uncertainty quantification, and ensemble methods.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from config import BACKBONE, HIDDEN_DIM, DROPOUT


class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism for fusing image and tabular features."""

    def __init__(self, img_dim: int, tab_dim: int, hidden_dim: int):
        super().__init__()
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        self.tab_proj = nn.Linear(tab_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, img_features: torch.Tensor, tab_features: torch.Tensor) -> torch.Tensor:
        # Project to common space
        img_proj = self.img_proj(img_features).unsqueeze(1)  # [B, 1, H]
        tab_proj = self.tab_proj(tab_features).unsqueeze(1)  # [B, 1, H]

        # Concatenate for cross-attention
        combined = torch.cat([img_proj, tab_proj], dim=1)  # [B, 2, H]

        # Self-attention
        attended, _ = self.attention(combined, combined, combined)

        # Pool and normalize
        pooled = attended.mean(dim=1)  # [B, H]
        output = self.norm(pooled)
        output = self.dropout(output)

        return output


class UncertaintyHead(nn.Module):
    """Uncertainty quantification head using aleatoric uncertainty."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.mean_head = nn.Linear(input_dim, output_dim)
        self.log_var_head = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_head(x)
        log_var = self.log_var_head(x)
        return mean, log_var

    def sample(self, mean: torch.Tensor, log_var: torch.Tensor, num_samples: int = 10) -> torch.Tensor:
        """Sample from the predictive distribution."""
        var = torch.exp(log_var)
        samples = []
        for _ in range(num_samples):
            noise = torch.randn_like(mean)
            sample = mean + torch.sqrt(var) * noise
            samples.append(sample)
        return torch.stack(samples).mean(dim=0)


class AdvancedBiomassModel(nn.Module):
    """Advanced biomass prediction model with cross-modal attention and uncertainty."""

    def __init__(self, num_tabular_features: int, num_targets: int = 5):
        super().__init__()

        # Image backbone
        self.backbone = timm.create_model(BACKBONE, pretrained=True, num_classes=0)
        self.backbone_dim = self.backbone.num_features

        # Freeze early layers
        for param in list(self.backbone.parameters())[:20]:
            param.requires_grad = False

        # Tabular encoder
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

        # Cross-modal attention
        self.cross_attention = CrossModalAttention(
            self.backbone_dim, HIDDEN_DIM // 2, HIDDEN_DIM
        )

        # Uncertainty-aware prediction head
        self.uncertainty_head = UncertaintyHead(HIDDEN_DIM, num_targets)

    def forward(self, images: torch.Tensor, tabular_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Extract image features
        img_features = self.backbone(images)

        # Encode tabular features
        tab_features = self.tabular_encoder(tabular_features)

        # Cross-modal fusion
        fused_features = self.cross_attention(img_features, tab_features)

        # Uncertainty-aware prediction
        mean, log_var = self.uncertainty_head(fused_features)

        return mean, log_var

    def predict_with_uncertainty(self, images: torch.Tensor, tabular_features: torch.Tensor,
                               num_samples: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict with uncertainty quantification."""
        mean, log_var = self.forward(images, tabular_features)
        prediction = self.uncertainty_head.sample(mean, log_var, num_samples)
        uncertainty = torch.exp(log_var)  # Convert log variance to variance
        return prediction, uncertainty


class EnsembleModel(nn.Module):
    """Ensemble of multiple biomass prediction models."""

    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, images: torch.Tensor, tabular_features: torch.Tensor) -> torch.Tensor:
        """Ensemble prediction using averaging."""
        predictions = []
        for model in self.models:
            with torch.no_grad():
                if hasattr(model, 'predict_with_uncertainty'):
                    pred, _ = model.predict_with_uncertainty(images, tabular_features, num_samples=1)
                else:
                    pred = model(images, tabular_features)
                    if isinstance(pred, tuple):  # Handle uncertainty models
                        pred = pred[0]
                predictions.append(pred)

        # Average predictions
        ensemble_pred = torch.stack(predictions).mean(dim=0)
        return ensemble_pred


def create_ensemble(models: List[nn.Module]) -> EnsembleModel:
    """Create an ensemble from multiple models."""
    return EnsembleModel(models)


def uncertainty_loss(mean: torch.Tensor, log_var: torch.Tensor,
                    targets: torch.Tensor) -> torch.Tensor:
    """Uncertainty-aware loss function."""
    var = torch.exp(log_var)
    loss = 0.5 * (torch.exp(-log_var) * (targets - mean)**2 + log_var)
    return loss.mean()


def train_with_uncertainty(model: nn.Module, train_loader: Any, optimizer: Any,
                          device: torch.device, num_epochs: int = 50) -> List[float]:
    """Train model with uncertainty quantification."""
    model.train()
    losses = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0

        for images, tabular, targets in train_loader:
            images, tabular, targets = images.to(device), tabular.to(device), targets.to(device)

            optimizer.zero_grad()

            if hasattr(model, 'forward'):  # Uncertainty model
                mean, log_var = model(images, tabular)
                loss = uncertainty_loss(mean, log_var, targets)
            else:  # Regular model
                outputs = model(images, tabular)
                loss = F.mse_loss(outputs, targets)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

    return losses


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create advanced model
    model = AdvancedBiomassModel(num_tabular_features=4, num_targets=5)
    model = model.to(device)

    # Example forward pass
    batch_size = 8
    img_size = 224

    images = torch.randn(batch_size, 3, img_size, img_size).to(device)
    tabular = torch.randn(batch_size, 4).to(device)

    with torch.no_grad():
        mean, log_var = model(images, tabular)
        pred, uncertainty = model.predict_with_uncertainty(images, tabular)

    print(f"Mean prediction shape: {mean.shape}")
    print(f"Log variance shape: {log_var.shape}")
    print(f"Final prediction shape: {pred.shape}")
    print(f"Uncertainty shape: {uncertainty.shape}")