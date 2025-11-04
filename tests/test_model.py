"""
Unit tests for model components.
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock

from model import BiomassModel, BiomassModelV2
from advanced_model import AdvancedBiomassModel, CrossModalAttention, UncertaintyHead
from config import *


class TestBiomassModel:
    """Test cases for BiomassModel."""

    @pytest.fixture
    def model(self):
        """Create a BiomassModel instance."""
        return BiomassModel(num_tabular_features=4, num_targets=5)

    @pytest.fixture
    def sample_input(self):
        """Create sample input tensors."""
        batch_size = 8
        images = torch.randn(batch_size, 3, 224, 224)
        tabular = torch.randn(batch_size, 4)
        return images, tabular

    def test_model_initialization(self, model):
        """Test model initialization."""
        assert isinstance(model, BiomassModel)
        assert hasattr(model, 'backbone')
        assert hasattr(model, 'tabular_encoder')
        assert hasattr(model, 'regression_head')

    def test_forward_pass(self, model, sample_input):
        """Test forward pass."""
        images, tabular = sample_input

        with torch.no_grad():
            output = model(images, tabular)

        assert output.shape == (8, 5)  # batch_size x num_targets
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_model_parameters(self, model):
        """Test model parameter count."""
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 1000  # Should have reasonable number of parameters


class TestBiomassModelV2:
    """Test cases for BiomassModelV2."""

    @pytest.fixture
    def model(self):
        """Create a BiomassModelV2 instance."""
        return BiomassModelV2(num_tabular_features=4, num_targets=5)

    def test_model_initialization(self, model):
        """Test model initialization."""
        assert isinstance(model, BiomassModelV2)
        assert hasattr(model, 'attention')

    def test_layer_norm_presence(self, model):
        """Test that layer normalization is present."""
        # Check if any layer has LayerNorm
        has_layernorm = any(isinstance(module, torch.nn.LayerNorm)
                          for module in model.modules())
        assert has_layernorm


class TestAdvancedModel:
    """Test cases for AdvancedBiomassModel."""

    @pytest.fixture
    def model(self):
        """Create an AdvancedBiomassModel instance."""
        return AdvancedBiomassModel(num_tabular_features=4, num_targets=5)

    def test_model_initialization(self, model):
        """Test model initialization."""
        assert isinstance(model, AdvancedBiomassModel)
        assert hasattr(model, 'cross_attention')

    def test_uncertainty_output(self, model, sample_input):
        """Test uncertainty quantification output."""
        images, tabular = sample_input

        with torch.no_grad():
            mean, log_var = model(images, tabular)

        assert mean.shape == (8, 5)
        assert log_var.shape == (8, 5)
        assert not torch.isnan(mean).any()
        assert not torch.isnan(log_var).any()

    def test_predict_with_uncertainty(self, model, sample_input):
        """Test prediction with uncertainty."""
        images, tabular = sample_input

        with torch.no_grad():
            pred, uncertainty = model.predict_with_uncertainty(images, tabular)

        assert pred.shape == (8, 5)
        assert uncertainty.shape == (8, 5)
        assert torch.all(uncertainty >= 0)  # Uncertainty should be non-negative


class TestCrossModalAttention:
    """Test cases for CrossModalAttention."""

    @pytest.fixture
    def attention(self):
        """Create a CrossModalAttention instance."""
        return CrossModalAttention(img_dim=512, tab_dim=256, hidden_dim=128)

    def test_attention_forward(self, attention):
        """Test attention mechanism forward pass."""
        batch_size = 4
        img_features = torch.randn(batch_size, 512)
        tab_features = torch.randn(batch_size, 256)

        output = attention(img_features, tab_features)

        assert output.shape == (batch_size, 128)
        assert not torch.isnan(output).any()


class TestUncertaintyHead:
    """Test cases for UncertaintyHead."""

    @pytest.fixture
    def uncertainty_head(self):
        """Create an UncertaintyHead instance."""
        return UncertaintyHead(input_dim=128, output_dim=5)

    def test_uncertainty_forward(self, uncertainty_head):
        """Test uncertainty head forward pass."""
        batch_size = 4
        x = torch.randn(batch_size, 128)

        mean, log_var = uncertainty_head(x)

        assert mean.shape == (batch_size, 5)
        assert log_var.shape == (batch_size, 5)

    def test_sampling(self, uncertainty_head):
        """Test uncertainty sampling."""
        batch_size = 4
        mean = torch.randn(batch_size, 5)
        log_var = torch.randn(batch_size, 5)

        samples = uncertainty_head.sample(mean, log_var, num_samples=10)

        assert samples.shape == (batch_size, 5)


class TestModelIntegration:
    """Integration tests for model components."""

    def test_model_gradient_flow(self):
        """Test that gradients flow through the model."""
        model = BiomassModel(num_tabular_features=4, num_targets=5)
        images = torch.randn(2, 3, 224, 224)
        tabular = torch.randn(2, 4)
        targets = torch.randn(2, 5)

        # Forward pass
        output = model(images, tabular)
        loss = torch.nn.functional.mse_loss(output, targets)

        # Backward pass
        loss.backward()

        # Check that gradients exist
        assert model.tabular_encoder[0].weight.grad is not None
        assert not torch.isnan(model.tabular_encoder[0].weight.grad).any()

    def test_model_device_transfer(self):
        """Test model device transfer."""
        model = BiomassModel(num_tabular_features=4, num_targets=5)

        # Test CPU
        model_cpu = model.to('cpu')
        assert next(model_cpu.parameters()).device.type == 'cpu'

        # Test CUDA if available
        if torch.cuda.is_available():
            model_cuda = model.to('cuda')
            assert next(model_cuda.parameters()).device.type == 'cuda'

    def test_model_save_load(self, tmp_path):
        """Test model saving and loading."""
        model = BiomassModel(num_tabular_features=4, num_targets=5)

        # Save model
        save_path = tmp_path / "test_model.pth"
        torch.save(model.state_dict(), save_path)

        # Load model
        new_model = BiomassModel(num_tabular_features=4, num_targets=5)
        new_model.load_state_dict(torch.load(save_path))

        # Check parameters are the same
        for (old_param, new_param) in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(old_param, new_param)


if __name__ == "__main__":
    pytest.main([__file__])