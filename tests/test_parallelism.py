"""Tests for parallelism strategies."""

import torch
import torch.nn as nn
import pytest


def test_data_parallel_setup():
    """Test data parallelism setup."""
    from ddlf.parallelism import DataParallel
    from ddlf.communication import GlooBackend
    
    # Create simple model
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 1),
    )
    
    # Create backend (would need actual distributed setup)
    backend = GlooBackend(rank=0, world_size=1)
    
    # Create data parallel strategy
    strategy = DataParallel(
        world_size=1,
        rank=0,
        device=torch.device("cpu"),
        communication_backend=backend,
    )
    
    # Setup model
    model = strategy.setup_model(model)
    
    assert model is not None


def test_gradient_sync():
    """Test gradient synchronization."""
    # This would require actual distributed setup
    pass


if __name__ == "__main__":
    pytest.main([__file__])
