"""Tests for checkpointing."""

import torch
import torch.nn as nn
import torch.optim as optim
import tempfile
import os
import pytest

from ddlf.checkpoint import CheckpointManager


def test_checkpoint_save_load():
    """Test checkpoint save and load."""
    # Create temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create simple model
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )
        
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        
        # Create checkpoint manager
        checkpoint_manager = CheckpointManager(
            save_dir=tmpdir,
            rank=0,
            world_size=1,
        )
        
        # Save checkpoint
        checkpoint_path = checkpoint_manager.save(
            model=model,
            optimizer=optimizer,
            epoch=1,
            step=100,
            metrics={"loss": 0.5},
        )
        
        assert os.path.exists(checkpoint_path)
        
        # Create new model and optimizer
        model2 = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )
        optimizer2 = optim.SGD(model2.parameters(), lr=0.01)
        
        # Load checkpoint
        checkpoint_data = checkpoint_manager.load(
            checkpoint_path=checkpoint_path,
            model=model2,
            optimizer=optimizer2,
        )
        
        assert checkpoint_data["epoch"] == 1
        assert checkpoint_data["step"] == 100
        assert checkpoint_data["metrics"]["loss"] == 0.5


if __name__ == "__main__":
    pytest.main([__file__])
