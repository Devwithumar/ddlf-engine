"""Tests for data loading utilities."""

import torch
from torch.utils.data import Dataset, TensorDataset
import pytest

from ddlf.data import DistributedSampler, create_distributed_loader


class DummyDataset(Dataset):
    """Dummy dataset for testing."""
    
    def __init__(self, size=100):
        self.size = size
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return torch.randn(10), torch.randint(0, 2, (1,))


def test_distributed_sampler():
    """Test distributed sampler."""
    dataset = DummyDataset(size=100)
    
    sampler = DistributedSampler(
        dataset=dataset,
        num_replicas=2,
        rank=0,
        shuffle=False,
    )
    
    indices = list(sampler)
    assert len(indices) == 50  # 100 / 2
    
    # Test with different rank
    sampler1 = DistributedSampler(
        dataset=dataset,
        num_replicas=2,
        rank=1,
        shuffle=False,
    )
    indices1 = list(sampler1)
    
    # Indices should not overlap
    assert set(indices).isdisjoint(set(indices1))


def test_create_distributed_loader():
    """Test creating distributed loader."""
    dataset = DummyDataset(size=100)
    
    loader = create_distributed_loader(
        dataset=dataset,
        batch_size=10,
        rank=0,
        world_size=1,
    )
    
    assert loader is not None
    assert len(loader) > 0


if __name__ == "__main__":
    pytest.main([__file__])
