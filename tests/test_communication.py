"""Tests for communication backends."""

import torch
import pytest
import os

# Set environment variables for testing
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "29500"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_nccl_backend():
    """Test NCCL backend."""
    from ddlf.communication import NCCLBackend
    
    # This would require actual distributed setup
    # For now, just test initialization
    backend = NCCLBackend(
        rank=0,
        world_size=1,
        init_method="env://",
    )
    
    # Test would require multiple processes
    # backend.initialize()
    # ... test operations ...
    # backend.cleanup()


def test_gloo_backend():
    """Test Gloo backend."""
    from ddlf.communication import GlooBackend
    
    backend = GlooBackend(
        rank=0,
        world_size=1,
        init_method="env://",
    )
    
    # Test would require multiple processes
    # Similar to NCCL test


def test_allreduce_operation():
    """Test AllReduce operation."""
    # This would require actual distributed setup
    pass


if __name__ == "__main__":
    pytest.main([__file__])
