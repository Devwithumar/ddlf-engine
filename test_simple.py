"""Simple test script to verify DDLF installation and basic functionality."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from ddlf import DistributedTrainer, TrainingConfig
    from ddlf.core.config import ParallelismConfig, OptimizationConfig
except ImportError as e:
    logger.error(f"Import error: {e}")
    logger.error("Make sure you've installed the package: pip install -e .")
    raise


def test_basic_training():
    """Test basic training functionality."""
    logger.info("Starting basic training test...")
    
    # Create simple model
    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
    
    # Create optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Create dummy dataset
    X = torch.randn(1000, 784)
    y = torch.randint(0, 10, (1000,))
    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Create config
    config = TrainingConfig(
        num_epochs=2,
        seed=42,
    )
    
    # Configure for single process
    config.parallelism.num_workers = 1
    config.parallelism.gradient_accumulation_steps = 1
    
    # Disable features that require distributed setup
    config.optimization.mixed_precision = False
    config.checkpoint.save_frequency = 1000  # Don't save during short test
    config.monitoring.dashboard = False
    config.monitoring.tensorboard = False
    config.fault_tolerance.enable = False
    
    # Create trainer
    trainer = DistributedTrainer(
        model=model,
        optimizer=optimizer,
        config=config,
    )
    
    try:
        # Train for a few steps
        logger.info("Training started...")
        trainer.train(train_loader, num_epochs=2)
        logger.info("Training completed successfully!")
        
        # Test checkpointing
        logger.info("Testing checkpointing...")
        checkpoint_path = trainer.checkpoint_manager.save(
            model=trainer.model,
            optimizer=trainer.optimizer,
            epoch=1,
            step=10,
            metrics={"loss": 0.5},
        )
        logger.info(f"Checkpoint saved to: {checkpoint_path}")
        
        # Test metrics
        logger.info("Testing metrics collection...")
        trainer.metrics_collector.log(
            step=1,
            metrics={"loss": 0.5, "accuracy": 0.9},
        )
        metrics = trainer.metrics_collector.get_metrics()
        logger.info(f"Metrics collected: {len(metrics)} metrics")
        
    finally:
        trainer.cleanup()
        logger.info("Cleanup completed")
    
    logger.info("✓ All basic tests passed!")


def test_data_sampler():
    """Test distributed sampler."""
    logger.info("Testing DistributedSampler...")
    
    from ddlf.data import DistributedSampler
    
    dataset = TensorDataset(torch.randn(100, 10))
    
    sampler = DistributedSampler(
        dataset=dataset,
        num_replicas=2,
        rank=0,
        shuffle=False,
    )
    
    indices = list(sampler)
    assert len(indices) == 50, f"Expected 50 samples, got {len(indices)}"
    logger.info(f"✓ Sampler test passed: {len(indices)} samples for rank 0")


def test_checkpoint_manager():
    """Test checkpoint manager."""
    logger.info("Testing CheckpointManager...")
    
    import tempfile
    import os
    from ddlf.checkpoint import CheckpointManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        model = nn.Linear(10, 1)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        
        checkpoint_manager = CheckpointManager(
            save_dir=tmpdir,
            rank=0,
            world_size=1,
        )
        
        # Save
        checkpoint_path = checkpoint_manager.save(
            model=model,
            optimizer=optimizer,
            epoch=1,
            step=100,
            metrics={"loss": 0.5},
        )
        
        assert os.path.exists(checkpoint_path), "Checkpoint file not created"
        
        # Load
        model2 = nn.Linear(10, 1)
        optimizer2 = optim.SGD(model2.parameters(), lr=0.01)
        
        checkpoint_data = checkpoint_manager.load(
            checkpoint_path,
            model=model2,
            optimizer=optimizer2,
        )
        
        assert checkpoint_data["epoch"] == 1, "Epoch mismatch"
        assert checkpoint_data["step"] == 100, "Step mismatch"
        
        logger.info("✓ CheckpointManager test passed")


def test_metrics_collector():
    """Test metrics collector."""
    logger.info("Testing MetricsCollector...")
    
    import tempfile
    from ddlf.monitor import MetricsCollector
    
    with tempfile.TemporaryDirectory() as tmpdir:
        collector = MetricsCollector(
            log_dir=tmpdir,
            tensorboard=False,
            prometheus=False,
        )
        
        # Log some metrics
        for step in range(5):
            collector.log(
                step=step,
                metrics={
                    "loss": 1.0 / (step + 1),
                    "accuracy": step * 0.1,
                },
            )
        
        # Get metrics
        metrics = collector.get_metrics()
        assert len(metrics) > 0, "No metrics collected"
        
        collector.close()
        logger.info("✓ MetricsCollector test passed")


def test_profiler():
    """Test profiler."""
    logger.info("Testing Profiler...")
    
    from ddlf.monitor import Profiler
    
    profiler = Profiler(enabled=True)
    
    # Profile some operations
    with profiler.profile("test_operation"):
        x = torch.randn(100, 100)
        y = x @ x.T
    
    stats = profiler.get_timing_stats("test_operation")
    assert stats["count"] == 1, "Operation not profiled"
    
    logger.info("✓ Profiler test passed")


if __name__ == "__main__":
    print("=" * 60)
    print("DDLF Simple Test Suite")
    print("=" * 60)
    print()
    
    try:
        test_data_sampler()
        print()
        
        test_checkpoint_manager()
        print()
        
        test_metrics_collector()
        print()
        
        test_profiler()
        print()
        
        test_basic_training()
        print()
        
        print("=" * 60)
        print("✓ All tests passed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
