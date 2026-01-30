# Quick Start Guide

## Prerequisites

- Python 3.8 or higher
- PyTorch 1.12+ (with CUDA if using GPU)
- pip

## Installation

### 1. Install Dependencies

```bash
cd distributed-dl-framework
pip install -r requirements.txt
```

### 2. Install the Package

```bash
pip install -e .
```

## Running Tests

### Run All Tests

```bash
# From the project root
pytest tests/

# With verbose output
pytest tests/ -v

# With coverage report
pytest tests/ --cov=ddlf --cov-report=html
```

### Run Specific Test Files

```bash
# Test data loading
pytest tests/test_data_loading.py -v

# Test checkpointing
pytest tests/test_checkpoint.py -v

# Test parallelism
pytest tests/test_parallelism.py -v

# Test communication (requires distributed setup)
pytest tests/test_communication.py -v
```

### Run Individual Test Functions

```bash
pytest tests/test_data_loading.py::test_distributed_sampler -v
```

## Running Examples

### Example 1: Simple Training (Single Process)

Create a simple test script:

```python
# test_simple.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from ddlf import DistributedTrainer, TrainingConfig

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
    parallelism=ParallelismConfig(num_workers=1),
)

# Create trainer
trainer = DistributedTrainer(
    model=model,
    optimizer=optimizer,
    config=config,
)

# Train
trainer.train(train_loader)
trainer.cleanup()
```

Run it:
```bash
python test_simple.py
```

### Example 2: ResNet Example (Requires ImageNet)

```bash
# Update the data_dir path in examples/resnet_example.py first
python examples/resnet_example.py
```

### Example 3: BERT Example

```bash
# Install transformers if not already installed
pip install transformers

# Run the example
python examples/bert_example.py
```

## Testing Distributed Training (Multi-Process)

### Using PyTorch's torchrun (Recommended)

```bash
# Single node, 4 GPUs
torchrun --nproc_per_node=4 examples/resnet_example.py

# Multi-node (example)
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=4 \
    --master_addr=192.168.1.100 --master_port=29500 \
    examples/resnet_example.py
```

### Using the CLI Tool

```bash
# Create a config file first (config.yaml)
ddlf-launch config.yaml --num-processes 4 --backend nccl
```

## Manual Testing

### Test Individual Components

#### 1. Test Data Sampler

```python
# test_sampler.py
from ddlf.data import DistributedSampler
from torch.utils.data import TensorDataset
import torch

dataset = TensorDataset(torch.randn(100, 10))
sampler = DistributedSampler(
    dataset=dataset,
    num_replicas=2,
    rank=0,
    shuffle=True,
)

indices = list(sampler)
print(f"Rank 0 indices: {indices}")
print(f"Number of samples: {len(indices)}")
```

#### 2. Test Checkpointing

```python
# test_checkpoint.py
import torch
import torch.nn as nn
import torch.optim as optim
from ddlf.checkpoint import CheckpointManager

model = nn.Linear(10, 1)
optimizer = optim.SGD(model.parameters(), lr=0.01)

checkpoint_manager = CheckpointManager(
    save_dir="./test_checkpoints",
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

print(f"Checkpoint saved to: {checkpoint_path}")

# Load checkpoint
model2 = nn.Linear(10, 1)
optimizer2 = optim.SGD(model2.parameters(), lr=0.01)

checkpoint_data = checkpoint_manager.load(
    checkpoint_path,
    model=model2,
    optimizer=optimizer2,
)

print(f"Loaded epoch: {checkpoint_data['epoch']}")
print(f"Loaded step: {checkpoint_data['step']}")
```

#### 3. Test Metrics Collection

```python
# test_metrics.py
from ddlf.monitor import MetricsCollector

collector = MetricsCollector(
    log_dir="./test_logs",
    tensorboard=False,  # Set to True if TensorBoard installed
)

# Log some metrics
for step in range(10):
    collector.log(
        step=step,
        metrics={
            "loss": 1.0 / (step + 1),
            "accuracy": step * 0.1,
        },
    )

# Get aggregated metrics
metrics = collector.get_metrics()
print(metrics)

collector.close()
```

#### 4. Test Communication Backend (Single Process)

```python
# test_comm.py
import torch
from ddlf.communication import GlooBackend

# Note: This requires actual distributed setup for full testing
# This is just initialization test

backend = GlooBackend(
    rank=0,
    world_size=1,
    init_method="env://",
)

# For actual communication, you need multiple processes
# Use torch.multiprocessing or torchrun for that
```

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Make sure package is installed
   pip install -e .
   ```

2. **CUDA/GPU Issues**
   ```bash
   # Check PyTorch CUDA availability
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **Distributed Training Issues**
   - Make sure all processes can communicate
   - Check firewall settings
   - Verify MASTER_ADDR and MASTER_PORT are set correctly

4. **Missing Dependencies**
   ```bash
   # Install all requirements
   pip install -r requirements.txt
   ```

## Performance Testing

### Benchmark Script

```python
# benchmark.py
import time
import torch
import torch.nn as nn
from ddlf.monitor import Profiler

model = nn.Sequential(
    nn.Linear(1000, 2000),
    nn.ReLU(),
    nn.Linear(2000, 1000),
)

profiler = Profiler(enabled=True)

# Profile forward pass
with profiler.profile("forward"):
    x = torch.randn(32, 1000)
    output = model(x)

# Profile backward pass
with profiler.profile("backward"):
    loss = output.sum()
    loss.backward()

# Print summary
profiler.print_summary()
```

Run:
```bash
python benchmark.py
```

## Next Steps

1. Read the [README.md](README.md) for detailed documentation
2. Check [docs/architecture.md](docs/architecture.md) for architecture details
3. Explore the examples in `examples/` directory
4. Review the API in source code docstrings
