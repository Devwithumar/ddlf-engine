"""Configuration management for distributed training."""

import json
import yaml
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class CommunicationConfig:
    """Configuration for communication backend."""
    backend: str = "nccl"  # nccl, gloo, zmq, grpc
    init_method: str = "env://"  # env://, tcp://, file://
    master_addr: Optional[str] = None
    master_port: int = 29500
    timeout: int = 1800  # seconds
    compression: Optional[str] = None  # quantization, sparsification
    compression_ratio: float = 0.5


@dataclass
class ParallelismConfig:
    """Configuration for parallelism strategy."""
    strategy: str = "data"  # data, pipeline, tensor, hybrid
    num_workers: int = 1
    num_gpus_per_worker: int = 1
    pipeline_stages: Optional[List[int]] = None  # For pipeline parallelism
    tensor_parallel_size: int = 1  # For tensor parallelism
    gradient_accumulation_steps: int = 1
    sync_mode: str = "sync"  # sync, async


@dataclass
class OptimizationConfig:
    """Configuration for optimization features."""
    mixed_precision: bool = False
    precision: str = "fp16"  # fp16, bf16
    loss_scale: float = 1.0
    dynamic_loss_scaling: bool = True
    zero_redundancy: bool = False
    zero_stage: int = 1  # 1, 2, 3
    gradient_clipping: bool = False
    max_grad_norm: float = 1.0
    learning_rate: float = 0.001
    lr_scheduler: Optional[str] = None  # cosine, step, warmup
    warmup_steps: int = 0
    weight_decay: float = 0.0


@dataclass
class CheckpointConfig:
    """Configuration for checkpointing."""
    save_dir: str = "./checkpoints"
    save_frequency: int = 1000  # Save every N steps
    save_best: bool = True
    max_checkpoints: int = 5
    distributed_storage: bool = True
    resume_from: Optional[str] = None


@dataclass
class DataConfig:
    """Configuration for data loading."""
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2
    persistent_workers: bool = True
    shuffle: bool = True
    drop_last: bool = False


@dataclass
class MonitoringConfig:
    """Configuration for monitoring."""
    log_dir: str = "./logs"
    log_frequency: int = 10  # Log every N steps
    tensorboard: bool = True
    prometheus: bool = False
    prometheus_port: int = 9090
    dashboard: bool = True
    dashboard_port: int = 8080
    track_metrics: List[str] = field(default_factory=lambda: [
        "loss", "throughput", "gpu_utilization", "communication_time"
    ])


@dataclass
class FaultToleranceConfig:
    """Configuration for fault tolerance."""
    enable: bool = True
    heartbeat_interval: int = 10  # seconds
    heartbeat_timeout: int = 30  # seconds
    max_retries: int = 3
    retry_backoff: float = 2.0
    straggler_detection: bool = True
    straggler_threshold: float = 2.0  # Multiple of average time


@dataclass
class TrainingConfig:
    """Complete training configuration."""
    # Core settings
    num_epochs: int = 10
    max_steps: Optional[int] = None
    seed: int = 42
    
    # Module configurations
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    data: DataConfig = field(default_factory=DataConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    fault_tolerance: FaultToleranceConfig = field(default_factory=FaultToleranceConfig)
    
    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, path: str) -> "TrainingConfig":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
    
    @classmethod
    def from_json(cls, path: str) -> "TrainingConfig":
        """Load configuration from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        """Create configuration from dictionary."""
        # Extract module configs
        comm_data = data.pop("communication", {})
        parallel_data = data.pop("parallelism", {})
        opt_data = data.pop("optimization", {})
        ckpt_data = data.pop("checkpoint", {})
        data_config = data.pop("data", {})
        monitor_data = data.pop("monitoring", {})
        ft_data = data.pop("fault_tolerance", {})
        metadata = data.pop("metadata", {})
        
        # Create nested configs
        comm_config = CommunicationConfig(**comm_data)
        parallel_config = ParallelismConfig(**parallel_data)
        opt_config = OptimizationConfig(**opt_data)
        ckpt_config = CheckpointConfig(**ckpt_data)
        data_cfg = DataConfig(**data_config)
        monitor_config = MonitoringConfig(**monitor_data)
        ft_config = FaultToleranceConfig(**ft_data)
        
        return cls(
            communication=comm_config,
            parallelism=parallel_config,
            optimization=opt_config,
            checkpoint=ckpt_config,
            data=data_cfg,
            monitoring=monitor_config,
            fault_tolerance=ft_config,
            metadata=metadata,
            **data
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    def to_json(self, path: str) -> None:
        """Save configuration to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def validate(self) -> None:
        """Validate configuration values."""
        errors = []
        
        # Validate communication config
        if self.communication.backend not in ["nccl", "gloo", "zmq", "grpc"]:
            errors.append(f"Invalid communication backend: {self.communication.backend}")
        
        # Validate parallelism config
        if self.parallelism.strategy not in ["data", "pipeline", "tensor", "hybrid"]:
            errors.append(f"Invalid parallelism strategy: {self.parallelism.strategy}")
        
        if self.parallelism.num_workers < 1:
            errors.append("num_workers must be >= 1")
        
        # Validate optimization config
        if self.optimization.precision not in ["fp16", "bf16"]:
            errors.append(f"Invalid precision: {self.optimization.precision}")
        
        if self.optimization.zero_stage not in [1, 2, 3]:
            errors.append(f"Invalid ZeRO stage: {self.optimization.zero_stage}")
        
        if errors:
            raise ValueError(f"Configuration validation failed:\n" + "\n".join(errors))
        
        logger.info("Configuration validated successfully")
