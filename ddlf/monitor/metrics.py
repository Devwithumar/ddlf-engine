"""Metrics collection for distributed training."""

import time
import torch
from typing import Dict, List, Optional, Any
from collections import defaultdict, deque
import logging
import json
from pathlib import Path

try:
    from tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    Counter = Gauge = Histogram = None
    start_http_server = None

logger = logging.getLogger(__name__)


class MetricsCollector:
    """
    Collects and aggregates training metrics.
    
    Features:
    - Real-time metric tracking
    - TensorBoard integration
    - Prometheus metrics export
    - Distributed metric aggregation
    - Performance metrics (throughput, GPU utilization)
    """
    
    def __init__(
        self,
        log_dir: str = "./logs",
        log_frequency: int = 10,
        tensorboard: bool = True,
        prometheus: bool = False,
        prometheus_port: int = 9090,
        rank: int = 0,
    ):
        """
        Initialize metrics collector.
        
        Args:
            log_dir: Directory for logs
            log_frequency: Log every N steps
            tensorboard: Whether to use TensorBoard
            prometheus: Whether to export Prometheus metrics
            prometheus_port: Port for Prometheus server
            rank: Current process rank
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_frequency = log_frequency
        self.rank = rank
        
        # TensorBoard writer
        self.tensorboard_writer = None
        if tensorboard and TENSORBOARD_AVAILABLE:
            try:
                self.tensorboard_writer = SummaryWriter(
                    log_dir=str(self.log_dir / "tensorboard")
                )
                logger.info("TensorBoard logging enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize TensorBoard: {e}")
        
        # Prometheus metrics
        self.prometheus_metrics = {}
        if prometheus and PROMETHEUS_AVAILABLE:
            try:
                start_http_server(prometheus_port)
                self.prometheus_metrics = {
                    "loss": Gauge("training_loss", "Training loss"),
                    "throughput": Gauge("training_throughput", "Samples per second"),
                    "gpu_utilization": Gauge("gpu_utilization", "GPU utilization %"),
                }
                logger.info(f"Prometheus metrics server started on port {prometheus_port}")
            except Exception as e:
                logger.warning(f"Failed to initialize Prometheus: {e}")
        
        # Metric storage
        self.metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self.step_metrics: Dict[int, Dict[str, float]] = {}
        self.current_step = 0
    
    def log(
        self,
        step: int,
        metrics: Dict[str, float],
        prefix: str = "",
    ) -> None:
        """
        Log metrics at a given step.
        
        Args:
            step: Training step
            metrics: Dictionary of metric names to values
            prefix: Prefix for metric names
        """
        self.current_step = step
        
        # Store metrics
        for key, value in metrics.items():
            full_key = f"{prefix}/{key}" if prefix else key
            self.metrics[full_key].append(value)
            self.step_metrics[step] = self.step_metrics.get(step, {})
            self.step_metrics[step][full_key] = value
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            for key, value in metrics.items():
                full_key = f"{prefix}/{key}" if prefix else key
                self.tensorboard_writer.add_scalar(full_key, value, step)
        
        # Update Prometheus metrics
        if self.prometheus_metrics:
            if "loss" in metrics and "loss" in self.prometheus_metrics:
                self.prometheus_metrics["loss"].set(metrics["loss"])
            if "throughput" in metrics and "throughput" in self.prometheus_metrics:
                self.prometheus_metrics["throughput"].set(metrics["throughput"])
    
    def log_gradients(
        self,
        step: int,
        model: torch.nn.Module,
        prefix: str = "gradients",
    ) -> None:
        """
        Log gradient statistics.
        
        Args:
            step: Training step
            model: Model to log gradients from
            prefix: Prefix for metric names
        """
        if not self.tensorboard_writer:
            return
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2).item()
                self.tensorboard_writer.add_scalar(
                    f"{prefix}/{name}/norm",
                    grad_norm,
                    step,
                )
                self.tensorboard_writer.add_histogram(
                    f"{prefix}/{name}",
                    param.grad.data,
                    step,
                )
    
    def log_weights(
        self,
        step: int,
        model: torch.nn.Module,
        prefix: str = "weights",
    ) -> None:
        """
        Log weight statistics.
        
        Args:
            step: Training step
            model: Model to log weights from
            prefix: Prefix for metric names
        """
        if not self.tensorboard_writer:
            return
        
        for name, param in model.named_parameters():
            self.tensorboard_writer.add_histogram(
                f"{prefix}/{name}",
                param.data,
                step,
            )
    
    def get_metrics(self, step: Optional[int] = None) -> Dict[str, Any]:
        """
        Get metrics for a step or all metrics.
        
        Args:
            step: Step to get metrics for (None for all)
        
        Returns:
            Dictionary of metrics
        """
        if step is not None:
            return self.step_metrics.get(step, {})
        
        # Return aggregated metrics
        aggregated = {}
        for key, values in self.metrics.items():
            if values:
                aggregated[key] = {
                    "mean": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "latest": values[-1],
                }
        return aggregated
    
    def save_metrics(self, path: Optional[str] = None) -> None:
        """Save metrics to JSON file."""
        if path is None:
            path = self.log_dir / "metrics.json"
        
        with open(path, "w") as f:
            json.dump(self.step_metrics, f, indent=2)
        
        logger.info(f"Metrics saved to {path}")
    
    def close(self) -> None:
        """Close metrics collectors."""
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
