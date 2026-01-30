"""Training state management for distributed training."""

import torch
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrainingState:
    """Represents the current state of distributed training."""
    # Training progress
    epoch: int = 0
    step: int = 0
    global_step: int = 0
    
    # Model state
    model_state: Optional[Dict[str, Any]] = None
    optimizer_state: Optional[Dict[str, Any]] = None
    scheduler_state: Optional[Dict[str, Any]] = None
    
    # Training metrics
    loss: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)
    
    # Distributed training info
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    
    # Checkpoint info
    best_loss: float = float('inf')
    checkpoint_path: Optional[str] = None
    
    # Fault tolerance
    last_heartbeat: float = 0.0
    worker_status: Dict[int, bool] = field(default_factory=dict)
    
    def save(self, path: str) -> None:
        """Save training state to file."""
        state_dict = {
            "epoch": self.epoch,
            "step": self.step,
            "global_step": self.global_step,
            "model_state": self.model_state,
            "optimizer_state": self.optimizer_state,
            "scheduler_state": self.scheduler_state,
            "loss": self.loss,
            "metrics": self.metrics,
            "rank": self.rank,
            "world_size": self.world_size,
            "best_loss": self.best_loss,
            "worker_status": self.worker_status,
        }
        torch.save(state_dict, path)
        logger.info(f"Training state saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> "TrainingState":
        """Load training state from file."""
        state_dict = torch.load(path, map_location="cpu")
        state = cls(
            epoch=state_dict.get("epoch", 0),
            step=state_dict.get("step", 0),
            global_step=state_dict.get("global_step", 0),
            model_state=state_dict.get("model_state"),
            optimizer_state=state_dict.get("optimizer_state"),
            scheduler_state=state_dict.get("scheduler_state"),
            loss=state_dict.get("loss", 0.0),
            metrics=state_dict.get("metrics", {}),
            rank=state_dict.get("rank", 0),
            world_size=state_dict.get("world_size", 1),
            best_loss=state_dict.get("best_loss", float('inf')),
            worker_status=state_dict.get("worker_status", {}),
        )
        logger.info(f"Training state loaded from {path}")
        return state
    
    def update_metrics(self, **kwargs: float) -> None:
        """Update training metrics."""
        self.metrics.update(kwargs)
    
    def reset_epoch(self) -> None:
        """Reset epoch-specific state."""
        self.step = 0
        self.metrics.clear()
