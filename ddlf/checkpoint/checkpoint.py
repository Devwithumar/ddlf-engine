"""Checkpoint management for distributed training."""

import torch
import os
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Manages checkpoint saving and loading for distributed training.
    
    Features:
    - Periodic checkpoint saving
    - Best model checkpointing
    - Distributed checkpoint storage (sharded across nodes)
    - Checkpoint versioning and cleanup
    - Resume from checkpoint
    """
    
    def __init__(
        self,
        save_dir: str = "./checkpoints",
        save_frequency: int = 1000,
        save_best: bool = True,
        max_checkpoints: int = 5,
        distributed_storage: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ):
        """
        Initialize checkpoint manager.
        
        Args:
            save_dir: Directory to save checkpoints
            save_frequency: Save every N steps
            save_best: Whether to save best model
            max_checkpoints: Maximum number of checkpoints to keep
            distributed_storage: Whether to use distributed storage
            rank: Current process rank
            world_size: Total number of processes
        """
        self.save_dir = Path(save_dir)
        self.save_frequency = save_frequency
        self.save_best = save_best
        self.max_checkpoints = max_checkpoints
        self.distributed_storage = distributed_storage
        self.rank = rank
        self.world_size = world_size
        
        # Create save directory
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Track checkpoints
        self.checkpoint_history: List[str] = []
        self.best_metric: Optional[float] = None
        self.best_checkpoint_path: Optional[str] = None
    
    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        step: int = 0,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False,
        parallelism_strategy = None,
    ) -> str:
        """
        Save checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            scheduler: Learning rate scheduler state
            epoch: Current epoch
            step: Current step
            metrics: Training metrics
            is_best: Whether this is the best model
            parallelism_strategy: Parallelism strategy for state dict handling
        
        Returns:
            Path to saved checkpoint
        """
        # Get model state dict (handling parallelism)
        if parallelism_strategy:
            model_state = parallelism_strategy.get_model_state_dict(model)
        else:
            model_state = model.state_dict()
        
        # Prepare checkpoint
        checkpoint = {
            "epoch": epoch,
            "step": step,
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "metrics": metrics or {},
            "timestamp": datetime.now().isoformat(),
        }
        
        # Determine checkpoint path
        if is_best:
            checkpoint_path = self.save_dir / "best_model.pt"
        else:
            checkpoint_path = self.save_dir / f"checkpoint_epoch_{epoch}_step_{step}.pt"
        
        # Save checkpoint
        if self.distributed_storage:
            # In distributed mode, only rank 0 saves full checkpoint
            # Other ranks save sharded checkpoints if needed
            if self.rank == 0:
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")
            else:
                # Save sharded checkpoint for this rank
                shard_path = checkpoint_path.parent / f"{checkpoint_path.stem}_rank_{self.rank}.pt"
                torch.save(checkpoint, shard_path)
        else:
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
        
        # Update history
        if str(checkpoint_path) not in self.checkpoint_history:
            self.checkpoint_history.append(str(checkpoint_path))
        
        # Cleanup old checkpoints
        self._cleanup_old_checkpoints()
        
        return str(checkpoint_path)
    
    def load(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        parallelism_strategy = None,
    ) -> Dict[str, Any]:
        """
        Load checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            model: Model to load state into
            optimizer: Optimizer to load state into
            scheduler: Scheduler to load state into
            parallelism_strategy: Parallelism strategy for state dict handling
        
        Returns:
            Checkpoint metadata (epoch, step, metrics, etc.)
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        # Load model state
        if parallelism_strategy:
            parallelism_strategy.load_model_state_dict(
                model,
                checkpoint["model_state_dict"],
            )
        else:
            model.load_state_dict(checkpoint["model_state_dict"])
        
        # Load optimizer state
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        # Load scheduler state
        if scheduler and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        
        return {
            "epoch": checkpoint.get("epoch", 0),
            "step": checkpoint.get("step", 0),
            "metrics": checkpoint.get("metrics", {}),
        }
    
    def should_save(self, step: int) -> bool:
        """Check if checkpoint should be saved at this step."""
        return step % self.save_frequency == 0
    
    def _cleanup_old_checkpoints(self) -> None:
        """Remove old checkpoints, keeping only the most recent ones."""
        if len(self.checkpoint_history) <= self.max_checkpoints:
            return
        
        # Sort by modification time
        checkpoints_with_time = []
        for ckpt_path in self.checkpoint_history:
            if Path(ckpt_path).exists():
                checkpoints_with_time.append((
                    Path(ckpt_path).stat().st_mtime,
                    ckpt_path,
                ))
        
        # Sort by time (oldest first)
        checkpoints_with_time.sort()
        
        # Remove oldest checkpoints (but keep best)
        to_remove = len(checkpoints_with_time) - self.max_checkpoints
        for i in range(to_remove):
            ckpt_path = checkpoints_with_time[i][1]
            if "best_model" not in ckpt_path:
                try:
                    Path(ckpt_path).unlink()
                    self.checkpoint_history.remove(ckpt_path)
                    logger.info(f"Removed old checkpoint: {ckpt_path}")
                except Exception as e:
                    logger.warning(f"Failed to remove checkpoint {ckpt_path}: {e}")
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """Get path to latest checkpoint."""
        if not self.checkpoint_history:
            return None
        
        # Return most recent checkpoint
        checkpoints = [Path(p) for p in self.checkpoint_history if Path(p).exists()]
        if not checkpoints:
            return None
        
        checkpoints.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return str(checkpoints[0])
    
    def get_best_checkpoint(self) -> Optional[str]:
        """Get path to best checkpoint."""
        best_path = self.save_dir / "best_model.pt"
        if best_path.exists():
            return str(best_path)
        return None
