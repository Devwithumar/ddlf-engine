"""Base parallelism strategy interface."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Iterator
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class ParallelismStrategy(ABC):
    """
    Abstract base class for parallelism strategies.
    
    Defines the interface for different parallelism approaches:
    - Data Parallelism: Split batches across devices
    - Model Parallelism: Split model across devices
      - Pipeline Parallelism: Split by layers
      - Tensor Parallelism: Split within layers
    - Hybrid: Combination of above
    """
    
    def __init__(
        self,
        world_size: int,
        rank: int,
        device: torch.device,
    ):
        """
        Initialize parallelism strategy.
        
        Args:
            world_size: Total number of processes
            rank: Current process rank
            device: Device to use (cuda/cpu)
        """
        self.world_size = world_size
        self.rank = rank
        self.device = device
    
    @abstractmethod
    def setup_model(self, model: nn.Module) -> nn.Module:
        """
        Setup model for this parallelism strategy.
        
        Args:
            model: Original model
        
        Returns:
            Model configured for parallelism
        """
        pass
    
    @abstractmethod
    def forward(self, model: nn.Module, *args, **kwargs) -> Any:
        """
        Forward pass with parallelism.
        
        Args:
            model: Model to run forward on
            *args: Forward pass arguments
            **kwargs: Forward pass keyword arguments
        
        Returns:
            Model output
        """
        pass
    
    @abstractmethod
    def backward(self, loss: torch.Tensor) -> None:
        """
        Backward pass with gradient synchronization.
        
        Args:
            loss: Loss tensor
        """
        pass
    
    @abstractmethod
    def sync_gradients(self, model: nn.Module) -> None:
        """
        Synchronize gradients across devices.
        
        Args:
            model: Model with gradients to sync
        """
        pass
    
    @abstractmethod
    def get_model_state_dict(self, model: nn.Module) -> Dict[str, Any]:
        """
        Get model state dict (handling sharding if needed).
        
        Args:
            model: Model to get state from
        
        Returns:
            State dictionary
        """
        pass
    
    @abstractmethod
    def load_model_state_dict(
        self,
        model: nn.Module,
        state_dict: Dict[str, Any],
    ) -> None:
        """
        Load model state dict (handling sharding if needed).
        
        Args:
            model: Model to load state into
            state_dict: State dictionary to load
        """
        pass
