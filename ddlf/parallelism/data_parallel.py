"""Data parallelism implementation."""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional
import logging

from ddlf.parallelism.base import ParallelismStrategy
from ddlf.communication.base import CommunicationBackend

logger = logging.getLogger(__name__)


class DataParallel(ParallelismStrategy):
    """
    Data Parallelism Strategy.
    
    Splits training batches across multiple GPUs/machines. Each device
    processes a different subset of the batch, computes gradients, and
    then synchronizes gradients using AllReduce.
    
    Key features:
    - Batch splitting across devices
    - Gradient synchronization via AllReduce
    - Support for Ring-AllReduce algorithm
    - Gradient accumulation for larger effective batch sizes
    - Synchronized and asynchronous SGD modes
    
    Algorithm:
    1. Split batch across devices
    2. Each device computes forward and backward pass
    3. Gradients are averaged using AllReduce
    4. Each device updates parameters with averaged gradients
    """
    
    def __init__(
        self,
        world_size: int,
        rank: int,
        device: torch.device,
        communication_backend: CommunicationBackend,
        gradient_accumulation_steps: int = 1,
        sync_mode: str = "sync",
        find_unused_parameters: bool = False,
    ):
        """
        Initialize data parallelism.
        
        Args:
            world_size: Total number of processes
            rank: Current process rank
            device: Device to use
            communication_backend: Backend for gradient synchronization
            gradient_accumulation_steps: Steps to accumulate gradients
            sync_mode: "sync" or "async" for gradient synchronization
            find_unused_parameters: Whether to find unused parameters (for DDP)
        """
        super().__init__(world_size, rank, device)
        self.communication_backend = communication_backend
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.sync_mode = sync_mode
        self.find_unused_parameters = find_unused_parameters
        
        self._gradient_accumulator = {}
        self._accumulation_step = 0
    
    def setup_model(self, model: nn.Module) -> nn.Module:
        """
        Setup model for data parallelism.
        
        Moves model to device and wraps with DDP if using PyTorch's
        distributed backend, otherwise uses manual gradient sync.
        """
        model = model.to(self.device)
        
        # If using PyTorch distributed backend, use DDP
        if hasattr(self.communication_backend, 'backend') and \
           self.communication_backend.backend in ['nccl', 'gloo']:
            try:
                model = nn.parallel.DistributedDataParallel(
                    model,
                    device_ids=[self.device.index] if self.device.type == 'cuda' else None,
                    output_device=self.device.index if self.device.type == 'cuda' else None,
                    find_unused_parameters=self.find_unused_parameters,
                )
                logger.info(f"Rank {self.rank}: Model wrapped with DDP")
            except Exception as e:
                logger.warning(f"Failed to use DDP, using manual sync: {e}")
        
        return model
    
    def forward(self, model: nn.Module, *args, **kwargs) -> Any:
        """
        Forward pass - model handles parallelism internally if using DDP.
        
        For manual sync, we just do normal forward pass.
        """
        # Move inputs to device
        args = tuple(arg.to(self.device) if isinstance(arg, torch.Tensor) else arg 
                    for arg in args)
        kwargs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                 for k, v in kwargs.items()}
        
        return model(*args, **kwargs)
    
    def backward(self, loss: torch.Tensor) -> None:
        """
        Backward pass with gradient accumulation.
        
        If gradient_accumulation_steps > 1, we scale the loss and
        accumulate gradients over multiple steps before synchronizing.
        """
        # Scale loss for gradient accumulation
        scaled_loss = loss / self.gradient_accumulation_steps
        scaled_loss.backward()
        
        self._accumulation_step += 1
        
        # Synchronize gradients after accumulation steps
        if self._accumulation_step >= self.gradient_accumulation_steps:
            self._accumulation_step = 0
    
    def sync_gradients(self, model: nn.Module) -> None:
        """
        Synchronize gradients across all devices using AllReduce.
        
        This implements the core of data parallelism:
        1. Collect all parameter gradients
        2. Average them using AllReduce
        3. Update local gradients with averaged values
        
        For Ring-AllReduce, the communication backend handles the
        efficient ring topology communication.
        """
        if self._accumulation_step != 0:
            # Still accumulating, don't sync yet
            return
        
        # If using DDP, gradients are already synchronized
        if isinstance(model, nn.parallel.DistributedDataParallel):
            return
        
        # Manual gradient synchronization
        parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        
        if self.sync_mode == "sync":
            # Synchronous: wait for all gradients before continuing
            self._sync_gradients_sync(parameters)
        else:
            # Asynchronous: overlap communication with computation
            self._sync_gradients_async(parameters)
    
    def _sync_gradients_sync(self, parameters: list) -> None:
        """Synchronous gradient synchronization."""
        for param in parameters:
            if param.grad is not None:
                # AllReduce: sum gradients from all processes
                self.communication_backend.all_reduce(
                    param.grad.data,
                    op="sum",
                    async_op=False,
                )
                # Average the gradients
                param.grad.data.div_(self.world_size)
    
    def _sync_gradients_async(self, parameters: list) -> None:
        """Asynchronous gradient synchronization."""
        # For async, we'd use async_op=True and handle work objects
        # Simplified version: use sync for now
        self._sync_gradients_sync(parameters)
    
    def get_model_state_dict(self, model: nn.Module) -> Dict[str, Any]:
        """
        Get model state dict.
        
        For data parallelism, we just get the state from the underlying model
        (DDP unwraps automatically, or we get from regular model).
        """
        if isinstance(model, nn.parallel.DistributedDataParallel):
            return model.module.state_dict()
        return model.state_dict()
    
    def load_model_state_dict(
        self,
        model: nn.Module,
        state_dict: Dict[str, Any],
    ) -> None:
        """
        Load model state dict.
        
        For data parallelism, we load into the underlying model.
        """
        if isinstance(model, nn.parallel.DistributedDataParallel):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
    
    def reset_gradient_accumulation(self) -> None:
        """Reset gradient accumulation counter."""
        self._accumulation_step = 0
        self._gradient_accumulator.clear()
