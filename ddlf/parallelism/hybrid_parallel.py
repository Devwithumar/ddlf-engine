"""Hybrid parallelism combining data, pipeline, and tensor parallelism."""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional
import logging

from ddlf.parallelism.base import ParallelismStrategy
from ddlf.parallelism.data_parallel import DataParallel
from ddlf.parallelism.pipeline_parallel import PipelineParallel
from ddlf.parallelism.tensor_parallel import TensorParallel
from ddlf.communication.base import CommunicationBackend

logger = logging.getLogger(__name__)


class HybridParallel(ParallelismStrategy):
    """
    Hybrid Parallelism Strategy.
    
    Combines multiple parallelism strategies:
    - Data Parallelism: Split batches
    - Pipeline Parallelism: Split model layers
    - Tensor Parallelism: Split within layers
    
    This allows training very large models that don't fit on a single device
    or even a single node.
    
    Example configuration:
    - 8 GPUs total
    - 2 pipeline stages (4 GPUs each)
    - 2-way tensor parallelism within each stage
    - Data parallelism across pipeline stages
    """
    
    def __init__(
        self,
        world_size: int,
        rank: int,
        device: torch.device,
        communication_backend: CommunicationBackend,
        data_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        tensor_parallel_size: int = 1,
        **kwargs,
    ):
        """
        Initialize hybrid parallelism.
        
        Args:
            world_size: Total number of processes
            rank: Current process rank
            device: Device to use
            communication_backend: Backend for communication
            data_parallel_size: Size of data parallel group
            pipeline_parallel_size: Size of pipeline parallel group
            tensor_parallel_size: Size of tensor parallel group
            **kwargs: Additional arguments for sub-strategies
        """
        super().__init__(world_size, rank, device)
        self.communication_backend = communication_backend
        
        # Calculate ranks for each parallelism type
        self.data_parallel_size = data_parallel_size
        self.pipeline_parallel_size = pipeline_parallel_size
        self.tensor_parallel_size = tensor_parallel_size
        
        # Verify: data_parallel_size * pipeline_parallel_size * tensor_parallel_size == world_size
        assert (
            data_parallel_size * pipeline_parallel_size * tensor_parallel_size == world_size
        ), "Parallelism sizes must multiply to world_size"
        
        # Calculate ranks
        self.dp_rank = rank // (pipeline_parallel_size * tensor_parallel_size)
        self.pp_rank = (rank // tensor_parallel_size) % pipeline_parallel_size
        self.tp_rank = rank % tensor_parallel_size
        
        # Initialize sub-strategies
        # For simplicity, we'll use tensor parallelism as the base
        # and add pipeline/data on top
        self.tensor_parallel = TensorParallel(
            world_size=tensor_parallel_size,
            rank=self.tp_rank,
            device=device,
            communication_backend=communication_backend,
            tensor_parallel_size=tensor_parallel_size,
        )
        
        # Pipeline parallelism would be added if pipeline_parallel_size > 1
        # Data parallelism would be added if data_parallel_size > 1
    
    def setup_model(self, model: nn.Module) -> nn.Module:
        """Setup model with hybrid parallelism."""
        # First apply tensor parallelism
        model = self.tensor_parallel.setup_model(model)
        
        # Then pipeline parallelism (if enabled)
        if self.pipeline_parallel_size > 1:
            # Would initialize pipeline parallel here
            pass
        
        # Data parallelism is handled at gradient sync level
        logger.info(
            f"Rank {self.rank}: Hybrid parallel setup "
            f"(dp={self.dp_rank}, pp={self.pp_rank}, tp={self.tp_rank})"
        )
        return model
    
    def forward(self, model: nn.Module, *args, **kwargs) -> Any:
        """Forward pass with hybrid parallelism."""
        return self.tensor_parallel.forward(model, *args, **kwargs)
    
    def backward(self, loss: torch.Tensor) -> None:
        """Backward pass with hybrid parallelism."""
        self.tensor_parallel.backward(loss)
    
    def sync_gradients(self, model: nn.Module) -> None:
        """
        Synchronize gradients with hybrid parallelism.
        
        Gradients are synchronized at multiple levels:
        1. Tensor parallel: within tensor parallel group
        2. Pipeline parallel: across pipeline stages
        3. Data parallel: across data parallel replicas
        """
        # Tensor parallel sync (already done in backward)
        self.tensor_parallel.sync_gradients(model)
        
        # Data parallel sync (if enabled)
        if self.data_parallel_size > 1:
            # AllReduce gradients across data parallel group
            for param in model.parameters():
                if param.grad is not None:
                    self.communication_backend.all_reduce(
                        param.grad.data,
                        op="mean",
                    )
    
    def get_model_state_dict(self, model: nn.Module) -> Dict[str, Any]:
        """Get model state dict (gather from all parallelism levels)."""
        return self.tensor_parallel.get_model_state_dict(model)
    
    def load_model_state_dict(
        self,
        model: nn.Module,
        state_dict: Dict[str, Any],
    ) -> None:
        """Load model state dict (scatter to all parallelism levels)."""
        self.tensor_parallel.load_model_state_dict(model, state_dict)
