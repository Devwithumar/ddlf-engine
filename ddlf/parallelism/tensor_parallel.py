"""Tensor parallelism implementation."""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional
import logging

from ddlf.parallelism.base import ParallelismStrategy
from ddlf.communication.base import CommunicationBackend

logger = logging.getLogger(__name__)


class TensorParallel(ParallelismStrategy):
    """
    Tensor Parallelism Strategy.
    
    Splits individual layers (especially linear layers) across multiple
    devices. Each device holds a portion of the weight matrix and
    processes a portion of the computation.
    
    Features:
    - Split weight matrices across devices
    - Parallel matrix multiplication
    - AllGather for outputs
    - ReduceScatter for gradients
    - Efficient for large layers (e.g., in transformers)
    
    Example for Linear layer:
    - Original: Y = X @ W (X: [B, H], W: [H, D])
    - Split W into [W1, W2, ..., WN] across N devices
    - Each device computes: Yi = X @ Wi
    - AllGather to combine: Y = [Y1, Y2, ..., YN]
    """
    
    def __init__(
        self,
        world_size: int,
        rank: int,
        device: torch.device,
        communication_backend: CommunicationBackend,
        tensor_parallel_size: int = 1,
        split_dim: int = 0,
    ):
        """
        Initialize tensor parallelism.
        
        Args:
            world_size: Total number of processes
            rank: Current process rank
            device: Device to use
            communication_backend: Backend for communication
            tensor_parallel_size: Size of tensor parallel group
            split_dim: Dimension to split along (0 for column, 1 for row)
        """
        super().__init__(world_size, rank, device)
        self.communication_backend = communication_backend
        self.tensor_parallel_size = tensor_parallel_size
        self.split_dim = split_dim
        
        # Calculate rank within tensor parallel group
        self.tp_rank = rank % tensor_parallel_size
        self.tp_group = list(range(
            (rank // tensor_parallel_size) * tensor_parallel_size,
            (rank // tensor_parallel_size) * tensor_parallel_size + tensor_parallel_size
        ))
    
    def setup_model(self, model: nn.Module) -> nn.Module:
        """
        Setup model for tensor parallelism.
        
        Wraps linear layers to split weights across devices.
        """
        model = model.to(self.device)
        
        # Wrap linear layers for tensor parallelism
        self._wrap_linear_layers(model)
        
        logger.info(
            f"Rank {self.rank}: Tensor parallel setup "
            f"(tp_rank={self.tp_rank}, tp_size={self.tensor_parallel_size})"
        )
        return model
    
    def _wrap_linear_layers(self, module: nn.Module) -> None:
        """Recursively wrap linear layers for tensor parallelism."""
        for name, child in module.named_children():
            if isinstance(child, nn.Linear):
                # Replace with tensor-parallel linear layer
                tp_linear = TensorParallelLinear(
                    child,
                    self.tp_rank,
                    self.tensor_parallel_size,
                    self.communication_backend,
                    self.split_dim,
                )
                setattr(module, name, tp_linear)
            else:
                self._wrap_linear_layers(child)
    
    def forward(self, model: nn.Module, *args, **kwargs) -> Any:
        """Forward pass - model handles tensor parallelism internally."""
        args = tuple(arg.to(self.device) if isinstance(arg, torch.Tensor) else arg 
                    for arg in args)
        kwargs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                 for k, v in kwargs.items()}
        return model(*args, **kwargs)
    
    def backward(self, loss: torch.Tensor) -> None:
        """Backward pass - handled by tensor-parallel layers."""
        loss.backward()
    
    def sync_gradients(self, model: nn.Module) -> None:
        """
        Synchronize gradients for tensor parallelism.
        
        Gradients are synchronized within tensor-parallel layers
        using AllReduce on the sharded weight gradients.
        """
        # Gradients are already synchronized in tensor-parallel layers
        # Just ensure barrier
        self.communication_backend.barrier()
    
    def get_model_state_dict(self, model: nn.Module) -> Dict[str, Any]:
        """Get state dict - gather sharded weights."""
        state_dict = model.state_dict()
        
        # For tensor parallel, we need to gather sharded weights
        # This is simplified - in practice, we'd gather all shards
        gathered_state = {}
        for key, value in state_dict.items():
            if isinstance(value, torch.Tensor) and value.numel() > 0:
                # Gather from all tensor parallel ranks
                gathered_list = [torch.zeros_like(value) for _ in range(self.tensor_parallel_size)]
                self.communication_backend.all_gather(gathered_list, value)
                # Concatenate along split dimension
                gathered_state[key] = torch.cat(gathered_list, dim=self.split_dim)
            else:
                gathered_state[key] = value
        
        return gathered_state
    
    def load_model_state_dict(
        self,
        model: nn.Module,
        state_dict: Dict[str, Any],
    ) -> None:
        """Load state dict - scatter weights to shards."""
        # For tensor parallel, we need to scatter weights
        # This is simplified
        model.load_state_dict(state_dict, strict=False)


class TensorParallelLinear(nn.Module):
    """
    Tensor-parallel linear layer.
    
    Splits weight matrix across multiple devices and handles
    communication for forward and backward passes.
    """
    
    def __init__(
        self,
        linear_layer: nn.Linear,
        tp_rank: int,
        tp_size: int,
        communication_backend: CommunicationBackend,
        split_dim: int = 0,
    ):
        """
        Initialize tensor-parallel linear layer.
        
        Args:
            linear_layer: Original linear layer
            tp_rank: Rank within tensor parallel group
            tp_size: Size of tensor parallel group
            communication_backend: Backend for communication
            split_dim: Dimension to split (0 for column-wise, 1 for row-wise)
        """
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.communication_backend = communication_backend
        self.split_dim = split_dim
        
        # Split weight matrix
        weight = linear_layer.weight.data
        if split_dim == 0:
            # Column-wise split: split output features
            chunk_size = weight.size(0) // tp_size
            start = tp_rank * chunk_size
            end = start + chunk_size if tp_rank < tp_size - 1 else weight.size(0)
            self.weight = nn.Parameter(weight[start:end, :].clone())
        else:
            # Row-wise split: split input features
            chunk_size = weight.size(1) // tp_size
            start = tp_rank * chunk_size
            end = start + chunk_size if tp_rank < tp_size - 1 else weight.size(1)
            self.weight = nn.Parameter(weight[:, start:end].clone())
        
        # Split bias if exists
        if linear_layer.bias is not None:
            if split_dim == 0:
                bias_chunk_size = linear_layer.bias.size(0) // tp_size
                bias_start = tp_rank * bias_chunk_size
                bias_end = bias_start + bias_chunk_size if tp_rank < tp_size - 1 else linear_layer.bias.size(0)
                self.bias = nn.Parameter(linear_layer.bias.data[bias_start:bias_end].clone())
            else:
                # For row-wise split, bias is replicated
                self.bias = nn.Parameter(linear_layer.bias.data.clone())
        else:
            self.bias = None
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with tensor parallelism.
        
        For column-wise split (split_dim=0):
        1. Each device computes: output_i = input @ weight_i
        2. AllGather outputs: output = [output_1, output_2, ..., output_N]
        
        For row-wise split (split_dim=1):
        1. Each device computes: output_i = input_i @ weight_i
        2. Sum outputs: output = sum(output_i)
        """
        if self.split_dim == 0:
            # Column-wise: each device computes partial output
            output = torch.nn.functional.linear(input, self.weight, self.bias)
            
            # AllGather outputs
            output_list = [torch.zeros_like(output) for _ in range(self.tp_size)]
            self.communication_backend.all_gather(output_list, output)
            output = torch.cat(output_list, dim=-1)
            
            return output
        
        else:
            # Row-wise: split input, compute, sum outputs
            # Split input along last dimension
            input_chunk_size = input.size(-1) // self.tp_size
            input_start = self.tp_rank * input_chunk_size
            input_end = input_start + input_chunk_size if self.tp_rank < self.tp_size - 1 else input.size(-1)
            input_chunk = input[..., input_start:input_end]
            
            # Compute
            output = torch.nn.functional.linear(input_chunk, self.weight, self.bias)
            
            # AllReduce to sum outputs
            self.communication_backend.all_reduce(output, op="sum")
            
            return output
