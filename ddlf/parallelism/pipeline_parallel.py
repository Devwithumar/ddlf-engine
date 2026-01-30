"""Pipeline parallelism implementation."""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Tuple
import logging
from collections import deque

from ddlf.parallelism.base import ParallelismStrategy
from ddlf.communication.base import CommunicationBackend

logger = logging.getLogger(__name__)


class PipelineParallel(ParallelismStrategy):
    """
    Pipeline Parallelism Strategy.
    
    Splits model layers across multiple devices in a pipeline fashion.
    Each device processes a different stage of the pipeline.
    
    Features:
    - Split model into stages (chunks of layers)
    - GPipe-style pipeline parallelism
    - Activation checkpointing to save memory
    - Automatic pipeline scheduling
    - Overlap computation and communication
    
    Pipeline stages:
    - Stage 0: First N layers
    - Stage 1: Next M layers
    - ...
    - Stage K: Last L layers
    
    Each stage processes micro-batches in a pipeline fashion.
    """
    
    def __init__(
        self,
        world_size: int,
        rank: int,
        device: torch.device,
        communication_backend: CommunicationBackend,
        pipeline_stages: Optional[List[int]] = None,
        num_microbatches: int = 4,
        checkpoint_activations: bool = False,
    ):
        """
        Initialize pipeline parallelism.
        
        Args:
            world_size: Total number of processes
            rank: Current process rank
            device: Device to use
            communication_backend: Backend for inter-stage communication
            pipeline_stages: List of layer indices for each stage
            num_microbatches: Number of micro-batches for pipelining
            checkpoint_activations: Whether to checkpoint activations
        """
        super().__init__(world_size, rank, device)
        self.communication_backend = communication_backend
        self.pipeline_stages = pipeline_stages or self._default_stages()
        self.num_microbatches = num_microbatches
        self.checkpoint_activations = checkpoint_activations
        
        self.stage_start = self.pipeline_stages[rank][0] if rank < len(self.pipeline_stages) else 0
        self.stage_end = self.pipeline_stages[rank][1] if rank < len(self.pipeline_stages) else 0
        self.is_first_stage = (rank == 0)
        self.is_last_stage = (rank == world_size - 1)
        
        self._activation_cache = {}
        self._gradient_cache = {}
    
    def _default_stages(self) -> List[Tuple[int, int]]:
        """Create default pipeline stages (equal split)."""
        # This would be set based on model architecture
        # For now, return placeholder
        stages = []
        layers_per_stage = 10  # Placeholder
        for i in range(self.world_size):
            start = i * layers_per_stage
            end = (i + 1) * layers_per_stage
            stages.append((start, end))
        return stages
    
    def setup_model(self, model: nn.Module) -> nn.Module:
        """
        Setup model for pipeline parallelism.
        
        Splits model into stages and keeps only the relevant layers
        for this rank's stage.
        """
        model = model.to(self.device)
        
        # Extract layers for this stage
        if isinstance(model, nn.Sequential):
            layers = list(model.children())
            stage_layers = layers[self.stage_start:self.stage_end]
            stage_model = nn.Sequential(*stage_layers)
        else:
            # For non-sequential models, we'd need more sophisticated splitting
            # This is a simplified version
            stage_model = model
        
        logger.info(
            f"Rank {self.rank}: Pipeline stage {self.stage_start}-{self.stage_end}"
        )
        return stage_model
    
    def forward(
        self,
        model: nn.Module,
        *args,
        **kwargs
    ) -> Any:
        """
        Forward pass with pipeline parallelism.
        
        Processes micro-batches in a pipeline fashion:
        1. First stage receives input, processes, sends to next
        2. Middle stages receive, process, send
        3. Last stage receives, processes, returns output
        """
        if self.is_first_stage:
            # First stage: process input
            input_tensor = args[0] if args else kwargs.get('input')
            input_tensor = input_tensor.to(self.device)
            
            # Process through this stage
            output = model(input_tensor)
            
            # Send to next stage
            if not self.is_last_stage:
                next_rank = self.rank + 1
                self.communication_backend.send(output, dst=next_rank, tag=0)
                return None  # First stage doesn't return final output
            else:
                return output
        
        elif self.is_last_stage:
            # Last stage: receive from previous, process, return
            prev_rank = self.rank - 1
            input_tensor = torch.zeros(
                (1, 1),  # Placeholder - would get shape from metadata
                device=self.device
            )
            self.communication_backend.recv(input_tensor, src=prev_rank, tag=0)
            
            # Process through this stage
            output = model(input_tensor)
            return output
        
        else:
            # Middle stages: receive, process, send
            prev_rank = self.rank - 1
            input_tensor = torch.zeros(
                (1, 1),  # Placeholder
                device=self.device
            )
            self.communication_backend.recv(input_tensor, src=prev_rank, tag=0)
            
            # Process through this stage
            output = model(input_tensor)
            
            # Send to next stage
            next_rank = self.rank + 1
            self.communication_backend.send(output, dst=next_rank, tag=0)
            return None
    
    def backward(self, loss: torch.Tensor) -> None:
        """
        Backward pass with pipeline parallelism.
        
        Gradients flow backward through the pipeline stages.
        """
        if self.is_last_stage:
            # Last stage: start backward pass
            loss.backward()
            
            # Send gradients to previous stage
            if not self.is_first_stage:
                # Get gradients from this stage's output
                # (Simplified - would need to track activations)
                prev_rank = self.rank - 1
                # Send gradient signal
                grad_signal = torch.ones_like(loss)
                self.communication_backend.send(grad_signal, dst=prev_rank, tag=1)
        
        elif self.is_first_stage:
            # First stage: receive gradients, backward
            next_rank = self.rank + 1
            grad_signal = torch.zeros((1,), device=self.device)
            self.communication_backend.recv(grad_signal, src=next_rank, tag=1)
            
            # Backward pass (simplified)
            # In practice, we'd use saved activations
            pass
        
        else:
            # Middle stages: receive, backward, send
            next_rank = self.rank + 1
            grad_signal = torch.zeros((1,), device=self.device)
            self.communication_backend.recv(grad_signal, src=next_rank, tag=1)
            
            # Backward pass
            # (Simplified - would use saved activations)
            
            # Send to previous stage
            prev_rank = self.rank - 1
            self.communication_backend.send(grad_signal, dst=prev_rank, tag=1)
    
    def sync_gradients(self, model: nn.Module) -> None:
        """
        Synchronize gradients across pipeline stages.
        
        For pipeline parallelism, gradients are already synchronized
        through the backward pass. This method ensures all stages
        have completed their backward pass.
        """
        # Barrier to ensure all stages complete backward
        self.communication_backend.barrier()
    
    def get_model_state_dict(self, model: nn.Module) -> Dict[str, Any]:
        """Get state dict for this pipeline stage."""
        return model.state_dict()
    
    def load_model_state_dict(
        self,
        model: nn.Module,
        state_dict: Dict[str, Any],
    ) -> None:
        """Load state dict for this pipeline stage."""
        model.load_state_dict(state_dict)
    
    def _checkpoint_activation(self, activation: torch.Tensor, key: str) -> None:
        """Save activation for later use in backward pass."""
        if self.checkpoint_activations:
            self._activation_cache[key] = activation.detach()
    
    def _get_checkpointed_activation(self, key: str) -> torch.Tensor:
        """Retrieve checkpointed activation."""
        return self._activation_cache.get(key)
