"""Ring-AllReduce algorithm implementation."""

import torch
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class RingAllReduce:
    """
    Ring-AllReduce Algorithm Implementation.
    
    Ring-AllReduce is a bandwidth-optimal algorithm for gradient
    synchronization that minimizes communication overhead.
    
    Algorithm:
    1. Arrange processes in a ring topology
    2. Scatter-Reduce phase: Each process sends its chunk to the next
       and receives from the previous, accumulating values
    3. AllGather phase: Each process broadcasts its final chunk
    
    Communication complexity: O(N) where N is the number of parameters
    Bandwidth: Optimal (uses full bandwidth of each link)
    """
    
    def __init__(
        self,
        rank: int,
        world_size: int,
        communication_backend,
    ):
        """
        Initialize Ring-AllReduce.
        
        Args:
            rank: Current process rank
            world_size: Total number of processes
            communication_backend: Backend for communication
        """
        self.rank = rank
        self.world_size = world_size
        self.communication_backend = communication_backend
    
    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: str = "sum",
    ) -> None:
        """
        Perform Ring-AllReduce on a tensor.
        
        Args:
            tensor: Tensor to reduce (modified in-place)
            op: Reduction operation (sum, mean, max, min)
        """
        # Split tensor into chunks for ring communication
        chunk_size = tensor.numel() // self.world_size
        remainder = tensor.numel() % self.world_size
        
        # Calculate chunk boundaries
        chunks = []
        start = 0
        for i in range(self.world_size):
            size = chunk_size + (1 if i < remainder else 0)
            end = start + size
            chunks.append((start, end))
            start = end
        
        # Flatten tensor for easier chunking
        flat_tensor = tensor.flatten()
        
        # Scatter-Reduce phase
        self._scatter_reduce(flat_tensor, chunks, op)
        
        # AllGather phase
        self._all_gather(flat_tensor, chunks)
        
        # Apply mean division if needed
        if op == "mean":
            tensor.div_(self.world_size)
    
    def _scatter_reduce(
        self,
        flat_tensor: torch.Tensor,
        chunks: List[tuple],
        op: str,
    ) -> None:
        """
        Scatter-Reduce phase of Ring-AllReduce.
        
        Each process sends its chunk to the next rank and receives
        from the previous rank, accumulating values.
        """
        next_rank = (self.rank + 1) % self.world_size
        prev_rank = (self.rank - 1) % self.world_size
        
        # Get this rank's chunk
        start, end = chunks[self.rank]
        my_chunk = flat_tensor[start:end].clone()
        
        # Perform (world_size - 1) communication steps
        for step in range(self.world_size - 1):
            # Send chunk to next rank
            send_chunk = my_chunk.clone()
            self.communication_backend.send(send_chunk, dst=next_rank, tag=step)
            
            # Receive chunk from previous rank
            recv_chunk = torch.zeros_like(my_chunk)
            self.communication_backend.recv(recv_chunk, src=prev_rank, tag=step)
            
            # Accumulate based on operation
            if op == "sum" or op == "mean":
                my_chunk.add_(recv_chunk)
            elif op == "max":
                my_chunk = torch.maximum(my_chunk, recv_chunk)
            elif op == "min":
                my_chunk = torch.minimum(my_chunk, recv_chunk)
            elif op == "product":
                my_chunk.mul_(recv_chunk)
        
        # Write back accumulated chunk
        flat_tensor[start:end] = my_chunk
    
    def _all_gather(
        self,
        flat_tensor: torch.Tensor,
        chunks: List[tuple],
    ) -> None:
        """
        AllGather phase of Ring-AllReduce.
        
        Each process broadcasts its final chunk to all other processes.
        """
        next_rank = (self.rank + 1) % self.world_size
        prev_rank = (self.rank - 1) % self.world_size
        
        # Get this rank's chunk
        start, end = chunks[self.rank]
        my_chunk = flat_tensor[start:end].clone()
        
        # Perform (world_size - 1) communication steps
        for step in range(self.world_size - 1):
            # Send chunk to next rank
            send_chunk = my_chunk.clone()
            self.communication_backend.send(
                send_chunk,
                dst=next_rank,
                tag=1000 + step,  # Different tag for allgather phase
            )
            
            # Receive chunk from previous rank
            recv_rank = (self.rank - step - 1) % self.world_size
            recv_start, recv_end = chunks[recv_rank]
            recv_chunk = torch.zeros(recv_end - recv_start, dtype=flat_tensor.dtype)
            self.communication_backend.recv(
                recv_chunk,
                src=prev_rank,
                tag=1000 + step,
            )
            
            # Write received chunk
            flat_tensor[recv_start:recv_end] = recv_chunk
            
            # Update my_chunk for next iteration
            next_recv_rank = (self.rank - step - 2) % self.world_size
            if next_recv_rank >= 0:
                next_start, next_end = chunks[next_recv_rank]
                my_chunk = flat_tensor[next_start:next_end].clone()
