"""Base communication backend interface."""

from abc import ABC, abstractmethod
from typing import List, Optional, Any
import torch
import logging

logger = logging.getLogger(__name__)


class CommunicationBackend(ABC):
    """
    Abstract base class for communication backends.
    
    This defines the interface for all communication backends used in
    distributed training. Each backend must implement collective operations
    like all_reduce, broadcast, all_gather, etc.
    """
    
    def __init__(
        self,
        rank: int,
        world_size: int,
        init_method: str = "env://",
        timeout: int = 1800,
    ):
        """
        Initialize communication backend.
        
        Args:
            rank: Process rank in the distributed group
            world_size: Total number of processes
            init_method: Initialization method (env://, tcp://, file://)
            timeout: Communication timeout in seconds
        """
        self.rank = rank
        self.world_size = world_size
        self.init_method = init_method
        self.timeout = timeout
        self._initialized = False
    
    @abstractmethod
    def initialize(self) -> None:
        """Initialize the communication backend."""
        pass
    
    @abstractmethod
    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: str = "sum",
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """
        AllReduce operation: sum all tensors across all processes.
        
        Args:
            tensor: Tensor to reduce (modified in-place)
            op: Reduction operation (sum, mean, max, min, product)
            async_op: If True, return a Work object for async operation
        
        Returns:
            Work object if async_op=True, None otherwise
        """
        pass
    
    @abstractmethod
    def reduce(
        self,
        tensor: torch.Tensor,
        dst: int,
        op: str = "sum",
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """
        Reduce operation: reduce tensors to a destination rank.
        
        Args:
            tensor: Tensor to reduce (modified in-place)
            dst: Destination rank
            op: Reduction operation
            async_op: If True, return a Work object
        
        Returns:
            Work object if async_op=True, None otherwise
        """
        pass
    
    @abstractmethod
    def broadcast(
        self,
        tensor: torch.Tensor,
        src: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """
        Broadcast operation: send tensor from src to all processes.
        
        Args:
            tensor: Tensor to broadcast (modified in-place)
            src: Source rank
            async_op: If True, return a Work object
        
        Returns:
            Work object if async_op=True, None otherwise
        """
        pass
    
    @abstractmethod
    def all_gather(
        self,
        tensor_list: List[torch.Tensor],
        tensor: torch.Tensor,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """
        AllGather operation: gather tensors from all processes.
        
        Args:
            tensor_list: List of tensors to store gathered results
            tensor: Local tensor to gather
            async_op: If True, return a Work object
        
        Returns:
            Work object if async_op=True, None otherwise
        """
        pass
    
    @abstractmethod
    def gather(
        self,
        tensor: torch.Tensor,
        gather_list: Optional[List[torch.Tensor]],
        dst: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """
        Gather operation: gather tensors from all processes to dst.
        
        Args:
            tensor: Local tensor to gather
            gather_list: List to store gathered tensors (only on dst)
            dst: Destination rank
            async_op: If True, return a Work object
        
        Returns:
            Work object if async_op=True, None otherwise
        """
        pass
    
    @abstractmethod
    def scatter(
        self,
        tensor: torch.Tensor,
        scatter_list: Optional[List[torch.Tensor]],
        src: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """
        Scatter operation: scatter tensors from src to all processes.
        
        Args:
            tensor: Tensor to receive scattered data
            scatter_list: List of tensors to scatter (only on src)
            src: Source rank
            async_op: If True, return a Work object
        
        Returns:
            Work object if async_op=True, None otherwise
        """
        pass
    
    @abstractmethod
    def barrier(self) -> None:
        """Synchronize all processes (barrier operation)."""
        pass
    
    @abstractmethod
    def send(
        self,
        tensor: torch.Tensor,
        dst: int,
        tag: int = 0,
    ) -> None:
        """
        Send tensor to destination rank.
        
        Args:
            tensor: Tensor to send
            dst: Destination rank
            tag: Message tag
        """
        pass
    
    @abstractmethod
    def recv(
        self,
        tensor: torch.Tensor,
        src: Optional[int] = None,
        tag: int = 0,
    ) -> None:
        """
        Receive tensor from source rank.
        
        Args:
            tensor: Tensor to receive into
            src: Source rank (None for any source)
            tag: Message tag
        """
        pass
    
    def cleanup(self) -> None:
        """Clean up communication resources."""
        if self._initialized:
            try:
                torch.distributed.destroy_process_group()
                self._initialized = False
                logger.info(f"Rank {self.rank}: Communication backend cleaned up")
            except Exception as e:
                logger.warning(f"Error during cleanup: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()
