"""NCCL backend for GPU-to-GPU communication."""

import torch
import torch.distributed as dist
from typing import Optional
import logging
import os

from ddlf.communication.base import CommunicationBackend

logger = logging.getLogger(__name__)


class NCCLBackend(CommunicationBackend):
    """
    NCCL (NVIDIA Collective Communications Library) backend.
    
    NCCL is optimized for GPU-to-GPU communication and provides
    high-performance collective operations on NVIDIA GPUs. It's the
    recommended backend for multi-GPU training.
    
    Features:
    - Optimized for NVIDIA GPUs
    - Supports Ring-AllReduce algorithm
    - Low latency, high bandwidth
    - Automatic topology detection
    """
    
    def __init__(
        self,
        rank: int,
        world_size: int,
        init_method: str = "env://",
        timeout: int = 1800,
        backend: str = "nccl",
    ):
        """
        Initialize NCCL backend.
        
        Args:
            rank: Process rank
            world_size: Total number of processes
            init_method: Initialization method
            timeout: Communication timeout
            backend: Backend name (should be 'nccl')
        """
        super().__init__(rank, world_size, init_method, timeout)
        self.backend = backend
        self._process_group = None
    
    def initialize(self) -> None:
        """Initialize NCCL process group."""
        if self._initialized:
            logger.warning("NCCL backend already initialized")
            return
        
        # Set environment variables if not already set
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = "localhost"
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = "29500"
        
        # Initialize process group
        try:
            dist.init_process_group(
                backend=self.backend,
                init_method=self.init_method,
                rank=self.rank,
                world_size=self.world_size,
                timeout=torch.distributed.default_pg_timeout,
            )
            self._process_group = dist.group.WORLD
            self._initialized = True
            logger.info(
                f"Rank {self.rank}: NCCL backend initialized "
                f"(world_size={self.world_size})"
            )
        except Exception as e:
            logger.error(f"Failed to initialize NCCL backend: {e}")
            raise
    
    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: str = "sum",
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """AllReduce using NCCL backend."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        reduce_op = self._get_reduce_op(op)
        return dist.all_reduce(
            tensor,
            op=reduce_op,
            group=self._process_group,
            async_op=async_op,
        )
    
    def reduce(
        self,
        tensor: torch.Tensor,
        dst: int,
        op: str = "sum",
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """Reduce to destination rank."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        reduce_op = self._get_reduce_op(op)
        return dist.reduce(
            tensor,
            dst=dst,
            op=reduce_op,
            group=self._process_group,
            async_op=async_op,
        )
    
    def broadcast(
        self,
        tensor: torch.Tensor,
        src: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """Broadcast from source rank."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        return dist.broadcast(
            tensor,
            src=src,
            group=self._process_group,
            async_op=async_op,
        )
    
    def all_gather(
        self,
        tensor_list: list,
        tensor: torch.Tensor,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """AllGather tensors from all processes."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        return dist.all_gather(
            tensor_list,
            tensor,
            group=self._process_group,
            async_op=async_op,
        )
    
    def gather(
        self,
        tensor: torch.Tensor,
        gather_list: Optional[list],
        dst: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """Gather tensors to destination rank."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        return dist.gather(
            tensor,
            gather_list,
            dst=dst,
            group=self._process_group,
            async_op=async_op,
        )
    
    def scatter(
        self,
        tensor: torch.Tensor,
        scatter_list: Optional[list],
        src: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """Scatter tensors from source rank."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        return dist.scatter(
            tensor,
            scatter_list,
            src=src,
            group=self._process_group,
            async_op=async_op,
        )
    
    def barrier(self) -> None:
        """Synchronize all processes."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        dist.barrier(group=self._process_group)
    
    def send(
        self,
        tensor: torch.Tensor,
        dst: int,
        tag: int = 0,
    ) -> None:
        """Send tensor to destination."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        dist.send(tensor, dst=dst, group=self._process_group, tag=tag)
    
    def recv(
        self,
        tensor: torch.Tensor,
        src: Optional[int] = None,
        tag: int = 0,
    ) -> None:
        """Receive tensor from source."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        dist.recv(tensor, src=src, group=self._process_group, tag=tag)
    
    def _get_reduce_op(self, op: str):
        """Convert string op to dist.ReduceOp."""
        op_map = {
            "sum": dist.ReduceOp.SUM,
            "mean": dist.ReduceOp.SUM,  # Mean requires division after
            "max": dist.ReduceOp.MAX,
            "min": dist.ReduceOp.MIN,
            "product": dist.ReduceOp.PRODUCT,
        }
        if op not in op_map:
            raise ValueError(f"Unsupported reduce operation: {op}")
        return op_map[op]
