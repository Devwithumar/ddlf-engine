"""ZeroMQ backend for custom communication."""

import torch
import numpy as np
from typing import Optional, List
import logging
import threading
import time
import socket

try:
    import zmq
    ZMQ_AVAILABLE = True
except ImportError:
    ZMQ_AVAILABLE = False
    zmq = None

from ddlf.communication.base import CommunicationBackend

logger = logging.getLogger(__name__)


class ZeroMQBackend(CommunicationBackend):
    """
    ZeroMQ-based communication backend.
    
    A custom implementation using ZeroMQ for distributed communication.
    This provides more control over the communication protocol and can
    be useful for custom topologies or when PyTorch distributed is not
    available.
    
    Features:
    - Custom communication protocol
    - Support for various ZeroMQ patterns
    - Can work without PyTorch distributed
    - Flexible topology configuration
    """
    
    def __init__(
        self,
        rank: int,
        world_size: int,
        init_method: str = "tcp://localhost:29500",
        timeout: int = 1800,
    ):
        """Initialize ZeroMQ backend."""
        super().__init__(rank, world_size, init_method, timeout)
        
        if not ZMQ_AVAILABLE:
            raise ImportError(
                "ZeroMQ not available. Install with: pip install pyzmq"
            )
        
        self.context = None
        self.sockets = {}  # Dictionary of sockets for different operations
        self._lock = threading.Lock()
        self._parse_init_method()
    
    def _parse_init_method(self) -> None:
        """Parse initialization method to extract address and port."""
        if self.init_method.startswith("tcp://"):
            parts = self.init_method.replace("tcp://", "").split(":")
            self.master_addr = parts[0] if len(parts) > 0 else "localhost"
            self.master_port = int(parts[1]) if len(parts) > 1 else 29500
        else:
            self.master_addr = "localhost"
            self.master_port = 29500
    
    def initialize(self) -> None:
        """Initialize ZeroMQ context and sockets."""
        if self._initialized:
            logger.warning("ZeroMQ backend already initialized")
            return
        
        try:
            self.context = zmq.Context()
            
            # Create sockets for different operations
            # PUSH-PULL for one-to-many communication
            # REQ-REP for request-reply patterns
            # PUB-SUB for broadcast
            
            # AllReduce socket (PUSH-PULL pattern)
            self.sockets["allreduce"] = self.context.socket(zmq.PUSH)
            self.sockets["allreduce"].bind(f"tcp://*:{self.master_port + self.rank}")
            
            # Broadcast socket (PUB-SUB pattern)
            if self.rank == 0:
                self.sockets["broadcast"] = self.context.socket(zmq.PUB)
                self.sockets["broadcast"].bind(f"tcp://*:{self.master_port + 1000}")
            else:
                self.sockets["broadcast"] = self.context.socket(zmq.SUB)
                self.sockets["broadcast"].connect(
                    f"tcp://{self.master_addr}:{self.master_port + 1000}"
                )
                self.sockets["broadcast"].setsockopt(zmq.SUBSCRIBE, b"")
            
            # Connect to other ranks for AllReduce
            for other_rank in range(self.world_size):
                if other_rank != self.rank:
                    pull_socket = self.context.socket(zmq.PULL)
                    pull_socket.connect(
                        f"tcp://{self.master_addr}:{self.master_port + other_rank}"
                    )
                    self.sockets[f"pull_{other_rank}"] = pull_socket
            
            self._initialized = True
            logger.info(
                f"Rank {self.rank}: ZeroMQ backend initialized "
                f"(world_size={self.world_size})"
            )
        except Exception as e:
            logger.error(f"Failed to initialize ZeroMQ backend: {e}")
            raise
    
    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: str = "sum",
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """
        AllReduce using ZeroMQ.
        
        Implements a simple ring AllReduce algorithm:
        1. Each rank sends its tensor to the next rank
        2. Each rank accumulates values as they pass through
        3. After (world_size - 1) steps, all ranks have the sum
        4. Broadcast the result back
        """
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        if async_op:
            # For async, we'd need to return a Work object
            # For simplicity, we'll do sync here
            logger.warning("Async AllReduce not fully supported, using sync")
        
        # Convert tensor to numpy for serialization
        data = tensor.cpu().numpy()
        shape = data.shape
        dtype = data.dtype
        
        # Ring AllReduce implementation
        result = data.copy()
        
        # Forward pass: accumulate values
        for step in range(self.world_size - 1):
            # Send to next rank
            next_rank = (self.rank + 1) % self.world_size
            self.sockets["allreduce"].send_pyobj({
                "data": result,
                "step": step,
                "rank": self.rank,
            })
            
            # Receive from previous rank
            prev_rank = (self.rank - 1) % self.world_size
            msg = self.sockets[f"pull_{prev_rank}"].recv_pyobj()
            
            if op == "sum":
                result = result + msg["data"]
            elif op == "mean":
                result = result + msg["data"]
            elif op == "max":
                result = np.maximum(result, msg["data"])
            elif op == "min":
                result = np.minimum(result, msg["data"])
            elif op == "product":
                result = result * msg["data"]
        
        # Backward pass: broadcast result
        if self.rank == 0:
            # Rank 0 sends to all
            for other_rank in range(1, self.world_size):
                self.sockets["allreduce"].send_pyobj({
                    "data": result,
                    "step": "broadcast",
                })
        else:
            # Other ranks receive
            msg = self.sockets[f"pull_0"].recv_pyobj()
            if msg.get("step") == "broadcast":
                result = msg["data"]
        
        # Apply mean division if needed
        if op == "mean":
            result = result / self.world_size
        
        # Update tensor
        tensor.copy_(torch.from_numpy(result).to(tensor.device))
        
        return None
    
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
        
        # Simple implementation: send to destination
        if self.rank == dst:
            # Destination receives from all
            result = tensor.cpu().numpy().copy()
            for other_rank in range(self.world_size):
                if other_rank != dst:
                    msg = self.sockets[f"pull_{other_rank}"].recv_pyobj()
                    if op == "sum":
                        result = result + msg["data"]
                    elif op == "max":
                        result = np.maximum(result, msg["data"])
                    elif op == "min":
                        result = np.minimum(result, msg["data"])
            tensor.copy_(torch.from_numpy(result).to(tensor.device))
        else:
            # Others send to destination
            data = tensor.cpu().numpy()
            self.sockets["allreduce"].send_pyobj({
                "data": data,
                "dst": dst,
                "op": op,
            })
        
        return None
    
    def broadcast(
        self,
        tensor: torch.Tensor,
        src: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """Broadcast from source rank."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        if self.rank == src:
            # Source broadcasts
            data = tensor.cpu().numpy()
            self.sockets["broadcast"].send_pyobj({
                "data": data,
                "shape": tensor.shape,
                "dtype": str(tensor.dtype),
            })
        else:
            # Others receive
            msg = self.sockets["broadcast"].recv_pyobj()
            tensor.copy_(torch.from_numpy(msg["data"]).to(tensor.device))
        
        return None
    
    def all_gather(
        self,
        tensor_list: List[torch.Tensor],
        tensor: torch.Tensor,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """AllGather tensors from all processes."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        # Send local tensor to all others
        data = tensor.cpu().numpy()
        for other_rank in range(self.world_size):
            if other_rank != self.rank:
                self.sockets["allreduce"].send_pyobj({
                    "data": data,
                    "rank": self.rank,
                    "op": "all_gather",
                })
        
        # Receive from all others
        gathered = {}
        gathered[self.rank] = data
        for _ in range(self.world_size - 1):
            msg = self.sockets[f"pull_{(self.rank + 1) % self.world_size}"].recv_pyobj()
            if msg.get("op") == "all_gather":
                gathered[msg["rank"]] = msg["data"]
        
        # Fill tensor_list
        for i, rank in enumerate(sorted(gathered.keys())):
            tensor_list[i].copy_(
                torch.from_numpy(gathered[rank]).to(tensor_list[i].device)
            )
        
        return None
    
    def gather(
        self,
        tensor: torch.Tensor,
        gather_list: Optional[List[torch.Tensor]],
        dst: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """Gather tensors to destination rank."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        # Similar to all_gather but only destination receives
        if self.rank == dst and gather_list is not None:
            data = tensor.cpu().numpy()
            gather_list[self.rank].copy_(tensor)
            
            for other_rank in range(self.world_size):
                if other_rank != dst:
                    msg = self.sockets[f"pull_{other_rank}"].recv_pyobj()
                    if msg.get("op") == "gather":
                        gather_list[msg["rank"]].copy_(
                            torch.from_numpy(msg["data"]).to(gather_list[msg["rank"]].device)
                        )
        else:
            data = tensor.cpu().numpy()
            self.sockets["allreduce"].send_pyobj({
                "data": data,
                "rank": self.rank,
                "op": "gather",
                "dst": dst,
            })
        
        return None
    
    def scatter(
        self,
        tensor: torch.Tensor,
        scatter_list: Optional[List[torch.Tensor]],
        src: int,
        async_op: bool = False,
    ) -> Optional[torch.distributed.Work]:
        """Scatter tensors from source rank."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        if self.rank == src and scatter_list is not None:
            # Source scatters
            for i, other_rank in enumerate(range(self.world_size)):
                if other_rank != src:
                    data = scatter_list[i].cpu().numpy()
                    self.sockets["allreduce"].send_pyobj({
                        "data": data,
                        "rank": other_rank,
                        "op": "scatter",
                    })
                else:
                    tensor.copy_(scatter_list[i])
        else:
            # Others receive
            msg = self.sockets[f"pull_{src}"].recv_pyobj()
            if msg.get("op") == "scatter" and msg.get("rank") == self.rank:
                tensor.copy_(torch.from_numpy(msg["data"]).to(tensor.device))
        
        return None
    
    def barrier(self) -> None:
        """Synchronize all processes."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        # Simple barrier: all ranks send and receive
        for other_rank in range(self.world_size):
            if other_rank != self.rank:
                self.sockets["allreduce"].send_pyobj({
                    "op": "barrier",
                    "rank": self.rank,
                })
        
        # Wait for all others
        for _ in range(self.world_size - 1):
            msg = self.sockets[f"pull_{(self.rank + 1) % self.world_size}"].recv_pyobj()
            if msg.get("op") == "barrier":
                continue
    
    def send(
        self,
        tensor: torch.Tensor,
        dst: int,
        tag: int = 0,
    ) -> None:
        """Send tensor to destination."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        data = tensor.cpu().numpy()
        self.sockets["allreduce"].send_pyobj({
            "data": data,
            "dst": dst,
            "tag": tag,
            "op": "send",
        })
    
    def recv(
        self,
        tensor: torch.Tensor,
        src: Optional[int] = None,
        tag: int = 0,
    ) -> None:
        """Receive tensor from source."""
        if not self._initialized:
            raise RuntimeError("Backend not initialized")
        
        # Receive from any socket
        if src is not None:
            msg = self.sockets[f"pull_{src}"].recv_pyobj()
        else:
            # Receive from any source
            for other_rank in range(self.world_size):
                if other_rank != self.rank:
                    try:
                        msg = self.sockets[f"pull_{other_rank}"].recv_pyobj(zmq.NOBLOCK)
                        if msg.get("op") == "send" and msg.get("tag") == tag:
                            break
                    except zmq.Again:
                        continue
        
        if msg.get("op") == "send" and msg.get("tag") == tag:
            tensor.copy_(torch.from_numpy(msg["data"]).to(tensor.device))
    
    def cleanup(self) -> None:
        """Clean up ZeroMQ resources."""
        if self._initialized:
            try:
                for socket in self.sockets.values():
                    socket.close()
                if self.context:
                    self.context.term()
                self._initialized = False
                logger.info(f"Rank {self.rank}: ZeroMQ backend cleaned up")
            except Exception as e:
                logger.warning(f"Error during ZeroMQ cleanup: {e}")
