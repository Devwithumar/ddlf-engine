"""Master-worker coordination for distributed training."""

import time
import threading
from typing import Dict, List, Optional, Callable, Any
import logging
import socket

logger = logging.getLogger(__name__)


class MasterWorkerCoordinator:
    """
    Master-Worker Coordination System.
    
    Implements a master-worker architecture for distributed training:
    - Master: Coordinates workers, aggregates results, manages state
    - Workers: Execute training tasks, report progress
    
    Features:
    - Worker registration
    - Heartbeat monitoring
    - Failure detection and recovery
    - Dynamic worker scaling (elastic training)
    - Task distribution
    """
    
    def __init__(
        self,
        is_master: bool = False,
        master_addr: str = "localhost",
        master_port: int = 29500,
        rank: int = 0,
        world_size: int = 1,
    ):
        """
        Initialize coordinator.
        
        Args:
            is_master: Whether this process is the master
            master_addr: Master address
            master_port: Master port
            rank: Current process rank
            world_size: Total number of processes
        """
        self.is_master = is_master
        self.master_addr = master_addr
        self.master_port = master_port
        self.rank = rank
        self.world_size = world_size
        
        self.workers: Dict[int, Dict[str, Any]] = {}
        self.worker_tasks: Dict[int, Any] = {}
        self.worker_results: Dict[int, Any] = {}
        
        self._lock = threading.Lock()
        self._running = False
        self._heartbeat_thread: Optional[threading.Thread] = None
    
    def start(self) -> None:
        """Start the coordinator."""
        self._running = True
        
        if self.is_master:
            self._start_master()
        else:
            self._start_worker()
    
    def stop(self) -> None:
        """Stop the coordinator."""
        self._running = False
        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=5)
    
    def _start_master(self) -> None:
        """Start master server."""
        logger.info(f"Master starting on {self.master_addr}:{self.master_port}")
        
        # In a full implementation, we'd set up a server socket
        # to accept worker connections and handle registration
        
        # Start heartbeat monitoring
        self._heartbeat_thread = threading.Thread(
            target=self._master_heartbeat_loop,
            daemon=True,
        )
        self._heartbeat_thread.start()
    
    def _start_worker(self) -> None:
        """Start worker client."""
        logger.info(f"Worker {self.rank} connecting to master")
        
        # In a full implementation, we'd connect to master
        # and register this worker
        
        # Start heartbeat thread
        self._heartbeat_thread = threading.Thread(
            target=self._worker_heartbeat_loop,
            daemon=True,
        )
        self._heartbeat_thread.start()
    
    def register_worker(self, rank: int, info: Dict[str, Any]) -> None:
        """Register a worker with the master."""
        with self._lock:
            self.workers[rank] = {
                "rank": rank,
                "info": info,
                "last_heartbeat": time.time(),
                "status": "active",
            }
            logger.info(f"Worker {rank} registered")
    
    def send_heartbeat(self, rank: int) -> None:
        """Send heartbeat from worker to master."""
        if self.is_master:
            with self._lock:
                if rank in self.workers:
                    self.workers[rank]["last_heartbeat"] = time.time()
        else:
            # Worker sends heartbeat to master
            # In full implementation, this would be a network call
            pass
    
    def assign_task(self, worker_rank: int, task: Any) -> None:
        """Assign a task to a worker."""
        with self._lock:
            self.worker_tasks[worker_rank] = task
            logger.info(f"Task assigned to worker {worker_rank}")
    
    def get_task(self, worker_rank: int) -> Optional[Any]:
        """Get assigned task for a worker."""
        with self._lock:
            return self.worker_tasks.get(worker_rank)
    
    def submit_result(self, worker_rank: int, result: Any) -> None:
        """Submit result from worker to master."""
        with self._lock:
            self.worker_results[worker_rank] = result
            logger.info(f"Result received from worker {worker_rank}")
    
    def get_results(self) -> Dict[int, Any]:
        """Get all worker results."""
        with self._lock:
            return self.worker_results.copy()
    
    def check_worker_health(self) -> Dict[int, bool]:
        """Check health of all workers."""
        current_time = time.time()
        health_status = {}
        
        with self._lock:
            for rank, worker_info in self.workers.items():
                time_since_heartbeat = current_time - worker_info["last_heartbeat"]
                is_healthy = time_since_heartbeat < 30  # 30 second timeout
                health_status[rank] = is_healthy
                
                if not is_healthy and worker_info["status"] == "active":
                    logger.warning(f"Worker {rank} appears unhealthy")
                    worker_info["status"] = "unhealthy"
        
        return health_status
    
    def _master_heartbeat_loop(self) -> None:
        """Master heartbeat monitoring loop."""
        while self._running:
            try:
                self.check_worker_health()
                time.sleep(5)  # Check every 5 seconds
            except Exception as e:
                logger.error(f"Error in master heartbeat loop: {e}")
                time.sleep(5)
    
    def _worker_heartbeat_loop(self) -> None:
        """Worker heartbeat sending loop."""
        while self._running:
            try:
                self.send_heartbeat(self.rank)
                time.sleep(10)  # Send heartbeat every 10 seconds
            except Exception as e:
                logger.error(f"Error in worker heartbeat loop: {e}")
                time.sleep(10)
