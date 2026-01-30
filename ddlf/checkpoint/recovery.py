"""Recovery and fault tolerance utilities."""
import time
import logging
from typing import Dict, Optional, Callable
import threading
from typing import Any, Dict, Optional 

logger = logging.getLogger(__name__)


class RecoveryManager:
    """
    Manages recovery from failures in distributed training.
    
    Features:
    - Automatic recovery from worker failures
    - Heartbeat monitoring
    - Straggler detection
    - Retry logic with exponential backoff
    - Graceful shutdown handling
    """
    
    def __init__(
        self,
        heartbeat_interval: int = 10,
        heartbeat_timeout: int = 30,
        max_retries: int = 3,
        retry_backoff: float = 2.0,
        straggler_detection: bool = True,
        straggler_threshold: float = 2.0,
    ):
        """
        Initialize recovery manager.
        
        Args:
            heartbeat_interval: Seconds between heartbeats
            heartbeat_timeout: Seconds before considering worker dead
            max_retries: Maximum retry attempts
            retry_backoff: Exponential backoff multiplier
            straggler_detection: Whether to detect slow workers
            straggler_threshold: Multiple of average time to consider straggler
        """
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_timeout = heartbeat_timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.straggler_detection = straggler_detection
        self.straggler_threshold = straggler_threshold
        
        self.worker_heartbeats: Dict[int, float] = {}
        self.worker_status: Dict[int, bool] = {}
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._running = False
    
    def start_monitoring(self, rank: int, world_size: int) -> None:
        """Start heartbeat monitoring."""
        self.rank = rank
        self.world_size = world_size
        self._running = True
        
        # Initialize worker status
        for i in range(world_size):
            self.worker_status[i] = True
            self.worker_heartbeats[i] = time.time()
        
        # Start heartbeat thread
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
        )
        self._heartbeat_thread.start()
        logger.info("Recovery manager started monitoring")
    
    def stop_monitoring(self) -> None:
        """Stop heartbeat monitoring."""
        self._running = False
        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=5)
        logger.info("Recovery manager stopped monitoring")
    
    def send_heartbeat(self, rank: int) -> None:
        """Send heartbeat from a worker."""
        self.worker_heartbeats[rank] = time.time()
        self.worker_status[rank] = True
    
    def check_worker_health(self) -> Dict[int, bool]:
        """Check health of all workers."""
        current_time = time.time()
        failed_workers = []
        
        for rank, last_heartbeat in self.worker_heartbeats.items():
            time_since_heartbeat = current_time - last_heartbeat
            if time_since_heartbeat > self.heartbeat_timeout:
                if self.worker_status.get(rank, True):
                    logger.warning(f"Worker {rank} appears to have failed")
                    self.worker_status[rank] = False
                    failed_workers.append(rank)
        
        return self.worker_status
    
    def retry_with_backoff(
        self,
        func: Callable,
        *args,
        **kwargs,
    ) -> Any:
        """
        Execute function with retry and exponential backoff.
        
        Args:
            func: Function to execute
            *args: Function arguments
            **kwargs: Function keyword arguments
        
        Returns:
            Function result
        
        Raises:
            Exception: If all retries fail
        """
        last_exception = None
        wait_time = 1.0
        
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    logger.warning(
                        f"Attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {wait_time:.2f}s..."
                    )
                    time.sleep(wait_time)
                    wait_time *= self.retry_backoff
                else:
                    logger.error(f"All {self.max_retries} attempts failed")
        
        raise last_exception
    
    def detect_stragglers(self, worker_times: Dict[int, float]) -> list:
        """
        Detect straggler workers (slow nodes).
        
        Args:
            worker_times: Dictionary mapping rank to computation time
        
        Returns:
            List of straggler ranks
        """
        if not self.straggler_detection or not worker_times:
            return []
        
        times = list(worker_times.values())
        avg_time = sum(times) / len(times)
        threshold = avg_time * self.straggler_threshold
        
        stragglers = [
            rank for rank, time in worker_times.items()
            if time > threshold
        ]
        
        if stragglers:
            logger.warning(f"Detected stragglers: {stragglers}")
        
        return stragglers
    
    def _heartbeat_loop(self) -> None:
        """Heartbeat monitoring loop."""
        while self._running:
            try:
                # Send own heartbeat
                self.send_heartbeat(self.rank)
                
                # Check other workers
                self.check_worker_health()
                
                time.sleep(self.heartbeat_interval)
            except Exception as e:
                logger.error(f"Error in heartbeat loop: {e}")
                time.sleep(self.heartbeat_interval)
