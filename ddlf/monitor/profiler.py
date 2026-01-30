"""Performance profiling utilities."""

import time
import torch
from typing import Dict, List, Optional
import logging
from contextlib import contextmanager
from collections import defaultdict

logger = logging.getLogger(__name__)


class Profiler:
    """
    Performance profiler for distributed training.
    
    Features:
    - Timing of operations
    - GPU utilization tracking
    - Communication overhead measurement
    - Memory usage tracking
    - Bottleneck identification
    """
    
    def __init__(self, enabled: bool = True):
        """
        Initialize profiler.
        
        Args:
            enabled: Whether profiling is enabled
        """
        self.enabled = enabled
        self.timings: Dict[str, List[float]] = defaultdict(list)
        self.counts: Dict[str, int] = defaultdict(int)
        self.memory_usage: Dict[str, List[float]] = defaultdict(list)
    
    @contextmanager
    def profile(self, name: str):
        """
        Context manager for profiling a code block.
        
        Usage:
            with profiler.profile("forward_pass"):
                output = model(input)
        """
        if not self.enabled:
            yield
            return
        
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        try:
            yield
        finally:
            end_time = time.time()
            end_memory = self._get_memory_usage()
            
            duration = end_time - start_time
            memory_delta = end_memory - start_memory
            
            self.timings[name].append(duration)
            self.counts[name] += 1
            self.memory_usage[name].append(memory_delta)
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024**2
        return 0.0
    
    def get_timing_stats(self, name: str) -> Dict[str, float]:
        """
        Get timing statistics for an operation.
        
        Args:
            name: Operation name
        
        Returns:
            Dictionary with mean, min, max, total, count
        """
        if name not in self.timings or not self.timings[name]:
            return {}
        
        times = self.timings[name]
        return {
            "mean": sum(times) / len(times),
            "min": min(times),
            "max": max(times),
            "total": sum(times),
            "count": len(times),
        }
    
    def get_all_timings(self) -> Dict[str, Dict[str, float]]:
        """Get timing statistics for all operations."""
        return {
            name: self.get_timing_stats(name)
            for name in self.timings.keys()
        }
    
    def identify_bottlenecks(self, threshold: float = 0.1) -> List[str]:
        """
        Identify operations that take more than threshold fraction of total time.
        
        Args:
            threshold: Fraction threshold (0.0 to 1.0)
        
        Returns:
            List of bottleneck operation names
        """
        all_timings = self.get_all_timings()
        if not all_timings:
            return []
        
        total_time = sum(stats["total"] for stats in all_timings.values())
        if total_time == 0:
            return []
        
        bottlenecks = []
        for name, stats in all_timings.items():
            fraction = stats["total"] / total_time
            if fraction > threshold:
                bottlenecks.append((name, fraction))
        
        # Sort by fraction (descending)
        bottlenecks.sort(key=lambda x: x[1], reverse=True)
        return [name for name, _ in bottlenecks]
    
    def reset(self) -> None:
        """Reset all profiling data."""
        self.timings.clear()
        self.counts.clear()
        self.memory_usage.clear()
    
    def print_summary(self) -> None:
        """Print profiling summary."""
        if not self.enabled:
            return
        
        print("\n=== Profiling Summary ===")
        all_timings = self.get_all_timings()
        
        if not all_timings:
            print("No profiling data collected")
            return
        
        total_time = sum(stats["total"] for stats in all_timings.values())
        
        print(f"\nTotal time: {total_time:.2f}s")
        print("\nOperation timings:")
        for name, stats in sorted(all_timings.items(), key=lambda x: x[1]["total"], reverse=True):
            fraction = stats["total"] / total_time * 100
            print(
                f"  {name:30s} "
                f"mean={stats['mean']:.4f}s "
                f"total={stats['total']:.2f}s "
                f"({fraction:.1f}%) "
                f"count={stats['count']}"
            )
        
        bottlenecks = self.identify_bottlenecks()
        if bottlenecks:
            print(f"\nBottlenecks (>10% of total time):")
            for name in bottlenecks:
                stats = all_timings[name]
                fraction = stats["total"] / total_time * 100
                print(f"  {name}: {fraction:.1f}%")
