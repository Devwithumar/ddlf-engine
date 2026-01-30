"""Distributed data sampler implementation."""

import torch
from torch.utils.data import Sampler
from typing import List, Optional, Iterator
import logging

logger = logging.getLogger(__name__)


class DistributedSampler(Sampler):
    """
    Distributed Sampler for data parallelism.
    
    Ensures each process/worker gets a different subset of the dataset
    with no overlap. Supports shuffling that is consistent across epochs
    but different for each process.
    
    Features:
    - Non-overlapping data splits across processes
    - Consistent shuffling across epochs
    - Support for drop_last to ensure equal-sized batches
    - Handles dataset size not divisible by world_size
    """
    
    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ):
        """
        Initialize distributed sampler.
        
        Args:
            dataset: Dataset to sample from
            num_replicas: Number of processes (world_size)
            rank: Current process rank
            shuffle: Whether to shuffle data
            seed: Random seed for shuffling
            drop_last: Whether to drop last incomplete batch
        """
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the range [0, {num_replicas})"
            )
        
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        
        # Calculate samples per replica
        if self.drop_last:
            self.num_samples = len(self.dataset) // self.num_replicas
        else:
            self.num_samples = (len(self.dataset) + self.num_replicas - 1) // self.num_replicas
        
        self.total_size = self.num_samples * self.num_replicas
    
    def __iter__(self) -> Iterator[int]:
        """Generate indices for this replica."""
        if self.shuffle:
            # Deterministic shuffle based on epoch
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            indices = list(range(len(self.dataset)))
        
        # If dataset size is not divisible by num_replicas, add padding
        if not self.drop_last:
            padding_size = self.total_size - len(indices)
            if padding_size > 0:
                indices += indices[:padding_size]
        
        # Subsample for this rank
        indices = indices[self.rank:self.total_size:self.num_replicas]
        
        return iter(indices)
    
    def __len__(self) -> int:
        """Return number of samples for this replica."""
        return self.num_samples
    
    def set_epoch(self, epoch: int) -> None:
        """
        Set epoch for shuffling.
        
        This should be called at the beginning of each epoch to ensure
        different shuffling across epochs while maintaining consistency
        across processes.
        """
        self.epoch = epoch
