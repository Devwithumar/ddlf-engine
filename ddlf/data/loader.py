"""Distributed data loader utilities."""

import torch
from torch.utils.data import DataLoader, Dataset
from typing import Optional, Callable
import logging

from ddlf.data.sampler import DistributedSampler

logger = logging.getLogger(__name__)


def create_distributed_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    shuffle: bool = True,
    drop_last: bool = False,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    seed: int = 0,
    collate_fn: Optional[Callable] = None,
) -> DataLoader:
    """
    Create a distributed data loader.
    
    Creates a DataLoader with DistributedSampler that ensures each
    process gets a non-overlapping subset of the data.
    
    Args:
        dataset: Dataset to load from
        batch_size: Batch size per process
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory (faster GPU transfer)
        prefetch_factor: Number of batches to prefetch
        persistent_workers: Whether to keep workers alive between epochs
        shuffle: Whether to shuffle data
        drop_last: Whether to drop last incomplete batch
        rank: Current process rank (None to auto-detect)
        world_size: Total number of processes (None to auto-detect)
        seed: Random seed for shuffling
        collate_fn: Custom collate function
    
    Returns:
        DataLoader configured for distributed training
    """
    # Auto-detect rank and world_size if not provided
    if rank is None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        else:
            rank = 0
    
    if world_size is None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
        else:
            world_size = 1
    
    # Create distributed sampler
    sampler = DistributedSampler(
        dataset=dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
    )
    
    # Create data loader
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
    )
    
    logger.info(
        f"Rank {rank}: Created distributed loader "
        f"(batch_size={batch_size}, num_workers={num_workers})"
    )
    
    return loader
