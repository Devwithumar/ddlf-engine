"""CLI tool for launching distributed training jobs."""

import argparse
import sys
import os
import yaml
import logging
import torch
import torch.multiprocessing as mp

from ddlf.core.config import TrainingConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def launch_distributed(
    config_path: str,
    num_processes: int = 1,
    backend: str = "nccl",
    master_addr: str = "localhost",
    master_port: int = 29500,
):
    """
    Launch distributed training.
    
    Args:
        config_path: Path to training configuration file
        num_processes: Number of processes to spawn
        backend: Communication backend (nccl, gloo)
        master_addr: Master address
        master_port: Master port
    """
    # Load configuration
    if config_path.endswith(".yaml") or config_path.endswith(".yml"):
        config = TrainingConfig.from_yaml(config_path)
    else:
        config = TrainingConfig.from_json(config_path)
    
    # Set environment variables for distributed training
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    
    # Spawn processes
    mp.spawn(
        _worker_process,
        args=(num_processes, config, backend),
        nprocs=num_processes,
        join=True,
    )


def _worker_process(
    rank: int,
    world_size: int,
    config: TrainingConfig,
    backend: str,
):
    """Worker process for distributed training."""
    # Set rank and world size
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    
    # Set device
    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())
    
    # Import here to avoid issues with multiprocessing
    from ddlf import DistributedTrainer
    
    # This is a placeholder - in practice, you'd load your model,
    # dataset, etc. from the config
    logger.info(f"Worker {rank}/{world_size} starting")
    
    # Example: You would create model, optimizer, data loaders here
    # and then create trainer and call train()
    
    logger.info(f"Worker {rank} completed")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="DDLF: Distributed Deep Learning Framework"
    )
    
    parser.add_argument(
        "config",
        type=str,
        help="Path to training configuration file (YAML or JSON)",
    )
    
    parser.add_argument(
        "--num-processes",
        type=int,
        default=1,
        help="Number of processes to spawn",
    )
    
    parser.add_argument(
        "--backend",
        type=str,
        default="nccl",
        choices=["nccl", "gloo"],
        help="Communication backend",
    )
    
    parser.add_argument(
        "--master-addr",
        type=str,
        default="localhost",
        help="Master address",
    )
    
    parser.add_argument(
        "--master-port",
        type=int,
        default=29500,
        help="Master port",
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    
    args = parser.parse_args()
    
    # Set logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    
    # Launch distributed training
    launch_distributed(
        config_path=args.config,
        num_processes=args.num_processes,
        backend=args.backend,
        master_addr=args.master_addr,
        master_port=args.master_port,
    )


if __name__ == "__main__":
    main()
