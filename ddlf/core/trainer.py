"""Core distributed trainer implementation."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Callable
import logging
import time

from ddlf.core.config import TrainingConfig
from ddlf.core.state import TrainingState
from ddlf.communication.base import CommunicationBackend
from ddlf.parallelism.base import ParallelismStrategy
from ddlf.data.loader import create_distributed_loader
from ddlf.checkpoint.checkpoint import CheckpointManager
from ddlf.checkpoint.recovery import RecoveryManager
from ddlf.monitor.metrics import MetricsCollector
from ddlf.monitor.profiler import Profiler
from ddlf.monitor.dashboard import MetricsDashboard
from ddlf.optimization.mixed_precision import MixedPrecisionTrainer
from ddlf.optimization.zero import ZeroOptimizer
from ddlf.optimization.gradient_clipping import GradientClipper

logger = logging.getLogger(__name__)


class DistributedTrainer:
    """
    Main Distributed Training Framework.
    
    Orchestrates all components for distributed deep learning training:
    - Parallelism strategies (data, pipeline, tensor, hybrid)
    - Communication backends (NCCL, Gloo, ZeroMQ, gRPC)
    - Optimization features (mixed precision, ZeRO, gradient clipping)
    - Checkpointing and recovery
    - Monitoring and profiling
    
    Usage:
        trainer = DistributedTrainer(
            model=model,
            optimizer=optimizer,
            config=config,
        )
        trainer.train(train_loader, num_epochs=10)
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: TrainingConfig,
        communication_backend: Optional[CommunicationBackend] = None,
        parallelism_strategy: Optional[ParallelismStrategy] = None,
        scheduler: Optional[Any] = None,
        loss_fn: Optional[Callable] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize distributed trainer.
        
        Args:
            model: Model to train
            optimizer: Optimizer
            config: Training configuration
            communication_backend: Communication backend (auto-created if None)
            parallelism_strategy: Parallelism strategy (auto-created if None)
            scheduler: Learning rate scheduler
            loss_fn: Loss function
            device: Device to use (auto-detected if None)
        """
        self.config = config
        self.config.validate()
        
        # Setup device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device
        
        # Get rank and world_size
        self.rank = config.parallelism.num_workers if hasattr(config.parallelism, 'num_workers') else 0
        self.world_size = config.parallelism.num_workers
        
        # Initialize communication backend
        if communication_backend is None:
            from ddlf.communication import NCCLBackend, GlooBackend
            if self.device.type == "cuda":
                self.communication_backend = NCCLBackend(
                    rank=self.rank,
                    world_size=self.world_size,
                    init_method=config.communication.init_method,
                    timeout=config.communication.timeout,
                )
            else:
                self.communication_backend = GlooBackend(
                    rank=self.rank,
                    world_size=self.world_size,
                    init_method=config.communication.init_method,
                    timeout=config.communication.timeout,
                )
        else:
            self.communication_backend = communication_backend
        
        # Initialize communication
        self.communication_backend.initialize()
        
        # Initialize parallelism strategy
        if parallelism_strategy is None:
            from ddlf.parallelism import DataParallel
            self.parallelism_strategy = DataParallel(
                world_size=self.world_size,
                rank=self.rank,
                device=self.device,
                communication_backend=self.communication_backend,
                gradient_accumulation_steps=config.parallelism.gradient_accumulation_steps,
                sync_mode=config.parallelism.sync_mode,
            )
        else:
            self.parallelism_strategy = parallelism_strategy
        
        # Setup model
        self.model = self.parallelism_strategy.setup_model(model)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()
        
        # Initialize optimization features
        self.mixed_precision = None
        if config.optimization.mixed_precision:
            self.mixed_precision = MixedPrecisionTrainer(
                enabled=True,
                precision=config.optimization.precision,
                dynamic_loss_scaling=config.optimization.dynamic_loss_scaling,
                initial_scale=config.optimization.loss_scale,
            )
        
        self.zero_optimizer = None
        if config.optimization.zero_redundancy:
            self.zero_optimizer = ZeroOptimizer(
                optimizer=self.optimizer,
                stage=config.optimization.zero_stage,
                world_size=self.world_size,
                rank=self.rank,
            )
            self.optimizer = self.zero_optimizer
        
        self.gradient_clipper = None
        if config.optimization.gradient_clipping:
            self.gradient_clipper = GradientClipper(
                max_norm=config.optimization.max_grad_norm,
            )
        
        # Initialize checkpointing
        self.checkpoint_manager = CheckpointManager(
            save_dir=config.checkpoint.save_dir,
            save_frequency=config.checkpoint.save_frequency,
            save_best=config.checkpoint.save_best,
            max_checkpoints=config.checkpoint.max_checkpoints,
            distributed_storage=config.checkpoint.distributed_storage,
            rank=self.rank,
            world_size=self.world_size,
        )
        
        # Initialize recovery
        self.recovery_manager = None
        if config.fault_tolerance.enable:
            self.recovery_manager = RecoveryManager(
                heartbeat_interval=config.fault_tolerance.heartbeat_interval,
                heartbeat_timeout=config.fault_tolerance.heartbeat_timeout,
                max_retries=config.fault_tolerance.max_retries,
                retry_backoff=config.fault_tolerance.retry_backoff,
                straggler_detection=config.fault_tolerance.straggler_detection,
                straggler_threshold=config.fault_tolerance.straggler_threshold,
            )
            self.recovery_manager.start_monitoring(self.rank, self.world_size)
        
        # Initialize monitoring
        self.metrics_collector = MetricsCollector(
            log_dir=config.monitoring.log_dir,
            log_frequency=config.monitoring.log_frequency,
            tensorboard=config.monitoring.tensorboard,
            prometheus=config.monitoring.prometheus,
            prometheus_port=config.monitoring.prometheus_port,
            rank=self.rank,
        )
        
        self.profiler = Profiler(enabled=True)
        
        self.dashboard = None
        if config.monitoring.dashboard and self.rank == 0:
            self.dashboard = MetricsDashboard(
                port=config.monitoring.dashboard_port,
                metrics_collector=self.metrics_collector,
            )
            self.dashboard.start()
        
        # Training state
        self.state = TrainingState(
            rank=self.rank,
            world_size=self.world_size,
        )
        
        # Resume from checkpoint if specified
        if config.checkpoint.resume_from:
            self._resume_from_checkpoint(config.checkpoint.resume_from)
    
    def train(
        self,
        train_loader: DataLoader,
        num_epochs: Optional[int] = None,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            num_epochs: Number of epochs (uses config if None)
        """
        num_epochs = num_epochs or self.config.num_epochs
        
        logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(self.state.epoch, num_epochs):
            self.state.epoch = epoch
            self.state.reset_epoch()
            
            # Set epoch for distributed sampler
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            # Train epoch
            self._train_epoch(train_loader)
            
            # Validate if validation loader provided
            if val_loader:
                val_metrics = self._validate(val_loader)
                self.metrics_collector.log(
                    self.state.global_step,
                    val_metrics,
                    prefix="val",
                )
            
            # Checkpoint
            if self.checkpoint_manager.should_save(self.state.global_step):
                is_best = False
                if val_loader and "loss" in val_metrics:
                    if val_metrics["loss"] < self.state.best_loss:
                        self.state.best_loss = val_metrics["loss"]
                        is_best = True
                
                self.checkpoint_manager.save(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    step=self.state.global_step,
                    metrics=self.state.metrics,
                    is_best=is_best,
                    parallelism_strategy=self.parallelism_strategy,
                )
    
    def _train_epoch(self, train_loader: DataLoader) -> None:
        """Train for one epoch."""
        self.model.train()
        
        epoch_start_time = time.time()
        samples_processed = 0
        
        for batch_idx, batch in enumerate(train_loader):
            step_start_time = time.time()
            
            # Move batch to device
            if isinstance(batch, (list, tuple)):
                inputs = batch[0].to(self.device)
                targets = batch[1].to(self.device) if len(batch) > 1 else None
            else:
                inputs = batch.to(self.device)
                targets = None
            
            # Forward pass
            with self.profiler.profile("forward"):
                if self.mixed_precision:
                    with self.mixed_precision.autocast_context():
                        outputs = self.parallelism_strategy.forward(
                            self.model,
                            inputs,
                        )
                else:
                    outputs = self.parallelism_strategy.forward(
                        self.model,
                        inputs,
                    )
            
            # Compute loss
            if targets is not None:
                loss = self.loss_fn(outputs, targets)
            else:
                # Assume outputs is the loss
                loss = outputs if isinstance(outputs, torch.Tensor) else outputs["loss"]
            
            # Scale loss for mixed precision
            if self.mixed_precision:
                loss = self.mixed_precision.scale_loss(loss)
            
            # Backward pass
            with self.profiler.profile("backward"):
                self.parallelism_strategy.backward(loss)
            
            # Gradient clipping
            if self.gradient_clipper:
                if self.mixed_precision:
                    self.mixed_precision.unscale_gradients(self.optimizer)
                self.gradient_clipper.clip(
                    self.model,
                    self.mixed_precision,
                )
            
            # Optimizer step
            with self.profiler.profile("optimizer_step"):
                if self.mixed_precision:
                    self.mixed_precision.scale_gradients(self.optimizer)
                    self.mixed_precision.update_scale()
                else:
                    self.optimizer.step()
            
            # Scheduler step
            if self.scheduler:
                self.scheduler.step()
            
            # Synchronize gradients
            self.parallelism_strategy.sync_gradients(self.model)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Update state
            self.state.step += 1
            self.state.global_step += 1
            self.state.loss = loss.item() if isinstance(loss, torch.Tensor) else loss
            
            # Compute metrics
            step_time = time.time() - step_start_time
            batch_size = inputs.size(0) if isinstance(inputs, torch.Tensor) else len(inputs)
            throughput = batch_size / step_time if step_time > 0 else 0
            samples_processed += batch_size
            
            # Log metrics
            if self.state.global_step % self.config.monitoring.log_frequency == 0:
                metrics = {
                    "loss": self.state.loss,
                    "throughput": throughput,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                }
                
                self.metrics_collector.log(
                    self.state.global_step,
                    metrics,
                    prefix="train",
                )
                
                if self.rank == 0:
                    logger.info(
                        f"Epoch {self.state.epoch}, Step {self.state.global_step}: "
                        f"Loss={self.state.loss:.4f}, "
                        f"Throughput={throughput:.2f} samples/s"
                    )
        
        epoch_time = time.time() - epoch_start_time
        logger.info(
            f"Epoch {self.state.epoch} completed in {epoch_time:.2f}s, "
            f"processed {samples_processed} samples"
        )
    
    def _validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)):
                    inputs = batch[0].to(self.device)
                    targets = batch[1].to(self.device) if len(batch) > 1 else None
                else:
                    inputs = batch.to(self.device)
                    targets = None
                
                outputs = self.model(inputs)
                
                if targets is not None:
                    loss = self.loss_fn(outputs, targets)
                    total_loss += loss.item()
                    num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {"loss": avg_loss}
    
    def _resume_from_checkpoint(self, checkpoint_path: str) -> None:
        """Resume training from checkpoint."""
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        
        checkpoint_data = self.checkpoint_manager.load(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            parallelism_strategy=self.parallelism_strategy,
        )
        
        self.state.epoch = checkpoint_data["epoch"]
        self.state.global_step = checkpoint_data["step"]
        self.state.metrics = checkpoint_data.get("metrics", {})
    
    def cleanup(self) -> None:
        """Clean up resources."""
        if self.communication_backend:
            self.communication_backend.cleanup()
        
        if self.recovery_manager:
            self.recovery_manager.stop_monitoring()
        
        if self.metrics_collector:
            self.metrics_collector.close()
        
        if self.dashboard:
            self.dashboard.stop()
        
        logger.info("Trainer cleaned up")
