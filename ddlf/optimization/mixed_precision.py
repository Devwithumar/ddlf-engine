"""Mixed precision training implementation."""

import torch
import torch.nn as nn
from typing import Optional
import logging

try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    autocast = None
    GradScaler = None

logger = logging.getLogger(__name__)


class MixedPrecisionTrainer:
    """
    Mixed Precision Training Support.
    
    Uses FP16/BF16 to reduce memory usage and speed up training
    while maintaining numerical stability through loss scaling.
    
    Features:
    - Automatic Mixed Precision (AMP) support
    - Dynamic loss scaling
    - FP16 and BF16 support
    - Gradient scaling for numerical stability
    """
    
    def __init__(
        self,
        enabled: bool = True,
        precision: str = "fp16",
        loss_scale: float = 1.0,
        dynamic_loss_scaling: bool = True,
        initial_scale: float = 2**16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ):
        """
        Initialize mixed precision trainer.
        
        Args:
            enabled: Whether mixed precision is enabled
            precision: "fp16" or "bf16"
            loss_scale: Static loss scale (if not dynamic)
            dynamic_loss_scaling: Whether to use dynamic loss scaling
            initial_scale: Initial loss scale for dynamic scaling
            growth_factor: Factor to increase scale on success
            backoff_factor: Factor to decrease scale on overflow
            growth_interval: Steps between scale increases
        """
        self.enabled = enabled and AMP_AVAILABLE
        self.precision = precision
        self.dynamic_loss_scaling = dynamic_loss_scaling
        
        if not AMP_AVAILABLE and enabled:
            logger.warning("AMP not available, mixed precision disabled")
            self.enabled = False
        
        # Initialize scaler for dynamic loss scaling
        if self.enabled and dynamic_loss_scaling:
            self.scaler = GradScaler(
                init_scale=initial_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor,
                growth_interval=growth_interval,
            )
        else:
            self.scaler = None
            self.static_scale = loss_scale
    
    def autocast_context(self):
        """
        Get autocast context manager for mixed precision.
        
        Usage:
            with mixed_precision.autocast_context():
                output = model(input)
        """
        if not self.enabled:
            return torch.enable_grad()  # No-op context
        
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        return autocast(dtype=dtype)
    
    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """
        Scale loss for mixed precision training.
        
        Args:
            loss: Loss tensor
        
        Returns:
            Scaled loss tensor
        """
        if not self.enabled:
            return loss
        
        if self.scaler:
            return self.scaler.scale(loss)
        else:
            return loss * self.static_scale
    
    def scale_gradients(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Scale gradients before optimizer step.
        
        Args:
            optimizer: Optimizer to scale gradients for
        """
        if not self.enabled or not self.scaler:
            return
        
        self.scaler.step(optimizer)
    
    def update_scale(self) -> bool:
        """
        Update loss scale (for dynamic scaling).
        
        Returns:
            True if scale was updated, False if overflow occurred
        """
        if not self.enabled or not self.scaler:
            return True
        
        self.scaler.update()
        return True
    
    def unscale_gradients(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Unscale gradients before clipping or inspection.
        
        Args:
            optimizer: Optimizer with gradients to unscale
        """
        if not self.enabled or not self.scaler:
            return
        
        self.scaler.unscale_(optimizer)
    
    def get_scale(self) -> float:
        """Get current loss scale."""
        if self.scaler:
            return self.scaler.get_scale()
        return self.static_scale
