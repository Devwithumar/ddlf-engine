"""Gradient clipping utilities."""

import torch
import torch.nn as nn
from typing import Optional, Union
import logging

logger = logging.getLogger(__name__)


class GradientClipper:
    """
    Gradient Clipping Utilities.
    
    Clips gradients to prevent exploding gradients and stabilize training.
    Supports both norm-based and value-based clipping.
    """
    
    def __init__(
        self,
        max_norm: Optional[float] = None,
        norm_type: float = 2.0,
        clip_value: Optional[float] = None,
    ):
        """
        Initialize gradient clipper.
        
        Args:
            max_norm: Maximum gradient norm (for norm-based clipping)
            norm_type: Type of norm (2.0 for L2, float('inf') for L-inf)
            clip_value: Maximum absolute value (for value-based clipping)
        """
        self.max_norm = max_norm
        self.norm_type = norm_type
        self.clip_value = clip_value
    
    def clip_gradients(
        self,
        model: nn.Module,
        max_norm: Optional[float] = None,
        norm_type: Optional[float] = None,
    ) -> float:
        """
        Clip gradients by norm.
        
        Args:
            model: Model with gradients to clip
            max_norm: Maximum norm (uses self.max_norm if None)
            norm_type: Norm type (uses self.norm_type if None)
        
        Returns:
            Total gradient norm before clipping
        """
        max_norm = max_norm or self.max_norm
        norm_type = norm_type or self.norm_type
        
        if max_norm is None:
            return 0.0
        
        # Compute total norm
        parameters = [p for p in model.parameters() if p.grad is not None]
        if not parameters:
            return 0.0
        
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), norm_type) for p in parameters]),
            norm_type,
        )
        
        # Clip gradients
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for p in parameters:
                p.grad.detach().mul_(clip_coef)
        
        return total_norm.item()
    
    def clip_grad_value(
        self,
        model: nn.Module,
        clip_value: Optional[float] = None,
    ) -> None:
        """
        Clip gradients by value.
        
        Args:
            model: Model with gradients to clip
            clip_value: Maximum absolute value (uses self.clip_value if None)
        """
        clip_value = clip_value or self.clip_value
        
        if clip_value is None:
            return
        
        for p in model.parameters():
            if p.grad is not None:
                p.grad.data.clamp_(-clip_value, clip_value)
    
    def clip(
        self,
        model: nn.Module,
        mixed_precision_trainer = None,
    ) -> float:
        """
        Clip gradients (norm-based, then value-based if configured).
        
        Args:
            model: Model with gradients to clip
            mixed_precision_trainer: Mixed precision trainer (for unscaling)
        
        Returns:
            Total gradient norm
        """
        # Unscale gradients if using mixed precision
        if mixed_precision_trainer and mixed_precision_trainer.enabled:
            # Gradients should be unscaled before clipping
            # This is typically done by the training loop
            pass
        
        # Clip by norm
        total_norm = 0.0
        if self.max_norm is not None:
            total_norm = self.clip_gradients(model, self.max_norm, self.norm_type)
        
        # Clip by value
        if self.clip_value is not None:
            self.clip_grad_value(model, self.clip_value)
        
        return total_norm
