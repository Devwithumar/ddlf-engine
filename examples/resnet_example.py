"""Example: Distributed training of ResNet on ImageNet."""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import logging

from ddlf import DistributedTrainer, TrainingConfig
from ddlf.data import create_distributed_loader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_resnet_model(num_classes: int = 1000) -> nn.Module:
    """Create ResNet model."""
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
):
    """Create training and validation data loaders."""
    # Data transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    
    # Datasets
    train_dataset = datasets.ImageFolder(
        f"{data_dir}/train",
        transform=train_transform,
    )
    
    val_dataset = datasets.ImageFolder(
        f"{data_dir}/val",
        transform=val_transform,
    )
    
    # Distributed loaders
    train_loader = create_distributed_loader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
    )
    
    val_loader = create_distributed_loader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )
    
    return train_loader, val_loader


def main():
    """Main training function."""
    # Configuration
    config = TrainingConfig(
        num_epochs=90,
        seed=42,
    )
    
    # Configure parallelism
    config.parallelism.num_workers = 4
    config.parallelism.gradient_accumulation_steps = 1
    config.parallelism.sync_mode = "sync"
    
    # Configure optimization
    config.optimization.mixed_precision = True
    config.optimization.precision = "fp16"
    config.optimization.dynamic_loss_scaling = True
    config.optimization.gradient_clipping = True
    config.optimization.max_grad_norm = 1.0
    config.optimization.learning_rate = 0.1
    config.optimization.lr_scheduler = "cosine"
    
    # Configure data
    config.data.batch_size = 32
    config.data.num_workers = 4
    
    # Configure checkpointing
    config.checkpoint.save_dir = "./checkpoints/resnet"
    config.checkpoint.save_frequency = 1000
    config.checkpoint.save_best = True
    
    # Configure monitoring
    config.monitoring.log_dir = "./logs/resnet"
    config.monitoring.tensorboard = True
    config.monitoring.dashboard = True
    
    # Create model
    model = create_resnet_model(num_classes=1000)
    
    # Create optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.optimization.learning_rate,
        momentum=0.9,
        weight_decay=1e-4,
    )
    
    # Create scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.num_epochs,
    )
    
    # Create loss function
    loss_fn = nn.CrossEntropyLoss()
    
    # Create trainer
    trainer = DistributedTrainer(
        model=model,
        optimizer=optimizer,
        config=config,
        scheduler=scheduler,
        loss_fn=loss_fn,
    )
    
    # Create data loaders
    # Note: Update data_dir to your ImageNet path
    data_dir = "/path/to/imagenet"
    train_loader, val_loader = create_data_loaders(
        data_dir=data_dir,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
    )
    
    # Train
    try:
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=config.num_epochs,
        )
    finally:
        trainer.cleanup()


if __name__ == "__main__":
    main()
