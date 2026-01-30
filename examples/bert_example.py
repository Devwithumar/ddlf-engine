"""Example: Distributed training of BERT on text corpus."""

import torch
import torch.nn as nn
import torch.optim as optim
from transformers import BertForMaskedLM, BertTokenizer
from torch.utils.data import Dataset, DataLoader
import logging

from ddlf import DistributedTrainer, TrainingConfig
from ddlf.data import create_distributed_loader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """Simple text dataset for BERT training."""
    
    def __init__(self, texts: list, tokenizer, max_length: int = 512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
        }


def create_bert_model(vocab_size: int = 30522) -> nn.Module:
    """Create BERT model for masked language modeling."""
    model = BertForMaskedLM.from_pretrained("bert-base-uncased")
    return model


def create_data_loaders(
    texts: list,
    tokenizer,
    batch_size: int = 16,
    max_length: int = 512,
):
    """Create training data loader."""
    dataset = TextDataset(texts, tokenizer, max_length)
    
    train_loader = create_distributed_loader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    
    return train_loader


def main():
    """Main training function."""
    # Configuration
    config = TrainingConfig(
        num_epochs=3,
        seed=42,
    )
    
    # Configure parallelism
    config.parallelism.num_workers = 4
    config.parallelism.gradient_accumulation_steps = 4  # Effective batch size = 16 * 4 * 4 = 256
    
    # Configure optimization
    config.optimization.mixed_precision = True
    config.optimization.precision = "fp16"
    config.optimization.zero_redundancy = True
    config.optimization.zero_stage = 2
    config.optimization.gradient_clipping = True
    config.optimization.max_grad_norm = 1.0
    config.optimization.learning_rate = 3e-5
    config.optimization.lr_scheduler = "warmup"
    config.optimization.warmup_steps = 10000
    
    # Configure data
    config.data.batch_size = 16
    config.data.num_workers = 4
    
    # Configure checkpointing
    config.checkpoint.save_dir = "./checkpoints/bert"
    config.checkpoint.save_frequency = 5000
    
    # Configure monitoring
    config.monitoring.log_dir = "./logs/bert"
    config.monitoring.tensorboard = True
    
    # Create model and tokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = create_bert_model()
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    
    # Create loss function (built into model)
    loss_fn = None  # BERT model returns loss
    
    # Create trainer
    trainer = DistributedTrainer(
        model=model,
        optimizer=optimizer,
        config=config,
        loss_fn=loss_fn,
    )
    
    # Create dummy text data
    # In practice, load from your corpus
    texts = [
        "This is a sample sentence for BERT training.",
        "Another example text for the model to learn from.",
        # ... more texts
    ] * 1000  # Repeat for demo
    
    train_loader = create_data_loaders(
        texts=texts,
        tokenizer=tokenizer,
        batch_size=config.data.batch_size,
    )
    
    # Train
    try:
        trainer.train(
            train_loader=train_loader,
            num_epochs=config.num_epochs,
        )
    finally:
        trainer.cleanup()


if __name__ == "__main__":
    main()
