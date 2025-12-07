"""
Setup and Execute Training for Sign Language Recognition Model

This script:
1. Loads the model and dataset
2. Sets up optimizer, scheduler, and loss function
3. Configures training parameters
4. Prepares for training execution
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from datetime import datetime
import time

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from features.feature_07_model.model import SignLanguageModel
from features.feature_08_training.dataset import create_data_loaders
from features.feature_08_training.train_utils import (
    setup_training,
    setup_loss_function,
    MetricsTracker,
    EarlyStopping,
    save_checkpoint,
    load_checkpoint,
    calculate_accuracy,
    get_lr,
    print_training_header,
    print_epoch_results,
    print_training_summary,
    AverageMeter
)


class TrainingConfig:
    """Training configuration"""
    
    def __init__(self):
        # Model parameters
        self.num_classes = 97
        self.in_channels = 5
        self.num_frames = 150
        self.num_nodes = 115
        
        # Training parameters - OPTIMIZED FOR BETTER LEARNING
        self.num_epochs = 100
        self.batch_size = 8  # Increased for better gradient estimates
        self.learning_rate = 0.01  # Increased 10x for faster learning
        self.weight_decay = 0.001  # Reduced to allow more learning
        self.label_smoothing = 0.0  # Removed - hurts with few samples per class
        
        # Early stopping - RELAXED FOR SMALL DATASET
        self.early_stop_patience = 15  # More patience
        self.early_stop_min_delta = 0.0  # Any improvement counts
        
        # Checkpoint
        self.checkpoint_dir = Path(__file__).parent.parent.parent / 'models' / 'checkpoints'
        self.save_frequency = 10  # Save checkpoint every N epochs
        
        # Logging
        self.log_dir = Path(__file__).parent.parent.parent / 'logs'
        self.print_frequency = 30  # Print every N batches (less spam)
        
        # Device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Resume training
        self.resume = None  # Path to checkpoint to resume from


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, config):
    """
    Train for one epoch
    
    Args:
        model: SignLanguageModel
        train_loader: Training DataLoader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        config: TrainingConfig
    
    Returns:
        avg_loss, avg_acc: Average loss and accuracy for the epoch
    """
    model.train()
    
    loss_meter = AverageMeter('loss')
    acc_meter = AverageMeter('acc')
    
    for batch_idx, (features, labels, lengths) in enumerate(train_loader):
        # Move to device
        features = features.to(device)  # (B, C, T, V)
        labels = labels.to(device)      # (B,)
        
        # Forward pass (model doesn't use lengths in forward)
        outputs = model(features)  # (B, T, num_classes)
        
        # Calculate loss (average across time steps)
        outputs_mean = outputs.mean(dim=1)  # (B, num_classes)
        loss = criterion(outputs_mean, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients (relaxed)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        
        optimizer.step()
        
        # Calculate accuracy
        acc = calculate_accuracy(outputs, labels)
        
        # Update meters
        loss_meter.update(loss.item(), features.size(0))
        acc_meter.update(acc, features.size(0))
        
        # Print progress
        if (batch_idx + 1) % config.print_frequency == 0:
            print(f"   Epoch [{epoch:3d}] Batch [{batch_idx+1:3d}/{len(train_loader):3d}] "
                  f"Loss: {loss_meter.avg:.4f} | Acc: {acc_meter.avg:6.2f}%")
    
    return loss_meter.avg, acc_meter.avg


def validate(model, val_loader, criterion, device):
    """
    Validate the model
    
    Args:
        model: SignLanguageModel
        val_loader: Validation DataLoader
        criterion: Loss function
        device: Device to validate on
    
    Returns:
        avg_loss, avg_acc: Average loss and accuracy
    """
    model.eval()
    
    loss_meter = AverageMeter('loss')
    acc_meter = AverageMeter('acc')
    
    with torch.no_grad():
        for features, labels, lengths in val_loader:
            # Move to device
            features = features.to(device)
            labels = labels.to(device)
            
            # Forward pass (model doesn't use lengths in forward)
            outputs = model(features)
            
            # Calculate loss
            outputs_mean = outputs.mean(dim=1)
            loss = criterion(outputs_mean, labels)
            
            # Calculate accuracy
            acc = calculate_accuracy(outputs, labels)
            
            # Update meters
            loss_meter.update(loss.item(), features.size(0))
            acc_meter.update(acc, features.size(0))
    
    return loss_meter.avg, acc_meter.avg


def main():
    """Main training function"""
    print_training_header()
    
    # Configuration
    config = TrainingConfig()
    print(f"\n📋 Training Configuration:")
    print(f"   Device: {config.device}")
    print(f"   Batch Size: {config.batch_size}")
    print(f"   Learning Rate: {config.learning_rate}")
    print(f"   Epochs: {config.num_epochs}")
    print(f"   Early Stop Patience: {config.early_stop_patience}")
    
    # Create data loaders
    print(f"\n📂 Loading datasets...")
    train_loader, val_loader, test_loader = create_data_loaders(
        batch_size=config.batch_size
    )
    print(f"   ✅ Train batches: {len(train_loader)}")
    print(f"   ✅ Val batches: {len(val_loader)}")
    print(f"   ✅ Test batches: {len(test_loader)}")
    
    # Create model
    print(f"\n🧠 Creating model...")
    model = SignLanguageModel(
        num_classes=config.num_classes,
        in_channels=config.in_channels
    )
    model = model.to(config.device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Model size: {total_params * 4 / (1024**2):.2f} MB")
    
    # Setup training
    print(f"\n⚙️  Setting up training...")
    optimizer, scheduler = setup_training(
        model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay
    )
    criterion = setup_loss_function(
        num_classes=config.num_classes,
        label_smoothing=config.label_smoothing
    )
    print(f"   ✅ Optimizer: {optimizer.__class__.__name__}")
    print(f"   ✅ Scheduler: {scheduler.__class__.__name__}")
    print(f"   ✅ Loss: {criterion.__class__.__name__}")
    
    # Metrics and early stopping
    metrics_tracker = MetricsTracker()
    early_stopping = EarlyStopping(
        patience=config.early_stop_patience,
        min_delta=config.early_stop_min_delta
    )
    
    # Resume from checkpoint if specified
    start_epoch = 1
    best_val_acc = 0.0
    if config.resume:
        start_epoch, best_val_acc = load_checkpoint(
            config.resume, model, optimizer
        )
    
    # Training loop
    print(f"\n{'=' * 100}")
    print(f"🚀 Starting training from epoch {start_epoch}")
    print(f"{'=' * 100}")
    
    start_time = time.time()
    
    for epoch in range(start_epoch, config.num_epochs + 1):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.device, epoch, config
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, config.device)
        
        # Get learning rate
        current_lr = get_lr(optimizer)
        
        # Update metrics
        metrics_tracker.update(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)
        
        # Check if best model
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
        
        # Print epoch results
        epoch_time = time.time() - epoch_start
        print_epoch_results(epoch, train_loss, train_acc, val_loss, val_acc, current_lr, best_val_acc)
        print(f"   Epoch time: {epoch_time:.1f}s")
        
        # Save checkpoint
        if epoch % config.save_frequency == 0 or is_best:
            checkpoint_state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_val_acc,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc
            }
            save_checkpoint(
                checkpoint_state,
                is_best,
                config.checkpoint_dir,
                filename=f'checkpoint_epoch_{epoch}.pth'
            )
        
        # Update scheduler
        scheduler.step(val_acc)
        
        # Early stopping check
        if early_stopping(val_acc):
            print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
            break
    
    # Training complete
    total_time = time.time() - start_time
    print_training_summary(metrics_tracker, total_time)
    
    # Save final metrics
    metrics_path = config.log_dir / 'training_metrics.json'
    metrics_tracker.save(metrics_path)
    
    print(f"\n✅ Training complete!")
    print(f"   Best validation accuracy: {best_val_acc:.2f}%")
    print(f"   Final model saved to: {config.checkpoint_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
