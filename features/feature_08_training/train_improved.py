"""
COMPREHENSIVE FIX FOR TRAINING ISSUES

Addresses:
1. Class imbalance (3-12 samples per class) 
2. Learning rate optimization
3. Better optimizer settings
4. Improved training loop
5. Class weights for imbalanced data
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
from collections import Counter
import time

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from features.feature_07_model.model import SignLanguageModel
from features.feature_08_training.dataset import create_data_loaders, SignLanguageDataset
from features.feature_08_training.train_utils import (
    AverageMeter,
    MetricsTracker,
    save_checkpoint,
    calculate_accuracy,
    print_training_header,
    print_epoch_results
)


class ImprovedTrainingConfig:
    """Optimized training configuration for imbalanced dataset"""
    
    def __init__(self):
        # Model parameters
        self.num_classes = 97
        self.in_channels = 5
        
        # Training parameters - OPTIMIZED
        self.num_epochs = 150  # More epochs for small dataset
        self.batch_size = 8  # Larger batch for stability
        self.learning_rate = 0.01  # Higher LR - your data needs it!
        self.weight_decay = 0.001  # Less regularization (small dataset)
        self.label_smoothing = 0.05  # Reduced (was 0.1)
        
        # Scheduler - MORE AGGRESSIVE
        self.scheduler_patience = 7  # Reduce LR faster
        self.scheduler_factor = 0.5
        self.min_lr = 1e-5
        
        # Early stopping - MORE PATIENT
        self.early_stop_patience = 20  # Wait longer (small dataset needs time)
        
        # Gradient clipping
        self.max_grad_norm = 5.0  # Increased from 1.0
        
        # Checkpoint
        self.checkpoint_dir = Path(__file__).parent.parent.parent / 'models' / 'checkpoints'
        self.save_frequency = 10
        
        # Logging
        self.log_dir = Path(__file__).parent.parent.parent / 'logs'
        self.print_frequency = 20  # Print more often
        
        # Device
        self.device = torch.device('mps' if torch.backends.mps.is_available() 
                                   else 'cuda' if torch.cuda.is_available() 
                                   else 'cpu')
        
        # CLASS IMBALANCE HANDLING
        self.use_class_weights = True  # CRITICAL FIX


def compute_class_weights(dataset):
    """
    Compute class weights for imbalanced dataset
    
    Critical for your dataset: some classes have only 3 samples!
    """
    print("\n📊 Computing class weights for imbalanced dataset...")
    
    # Count labels
    all_labels = []
    for i in range(len(dataset)):
        _, label, _ = dataset[i]
        all_labels.append(label.item() if isinstance(label, torch.Tensor) else label)
    
    # Count frequencies
    label_counts = Counter(all_labels)
    total_samples = len(all_labels)
    num_classes = 97
    
    # Compute weights: inverse frequency
    weights = torch.zeros(num_classes)
    for class_idx in range(num_classes):
        count = label_counts.get(class_idx, 1)  # Avoid division by zero
        # Weight = total / (num_classes * count)
        weights[class_idx] = total_samples / (num_classes * count)
    
    # Normalize weights
    weights = weights / weights.sum() * num_classes
    
    print(f"   ✅ Class weights computed")
    print(f"   Min weight: {weights.min().item():.4f}")
    print(f"   Max weight: {weights.max().item():.4f}")
    print(f"   Mean weight: {weights.mean().item():.4f}")
    
    return weights


def create_improved_optimizer(model, config):
    """Create optimizer with better settings"""
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=0.9,  # Add momentum
        weight_decay=config.weight_decay,
        nesterov=True  # Nesterov momentum
    )
    return optimizer


def create_improved_scheduler(optimizer, config):
    """Create learning rate scheduler"""
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        verbose=True,
        min_lr=config.min_lr
    )
    return scheduler


def create_improved_criterion(class_weights, config, device):
    """Create loss function with class weights"""
    if config.use_class_weights:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device),
            label_smoothing=config.label_smoothing
        )
        print(f"   ✅ Using weighted loss (handles class imbalance)")
    else:
        criterion = nn.CrossEntropyLoss(
            label_smoothing=config.label_smoothing
        )
    
    return criterion


def train_one_epoch_improved(model, train_loader, criterion, optimizer, device, epoch, config):
    """Improved training loop"""
    model.train()
    
    loss_meter = AverageMeter('loss')
    acc_meter = AverageMeter('acc')
    
    for batch_idx, (features, labels, lengths) in enumerate(train_loader):
        # Move to device
        features = features.to(device)
        labels = labels.to(device)
        
        # Forward
        outputs = model(features)
        outputs_mean = outputs.mean(dim=1)
        loss = criterion(outputs_mean, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm)
        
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


def validate_improved(model, val_loader, criterion, device):
    """Improved validation loop"""
    model.eval()
    
    loss_meter = AverageMeter('loss')
    acc_meter = AverageMeter('acc')
    
    with torch.no_grad():
        for features, labels, lengths in val_loader:
            features = features.to(device)
            labels = labels.to(device)
            
            outputs = model(features)
            outputs_mean = outputs.mean(dim=1)
            loss = criterion(outputs_mean, labels)
            
            acc = calculate_accuracy(outputs, labels)
            
            loss_meter.update(loss.item(), features.size(0))
            acc_meter.update(acc, features.size(0))
    
    return loss_meter.avg, acc_meter.avg


def main():
    """Main training with improvements"""
    print_training_header()
    
    # Configuration
    config = ImprovedTrainingConfig()
    
    print(f"\n📋 IMPROVED Training Configuration:")
    print(f"   Device: {config.device}")
    print(f"   Batch Size: {config.batch_size} (increased for stability)")
    print(f"   Learning Rate: {config.learning_rate} (INCREASED - critical fix!)")
    print(f"   Epochs: {config.num_epochs}")
    print(f"   Early Stop Patience: {config.early_stop_patience} (more patient)")
    print(f"   Gradient Clipping: {config.max_grad_norm}")
    print(f"   Class Weights: {'ENABLED' if config.use_class_weights else 'DISABLED'}")
    
    # Create data loaders
    print(f"\n📂 Loading datasets...")
    train_loader, val_loader, test_loader = create_data_loaders(
        batch_size=config.batch_size
    )
    print(f"   ✅ Train batches: {len(train_loader)}")
    print(f"   ✅ Val batches: {len(val_loader)}")
    
    # Compute class weights
    train_dataset = SignLanguageDataset(split='train')
    class_weights = compute_class_weights(train_dataset)
    
    # Create model
    print(f"\n🧠 Creating model...")
    model = SignLanguageModel(
        num_classes=config.num_classes,
        in_channels=config.in_channels
    )
    model = model.to(config.device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✅ Total parameters: {total_params:,}")
    
    # Setup training
    print(f"\n⚙️  Setting up improved training...")
    optimizer = create_improved_optimizer(model, config)
    scheduler = create_improved_scheduler(optimizer, config)
    criterion = create_improved_criterion(class_weights, config, config.device)
    
    print(f"   ✅ Optimizer: SGD with Nesterov momentum")
    print(f"   ✅ Scheduler: ReduceLROnPlateau")
    print(f"   ✅ Loss: Weighted CrossEntropyLoss")
    
    # Metrics tracking
    metrics_tracker = MetricsTracker()
    
    # Training loop
    print(f"\n{'=' * 100}")
    print(f"🚀 Starting IMPROVED training")
    print(f"   Key Changes:")
    print(f"   • Higher learning rate (0.01 vs 0.001)")
    print(f"   • Class weights for imbalanced data")
    print(f"   • SGD with momentum (more stable)")
    print(f"   • Larger batch size (8 vs 4)")
    print(f"   • More patient early stopping (20 vs 10)")
    print(f"{'=' * 100}")
    
    best_val_acc = 0.0
    patience_counter = 0
    start_time = time.time()
    
    for epoch in range(1, config.num_epochs + 1):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch_improved(
            model, train_loader, criterion, optimizer, config.device, epoch, config
        )
        
        # Validate
        val_loss, val_acc = validate_improved(
            model, val_loader, criterion, config.device
        )
        
        # Get learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update metrics
        metrics_tracker.update(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)
        
        # Check if best
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
        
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
        
        # Early stopping
        if patience_counter >= config.early_stop_patience:
            print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
            print(f"   No improvement for {config.early_stop_patience} epochs")
            break
    
    # Training complete
    total_time = time.time() - start_time
    print(f"\n{'=' * 100}")
    print(f"✅ TRAINING COMPLETE!")
    print(f"{'=' * 100}")
    print(f"   Total time: {total_time / 60:.1f} minutes")
    print(f"   Best validation accuracy: {best_val_acc:.2f}%")
    print(f"   Final model: {config.checkpoint_dir / 'best_model.pth'}")
    print(f"{'=' * 100}")
    
    # Save metrics
    metrics_path = config.log_dir / 'improved_training_metrics.json'
    metrics_tracker.save(metrics_path)


if __name__ == "__main__":
    main()
