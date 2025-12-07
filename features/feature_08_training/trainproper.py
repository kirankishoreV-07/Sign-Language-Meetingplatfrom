"""
PROPER Training Configuration - No Tricks, Real Learning
Focused on making the model genuinely learn sign patterns
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import time

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from features.feature_07_model.model import SignLanguageModel
from features.feature_08_training.dataset import create_data_loaders
from features.feature_08_training.train_utils import (
    AverageMeter,
    MetricsTracker,
    EarlyStopping,
    save_checkpoint,
    calculate_accuracy,
    get_lr,
    print_training_header,
    print_epoch_results
)


class ProperTrainingConfig:
    """Configuration for REAL learning - no shortcuts"""
    
    def __init__(self):
        # Model
        self.num_classes = 97
        self.in_channels = 5
        
        # Training - OPTIMIZED FOR REAL LEARNING (FIXED FOR SMALL DATASET)
        self.num_epochs = 200  # More epochs needed for small dataset
        self.batch_size = 8  # Reduced for MPS memory limits (was 32)
        self.gradient_accumulation_steps = 4  # Accumulate to simulate batch=32
        self.learning_rate = 0.01  # Higher LR - model was learning too slowly!
        self.weight_decay = 0.00001  # Very light regularization for small dataset
        
        # NO LABEL SMOOTHING - we want real accuracy
        # NO DROPOUT INCREASE - use model as designed
        # NO TRICKS - just proper training
        
        # Optimizer
        self.optimizer_type = 'AdamW'
        self.betas = (0.9, 0.999)
        
        # Learning rate schedule - AGGRESSIVE SCHEDULE FOR FASTER LEARNING
        self.scheduler_type = 'OneCycleLR'  # Changed from CosineAnnealing
        self.warmup_epochs = 5  # Faster warmup
        self.max_lr = 0.02  # Peak learning rate
        self.min_lr = 1e-5
        
        # Gradient handling - RELAXED FOR BETTER LEARNING
        self.grad_clip = 5.0  # Less aggressive clipping
        
        # Early stopping - MORE PATIENCE FOR SMALL DATASET
        self.patience = 30  # Much more patience
        
        # Checkpointing
        self.checkpoint_dir = Path(__file__).parent.parent.parent / 'models' / 'checkpoints'
        self.save_frequency = 20  # Save less often
        
        # Device
        self.device = 'cpu'  # Use CPU to avoid MPS out-of-memory issues
        
        # Logging
        self.log_dir = Path(__file__).parent.parent.parent / 'logs'
        self.print_frequency = 10  # More frequent updates to monitor learning


def create_optimizer(model, config):
    """Create optimizer for real learning"""
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay
    )


def create_scheduler(optimizer, config, steps_per_epoch):
    """Create OneCycleLR scheduler for faster convergence"""
    total_steps = config.num_epochs * steps_per_epoch
    
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.max_lr,
        total_steps=total_steps,
        pct_start=0.3,  # 30% warmup
        anneal_strategy='cos',
        cycle_momentum=True,
        base_momentum=0.85,
        max_momentum=0.95,
        div_factor=25.0,  # initial_lr = max_lr / div_factor
        final_div_factor=10000.0  # min_lr = initial_lr / final_div_factor
    )


def train_epoch(model, train_loader, criterion, optimizer, scheduler, device, epoch, config):
    """Train one epoch - REAL training, no shortcuts"""
    model.train()
    
    loss_meter = AverageMeter('loss')
    acc_meter = AverageMeter('acc')
    
    start_time = time.time()
    
    optimizer.zero_grad()  # Zero gradients at start
    
    for batch_idx, (features, labels, _) in enumerate(train_loader):
        # Move to device
        features = features.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(features)
        outputs_mean = outputs.mean(dim=1)
        loss = criterion(outputs_mean, labels)
        
        # Scale loss for gradient accumulation
        loss = loss / config.gradient_accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights every N steps (gradient accumulation)
        if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            
            # Update weights
            optimizer.step()
            optimizer.zero_grad()
            
            # Update scheduler every accumulated batch
            scheduler.step()
            
            # Clear MPS cache to free memory
            if device == 'mps':
                torch.mps.empty_cache()
        
        # Calculate accuracy (unscale loss for display)
        acc = calculate_accuracy(outputs, labels)
        
        # Track metrics (unscaled loss)
        loss_meter.update(loss.item() * config.gradient_accumulation_steps, features.size(0))
        acc_meter.update(acc, features.size(0))
        
        # Progress logging
        if (batch_idx + 1) % config.print_frequency == 0:
            elapsed = time.time() - start_time
            batches_done = batch_idx + 1
            batches_total = len(train_loader)
            eta = elapsed / batches_done * (batches_total - batches_done)
            
            print(f"   [{epoch:3d}][{batches_done:3d}/{batches_total:3d}] "
                  f"Loss: {loss_meter.avg:.4f} | Acc: {acc_meter.avg:6.2f}% | "
                  f"LR: {get_lr(optimizer):.6f} | ETA: {eta:.0f}s")
    
    return loss_meter.avg, acc_meter.avg


def validate_epoch(model, val_loader, criterion, device):
    """Validate - measure REAL performance"""
    model.eval()
    
    loss_meter = AverageMeter('loss')
    acc_meter = AverageMeter('acc')
    
    with torch.no_grad():
        for features, labels, _ in val_loader:
            features = features.to(device)
            labels = labels.to(device)
            
            outputs = model(features)
            outputs_mean = outputs.mean(dim=1)
            loss = criterion(outputs_mean, labels)
            
            acc = calculate_accuracy(outputs, labels)
            
            loss_meter.update(loss.item(), features.size(0))
            acc_meter.update(acc, features.size(0))
            
            # Clear cache after each batch
            if device == 'mps':
                torch.mps.empty_cache()
    
    return loss_meter.avg, acc_meter.avg


def main():
    """PROPER TRAINING - Real Learning Only"""
    
    print("\n" + "=" * 100)
    print(" " * 30 + "PROPER TRAINING SESSION")
    print(" " * 25 + "Real Learning - No Shortcuts - No Tricks")
    print("=" * 100)
    
    # Configuration
    config = ProperTrainingConfig()
    
    print(f"\n📋 Training Configuration (Optimized for Real Learning):")
    print(f"   Device: {config.device}")
    print(f"   Epochs: {config.num_epochs}")
    print(f"   Batch Size: {config.batch_size} (effective: {config.batch_size * config.gradient_accumulation_steps})")
    print(f"   Gradient Accumulation: {config.gradient_accumulation_steps} steps")
    print(f"   Learning Rate: {config.learning_rate}")
    print(f"   Weight Decay: {config.weight_decay}")
    print(f"   Scheduler: {config.scheduler_type} with {config.warmup_epochs} epoch warmup")
    print(f"   Gradient Clip: {config.grad_clip}")
    print(f"   Early Stop Patience: {config.patience}")
    
    # Load data
    print(f"\n📂 Loading datasets...")
    train_loader, val_loader, test_loader = create_data_loaders(
        batch_size=config.batch_size
    )
    print(f"   ✅ Train: {len(train_loader)} batches ({len(train_loader.dataset)} samples)")
    print(f"   ✅ Val: {len(val_loader)} batches ({len(val_loader.dataset)} samples)")
    print(f"   ✅ Test: {len(test_loader)} batches ({len(test_loader.dataset)} samples)")
    
    # Create model
    print(f"\n🧠 Creating model...")
    model = SignLanguageModel(
        num_classes=config.num_classes,
        in_channels=config.in_channels
    ).to(config.device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {total_params:,} ({trainable_params:,} trainable)")
    print(f"   Model size: {total_params * 4 / (1024**2):.2f} MB")
    
    # Setup training
    print(f"\n⚙️  Setting up training components...")
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, len(train_loader))
    
    # Weighted loss to handle class imbalance
    print(f"\n⚙️  Computing class weights for imbalanced dataset...")
    class_counts = torch.zeros(config.num_classes)
    for _, labels, _ in train_loader:
        for label in labels:
            class_counts[label] += 1
    
    # Inverse frequency weighting
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * config.num_classes
    class_weights = class_weights.to(config.device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    print(f"   ✅ Optimizer: {config.optimizer_type}")
    print(f"   ✅ Scheduler: {config.scheduler_type}")
    print(f"   ✅ Loss: CrossEntropyLoss with class weights (handles imbalance)")
    print(f"   ✅ Weight range: {class_weights.min():.2f} - {class_weights.max():.2f}")
    
    # Metrics tracking
    metrics = MetricsTracker()
    early_stopping = EarlyStopping(patience=config.patience, min_delta=0.0)
    
    best_val_acc = 0.0
    best_epoch = 0
    
    # Training loop
    print("\n" + "=" * 100)
    print("🚀 STARTING PROPER TRAINING")
    print("=" * 100)
    
    training_start = time.time()
    
    for epoch in range(1, config.num_epochs + 1):
        epoch_start = time.time()
        
        print(f"\n{'─' * 100}")
        print(f"Epoch {epoch}/{config.num_epochs}")
        print(f"{'─' * 100}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, config.device, epoch, config
        )
        
        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, config.device)
        
        # Get current learning rate (no scheduler.step() here - done in train_epoch)
        current_lr = get_lr(optimizer)
        
        # Track metrics
        metrics.update(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)
        
        # Check for improvement
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_epoch = epoch
            print(f"\n   🎉 NEW BEST! Validation Accuracy: {val_acc:.2f}%")
        
        # Print epoch summary
        epoch_time = time.time() - epoch_start
        print(f"\n   📊 Epoch {epoch} Summary:")
        print(f"      Train: Loss={train_loss:.4f}, Acc={train_acc:6.2f}%")
        print(f"      Val:   Loss={val_loss:.4f}, Acc={val_acc:6.2f}%")
        print(f"      Best:  Acc={best_val_acc:6.2f}% (Epoch {best_epoch})")
        print(f"      LR:    {current_lr:.6f}")
        print(f"      Time:  {epoch_time:.1f}s")
        
        # Save checkpoint
        if epoch % config.save_frequency == 0 or is_best:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc': best_val_acc,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc
            }
            save_checkpoint(checkpoint, is_best, config.checkpoint_dir, 
                          f'checkpoint_epoch_{epoch}.pth')
        
        # Early stopping
        if early_stopping(val_acc):
            print(f"\n⚠️  Early stopping at epoch {epoch}")
            print(f"   No improvement for {config.patience} epochs")
            break
    
    # Training complete
    total_time = time.time() - training_start
    
    print("\n" + "=" * 100)
    print(" " * 35 + "TRAINING COMPLETE")
    print("=" * 100)
    print(f"   Total Epochs: {epoch}")
    print(f"   Total Time: {total_time/3600:.1f} hours")
    print(f"   Best Validation Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print(f"   Average Time/Epoch: {total_time/epoch:.1f}s")
    print("=" * 100)
    
    # Save metrics
    metrics_path = config.log_dir / 'training_metrics_proper.json'
    metrics.save(metrics_path)
    
    print(f"\n✅ Training complete!")
    print(f"   Best model: {config.checkpoint_dir / 'best_model.pth'}")
    print(f"   Metrics: {metrics_path}")
    print(f"   Ready for evaluation!")


if __name__ == "__main__":
    main()
