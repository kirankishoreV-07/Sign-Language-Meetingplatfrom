"""
Training Utilities for Sign Language Recognition
Checkpoint management, metrics tracking, and training helpers
"""

import sys
from pathlib import Path
import torch
import json
from datetime import datetime
import numpy as np

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self, name):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    """Track training metrics across epochs"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': [],
            'epoch': []
        }
    
    def update(self, epoch, train_loss, train_acc, val_loss, val_acc, lr):
        """Update metrics for current epoch"""
        self.history['epoch'].append(epoch)
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc)
        self.history['learning_rate'].append(lr)
    
    def save(self, save_path):
        """Save metrics history to JSON"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"✅ Metrics saved to {save_path}")
    
    def load(self, load_path):
        """Load metrics history from JSON"""
        with open(load_path, 'r') as f:
            self.history = json.load(f)
        
        print(f"✅ Metrics loaded from {load_path}")
    
    def get_best_val_acc(self):
        """Get best validation accuracy and its epoch"""
        if not self.history['val_acc']:
            return 0, 0
        
        best_acc = max(self.history['val_acc'])
        best_epoch = self.history['epoch'][self.history['val_acc'].index(best_acc)]
        return best_acc, best_epoch


def save_checkpoint(state, is_best, checkpoint_dir, filename='checkpoint.pth'):
    """
    Save training checkpoint
    
    Args:
        state: Dictionary containing model state, optimizer state, etc.
        is_best: Whether this is the best model so far
        checkpoint_dir: Directory to save checkpoints
        filename: Checkpoint filename
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = checkpoint_dir / filename
    torch.save(state, filepath)
    
    if is_best:
        best_filepath = checkpoint_dir / 'best_model.pth'
        torch.save(state, best_filepath)
        print(f"   💾 Best model saved: {best_filepath}")
    
    print(f"   💾 Checkpoint saved: {filepath}")


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """
    Load checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into (optional)
    
    Returns:
        start_epoch: Epoch to resume from
        best_acc: Best accuracy so far
    """
    print(f"\n📂 Loading checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    start_epoch = checkpoint.get('epoch', 0) + 1
    best_acc = checkpoint.get('best_acc', 0)
    
    print(f"   ✅ Loaded from epoch {start_epoch - 1}")
    print(f"   ✅ Best accuracy: {best_acc:.2f}%")
    
    return start_epoch, best_acc


def calculate_accuracy(outputs, targets):
    """
    Calculate top-1 accuracy
    
    Args:
        outputs: (N, T, C) model outputs or (N, C) if already pooled
        targets: (N,) ground truth labels
    
    Returns:
        accuracy: Float accuracy percentage
    """
    # If outputs are 3D (N, T, C), take mean across time
    if outputs.dim() == 3:
        outputs = outputs.mean(dim=1)  # (N, C)
    
    # Get predictions
    _, predicted = outputs.max(dim=1)  # (N,)
    
    # Calculate accuracy
    correct = (predicted == targets).sum().item()
    total = targets.size(0)
    accuracy = 100.0 * correct / total
    
    return accuracy


def get_lr(optimizer):
    """Get current learning rate from optimizer"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


def setup_training(model, learning_rate=0.001, weight_decay=0.01):
    """
    Setup optimizer and learning rate scheduler
    
    Args:
        model: PyTorch model
        learning_rate: Initial learning rate
        weight_decay: Weight decay for regularization
    
    Returns:
        optimizer, scheduler
    """
    # Optimizer: AdamW (Adam with weight decay)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay
    )
    
    # Scheduler: Reduce LR on plateau
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # Monitor validation accuracy
        factor=0.5,  # Reduce LR by 50%
        patience=8,  # Wait 8 epochs before reducing (increased for stability)
        verbose=True,
        min_lr=1e-5  # Higher minimum to keep learning
    )
    
    return optimizer, scheduler


def setup_loss_function(num_classes=97, label_smoothing=0.1):
    """
    Setup loss function
    
    Args:
        num_classes: Number of output classes
        label_smoothing: Label smoothing factor (0.0 = no smoothing)
    
    Returns:
        criterion: Loss function
    """
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=label_smoothing
    )
    
    return criterion


def print_training_header():
    """Print training session header"""
    print("\n" + "=" * 100)
    print(" " * 35 + "TRAINING SESSION")
    print("=" * 100)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)


def print_epoch_results(epoch, train_loss, train_acc, val_loss, val_acc, lr, best_acc):
    """Print results for one epoch"""
    print(f"\n{'─' * 100}")
    print(f"📊 Epoch {epoch:3d} Results:")
    print(f"{'─' * 100}")
    print(f"   Train Loss: {train_loss:.4f}  |  Train Acc: {train_acc:6.2f}%")
    print(f"   Val Loss:   {val_loss:.4f}  |  Val Acc:   {val_acc:6.2f}%")
    print(f"   LR: {lr:.6f}  |  Best Val Acc: {best_acc:.2f}%")
    print(f"{'─' * 100}")


def print_training_summary(metrics_tracker, total_time):
    """Print training summary"""
    best_acc, best_epoch = metrics_tracker.get_best_val_acc()
    
    print("\n" + "=" * 100)
    print(" " * 35 + "TRAINING SUMMARY")
    print("=" * 100)
    print(f"   Total Epochs: {len(metrics_tracker.history['epoch'])}")
    print(f"   Total Time: {total_time // 60:.0f}m {total_time % 60:.0f}s")
    print(f"   Best Val Accuracy: {best_acc:.2f}% (Epoch {best_epoch})")
    print(f"   Final Train Loss: {metrics_tracker.history['train_loss'][-1]:.4f}")
    print(f"   Final Val Loss: {metrics_tracker.history['val_loss'][-1]:.4f}")
    print("=" * 100)


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=10, min_delta=0.001):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_acc):
        """
        Check if training should stop
        
        Args:
            val_acc: Validation accuracy for current epoch
        
        Returns:
            True if should stop, False otherwise
        """
        score = val_acc
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            print(f"   ⚠️  EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


if __name__ == "__main__":
    print("=" * 80)
    print("🧪 Testing Training Utilities")
    print("=" * 80)
    
    # Test 1: AverageMeter
    print("\n1️⃣  Testing AverageMeter...")
    meter = AverageMeter('loss')
    meter.update(0.5, n=32)
    meter.update(0.4, n=32)
    meter.update(0.3, n=32)
    print(f"   Average: {meter.avg:.4f}")
    print(f"   ✅ AverageMeter works")
    
    # Test 2: MetricsTracker
    print("\n2️⃣  Testing MetricsTracker...")
    tracker = MetricsTracker()
    tracker.update(1, 0.5, 75.0, 0.4, 80.0, 0.001)
    tracker.update(2, 0.4, 80.0, 0.35, 82.0, 0.001)
    print(f"   Epochs tracked: {len(tracker.history['epoch'])}")
    best_acc, best_epoch = tracker.get_best_val_acc()
    print(f"   Best: {best_acc:.2f}% at epoch {best_epoch}")
    print(f"   ✅ MetricsTracker works")
    
    # Test 3: Optimizer and scheduler
    print("\n3️⃣  Testing optimizer setup...")
    from features.feature_07_model.model import SignLanguageModel
    
    model = SignLanguageModel(num_classes=97, in_channels=5)
    optimizer, scheduler = setup_training(model)
    print(f"   Optimizer: {optimizer.__class__.__name__}")
    print(f"   Scheduler: {scheduler.__class__.__name__}")
    print(f"   Initial LR: {get_lr(optimizer)}")
    print(f"   ✅ Optimizer setup works")
    
    # Test 4: Loss function
    print("\n4️⃣  Testing loss function...")
    criterion = setup_loss_function()
    print(f"   Criterion: {criterion.__class__.__name__}")
    print(f"   ✅ Loss function works")
    
    # Test 5: Accuracy calculation
    print("\n5️⃣  Testing accuracy calculation...")
    outputs = torch.randn(8, 25, 97)  # (batch, time, classes)
    targets = torch.randint(0, 97, (8,))
    acc = calculate_accuracy(outputs, targets)
    print(f"   Calculated accuracy: {acc:.2f}%")
    print(f"   ✅ Accuracy calculation works")
    
    # Test 6: Early stopping
    print("\n6️⃣  Testing early stopping...")
    early_stop = EarlyStopping(patience=3)
    for i, acc in enumerate([80.0, 81.0, 81.1, 81.0, 80.9, 80.8]):
        should_stop = early_stop(acc)
        print(f"   Epoch {i+1}: acc={acc:.1f}%, stop={should_stop}")
        if should_stop:
            break
    print(f"   ✅ Early stopping works")
    
    print("\n" + "=" * 80)
    print("✅ All training utilities working correctly!")
    print("=" * 80)
