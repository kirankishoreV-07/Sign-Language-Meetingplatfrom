"""
Feature 8: Training Pipeline - Complete Test Suite
Tests dataset loading, training utilities, and training setup
"""

import sys
from pathlib import Path
import torch

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from features.feature_08_training.dataset import (
    SignLanguageDataset,
    create_data_loaders
)
from features.feature_08_training.train_utils import (
    AverageMeter,
    MetricsTracker,
    EarlyStopping,
    setup_training,
    setup_loss_function,
    calculate_accuracy,
    get_lr
)
from features.feature_07_model.model import SignLanguageModel


def test_dataset():
    """Test 1: Dataset Loading"""
    print("\n" + "=" * 80)
    print("Test 1: Dataset Loading")
    print("=" * 80)
    
    try:
        # Test train dataset
        train_dataset = SignLanguageDataset(split='train')
        print(f"✅ Train dataset: {len(train_dataset)} samples")
        
        # Test val dataset
        val_dataset = SignLanguageDataset(split='val')
        print(f"✅ Val dataset: {len(val_dataset)} samples")
        
        # Test test dataset
        test_dataset = SignLanguageDataset(split='test')
        print(f"✅ Test dataset: {len(test_dataset)} samples")
        
        # Test data loading
        features, label, length = train_dataset[0]
        print(f"✅ Sample shape: {features.shape}")
        print(f"✅ Label: {label}")
        print(f"✅ Length: {length}")
        
        assert features.shape[0] == 5, "Features should have 5 channels"
        assert features.shape[2] == 115, "Features should have 115 nodes"
        
        return True
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
        return False


def test_data_loaders():
    """Test 2: Data Loaders"""
    print("\n" + "=" * 80)
    print("Test 2: Data Loaders")
    print("=" * 80)
    
    try:
        train_loader, val_loader, test_loader = create_data_loaders(batch_size=4)
        
        print(f"✅ Train loader: {len(train_loader)} batches")
        print(f"✅ Val loader: {len(val_loader)} batches")
        print(f"✅ Test loader: {len(test_loader)} batches")
        
        # Test batch loading
        features, labels, lengths = next(iter(train_loader))
        print(f"✅ Batch features shape: {features.shape}")
        print(f"✅ Batch labels shape: {labels.shape}")
        print(f"✅ Batch lengths: {lengths}")
        
        assert features.shape[0] <= 4, "Batch size should be <= 4"
        assert features.shape[1] == 5, "Features should have 5 channels"
        
        return True
    except Exception as e:
        print(f"❌ Data loader test failed: {e}")
        return False


def test_training_utilities():
    """Test 3: Training Utilities"""
    print("\n" + "=" * 80)
    print("Test 3: Training Utilities")
    print("=" * 80)
    
    try:
        # Test AverageMeter
        meter = AverageMeter('loss')
        meter.update(0.5, n=32)
        meter.update(0.3, n=32)
        assert abs(meter.avg - 0.4) < 0.01, "AverageMeter calculation wrong"
        print(f"✅ AverageMeter works (avg={meter.avg:.4f})")
        
        # Test MetricsTracker
        tracker = MetricsTracker()
        tracker.update(1, 0.5, 75.0, 0.4, 80.0, 0.001)
        tracker.update(2, 0.4, 80.0, 0.35, 85.0, 0.001)
        best_acc, best_epoch = tracker.get_best_val_acc()
        assert best_acc == 85.0, "MetricsTracker best accuracy wrong"
        print(f"✅ MetricsTracker works (best={best_acc:.2f}% at epoch {best_epoch})")
        
        # Test EarlyStopping
        early_stop = EarlyStopping(patience=3)
        should_stop = False
        for acc in [80.0, 81.0, 81.1, 81.0, 80.9, 80.8]:
            should_stop = early_stop(acc)
        assert should_stop, "EarlyStopping should trigger"
        print(f"✅ EarlyStopping works (triggered after patience)")
        
        return True
    except Exception as e:
        print(f"❌ Training utilities test failed: {e}")
        return False


def test_model_setup():
    """Test 4: Model Setup"""
    print("\n" + "=" * 80)
    print("Test 4: Model Setup")
    print("=" * 80)
    
    try:
        # Create model
        model = SignLanguageModel(num_classes=97, in_channels=5)
        print(f"✅ Model created")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✅ Total parameters: {total_params:,}")
        
        # Setup optimizer
        optimizer, scheduler = setup_training(model)
        print(f"✅ Optimizer: {optimizer.__class__.__name__}")
        print(f"✅ Scheduler: {scheduler.__class__.__name__}")
        print(f"✅ Initial LR: {get_lr(optimizer)}")
        
        # Setup loss
        criterion = setup_loss_function()
        print(f"✅ Loss function: {criterion.__class__.__name__}")
        
        return True
    except Exception as e:
        print(f"❌ Model setup test failed: {e}")
        return False


def test_forward_pass():
    """Test 5: Forward Pass"""
    print("\n" + "=" * 80)
    print("Test 5: Forward Pass")
    print("=" * 80)
    
    try:
        # Create model
        model = SignLanguageModel(num_classes=97, in_channels=5)
        model.eval()
        
        # Create dummy input
        batch_size = 4
        features = torch.randn(batch_size, 5, 150, 115)
        
        # Forward pass (model doesn't use lengths in forward)
        with torch.no_grad():
            outputs = model(features)
        
        print(f"✅ Input shape: {features.shape}")
        print(f"✅ Output shape: {outputs.shape}")
        
        # Check output shape
        assert outputs.shape[0] == batch_size, "Batch size mismatch"
        assert outputs.shape[2] == 97, "Number of classes mismatch"
        print(f"✅ Forward pass works")
        
        # Test accuracy calculation
        labels = torch.randint(0, 97, (batch_size,))
        acc = calculate_accuracy(outputs, labels)
        print(f"✅ Accuracy calculation works (acc={acc:.2f}%)")
        
        return True
    except Exception as e:
        print(f"❌ Forward pass test failed: {e}")
        return False


def test_training_step():
    """Test 6: Training Step"""
    print("\n" + "=" * 80)
    print("Test 6: Training Step")
    print("=" * 80)
    
    try:
        # Setup
        model = SignLanguageModel(num_classes=97, in_channels=5)
        optimizer, _ = setup_training(model)
        criterion = setup_loss_function()
        
        # Get one batch
        train_loader, _, _ = create_data_loaders(batch_size=4)
        features, labels, lengths = next(iter(train_loader))
        
        # Training step
        model.train()
        optimizer.zero_grad()
        
        # Forward (model doesn't use lengths in forward)
        outputs = model(features)
        outputs_mean = outputs.mean(dim=1)
        loss = criterion(outputs_mean, labels)
        
        # Backward
        loss.backward()
        optimizer.step()
        
        print(f"✅ Training step completed")
        print(f"✅ Loss: {loss.item():.4f}")
        
        # Calculate accuracy
        acc = calculate_accuracy(outputs, labels)
        print(f"✅ Accuracy: {acc:.2f}%")
        
        return True
    except Exception as e:
        print(f"❌ Training step test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 80)
    print("🧪 FEATURE 8: TRAINING PIPELINE - TEST SUITE")
    print("=" * 80)
    
    tests = [
        ("Dataset Loading", test_dataset),
        ("Data Loaders", test_data_loaders),
        ("Training Utilities", test_training_utilities),
        ("Model Setup", test_model_setup),
        ("Forward Pass", test_forward_pass),
        ("Training Step", test_training_step)
    ]
    
    results = []
    for name, test_func in tests:
        result = test_func()
        results.append((name, result))
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {name}")
    
    print("=" * 80)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("=" * 80)
        print("✅ FEATURE 8 COMPLETE: TRAINING PIPELINE READY")
        print("=" * 80)
        print("\n📋 Ready for Feature 9: Training Loop")
        print("   Run: python features/feature_08_training/setup_training.py")
    else:
        print("=" * 80)
        print("❌ Some tests failed. Please fix before proceeding.")
        print("=" * 80)


if __name__ == "__main__":
    main()
