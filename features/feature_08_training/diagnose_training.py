"""
Comprehensive Training Diagnostics
Identifies issues preventing model from learning
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from features.feature_08_training.dataset import SignLanguageDataset, create_data_loaders
from features.feature_07_model.model import SignLanguageModel


def check_data_loading():
    """Check if data loads correctly"""
    print("\n" + "=" * 80)
    print("1️⃣  CHECKING DATA LOADING")
    print("=" * 80)
    
    try:
        dataset = SignLanguageDataset(split='train')
        print(f"✅ Dataset loaded: {len(dataset)} samples")
        
        # Load first sample
        features, label, length = dataset[0]
        print(f"✅ Sample shape: {features.shape}")
        print(f"✅ Label: {label} (type: {type(label)})")
        print(f"✅ Length: {length}")
        
        # Check for NaN or Inf
        if torch.isnan(features).any():
            print("❌ WARNING: NaN values in features!")
            return False
        if torch.isinf(features).any():
            print("❌ WARNING: Inf values in features!")
            return False
        
        print(f"✅ No NaN/Inf values")
        return True
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False


def check_feature_statistics():
    """Check feature distributions and scaling"""
    print("\n" + "=" * 80)
    print("2️⃣  CHECKING FEATURE STATISTICS")
    print("=" * 80)
    
    try:
        dataset = SignLanguageDataset(split='train')
        
        # Collect statistics from 100 samples
        all_features = []
        for i in range(min(100, len(dataset))):
            features, _, _ = dataset[i]
            all_features.append(features)
        
        all_features = torch.stack(all_features)  # (100, 5, T, 115)
        
        print(f"\n📊 Feature Statistics (100 samples):")
        print(f"   Shape: {all_features.shape}")
        
        # Per-channel statistics
        for channel in range(5):
            channel_data = all_features[:, channel, :, :]
            print(f"\n   Channel {channel}:")
            print(f"      Min:    {channel_data.min().item():.6f}")
            print(f"      Max:    {channel_data.max().item():.6f}")
            print(f"      Mean:   {channel_data.mean().item():.6f}")
            print(f"      Std:    {channel_data.std().item():.6f}")
            print(f"      Range:  {(channel_data.max() - channel_data.min()).item():.6f}")
        
        # Check if features are scaled
        overall_mean = all_features.mean().item()
        overall_std = all_features.std().item()
        
        print(f"\n   Overall Statistics:")
        print(f"      Mean:   {overall_mean:.6f}")
        print(f"      Std:    {overall_std:.6f}")
        
        # Diagnosis
        if abs(overall_mean) > 1.0:
            print(f"\n   ⚠️  WARNING: Mean is large ({overall_mean:.2f})")
            print(f"   ⚠️  Features may need normalization!")
            return False
        elif overall_std > 10.0 or overall_std < 0.01:
            print(f"\n   ⚠️  WARNING: Std is unusual ({overall_std:.2f})")
            print(f"   ⚠️  Features may need scaling!")
            return False
        else:
            print(f"\n   ✅ Feature scaling looks reasonable")
            return True
            
    except Exception as e:
        print(f"❌ Feature statistics check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_label_distribution():
    """Check label distribution"""
    print("\n" + "=" * 80)
    print("3️⃣  CHECKING LABEL DISTRIBUTION")
    print("=" * 80)
    
    try:
        dataset = SignLanguageDataset(split='train')
        
        labels = []
        for i in range(len(dataset)):
            _, label, _ = dataset[i]
            labels.append(label)
        
        labels = np.array(labels)
        unique_labels = np.unique(labels)
        
        print(f"✅ Total samples: {len(labels)}")
        print(f"✅ Unique labels: {len(unique_labels)}")
        print(f"✅ Label range: {labels.min()} to {labels.max()}")
        
        # Check distribution
        label_counts = np.bincount(labels)
        print(f"\n📊 Label Distribution:")
        print(f"   Min count: {label_counts.min()}")
        print(f"   Max count: {label_counts.max()}")
        print(f"   Mean count: {label_counts.mean():.1f}")
        
        # Check for issues
        if len(unique_labels) != 97:
            print(f"\n   ⚠️  WARNING: Expected 97 classes, got {len(unique_labels)}")
            return False
        
        if label_counts.min() < 5:
            print(f"\n   ⚠️  WARNING: Some classes have very few samples")
            return False
        
        print(f"\n   ✅ Label distribution looks good")
        return True
        
    except Exception as e:
        print(f"❌ Label check failed: {e}")
        return False


def check_model_forward():
    """Check if model forward pass works"""
    print("\n" + "=" * 80)
    print("4️⃣  CHECKING MODEL FORWARD PASS")
    print("=" * 80)
    
    try:
        model = SignLanguageModel(num_classes=97, in_channels=5)
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(2, 5, 150, 115)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✅ Model forward pass successful")
        print(f"✅ Input shape: {dummy_input.shape}")
        print(f"✅ Output shape: {output.shape}")
        
        # Check for NaN
        if torch.isnan(output).any():
            print(f"❌ WARNING: NaN in model output!")
            return False
        
        print(f"✅ No NaN in output")
        return True
        
    except Exception as e:
        print(f"❌ Model forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_gradient_flow():
    """Check if gradients flow through model"""
    print("\n" + "=" * 80)
    print("5️⃣  CHECKING GRADIENT FLOW")
    print("=" * 80)
    
    try:
        model = SignLanguageModel(num_classes=97, in_channels=5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        criterion = torch.nn.CrossEntropyLoss()
        
        # Create dummy batch
        features = torch.randn(4, 5, 150, 115)
        labels = torch.randint(0, 97, (4,))
        
        # Forward pass
        model.train()
        outputs = model(features)
        outputs_mean = outputs.mean(dim=1)
        loss = criterion(outputs_mean, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Check gradients
        has_gradients = False
        grad_norms = []
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_gradients = True
                grad_norm = param.grad.norm().item()
                grad_norms.append(grad_norm)
        
        if not has_gradients:
            print(f"❌ No gradients computed!")
            return False
        
        print(f"✅ Gradients computed")
        print(f"✅ Number of parameters with gradients: {len(grad_norms)}")
        print(f"✅ Gradient norm range: {min(grad_norms):.6f} to {max(grad_norms):.6f}")
        print(f"✅ Mean gradient norm: {np.mean(grad_norms):.6f}")
        
        # Check for vanishing/exploding gradients
        if max(grad_norms) > 100:
            print(f"⚠️  WARNING: Large gradients detected (exploding gradients)")
            return False
        elif max(grad_norms) < 1e-7:
            print(f"⚠️  WARNING: Very small gradients (vanishing gradients)")
            return False
        
        print(f"✅ Gradient magnitudes look good")
        return True
        
    except Exception as e:
        print(f"❌ Gradient check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_overfitting_ability():
    """Critical test: Can model overfit on a single batch?"""
    print("\n" + "=" * 80)
    print("6️⃣  OVERFITTING TEST (Critical!)")
    print("=" * 80)
    print("Testing if model CAN learn by overfitting 1 batch...")
    print("If this fails, the model architecture has issues!")
    
    try:
        # Load one batch
        train_loader, _, _ = create_data_loaders(batch_size=8)
        features, labels, _ = next(iter(train_loader))
        
        print(f"\n📊 Test Setup:")
        print(f"   Batch size: {features.shape[0]}")
        print(f"   Features shape: {features.shape}")
        print(f"   Unique labels in batch: {len(torch.unique(labels))}")
        
        # Create model
        model = SignLanguageModel(num_classes=97, in_channels=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # High LR for quick overfitting
        criterion = torch.nn.CrossEntropyLoss()
        
        print(f"\n🔥 Training on single batch (50 iterations)...")
        
        losses = []
        accs = []
        
        for i in range(50):
            model.train()
            optimizer.zero_grad()
            
            # Forward
            outputs = model(features)
            outputs_mean = outputs.mean(dim=1)
            loss = criterion(outputs_mean, labels)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            # Calculate accuracy
            _, predicted = outputs_mean.max(dim=1)
            acc = (predicted == labels).float().mean().item() * 100
            
            losses.append(loss.item())
            accs.append(acc)
            
            if (i + 1) % 10 == 0:
                print(f"   Iter {i+1:2d}: Loss={loss.item():.4f}, Acc={acc:5.1f}%")
        
        # Evaluation
        final_loss = losses[-1]
        final_acc = accs[-1]
        
        print(f"\n📊 Results:")
        print(f"   Initial Loss: {losses[0]:.4f}")
        print(f"   Final Loss:   {final_loss:.4f}")
        print(f"   Initial Acc:  {accs[0]:.1f}%")
        print(f"   Final Acc:    {final_acc:.1f}%")
        
        # Diagnosis
        if final_acc < 80:
            print(f"\n❌ CRITICAL: Model cannot overfit!")
            print(f"   Expected: >90% accuracy on same batch")
            print(f"   Got: {final_acc:.1f}%")
            print(f"\n   Possible causes:")
            print(f"   - Model architecture issue")
            print(f"   - Feature scaling problem")
            print(f"   - Learning rate too low")
            return False
        else:
            print(f"\n✅ SUCCESS: Model CAN learn!")
            print(f"   Achieved {final_acc:.1f}% on single batch")
            return True
            
    except Exception as e:
        print(f"❌ Overfitting test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all diagnostics"""
    print("\n" + "=" * 80)
    print("🔍 COMPREHENSIVE TRAINING DIAGNOSTICS")
    print("=" * 80)
    print("This will identify why your model isn't learning...")
    
    results = {}
    
    # Run all checks
    results['data_loading'] = check_data_loading()
    results['feature_stats'] = check_feature_statistics()
    results['label_dist'] = check_label_distribution()
    results['model_forward'] = check_model_forward()
    results['gradient_flow'] = check_gradient_flow()
    results['overfitting'] = check_overfitting_ability()
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 DIAGNOSTIC SUMMARY")
    print("=" * 80)
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {check.replace('_', ' ').title()}")
    
    total_passed = sum(results.values())
    total_checks = len(results)
    
    print("=" * 80)
    print(f"Results: {total_passed}/{total_checks} checks passed")
    print("=" * 80)
    
    # Recommendations
    print("\n" + "=" * 80)
    print("🔧 RECOMMENDED FIXES")
    print("=" * 80)
    
    if not results['feature_stats']:
        print("\n1. FEATURE NORMALIZATION ISSUE")
        print("   → Features need proper scaling/normalization")
        print("   → Run: python features/feature_08_training/fix_dataset.py")
    
    if not results['overfitting']:
        print("\n2. MODEL CANNOT LEARN")
        print("   → Critical architecture or data issue")
        print("   → Check model architecture and feature engineering")
    
    if not results['gradient_flow']:
        print("\n3. GRADIENT FLOW ISSUE")
        print("   → Gradients vanishing or exploding")
        print("   → May need gradient clipping or different architecture")
    
    if total_passed == total_checks:
        print("\n✅ ALL CHECKS PASSED!")
        print("   The issue might be:")
        print("   1. Learning rate too low (try 0.001 → 0.01)")
        print("   2. Need more epochs")
        print("   3. Batch size too small")
    else:
        print(f"\n❌ {total_checks - total_passed} issues found!")
        print("   Fix these before continuing training")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
