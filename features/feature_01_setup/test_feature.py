"""
Feature 1: Setup Test Script
Tests if environment is properly configured
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        import torchvision
        import cv2
        import mediapipe
        import numpy
        import pandas
        import matplotlib
        import sklearn
        print("✅ All core packages imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def test_torch():
    """Test PyTorch functionality"""
    print("\nTesting PyTorch...")
    
    try:
        import torch
        
        # Create tensor
        x = torch.randn(3, 3)
        y = torch.randn(3, 3)
        z = x + y
        
        print(f"   Tensor operations: OK")
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        
        if hasattr(torch.backends, 'mps'):
            print(f"   MPS (Apple Metal) available: {torch.backends.mps.is_available()}")
        
        print("✅ PyTorch working correctly")
        return True
    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")
        return False

def test_mediapipe():
    """Test MediaPipe functionality"""
    print("\nTesting MediaPipe...")
    
    try:
        import mediapipe as mp
        import numpy as np
        
        # Initialize holistic
        mp_holistic = mp.solutions.holistic
        holistic = mp_holistic.Holistic(
            static_image_mode=True,
            model_complexity=1
        )
        
        # Create dummy image
        dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process (should not crash)
        results = holistic.process(dummy_image)
        
        holistic.close()
        
        print("   Holistic model initialized: OK")
        print("   Dummy image processed: OK")
        print("✅ MediaPipe working correctly")
        return True
    except Exception as e:
        print(f"❌ MediaPipe test failed: {e}")
        return False

def test_config():
    """Test configuration loading"""
    print("\nTesting configuration...")
    
    try:
        from configs.config import config
        
        print(f"   Project: {config.PROJECT_NAME}")
        print(f"   Version: {config.VERSION}")
        print(f"   Total landmarks: {config.data.TOTAL_LANDMARKS}")
        print(f"   Device: {config.training.DEVICE}")
        print("✅ Configuration loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return False

def test_directories():
    """Test if all directories exist"""
    print("\nTesting directory structure...")
    
    required_dirs = [
        "data/raw",
        "data/processed",
        "models/checkpoints",
        "src/utils",
        "logs",
        "results/metrics",
        "features/feature_01_setup",
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            print(f"   ✅ {dir_path}")
        else:
            print(f"   ❌ {dir_path} - MISSING")
            all_exist = False
    
    if all_exist:
        print("✅ All directories exist")
    
    return all_exist

def main():
    """Run all tests"""
    print("=" * 60)
    print("FEATURE 1: Setup Verification")
    print("=" * 60)
    
    tests = [
        ("Package Imports", test_imports),
        ("PyTorch", test_torch),
        ("MediaPipe", test_mediapipe),
        ("Configuration", test_config),
        ("Directory Structure", test_directories),
    ]
    
    results = {}
    for name, test_func in tests:
        print(f"\n{'=' * 60}")
        try:
            results[name] = test_func()
        except Exception as e:
            print(f"❌ Test '{name}' crashed: {e}")
            results[name] = False
    
    # Summary
    print(f"\n{'=' * 60}")
    print("TEST SUMMARY")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status:12} | {name}")
    
    all_passed = all(results.values())
    
    print(f"\n{'=' * 60}")
    if all_passed:
        print("🎉 FEATURE 1 COMPLETE!")
        print("✅ All tests passed")
        print("\n📝 Next steps:")
        print("   1. Mark Feature 1 as complete in PROJECT_PLAN.md")
        print("   2. Read features/feature_02_dataset/README.md")
        print("   3. Start Feature 2: Dataset Download")
    else:
        print("⚠️  FEATURE 1 INCOMPLETE")
        print("❌ Some tests failed")
        print("\n📝 Next steps:")
        print("   1. Fix failing tests")
        print("   2. Rerun this script")
        print("   3. Check features/feature_01_setup/README.md for troubleshooting")
    print("=" * 60)
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
