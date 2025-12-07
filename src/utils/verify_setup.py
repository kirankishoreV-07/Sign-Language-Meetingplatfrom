"""
Setup Verification Script
Checks if all dependencies are installed and working correctly
"""

import sys
from pathlib import Path

def check_python_version():
    """Check Python version"""
    print("=" * 50)
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("   ❌ Python 3.9+ required")
        return False
    print("   ✅ Python version OK")
    return True


def check_imports():
    """Check if all required packages can be imported"""
    print("\n" + "=" * 50)
    print("📦 Checking package imports...")
    
    packages = {
        "torch": "PyTorch",
        "torchvision": "TorchVision",
        "cv2": "OpenCV",
        "mediapipe": "MediaPipe",
        "numpy": "NumPy",
        "pandas": "Pandas",
        "matplotlib": "Matplotlib",
        "sklearn": "Scikit-learn",
        "tqdm": "tqdm",
    }
    
    all_ok = True
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - NOT INSTALLED")
            all_ok = False
    
    return all_ok


def check_torch_details():
    """Check PyTorch configuration"""
    print("\n" + "=" * 50)
    print("🔥 Checking PyTorch configuration...")
    
    try:
        import torch
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   GPU Device: {torch.cuda.get_device_name(0)}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("   ℹ️  Running on CPU (this is OK for Mac M1/M2)")
            if torch.backends.mps.is_available():
                print("   ✅ Apple Metal (MPS) available for GPU acceleration")
        
        return True
    except Exception as e:
        print(f"   ❌ Error checking PyTorch: {e}")
        return False


def check_mediapipe():
    """Check MediaPipe functionality"""
    print("\n" + "=" * 50)
    print("🎥 Checking MediaPipe...")
    
    try:
        import mediapipe as mp
        print(f"   MediaPipe version: {mp.__version__}")
        
        # Try to initialize Holistic
        mp_holistic = mp.solutions.holistic
        holistic = mp_holistic.Holistic(
            static_image_mode=True,
            model_complexity=1
        )
        holistic.close()
        
        print("   ✅ MediaPipe Holistic initialized successfully")
        return True
    except Exception as e:
        print(f"   ❌ MediaPipe error: {e}")
        return False


def check_directory_structure():
    """Check if project directories exist"""
    print("\n" + "=" * 50)
    print("📁 Checking directory structure...")
    
    root = Path(__file__).parent.parent
    required_dirs = [
        "data/raw",
        "data/processed",
        "data/augmented",
        "models/checkpoints",
        "models/pretrained",
        "src/preprocessing",
        "src/models",
        "src/training",
        "src/inference",
        "src/utils",
        "logs",
        "results/metrics",
        "results/visualizations",
        "configs",
    ]
    
    all_ok = True
    for dir_path in required_dirs:
        full_path = root / dir_path
        if full_path.exists():
            print(f"   ✅ {dir_path}")
        else:
            print(f"   ❌ {dir_path} - MISSING")
            all_ok = False
    
    return all_ok


def check_config():
    """Check if config file loads"""
    print("\n" + "=" * 50)
    print("⚙️  Checking configuration...")
    
    try:
        sys.path.append(str(Path(__file__).parent.parent))
        from configs.config import config
        
        print(f"   Project: {config.PROJECT_NAME}")
        print(f"   Version: {config.VERSION}")
        print(f"   Device: {config.training.DEVICE}")
        print(f"   Data dir: {config.paths.DATA_DIR}")
        print("   ✅ Configuration loaded successfully")
        return True
    except Exception as e:
        print(f"   ❌ Config error: {e}")
        return False


def main():
    """Run all verification checks"""
    print("\n")
    print("=" * 50)
    print("🚀 Sign Language Translation Project")
    print("   Setup Verification")
    print("=" * 50)
    
    checks = [
        ("Python Version", check_python_version),
        ("Package Imports", check_imports),
        ("PyTorch", check_torch_details),
        ("MediaPipe", check_mediapipe),
        ("Directory Structure", check_directory_structure),
        ("Configuration", check_config),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ Error in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 VERIFICATION SUMMARY")
    print("=" * 50)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:10} | {name}")
    
    all_passed = all(result for _, result in results)
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 ALL CHECKS PASSED!")
        print("✅ You're ready to start Feature 2: Dataset Download")
    else:
        print("⚠️  SOME CHECKS FAILED")
        print("Please fix the issues above before proceeding")
    print("=" * 50)
    print("\n")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
