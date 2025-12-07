"""
Feature 1: Complete Setup Test with Real Dataset Verification
Tests environment setup and ISL-CSLRT dataset structure
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)

def test_imports():
    """Test if all required packages can be imported"""
    print("\n🔧 Test 1: Package Imports")
    print("-" * 60)
    
    packages = {
        "torch": "PyTorch",
        "cv2": "OpenCV",
        "mediapipe": "MediaPipe",
        "numpy": "NumPy",
        "pandas": "Pandas",
        "matplotlib": "Matplotlib",
        "sklearn": "Scikit-learn",
        "tqdm": "tqdm"
    }
    
    all_passed = True
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"   ✅ {name}")
        except ImportError as e:
            print(f"   ❌ {name} - {e}")
            all_passed = False
    
    return all_passed

def test_pytorch():
    """Test PyTorch configuration"""
    print("\n🔥 Test 2: PyTorch Configuration")
    print("-" * 60)
    
    try:
        import torch
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print(f"   ✅ Apple Metal (MPS) available")
            device = "mps"
        elif torch.cuda.is_available():
            print(f"   ✅ CUDA GPU available")
            device = "cuda"
        else:
            print(f"   ℹ️  Running on CPU")
            device = "cpu"
        
        print(f"   Default device: {device}")
        
        # Test tensor creation
        test_tensor = torch.randn(3, 3)
        print(f"   ✅ Tensor creation works")
        
        return True
    except Exception as e:
        print(f"   ❌ PyTorch error: {e}")
        return False

def test_mediapipe():
    """Test MediaPipe functionality"""
    print("\n🎥 Test 3: MediaPipe Functionality")
    print("-" * 60)
    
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
        
        print(f"   ✅ MediaPipe Holistic initialized successfully")
        return True
    except Exception as e:
        print(f"   ❌ MediaPipe error: {e}")
        return False

def test_directory_structure():
    """Test if required directories exist"""
    print("\n📁 Test 4: Directory Structure")
    print("-" * 60)
    
    required_dirs = [
        "data",
        "models",
        "src",
        "logs",
        "results",
        "features",
        "configs"
    ]
    
    all_exist = True
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"   ✅ {dir_name}/")
        else:
            print(f"   ❌ {dir_name}/ - MISSING")
            all_exist = False
    
    return all_exist

def test_dataset():
    """Test ISL-CSLRT dataset structure"""
    print("\n📊 Test 5: ISL-CSLRT Dataset")
    print("-" * 60)
    
    dataset_root = project_root / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
    
    if not dataset_root.exists():
        print(f"   ❌ Dataset not found at: {dataset_root}")
        return False
    
    print(f"   ✅ Dataset found")
    
    # Check main folders
    frames_dir = dataset_root / "Frames_Sentence_Level"
    csv_dir = dataset_root / "corpus_csv_files"
    
    if not frames_dir.exists():
        print(f"   ❌ Frames_Sentence_Level not found")
        return False
    
    print(f"   ✅ Frames_Sentence_Level/")
    
    # Count sentences
    sentence_folders = [f for f in frames_dir.iterdir() 
                       if f.is_dir() and not f.name.startswith('.')]
    num_sentences = len(sentence_folders)
    print(f"   ✅ {num_sentences} sentence folders found")
    
    # Check first sentence structure
    if sentence_folders:
        sample_sentence = sentence_folders[0]
        signer_folders = [f for f in sample_sentence.iterdir() 
                         if f.is_dir() and not f.name.startswith('.')]
        num_signers = len(signer_folders)
        print(f"   ✅ {num_signers} signers per sentence")
        
        # Check frames in first signer
        if signer_folders:
            sample_signer = signer_folders[0]
            frames = list(sample_signer.glob("*.jpg"))
            print(f"   ✅ Sample video has {len(frames)} frames")
    
    if csv_dir.exists():
        print(f"   ✅ CSV annotation files found")
    
    return True

def test_configuration():
    """Test if configuration loads"""
    print("\n⚙️  Test 6: Configuration System")
    print("-" * 60)
    
    try:
        from configs.config import config
        print(f"   Project: {config.PROJECT_NAME}")
        print(f"   Version: {config.VERSION}")
        print(f"   Device: {config.training.DEVICE}")
        print(f"   ✅ Configuration loaded successfully")
        return True
    except Exception as e:
        print(f"   ❌ Configuration error: {e}")
        return False

def run_all_tests():
    """Run all tests and generate report"""
    print_header("🚀 Feature 1: Project Setup Test Suite")
    print(f"\nProject Root: {project_root}")
    
    tests = [
        ("Package Imports", test_imports),
        ("PyTorch Configuration", test_pytorch),
        ("MediaPipe", test_mediapipe),
        ("Directory Structure", test_directory_structure),
        ("ISL-CSLRT Dataset", test_dataset),
        ("Configuration", test_configuration),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ Test '{name}' crashed: {e}")
            results.append((name, False))
    
    # Summary
    print_header("📊 TEST SUMMARY")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {status:12} | {name}")
    
    print(f"\n   Total: {passed}/{total} tests passed")
    
    # Final verdict
    print("\n" + "=" * 60)
    if passed == total:
        print("🎉 ALL TESTS PASSED!")
        print("✅ Feature 1 Complete!")
        print("\n📝 Next Steps:")
        print("   1. Mark Feature 1 complete in PROJECT_PLAN.md")
        print("   2. Read: features/feature_02_dataset/README.md")
        print("   3. Start Feature 2: Dataset Exploration")
    else:
        print("⚠️  SOME TESTS FAILED")
        print(f"   {total - passed} test(s) need attention")
        print("\n📝 Action Items:")
        for name, result in results:
            if not result:
                print(f"   • Fix: {name}")
    print("=" * 60)
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
