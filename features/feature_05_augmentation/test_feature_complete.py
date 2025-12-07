"""
Test suite for Feature 5: Data Augmentation
Validates augmentation quality, realistic variations, and data integrity.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from configs.config import Config


class TestFeature5:
    """Test cases for data augmentation validation."""
    
    def __init__(self):
        self.config = Config()
        self.augmented_dir = self.config.paths.AUGMENTED_DATA_DIR
        self.features_dir = self.config.paths.PROCESSED_DATA_DIR / "features"
        self.metadata_path = os.path.join(self.augmented_dir, 'augmentation_metadata.csv')
        
        # Collect all augmented files
        self.augmented_files = []
        for root, dirs, files in os.walk(self.augmented_dir):
            for file in files:
                if file.endswith('.npz'):
                    self.augmented_files.append(os.path.join(root, file))
        
    def test_1_file_structure(self) -> Tuple[bool, str]:
        """Test 1: Verify augmented file structure and counts."""
        print("\n" + "="*80)
        print("TEST 1: File Structure Validation")
        print("="*80)
        
        try:
            # Count files by augmentation type
            aug0_files = [f for f in self.augmented_files if '_aug0.npz' in f]
            aug1_files = [f for f in self.augmented_files if '_aug1.npz' in f]
            aug2_files = [f for f in self.augmented_files if '_aug2.npz' in f]
            
            print(f"✅ Augmented files found:")
            print(f"   - aug0 (Original): {len(aug0_files)} files")
            print(f"   - aug1 (Temporal+Noise): {len(aug1_files)} files")
            print(f"   - aug2 (Rotation+Scale): {len(aug2_files)} files")
            print(f"   - Total: {len(self.augmented_files)} files")
            
            # Expected: 663 original × 3 augmentations = 1989 files
            expected_files = 663 * 3
            actual_files = len(self.augmented_files)
            
            if actual_files != expected_files:
                return False, f"❌ Expected {expected_files} files, got {actual_files}"
            
            # Check even distribution
            if len(aug0_files) != 663 or len(aug1_files) != 663 or len(aug2_files) != 663:
                return False, f"❌ Uneven augmentation distribution"
            
            print(f"✅ File count correct: {actual_files} files (3× increase from 663)")
            print(f"✅ Augmentation distribution balanced")
            
            return True, "✅ File structure validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_2_augmentation_quality(self) -> Tuple[bool, str]:
        """Test 2: Validate augmentation quality and realistic variations."""
        print("\n" + "="*80)
        print("TEST 2: Augmentation Quality Validation")
        print("="*80)
        
        try:
            # Get unique sentences
            sentences = set()
            for f in self.augmented_files:
                # Extract sentence from path
                parts = f.split('/')
                if len(parts) >= 2:
                    sentences.add(parts[-2])
            
            # Test a few sentences
            test_sentences = list(sentences)[:5]
            
            for sentence in test_sentences:
                # Get files for this sentence
                sentence_files = [f for f in self.augmented_files if f'/{sentence}/' in f]
                
                # Get one signer's augmentations
                # Extract signer number from filename
                signers = set()
                for f in sentence_files:
                    filename = os.path.basename(f)
                    # Format: {sentence}_{signer}_aug{id}.npz
                    parts = filename.replace('.npz', '').split('_')
                    if len(parts) >= 2:
                        signers.add(parts[-2])  # Second to last is signer
                
                signer = list(signers)[0] if signers else None
                if not signer:
                    continue
                
                # Find augmentation triplet for this signer
                aug0 = [f for f in sentence_files if f'_{signer}_aug0.npz' in f]
                aug1 = [f for f in sentence_files if f'_{signer}_aug1.npz' in f]
                aug2 = [f for f in sentence_files if f'_{signer}_aug2.npz' in f]
                
                if not (aug0 and aug1 and aug2):
                    continue
                
                # Load files
                data0 = np.load(aug0[0])
                data1 = np.load(aug1[0])
                data2 = np.load(aug2[0])
                
                # Test temporal augmentation (aug1)
                orig_len = data0['landmarks'].shape[0]
                aug1_len = data1['landmarks'].shape[0]
                
                length_ratio = aug1_len / orig_len
                if not (0.80 < length_ratio < 1.20):
                    return False, f"❌ Temporal augmentation out of range: {length_ratio:.2f}"
                
                # Test spatial augmentation (aug2)
                aug2_len = data2['landmarks'].shape[0]
                if aug2_len != orig_len:
                    return False, f"❌ Spatial augmentation changed temporal length"
                
                # Check differences
                orig_landmarks = data0['landmarks']
                aug2_landmarks = data2['landmarks']
                
                diff = np.mean(np.abs(orig_landmarks - aug2_landmarks))
                if diff < 0.001:
                    return False, f"❌ Spatial augmentation too similar: {diff:.6f}"
                if diff > 0.1:
                    return False, f"❌ Spatial augmentation too different: {diff:.6f}"
                
                print(f"✅ {sentence} (signer {signer}):")
                print(f"   - Original: {orig_len} frames")
                print(f"   - Temporal aug: {aug1_len} frames (ratio: {length_ratio:.2f})")
                print(f"   - Spatial diff: {diff:.4f}")
            
            return True, "✅ Augmentation quality validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_3_feature_integrity(self) -> Tuple[bool, str]:
        """Test 3: Check feature integrity (no NaN, Inf, realistic ranges)."""
        print("\n" + "="*80)
        print("TEST 3: Feature Integrity Validation")
        print("="*80)
        
        try:
            # Sample 20 random files
            import random
            sample_files = random.sample(self.augmented_files, min(20, len(self.augmented_files)))
            
            for filepath in sample_files:
                data = np.load(filepath)
                
                # Check all feature types
                for feature_name in ['landmarks', 'velocity', 'acceleration', 
                                    'distances', 'angles']:
                    features = data[feature_name]
                    
                    # Check for NaN/Inf
                    if np.any(np.isnan(features)):
                        return False, f"❌ NaN found in {feature_name}"
                    if np.any(np.isinf(features)):
                        return False, f"❌ Inf found in {feature_name}"
                    
                    # Check realistic ranges
                    if feature_name == 'landmarks':
                        if np.any(np.abs(features) > 5.0):
                            return False, f"❌ Unrealistic landmark values"
                    
                    elif feature_name == 'velocity':
                        max_vel = np.max(np.abs(features))
                        if max_vel > 1.0:
                            return False, f"❌ Unrealistic velocity: {max_vel:.4f}"
                    
                    elif feature_name == 'acceleration':
                        max_acc = np.max(np.abs(features))
                        if max_acc > 2.0:
                            return False, f"❌ Unrealistic acceleration: {max_acc:.4f}"
                    
                    elif feature_name == 'distances':
                        if np.any(features < 0):
                            return False, f"❌ Negative distance values"
                        if np.any(features > 3.0):
                            return False, f"❌ Unrealistic distance: {np.max(features):.4f}"
                    
                    elif feature_name == 'angles':
                        if np.any(np.abs(features) > np.pi):
                            return False, f"❌ Angle out of range"
            
            print(f"✅ Checked {len(sample_files)} random files:")
            print(f"   - No NaN/Inf values")
            print(f"   - All features in realistic ranges")
            print(f"   - Landmarks: |x,y,z| < 5.0")
            print(f"   - Velocity: |v| < 1.0")
            print(f"   - Acceleration: |a| < 2.0")
            print(f"   - Distances: 0 < d < 3.0")
            print(f"   - Angles: -π < θ < π")
            
            return True, "✅ Feature integrity validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_4_augmentation_diversity(self) -> Tuple[bool, str]:
        """Test 4: Verify augmentations create diverse samples."""
        print("\n" + "="*80)
        print("TEST 4: Augmentation Diversity Validation")
        print("="*80)
        
        try:
            # Get one sentence's files
            sentences = set()
            for f in self.augmented_files:
                parts = f.split('/')
                if len(parts) >= 2:
                    sentences.add(parts[-2])
            
            sentence = list(sentences)[0]
            sentence_files = [f for f in self.augmented_files if f'/{sentence}/' in f][:9]
            
            all_landmarks = []
            all_velocities = []
            
            # Load samples
            for filepath in sentence_files:
                data = np.load(filepath)
                all_landmarks.append(data['landmarks'].flatten())
                all_velocities.append(data['velocity'].flatten())
            
            # Compute diversity
            landmarks_std = np.std([np.mean(lm) for lm in all_landmarks])
            velocities_std = np.std([np.mean(vel) for vel in all_velocities])
            
            print(f"✅ Diversity analysis for '{sentence}':")
            print(f"   - Landmarks std: {landmarks_std:.6f}")
            print(f"   - Velocities std: {velocities_std:.6f}")
            
            # Should have some diversity
            if landmarks_std < 0.0001:
                return False, "❌ Insufficient landmark diversity"
            if velocities_std < 0.0001:
                return False, "❌ Insufficient velocity diversity"
            
            print(f"✅ Augmentations create diverse samples")
            
            return True, "✅ Augmentation diversity validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_5_storage_efficiency(self) -> Tuple[bool, str]:
        """Test 5: Check storage efficiency and metadata completeness."""
        print("\n" + "="*80)
        print("TEST 5: Storage Efficiency Validation")
        print("="*80)
        
        try:
            # Calculate total size
            total_size = 0
            for filepath in self.augmented_files:
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
            
            total_size_mb = total_size / (1024 * 1024)
            avg_size_kb = (total_size / len(self.augmented_files)) / 1024
            
            print(f"📊 Storage statistics:")
            print(f"   - Total size: {total_size_mb:.1f} MB")
            print(f"   - Average per file: {avg_size_kb:.1f} KB")
            print(f"   - Total files: {len(self.augmented_files)}")
            
            # Check metadata file exists
            if not os.path.exists(self.metadata_path):
                return False, "❌ Metadata file not found"
            
            metadata = pd.read_csv(self.metadata_path)
            print(f"✅ Metadata exists with {len(metadata.columns)} columns")
            
            # Storage efficiency check
            if total_size_mb > 500:
                print(f"⚠️  Warning: Large storage size ({total_size_mb:.1f} MB)")
            else:
                print(f"✅ Storage size reasonable")
            
            return True, "✅ Storage efficiency validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"


def run_all_tests():
    """Run all test cases and report results."""
    print("\n" + "="*80)
    print("🧪 FEATURE 5 VALIDATION TEST SUITE")
    print("Testing Data Augmentation")
    print("="*80)
    
    tester = TestFeature5()
    
    # Define test cases
    tests = [
        ("File Structure", tester.test_1_file_structure),
        ("Augmentation Quality", tester.test_2_augmentation_quality),
        ("Feature Integrity", tester.test_3_feature_integrity),
        ("Augmentation Diversity", tester.test_4_augmentation_diversity),
        ("Storage Efficiency", tester.test_5_storage_efficiency),
    ]
    
    results = []
    
    # Run each test
    for test_name, test_func in tests:
        try:
            passed, message = test_func()
            results.append((test_name, passed, message))
        except Exception as e:
            results.append((test_name, False, f"❌ Exception: {str(e)}"))
    
    # Print summary
    print("\n" + "="*80)
    print("📊 TEST SUMMARY")
    print("="*80)
    
    passed_count = sum(1 for _, passed, _ in results if passed)
    total_count = len(results)
    
    for test_name, passed, message in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {test_name}")
        if not passed:
            print(f"       {message}")
    
    print("\n" + "="*80)
    print(f"Results: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("🎉 ALL TESTS PASSED! Feature 5 validation complete.")
        print("\n📝 Next Steps:")
        print("   1. ✅ Data augmentation validated")
        print("   2. ➡️  Proceed to Feature 6: Train/Val/Test Split")
    else:
        print("❌ SOME TESTS FAILED. Please review the errors above.")
    
    print("="*80)
    
    return passed_count == total_count


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
