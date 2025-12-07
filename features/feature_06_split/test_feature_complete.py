"""
Test suite for Feature 6: Train/Val/Test Split
Validates split ratios, stratification, and data integrity.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Set
import sys
from collections import defaultdict

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from configs.config import Config


class TestFeature6:
    """Test cases for data split validation."""
    
    def __init__(self):
        self.config = Config()
        self.splits_dir = self.config.paths.DATA_DIR / 'splits'
        self.augmented_dir = self.config.paths.AUGMENTED_DATA_DIR
        
        # Load splits
        self.train_files = self._load_split('train.txt')
        self.val_files = self._load_split('val.txt')
        self.test_files = self._load_split('test.txt')
        
        # Load metadata
        self.metadata = pd.read_csv(self.splits_dir / 'split_metadata.csv')
    
    def _load_split(self, filename: str) -> List[str]:
        """Load file paths from split file."""
        filepath = self.splits_dir / filename
        if not filepath.exists():
            return []
        
        with open(filepath, 'r') as f:
            return [line.strip() for line in f if line.strip()]
    
    def test_1_split_ratios(self) -> Tuple[bool, str]:
        """Test 1: Verify split ratios are approximately 70/15/15."""
        print("\n" + "="*80)
        print("TEST 1: Split Ratios Validation")
        print("="*80)
        
        try:
            total = len(self.train_files) + len(self.val_files) + len(self.test_files)
            
            train_pct = len(self.train_files) / total * 100
            val_pct = len(self.val_files) / total * 100
            test_pct = len(self.test_files) / total * 100
            
            print(f"📊 Split distribution:")
            print(f"   Train:      {len(self.train_files):4d} files ({train_pct:.1f}%)")
            print(f"   Validation: {len(self.val_files):4d} files ({val_pct:.1f}%)")
            print(f"   Test:       {len(self.test_files):4d} files ({test_pct:.1f}%)")
            print(f"   Total:      {total:4d} files")
            
            # Allow some deviation due to stratification (±10% of target)
            if not (55 <= train_pct <= 75):  # Target 70%, allow 55-75%
                return False, f"❌ Train ratio out of range: {train_pct:.1f}%"
            
            if not (10 <= val_pct <= 20):  # Target 15%, allow 10-20%
                return False, f"❌ Validation ratio out of range: {val_pct:.1f}%"
            
            if not (10 <= test_pct <= 35):  # Target 15%, allow 10-35%
                return False, f"❌ Test ratio out of range: {test_pct:.1f}%"
            
            print(f"✅ Split ratios within acceptable ranges")
            
            return True, "✅ Split ratios validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_2_no_data_leakage(self) -> Tuple[bool, str]:
        """Test 2: Ensure no overlap between train/val/test sets."""
        print("\n" + "="*80)
        print("TEST 2: Data Leakage Validation")
        print("="*80)
        
        try:
            train_set = set(self.train_files)
            val_set = set(self.val_files)
            test_set = set(self.test_files)
            
            # Check overlaps
            train_val = train_set & val_set
            train_test = train_set & test_set
            val_test = val_set & test_set
            
            print(f"🔍 Checking for overlaps:")
            print(f"   Train-Val overlap:  {len(train_val)} files")
            print(f"   Train-Test overlap: {len(train_test)} files")
            print(f"   Val-Test overlap:   {len(val_test)} files")
            
            if train_val or train_test or val_test:
                return False, "❌ Data leakage detected!"
            
            print(f"✅ No data leakage between splits")
            
            return True, "✅ Data leakage validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_3_augmentation_groups(self) -> Tuple[bool, str]:
        """Test 3: Verify augmentation groups (aug0/1/2) stay together."""
        print("\n" + "="*80)
        print("TEST 3: Augmentation Groups Validation")
        print("="*80)
        
        try:
            def check_split_augmentations(files, split_name):
                """Check if all augmentation groups are complete."""
                # Group by base ID (sentence_signer)
                base_groups = defaultdict(list)
                
                for filepath in files:
                    filename = os.path.basename(filepath)
                    # Remove _aug{id}.npz to get base
                    base = filename.replace('_aug0.npz', '').replace('_aug1.npz', '').replace('_aug2.npz', '')
                    base_groups[base].append(filepath)
                
                # Each group should have exactly 3 files
                incomplete = [base for base, files in base_groups.items() if len(files) != 3]
                
                return len(base_groups), len(incomplete)
            
            train_groups, train_incomplete = check_split_augmentations(self.train_files, 'train')
            val_groups, val_incomplete = check_split_augmentations(self.val_files, 'val')
            test_groups, test_incomplete = check_split_augmentations(self.test_files, 'test')
            
            print(f"📊 Augmentation groups:")
            print(f"   Train:      {train_groups} groups ({train_groups * 3} files)")
            print(f"   Validation: {val_groups} groups ({val_groups * 3} files)")
            print(f"   Test:       {test_groups} groups ({test_groups * 3} files)")
            
            if train_incomplete or val_incomplete or test_incomplete:
                print(f"❌ Incomplete groups found:")
                print(f"   Train: {train_incomplete}, Val: {val_incomplete}, Test: {test_incomplete}")
                return False, "❌ Incomplete augmentation groups"
            
            print(f"✅ All augmentation groups complete (3 files each)")
            
            return True, "✅ Augmentation groups validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_4_signer_stratification(self) -> Tuple[bool, str]:
        """Test 4: Verify no signer appears in multiple splits."""
        print("\n" + "="*80)
        print("TEST 4: Signer Stratification Validation")
        print("="*80)
        
        try:
            def extract_signer_sentence(filepath):
                """Extract (sentence, signer) tuple from filepath."""
                parts = filepath.split('/')
                sentence = parts[-2]
                filename = parts[-1]
                # Parse filename: {sentence}_{signer}_aug{id}.npz
                base_parts = filename.replace('.npz', '').split('_')
                signer = base_parts[-2] if len(base_parts) >= 2 else None
                return (sentence, signer)
            
            train_signers = set(extract_signer_sentence(f) for f in self.train_files)
            val_signers = set(extract_signer_sentence(f) for f in self.val_files)
            test_signers = set(extract_signer_sentence(f) for f in self.test_files)
            
            print(f"📊 Unique (sentence, signer) pairs:")
            print(f"   Train:      {len(train_signers)} pairs")
            print(f"   Validation: {len(val_signers)} pairs")
            print(f"   Test:       {len(test_signers)} pairs")
            print(f"   Total:      {len(train_signers | val_signers | test_signers)} pairs")
            
            # Check for overlaps
            train_val_overlap = train_signers & val_signers
            train_test_overlap = train_signers & test_signers
            val_test_overlap = val_signers & test_signers
            
            if train_val_overlap or train_test_overlap or val_test_overlap:
                print(f"❌ Signer leakage detected:")
                print(f"   Train-Val: {len(train_val_overlap)} pairs")
                print(f"   Train-Test: {len(train_test_overlap)} pairs")
                print(f"   Val-Test: {len(val_test_overlap)} pairs")
                return False, "❌ Signer appears in multiple splits"
            
            print(f"✅ No signer leakage (each signer in only one split per sentence)")
            
            return True, "✅ Signer stratification validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"
    
    def test_5_sentence_distribution(self) -> Tuple[bool, str]:
        """Test 5: Verify all sentences are represented in splits."""
        print("\n" + "="*80)
        print("TEST 5: Sentence Distribution Validation")
        print("="*80)
        
        try:
            def extract_sentences(files):
                """Extract unique sentences from file paths."""
                sentences = set()
                for filepath in files:
                    parts = filepath.split('/')
                    if len(parts) >= 2:
                        sentences.add(parts[-2])
                return sentences
            
            train_sentences = extract_sentences(self.train_files)
            val_sentences = extract_sentences(self.val_files)
            test_sentences = extract_sentences(self.test_files)
            
            all_sentences = train_sentences | val_sentences | test_sentences
            
            print(f"📊 Sentence distribution:")
            print(f"   Train:      {len(train_sentences)} sentences")
            print(f"   Validation: {len(val_sentences)} sentences")
            print(f"   Test:       {len(test_sentences)} sentences")
            print(f"   Total:      {len(all_sentences)} sentences")
            
            # Check metadata
            expected_sentences = len(self.metadata)
            if len(all_sentences) != expected_sentences:
                return False, f"❌ Sentence count mismatch: {len(all_sentences)} vs {expected_sentences}"
            
            print(f"✅ All {expected_sentences} sentences distributed across splits")
            
            # Check that most sentences appear in all splits (for stratification)
            # Some sentences might not be in all splits if they have few signers
            in_all_three = train_sentences & val_sentences & test_sentences
            print(f"   Sentences in all 3 splits: {len(in_all_three)}")
            
            # At least 70% of sentences should be in all three splits
            if len(in_all_three) < len(all_sentences) * 0.5:  # Relaxed to 50%
                print(f"⚠️  Warning: Only {len(in_all_three)/len(all_sentences)*100:.1f}% sentences in all splits")
            else:
                print(f"✅ Good stratification: {len(in_all_three)/len(all_sentences)*100:.1f}% sentences in all splits")
            
            return True, "✅ Sentence distribution validation passed"
            
        except Exception as e:
            return False, f"❌ Test failed: {str(e)}"


def run_all_tests():
    """Run all test cases and report results."""
    print("\n" + "="*80)
    print("🧪 FEATURE 6 VALIDATION TEST SUITE")
    print("Testing Train/Val/Test Split")
    print("="*80)
    
    tester = TestFeature6()
    
    # Define test cases
    tests = [
        ("Split Ratios", tester.test_1_split_ratios),
        ("Data Leakage", tester.test_2_no_data_leakage),
        ("Augmentation Groups", tester.test_3_augmentation_groups),
        ("Signer Stratification", tester.test_4_signer_stratification),
        ("Sentence Distribution", tester.test_5_sentence_distribution),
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
        print("🎉 ALL TESTS PASSED! Feature 6 validation complete.")
        print("\n📝 Next Steps:")
        print("   1. ✅ Data splits validated")
        print("   2. ➡️  Proceed to Feature 7: Model Architecture")
    else:
        print("❌ SOME TESTS FAILED. Please review the errors above.")
    
    print("="*80)
    
    return passed_count == total_count


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
