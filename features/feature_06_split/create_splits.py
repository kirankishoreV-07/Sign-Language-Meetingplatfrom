"""
Feature 6: Train/Validation/Test Split
Create stratified splits ensuring balanced sentence distribution.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import sys
from collections import defaultdict
import random

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from configs.config import Config


class DataSplitter:
    """Create stratified train/val/test splits."""
    
    def __init__(self, 
                 augmented_dir: str,
                 splits_dir: str,
                 train_ratio: float = 0.7,
                 val_ratio: float = 0.15,
                 test_ratio: float = 0.15,
                 random_seed: int = 42):
        """
        Initialize data splitter.
        
        Args:
            augmented_dir: Directory with augmented data
            splits_dir: Output directory for split files
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
            test_ratio: Proportion for test set
            random_seed: Random seed for reproducibility
        """
        self.augmented_dir = Path(augmented_dir)
        self.splits_dir = Path(splits_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        
        # Set random seeds
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Create output directory
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"🔧 Data Splitter Initialized")
        print(f"Augmented data: {self.augmented_dir}")
        print(f"Output: {self.splits_dir}")
        print(f"Split ratios: {train_ratio:.0%}/{val_ratio:.0%}/{test_ratio:.0%}")
        print(f"Random seed: {random_seed}")
    
    def collect_files_by_sentence(self) -> Dict[str, List[Tuple[str, str, str]]]:
        """
        Collect all augmented files grouped by sentence.
        
        Returns:
            Dictionary mapping sentence -> [(signer, aug_id, filepath), ...]
        """
        sentence_files = defaultdict(list)
        
        # Walk through augmented directory
        for sentence_dir in self.augmented_dir.iterdir():
            if not sentence_dir.is_dir():
                continue
            
            sentence = sentence_dir.name
            
            # Collect all .npz files in this sentence directory
            for file in sentence_dir.glob("*.npz"):
                filename = file.name
                
                # Parse filename: {sentence}_{signer}_aug{id}.npz
                # Remove .npz extension
                parts = filename.replace('.npz', '').split('_')
                
                if len(parts) >= 2:
                    # Last part is aug{id}, second to last is signer
                    aug_part = parts[-1]  # aug0, aug1, aug2
                    signer = parts[-2]
                    
                    # Extract augmentation ID
                    if aug_part.startswith('aug'):
                        aug_id = aug_part[3:]  # '0', '1', '2'
                        
                        sentence_files[sentence].append((signer, aug_id, str(file)))
        
        return sentence_files
    
    def group_by_signer(self, files: List[Tuple[str, str, str]]) -> Dict[str, List[str]]:
        """
        Group files by signer, keeping all augmentations together.
        
        Args:
            files: List of (signer, aug_id, filepath) tuples
            
        Returns:
            Dictionary mapping signer -> [filepath for aug0, aug1, aug2]
        """
        signer_groups = defaultdict(list)
        
        for signer, aug_id, filepath in files:
            signer_groups[signer].append((aug_id, filepath))
        
        # Sort by augmentation ID to maintain order [aug0, aug1, aug2]
        result = {}
        for signer, aug_files in signer_groups.items():
            sorted_files = sorted(aug_files, key=lambda x: x[0])  # Sort by aug_id
            result[signer] = [filepath for _, filepath in sorted_files]
        
        return result
    
    def split_signers(self, signers: List[str]) -> Tuple[List[str], List[str], List[str]]:
        """
        Split signers into train/val/test sets.
        
        Args:
            signers: List of signer IDs
            
        Returns:
            Tuple of (train_signers, val_signers, test_signers)
        """
        n_signers = len(signers)
        
        # Shuffle signers
        shuffled = signers.copy()
        random.shuffle(shuffled)
        
        # Calculate split indices
        n_train = max(1, int(n_signers * self.train_ratio))
        n_val = max(1, int(n_signers * self.val_ratio))
        # Test gets the remainder
        
        train_signers = shuffled[:n_train]
        val_signers = shuffled[n_train:n_train + n_val]
        test_signers = shuffled[n_train + n_val:]
        
        # If no test signers due to rounding, take one from train
        if len(test_signers) == 0 and len(train_signers) > 1:
            test_signers = [train_signers.pop()]
        
        return train_signers, val_signers, test_signers
    
    def create_splits(self) -> Dict[str, List[str]]:
        """
        Create train/val/test splits with stratification by sentence.
        
        Returns:
            Dictionary with 'train', 'val', 'test' keys mapping to file lists
        """
        print(f"\n{'='*80}")
        print(f"🚀 Creating Data Splits")
        print(f"{'='*80}\n")
        
        # Collect files by sentence
        sentence_files = self.collect_files_by_sentence()
        
        print(f"📊 Found {len(sentence_files)} unique sentences")
        
        # Initialize split lists
        train_files = []
        val_files = []
        test_files = []
        
        # Process each sentence
        sentence_stats = []
        
        for sentence, files in sorted(sentence_files.items()):
            # Group by signer
            signer_groups = self.group_by_signer(files)
            signers = list(signer_groups.keys())
            
            # Split signers
            train_signers, val_signers, test_signers = self.split_signers(signers)
            
            # Collect files for each split
            for signer in train_signers:
                train_files.extend(signer_groups[signer])
            
            for signer in val_signers:
                val_files.extend(signer_groups[signer])
            
            for signer in test_signers:
                test_files.extend(signer_groups[signer])
            
            # Record statistics
            sentence_stats.append({
                'sentence': sentence,
                'total_signers': len(signers),
                'train_signers': len(train_signers),
                'val_signers': len(val_signers),
                'test_signers': len(test_signers),
                'train_files': len(train_signers) * 3,  # 3 augmentations per signer
                'val_files': len(val_signers) * 3,
                'test_files': len(test_signers) * 3,
            })
        
        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files
        }
        
        # Print summary
        total_files = len(train_files) + len(val_files) + len(test_files)
        
        print(f"\n📊 Split Summary:")
        print(f"{'='*80}")
        print(f"Train:      {len(train_files):4d} files ({len(train_files)/total_files*100:.1f}%)")
        print(f"Validation: {len(val_files):4d} files ({len(val_files)/total_files*100:.1f}%)")
        print(f"Test:       {len(test_files):4d} files ({len(test_files)/total_files*100:.1f}%)")
        print(f"Total:      {total_files:4d} files")
        print(f"{'='*80}\n")
        
        # Save statistics
        stats_df = pd.DataFrame(sentence_stats)
        stats_path = self.splits_dir / 'split_metadata.csv'
        stats_df.to_csv(stats_path, index=False)
        print(f"✅ Statistics saved: {stats_path}")
        
        return splits
    
    def save_splits(self, splits: Dict[str, List[str]]):
        """
        Save split file lists to text files.
        
        Args:
            splits: Dictionary with 'train', 'val', 'test' keys
        """
        for split_name, file_list in splits.items():
            output_path = self.splits_dir / f"{split_name}.txt"
            
            with open(output_path, 'w') as f:
                for filepath in sorted(file_list):
                    f.write(f"{filepath}\n")
            
            print(f"✅ {split_name.capitalize()} split saved: {output_path} ({len(file_list)} files)")
    
    def validate_splits(self, splits: Dict[str, List[str]]) -> bool:
        """
        Validate splits for data leakage and correctness.
        
        Args:
            splits: Dictionary with split file lists
            
        Returns:
            True if validation passes
        """
        print(f"\n{'='*80}")
        print(f"🔍 Validating Splits")
        print(f"{'='*80}\n")
        
        train_files = set(splits['train'])
        val_files = set(splits['val'])
        test_files = set(splits['test'])
        
        # Check 1: No overlap between splits
        train_val_overlap = train_files & val_files
        train_test_overlap = train_files & test_files
        val_test_overlap = val_files & test_files
        
        if train_val_overlap or train_test_overlap or val_test_overlap:
            print(f"❌ Data leakage detected!")
            print(f"   Train-Val overlap: {len(train_val_overlap)}")
            print(f"   Train-Test overlap: {len(train_test_overlap)}")
            print(f"   Val-Test overlap: {len(val_test_overlap)}")
            return False
        
        print(f"✅ No data leakage between splits")
        
        # Check 2: All files accounted for
        all_split_files = train_files | val_files | test_files
        expected_files = set()
        
        for sentence_dir in self.augmented_dir.iterdir():
            if sentence_dir.is_dir():
                for file in sentence_dir.glob("*.npz"):
                    expected_files.add(str(file))
        
        missing = expected_files - all_split_files
        extra = all_split_files - expected_files
        
        if missing or extra:
            print(f"⚠️  File count mismatch:")
            print(f"   Missing: {len(missing)}")
            print(f"   Extra: {len(extra)}")
            if missing:
                print(f"   First missing: {list(missing)[:3]}")
            return False
        
        print(f"✅ All files accounted for: {len(expected_files)} files")
        
        # Check 3: Augmentation groups stay together
        def extract_base_id(filepath):
            """Extract sentence_signer identifier."""
            filename = os.path.basename(filepath)
            # Remove _aug{id}.npz
            base = filename.replace('_aug0.npz', '').replace('_aug1.npz', '').replace('_aug2.npz', '')
            return base
        
        # Check each split has complete augmentation groups
        for split_name, files in splits.items():
            base_ids = defaultdict(list)
            for filepath in files:
                base_id = extract_base_id(filepath)
                base_ids[base_id].append(filepath)
            
            # Each base_id should have exactly 3 files (aug0, aug1, aug2)
            incomplete = [base_id for base_id, files in base_ids.items() if len(files) != 3]
            
            if incomplete:
                print(f"❌ Incomplete augmentation groups in {split_name}: {len(incomplete)}")
                print(f"   Examples: {incomplete[:3]}")
                return False
        
        print(f"✅ All augmentation groups complete (3 files each)")
        
        # Check 4: Signer-level split (no signer in multiple splits)
        def extract_signer_sentence(filepath):
            """Extract (sentence, signer) tuple."""
            parts = filepath.split('/')
            sentence = parts[-2]
            filename = parts[-1]
            # Extract signer from filename
            base = filename.replace('.npz', '').split('_')
            signer = base[-2] if len(base) >= 2 else None
            return (sentence, signer)
        
        train_signer_sentences = set(extract_signer_sentence(f) for f in splits['train'])
        val_signer_sentences = set(extract_signer_sentence(f) for f in splits['val'])
        test_signer_sentences = set(extract_signer_sentence(f) for f in splits['test'])
        
        signer_leakage = (train_signer_sentences & val_signer_sentences) | \
                        (train_signer_sentences & test_signer_sentences) | \
                        (val_signer_sentences & test_signer_sentences)
        
        if signer_leakage:
            print(f"❌ Signer leakage detected: {len(signer_leakage)} (sentence, signer) pairs")
            print(f"   Examples: {list(signer_leakage)[:3]}")
            return False
        
        print(f"✅ No signer leakage (same signer not in multiple splits)")
        
        print(f"\n{'='*80}")
        print(f"✅ All validation checks passed!")
        print(f"{'='*80}\n")
        
        return True


def main():
    """Main execution function."""
    print(f"\n{'='*80}")
    print(f"FEATURE 6: TRAIN/VALIDATION/TEST SPLIT")
    print(f"{'='*80}\n")
    
    # Load config
    config = Config()
    
    # Initialize splitter
    splitter = DataSplitter(
        augmented_dir=config.paths.AUGMENTED_DATA_DIR,
        splits_dir=config.paths.DATA_DIR / 'splits',
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42
    )
    
    # Create splits
    splits = splitter.create_splits()
    
    # Validate splits
    valid = splitter.validate_splits(splits)
    
    if not valid:
        print(f"❌ Split validation failed!")
        return
    
    # Save splits
    splitter.save_splits(splits)
    
    print(f"\n{'='*80}")
    print(f"✅ Data Split Complete!")
    print(f"{'='*80}\n")
    
    print(f"📂 Split files saved to: {splitter.splits_dir}")
    print(f"   - train.txt: {len(splits['train'])} files")
    print(f"   - val.txt: {len(splits['val'])} files")
    print(f"   - test.txt: {len(splits['test'])} files")
    print(f"   - split_metadata.csv: Detailed statistics")
    
    print(f"\n📝 Next Steps:")
    print(f"   1. Run test_feature_complete.py to validate")
    print(f"   2. Proceed to Feature 7: Model Architecture")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
