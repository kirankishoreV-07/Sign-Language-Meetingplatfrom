# Feature 6: Train/Validation/Test Split

## Overview
Create stratified train/validation/test splits ensuring balanced sentence distribution across all sets.

## Split Strategy
- **Train**: 70% of data
- **Validation**: 15% of data  
- **Test**: 15% of data

## Stratification
- **By sentence**: Each sentence distributed proportionally across splits
- **By signer**: Multiple signers per sentence ensure generalization
- **Maintains augmentations**: All 3 augmentations (aug0, aug1, aug2) stay together

## Implementation Details

### Split Logic
1. Group files by sentence
2. Within each sentence, split signers across train/val/test
3. Keep all augmentations (aug0/aug1/aug2) of a signer together
4. Ensure ~70/15/15 distribution overall

### Output Structure
```
data/splits/
├── train.txt           # List of training file paths
├── val.txt             # List of validation file paths
├── test.txt            # List of test file paths
└── split_metadata.csv  # Statistics and distribution info
```

## Usage
```bash
python features/feature_06_split/create_splits.py
```

## Expected Results
- **Train**: ~1,393 files (70%)
- **Validation**: ~298 files (15%)
- **Test**: ~298 files (15%)
- **Total**: 1,989 files

## Validation
- ✅ No data leakage (same signer not in multiple splits)
- ✅ Balanced sentence distribution
- ✅ Correct split ratios
- ✅ All augmentations grouped properly

## Next Steps
After completion:
1. Run test_feature_complete.py
2. Proceed to Feature 7: Model Architecture
