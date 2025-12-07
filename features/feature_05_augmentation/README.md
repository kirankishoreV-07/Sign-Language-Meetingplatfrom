# Feature 5: Data Augmentation

## Overview
Increase training data diversity through realistic augmentations to improve model generalization.

## Augmentation Strategies

### Strategy 1: Temporal + Noise
- **Temporal speed variation**: ±15% (0.85× to 1.15× speed)
- **Gaussian noise**: σ=0.005 on positions
- **Purpose**: Handles different signing speeds and camera noise

### Strategy 2: Spatial Transformations
- **Rotation**: ±10° around vertical axis
- **Scale**: ±5% (0.95× to 1.05×)
- **Purpose**: Handles different camera angles and signer sizes

## Augmentation Factor
- **Original**: 663 videos
- **Augmentation**: 2× per video
- **Total output**: 1,989 files (3× original)

## Output Structure
```
data/augmented/
├── {sentence}/
│   ├── {sentence}_{signer}_aug0.npz  (original copy)
│   ├── {sentence}_{signer}_aug1.npz  (temporal+noise)
│   └── {sentence}_{signer}_aug2.npz  (rotation+scale)
```

## Usage
```bash
python features/feature_05_augmentation/augment_data.py
```

## Expected Results
- **Processing time**: ~1-2 minutes
- **Output size**: ~210 MB
- **Success rate**: 100%

## Data Integrity
- ✅ Realistic variations only
- ✅ No distortions or artifacts
- ✅ Maintains temporal coherence
- ✅ Preserves feature relationships

## Next Steps
After completion:
1. Run test_feature_complete.py
2. Proceed to Feature 6: Train/Val/Test Split
