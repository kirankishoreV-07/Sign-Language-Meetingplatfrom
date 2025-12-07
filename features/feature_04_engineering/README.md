# Feature 4: Feature Engineering

## Overview
Extract meaningful features from raw 3D landmarks for enhanced sign language recognition.

## Features Computed

### 1. Velocity (dx/dt, dy/dt, dz/dt)
- **Description**: Frame-to-frame movement speed
- **Shape**: (T-1, 115, 3)
- **Use**: Captures motion dynamics critical for sign language

### 2. Acceleration (d²x/dt², d²y/dt², d²z/dt²)
- **Description**: Rate of change of velocity
- **Shape**: (T-2, 115, 3)
- **Use**: Captures sudden movements and gesture transitions

### 3. Hand Distances
- **Features** (6 total):
  1. Hand-to-hand distance
  2. Left hand to face distance
  3. Right hand to face distance
  4. Left hand to body center
  5. Right hand to body center
  6. Average hands to body center
- **Shape**: (T, 6)
- **Use**: Spatial relationships important for sign meaning

### 4. Hand Angles
- **Features** (10 total):
  1-2. Arm angles (shoulder-elbow-wrist)
  3-4. Hand elevation (relative to shoulders)
  5-6. Hand lateral spread
  7-8. Hand depth (Z-axis)
  9-10. Hand symmetry measures
- **Shape**: (T, 10)
- **Use**: Hand orientation and posture

### 5. Temporal Smoothing
- **Method**: Savitzky-Golay filter (window=5, polynomial=3)
- **Applied to**: Positions, velocities, accelerations
- **Benefit**: Reduces noise while preserving gesture peaks

### 6. Missing Value Interpolation
- **Method**: Linear interpolation with forward/backward fill
- **Applied to**: All landmark coordinates
- **Benefit**: Handles brief detection failures

## Output Format
- **File format**: Compressed NumPy `.npz` files
- **Organization**: `features/{sentence}/{sentence}_{signer}.npz`
- **Contents per file**:
  - `landmarks`: (T, 115, 4) - Smoothed positions
  - `velocity`: (T-1, 115, 3) - Movement vectors
  - `acceleration`: (T-2, 115, 3) - Acceleration vectors
  - `distances`: (T, 6) - Hand distance features
  - `angles`: (T, 10) - Hand angle features

## Usage
```bash
python features/feature_04_engineering/compute_features.py
```

## Expected Results
- **Processing time**: 2-3 hours for 663 videos
- **Output size**: ~50 MB (compressed)
- **Success rate**: >99%

## Next Steps
After completion:
1. Run test_feature_complete.py
2. Proceed to Feature 5: Data Augmentation
