# Feature 3: Landmark Extraction

## Overview
Extract 115 3D landmarks from all ISL-CSLRT video frames using MediaPipe Holistic.

## Landmarks Extracted
- **33 Pose landmarks**: Full body skeleton
- **21 Left hand landmarks**: Detailed hand keypoints
- **21 Right hand landmarks**: Detailed hand keypoints
- **40 Face landmarks**: Key facial features (eyes, eyebrows, nose, mouth, jaw)

**Total: 115 landmarks per frame**

Each landmark has 4 features: `[x, y, z, visibility]`

## Output Format
- **File format**: NumPy arrays (.npy)
- **Shape**: `(T, 115, 4)` where T = number of frames
- **Data type**: float32
- **Organization**: `landmarks/{sentence}/{sentence}_{signer}.npy`

## Processing Details
- **Model**: MediaPipe Holistic (complexity=2, highest accuracy)
- **Input**: Pre-extracted JPG frames (1920×1080)
- **Detection confidence**: 0.5 minimum
- **Tracking confidence**: 0.5 minimum
- **Face refinement**: Enabled

## Estimated Processing
- **Time**: 2-3 hours for 663 videos (18,863 frames)
- **Output size**: ~88 MB (30× compression from 2.5 GB frames)
- **Speed**: ~3-5 seconds per video

## Usage
```bash
python features/feature_03_landmarks/extract_landmarks.py
```

## Next Steps
After extraction:
1. Verify landmarks with sample visualizations
2. Run feature tests
3. Proceed to Feature 4: Feature Engineering
