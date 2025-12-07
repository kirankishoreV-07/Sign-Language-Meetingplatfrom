# ISL-CSLRT Dataset Preprocessing Requirements

## 📊 Current Dataset Status

### ✅ What's Already Done
The ISL-CSLRT dataset comes **pre-extracted** as individual frames:
- **Format**: JPG images (already extracted from videos)
- **Resolution**: 1920×1080 pixels (Full HD)
- **Color**: RGB (3 channels)
- **Quality**: Good quality (~130 KB per frame)
- **Consistency**: All frames have identical resolution ✅

### 🔍 Analysis Results

#### Frame Properties:
```
Resolution:    1920 × 1080 pixels (consistent across all videos)
Channels:      3 (BGR/RGB)
Data Type:     uint8 [0-255]
File Format:   JPEG
Average Size:  ~130 KB per frame
Brightness:    182.48 ± 6.79 (well-lit, consistent)
```

## 🎯 Required Preprocessing Steps

### **Feature 3: Landmark Extraction** (Next Step)
The primary preprocessing is **landmark extraction** using MediaPipe Holistic:

#### What Needs to Be Done:
1. **Extract 115 3D Landmarks** from each frame:
   - 33 pose landmarks (body skeleton)
   - 21 landmarks per hand (42 total)
   - 468 face landmarks (we'll use top 30)

2. **Normalization**:
   - Convert pixel coordinates to normalized coordinates [0, 1]
   - Center landmarks relative to body/hand bounding box
   - Make scale-invariant (handle signer distance variations)

3. **Temporal Smoothing**:
   - Apply Savitzky-Golay filter to reduce jitter
   - Handle missing detections (interpolate)

4. **Data Augmentation** (for training):
   - Random rotation (±10°)
   - Random scale (0.9-1.1×)
   - Random temporal speed (0.8-1.2×)
   - Gaussian noise on landmarks

---

## ❌ NOT Required (Dataset is Already Good!)

### What You DON'T Need to Do:

✅ **Video Extraction**: Already done - frames are pre-extracted as JPG files

✅ **Frame Sampling**: Not needed - all frames are already there (avg 28.5 frames per video is perfect)

✅ **Resolution Standardization**: Already consistent at 1920×1080

✅ **Color Correction**: Brightness is consistent (182.48 ± 6.79) - good lighting

✅ **Denoising**: Image quality is good, no significant noise

✅ **Background Removal**: Not needed for landmark-based approach (MediaPipe handles this)

✅ **Face/Hand Detection**: MediaPipe Holistic does this automatically

---

## 📋 Recommended Preprocessing Pipeline

### **Phase 1: Landmark Extraction** (Feature 3)
```python
For each video (663 total):
    For each frame:
        1. Load frame (1920×1080 RGB)
        2. Run MediaPipe Holistic
        3. Extract landmarks:
           - Pose: 33 points (x, y, z, visibility)
           - Left hand: 21 points
           - Right hand: 21 points
           - Face: 30 selected points
        4. Normalize coordinates
        5. Save as numpy array or JSON
```

**Output**: `data/processed/landmarks/`
- Format: `.npy` or `.json` per video
- Shape: (T, 115, 4) where T = num_frames
- Coordinates: (x, y, z, visibility)

### **Phase 2: Feature Engineering** (Feature 4)
```python
For each landmark sequence:
    1. Compute velocities (frame-to-frame changes)
    2. Compute accelerations (2nd derivatives)
    3. Compute hand distances, angles
    4. Extract facial action units
    5. Temporal smoothing
```

**Output**: Enhanced features for ST-GCN input

### **Phase 3: Data Splitting** (Feature 5)
```python
Split dataset:
    - Train: 70% (464 videos)
    - Validation: 15% (99 videos)
    - Test: 15% (100 videos)

Strategy: Stratified by sentence to ensure balance
```

---

## 🔧 Specific Preprocessing Considerations

### 1. **Resolution Handling**
- **Current**: 1920×1080 (Full HD)
- **For MediaPipe**: Can use as-is OR resize to 640×480 for speed
- **Recommendation**: Use 640×480 for landmark extraction (5× faster, same accuracy)

### 2. **Missing Detections**
MediaPipe may fail to detect hands/face in some frames:
- **Solution**: Interpolate missing landmarks from nearby frames
- **Alternative**: Mark as invalid and handle in model

### 3. **Temporal Alignment**
Videos have varying lengths (6-147 frames):
- **For Training**: Pad/truncate to fixed length (e.g., 64 frames)
- **For Inference**: Use full sequence length

### 4. **Data Augmentation Strategy**
Apply during training only:
```python
Spatial Augmentations:
- Random rotation: ±10°
- Random scale: 0.9-1.1×
- Random translation: ±10% of frame
- Random horizontal flip (NOT for ISL - breaks sign meaning!)

Temporal Augmentations:
- Random speed: 0.8-1.2× (time warping)
- Frame dropout: 10% probability
- Temporal cropping: Random subsequences

Landmark Augmentations:
- Gaussian noise: σ=0.01
- Random landmark dropout: 10%
```

### 5. **Normalization Strategy**
```python
# Option 1: Per-frame normalization
landmarks_normalized = (landmarks - mean) / std

# Option 2: Body-relative coordinates
landmarks_relative = landmarks - pose_center

# Option 3: Bounding box normalization (RECOMMENDED)
landmarks_norm = (landmarks - bbox_min) / (bbox_max - bbox_min)
```

---

## 💾 Storage Requirements

### Raw Frames (Current):
- 663 videos × 28.5 frames × 130 KB = **~2.5 GB**

### Processed Landmarks:
- 663 videos × 28.5 frames × 115 landmarks × 4 coords × 4 bytes = **~88 MB**
- Much smaller! (30× compression)

### Augmented Training Data (optional):
- 5× augmentation = **~440 MB** landmarks

**Total Storage**: < 1 GB for all processed data ✅

---

## 🚀 Implementation Plan

### **Immediate Next Steps (Feature 3)**:

1. **Create Landmark Extractor**:
   ```python
   class LandmarkExtractor:
       def __init__(self):
           self.holistic = mp.solutions.holistic.Holistic()
       
       def extract_from_video(self, frame_paths):
           landmarks = []
           for frame_path in frame_paths:
               img = cv2.imread(frame_path)
               results = self.holistic.process(img)
               landmark_vector = self.process_results(results)
               landmarks.append(landmark_vector)
           return np.array(landmarks)
   ```

2. **Batch Process All Videos**:
   - Progress bar with tqdm
   - Save landmarks incrementally
   - Handle errors gracefully

3. **Validation**:
   - Visualize landmarks on sample frames
   - Check for missing detections
   - Verify coordinate ranges

### **Later Steps**:
- Feature 4: Feature engineering & graph construction
- Feature 5: Train/val/test split
- Feature 6: Data augmentation implementation

---

## ✅ Summary

### **Preprocessing Status**:
| Task | Status | Notes |
|------|--------|-------|
| Frame Extraction | ✅ Done | Pre-extracted as JPG |
| Resolution | ✅ Consistent | 1920×1080 all frames |
| Color/Brightness | ✅ Good | Consistent lighting |
| **Landmark Extraction** | ⏳ **TODO** | **Feature 3 - Next!** |
| Feature Engineering | ⏳ TODO | Feature 4 |
| Data Splitting | ⏳ TODO | Feature 5 |
| Augmentation | ⏳ TODO | During training |

### **Key Takeaway**:
The dataset is in **excellent condition** and requires minimal preprocessing. The main task is **landmark extraction** (Feature 3), which will convert raw frames into structured 3D coordinates that our model can process.

---

## 📝 Notes

- **No need for video decoding** - saves significant time!
- **High-quality frames** - good for accurate landmark detection
- **Consistent format** - simplifies pipeline
- **Well-organized** - easy to batch process

The dataset is **ready for Feature 3: Landmark Extraction**! 🚀
