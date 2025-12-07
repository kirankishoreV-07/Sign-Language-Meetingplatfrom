# Feature 2: Dataset Download & Exploration

## 🎯 Goal
Download the ISL-CSLTR dataset from Kaggle and perform comprehensive exploratory data analysis.

## 📋 Success Criteria
- ✅ ISL-CSLTR dataset downloaded (700 videos)
- ✅ Dataset structure understood
- ✅ All 700 videos verified (playable, not corrupted)
- ✅ Annotations loaded and parsed
- ✅ Data distribution analyzed
- ✅ Visualization dashboard created

## 📦 Dataset: ISL-CSLTR

**ISL-CSLTR (Indian Sign Language - Continuous Sign Language Translation and Recognition)**

### Dataset Statistics
- **Total videos:** 700
- **Unique sentences:** 100
- **Number of signers:** 7
- **Total frames:** ~18,863
- **Language:** Indian Sign Language (ISL)
- **Translations:** English

### Source
Kaggle: https://www.kaggle.com/datasets/drblack00/isl-csltr-indian-sign-language-dataset

## 🛠️ What This Feature Includes

### 1. Kaggle API Setup
- Configure Kaggle credentials
- Test API connectivity
- Set up download path

### 2. Dataset Download
- Automated download script
- Progress tracking
- Extraction and organization
- Integrity verification

### 3. Data Exploration
- Video properties analysis (FPS, resolution, duration)
- Signer distribution
- Sentence distribution
- Gloss vocabulary size
- Frame length statistics

### 4. Annotation Parsing
- Load gloss annotations
- Parse frame-level labels
- Extract English translations
- Create vocabulary mapping

### 5. Visualization Dashboard
- Videos per signer (bar chart)
- Video length distribution (histogram)
- Gloss frequency (word cloud / bar chart)
- Top 20 most common signs
- Signer comparison

### 6. Data Quality Checks
- Detect corrupted videos
- Find missing annotations
- Identify outliers (too short/long)
- Check audio presence

## 🚀 Step-by-Step Instructions

### Prerequisite: Complete Feature 1
```bash
# Verify Feature 1 is complete
python features/feature_01_setup/test_feature.py
```

### Step 1: Configure Kaggle API

**Option A: Using Kaggle Token**
```bash
# 1. Go to https://www.kaggle.com/settings
# 2. Click "Create New API Token"
# 3. Download kaggle.json
# 4. Move to ~/.kaggle/

mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

**Option B: Manual Download**
```bash
# If Kaggle API doesn't work:
# 1. Go to dataset page
# 2. Click "Download" button
# 3. Extract to data/raw/
```

### Step 2: Test Kaggle Connection
```bash
source venv/bin/activate
python features/feature_02_dataset/test_kaggle.py
```

Expected output:
```
✅ Kaggle API configured
✅ Can access Kaggle datasets
```

### Step 3: Download Dataset
```bash
python features/feature_02_dataset/download_dataset.py
```

This will:
- Download ~2-3 GB of data
- Extract to `data/raw/ISL-CSLTR/`
- Organize videos and annotations
- Takes 10-20 minutes

### Step 4: Verify Dataset
```bash
python features/feature_02_dataset/verify_dataset.py
```

Checks:
- All 700 videos present
- Videos are playable
- Annotations exist
- No corrupted files

### Step 5: Explore Dataset
```bash
python features/feature_02_dataset/explore_dataset.py
```

Generates:
- Data statistics report
- Distribution visualizations
- Saves to `results/visualizations/`

### Step 6: Run Feature Test
```bash
python features/feature_02_dataset/test_feature.py
```

## 📊 Expected Data Structure

After download:
```
data/raw/ISL-CSLTR/
├── videos/
│   ├── signer_01/
│   │   ├── sentence_001.mp4
│   │   ├── sentence_002.mp4
│   │   └── ...
│   ├── signer_02/
│   └── ...
├── annotations/
│   ├── gloss_labels.json
│   ├── english_translations.json
│   └── frame_annotations.json
└── metadata.json
```

## 📈 Expected Analysis Results

### Video Statistics
- Average duration: ~2-3 seconds
- Average frames: 60-90 frames per video
- Resolution: 480x640 or 720x1280
- FPS: 30

### Distribution
- Videos per signer: ~100 each
- Signs per sentence: 3-8 glosses
- Vocabulary size: 200-300 unique signs

### Sample Annotations
```json
{
  "video_id": "signer_01_sentence_001",
  "gloss_sequence": ["HELLO", "MY", "NAME", "JOHN"],
  "english": "Hello, my name is John",
  "num_frames": 75,
  "signer_id": "01",
  "sentence_id": "001"
}
```

## 🔧 Scripts Provided

### 1. `test_kaggle.py`
Tests if Kaggle API is configured correctly

### 2. `download_dataset.py`
Downloads ISL-CSLTR from Kaggle

### 3. `verify_dataset.py`
Verifies dataset integrity

### 4. `explore_dataset.py`
Performs exploratory data analysis

### 5. `visualize_data.py`
Creates visualization dashboard

### 6. `test_feature.py`
Tests if Feature 2 is complete

## ✅ Verification Checklist

- [ ] Kaggle API configured (`~/.kaggle/kaggle.json` exists)
- [ ] Dataset downloaded (700 videos in `data/raw/ISL-CSLTR/videos/`)
- [ ] Annotations loaded (JSON files parsed)
- [ ] All videos verified (playable, correct format)
- [ ] Statistics computed (mean, std, min, max)
- [ ] Visualizations created (saved in `results/visualizations/`)
- [ ] Vocabulary extracted (list of unique signs)
- [ ] Feature test passes

## 🐛 Troubleshooting

### Issue: Kaggle API not configured
```bash
# Check if kaggle.json exists
ls ~/.kaggle/kaggle.json

# If not, download from Kaggle settings
# Then: chmod 600 ~/.kaggle/kaggle.json
```

### Issue: Download fails (network error)
```bash
# Retry download
python features/feature_02_dataset/download_dataset.py --force

# Or download manually from Kaggle website
```

### Issue: Videos won't play
```bash
# Check OpenCV installation
python -c "import cv2; print(cv2.__version__)"

# Reinstall if needed
pip install --upgrade opencv-python
```

### Issue: Out of disk space
- Dataset size: ~2-3 GB
- Check available space: `df -h`
- Clear space if needed

## 📊 Expected Time
- Kaggle setup: 5 minutes
- Download: 10-20 minutes (depends on internet)
- Exploration: 5 minutes
- **Total: ~30 minutes**

## 🎯 Next Feature
**Feature 3: MediaPipe Landmark Extraction**
- Extract 115 skeleton points from each video
- Save landmarks as NumPy arrays
- Visualize landmarks overlaid on video

---

**Status:** 📝 NOT STARTED (Complete Feature 1 first)
**Dependencies:** Feature 1 (Setup)
**Estimated Time:** 30 minutes
