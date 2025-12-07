# Feature 1: Project Setup & Environment Configuration

## 🎯 Goal
Set up a clean, organized project structure with all necessary dependencies installed and verified.

## 📋 Success Criteria
- ✅ All folders created
- ✅ Python virtual environment active
- ✅ All packages installed (PyTorch, MediaPipe, OpenCV, etc.)
- ✅ Can import all required libraries
- ✅ GPU/MPS detected (if available)
- ✅ Configuration system working

## 🛠️ What This Feature Includes

### 1. Directory Structure
```
CV/
├── configs/          # Configuration files
├── data/            # Dataset storage (raw, processed, augmented)
├── models/          # Model checkpoints and pretrained weights
├── src/             # Source code (preprocessing, models, training, etc.)
├── features/        # Feature-based development folders
├── notebooks/       # Jupyter notebooks
├── logs/           # Training logs
├── results/        # Metrics and visualizations
└── tests/          # Unit tests
```

### 2. Configuration System
- Centralized config management (`configs/config.py`)
- Dataclass-based configuration
- Path management
- Hyperparameter definitions

### 3. Dependency Management
- `requirements.txt` - All Python packages
- Virtual environment setup
- Version pinning for reproducibility

### 4. Verification System
- `verify_setup.py` - Comprehensive setup checker
- Tests Python version
- Tests package imports
- Tests PyTorch/GPU configuration
- Tests MediaPipe functionality

## 📦 Dependencies Installed

### Core Deep Learning
- PyTorch 2.0+
- TorchVision
- TorchAudio

### Computer Vision
- OpenCV
- MediaPipe
- Pillow

### Scientific Computing
- NumPy
- Pandas
- SciPy

### Visualization
- Matplotlib
- Seaborn
- Plotly

### Machine Learning
- Scikit-learn
- Transformers (Hugging Face)
- torch-geometric (GNN)

### Utilities
- tqdm (progress bars)
- tensorboard (logging)
- wandb (experiment tracking)
- kaggle (dataset download)

## 🚀 Setup Instructions

### Step 1: Run Setup Script
```bash
cd /Users/kirankishore/Downloads/sem6/PROJECTS/CV
chmod +x setup.sh
./setup.sh
```

This automatically:
1. Creates all directories
2. Creates Python virtual environment
3. Installs all dependencies
4. Takes 5-10 minutes

### Step 2: Activate Environment
```bash
source venv/bin/activate
```

### Step 3: Verify Installation
```bash
python src/utils/verify_setup.py
```

Expected output:
```
🚀 Sign Language Translation Project
   Setup Verification
==================================================

🐍 Checking Python version...
   Python 3.9.x
   ✅ Python version OK

📦 Checking package imports...
   ✅ PyTorch
   ✅ OpenCV
   ✅ MediaPipe
   ✅ NumPy
   ...

🔥 Checking PyTorch configuration...
   PyTorch version: 2.x.x
   CUDA available: True/False
   ✅ Apple Metal (MPS) available

🎥 Checking MediaPipe...
   MediaPipe version: 0.10.x
   ✅ MediaPipe Holistic initialized

📁 Checking directory structure...
   ✅ data/raw
   ✅ data/processed
   ...

⚙️  Checking configuration...
   ✅ Configuration loaded

📊 VERIFICATION SUMMARY
==================================================
✅ PASS     | Python Version
✅ PASS     | Package Imports
✅ PASS     | PyTorch
✅ PASS     | MediaPipe
✅ PASS     | Directory Structure
✅ PASS     | Configuration

🎉 ALL CHECKS PASSED!
✅ You're ready to start Feature 2: Dataset Download
```

## 🔧 Manual Setup (if script fails)

### Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies
```bash
pip install --upgrade pip
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

### Create directories manually
```bash
mkdir -p data/{raw,processed,augmented}
mkdir -p models/{checkpoints,pretrained}
mkdir -p src/{preprocessing,models,training,inference,utils}
mkdir -p logs results/{metrics,visualizations}
```

## ✅ Verification Checklist

- [ ] Setup script ran successfully
- [ ] Virtual environment activated (`(venv)` in terminal)
- [ ] `python src/utils/verify_setup.py` shows all checks passed
- [ ] Can import torch: `python -c "import torch; print(torch.__version__)"`
- [ ] Can import mediapipe: `python -c "import mediapipe; print(mediapipe.__version__)"`
- [ ] Can import cv2: `python -c "import cv2; print(cv2.__version__)"`
- [ ] Config loads: `python -c "from configs.config import config; print(config.PROJECT_NAME)"`

## 📝 Configuration Overview

### Path Configuration (`PathConfig`)
- ROOT_DIR, DATA_DIR, MODEL_DIR
- CHECKPOINT_DIR, RESULTS_DIR
- All paths relative to project root

### Data Configuration (`DataConfig`)
- Dataset metadata (700 videos, 7 signers)
- Landmark counts (115 total points)
- Sequence properties (max length, window size)

### Model Configuration (`ModelConfig`)
- ST-GCN parameters (channels, layers)
- Grammar branch dimensions
- Transformer architecture (6 layers, 8 heads)
- Vocabulary sizes

### Training Configuration (`TrainingConfig`)
- Batch size, learning rate
- Loss weights (gloss vs grammar)
- Early stopping parameters
- Device (CUDA/MPS/CPU)

### Augmentation Configuration (`AugmentationConfig`)
- Speed range, flip probability
- Rotation, translation ranges
- Noise parameters

## 🐛 Troubleshooting

### Issue: torch import fails
```bash
# Reinstall PyTorch
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio
```

### Issue: mediapipe import fails
```bash
# Reinstall MediaPipe
pip uninstall mediapipe
pip install mediapipe
```

### Issue: Permission denied on setup.sh
```bash
chmod +x setup.sh
```

### Issue: Virtual environment not found
```bash
python3 -m venv venv
source venv/bin/activate
```

## 📊 Expected Time
- Setup script: 5-10 minutes
- Verification: 1-2 minutes
- **Total: ~15 minutes**

## ✅ Feature 1 Completion Criteria

This feature is complete when:
1. ✅ All dependencies installed
2. ✅ Directory structure created
3. ✅ Configuration system working
4. ✅ Verification script passes all checks
5. ✅ Ready to move to Feature 2

## 🎯 Next Feature
**Feature 2: Dataset Download & Exploration**
- Download ISL-CSLTR from Kaggle
- Explore video properties
- Analyze annotations
- Visualize data distribution

---

**Status:** ✅ READY TO START
**Estimated Time:** 15 minutes
**Dependencies:** None (first feature)
