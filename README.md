# Sign Language Translation Project

## Overview
AI-powered real-time sign language translation system using holistic skeleton tracking, spatio-temporal graph convolutions, and transformer-based sequence modeling with integrated facial grammar recognition.

## Architecture Highlights
- **Holistic Landmark Extraction:** 115 body points (hands + face + pose)
- **Multi-Scale ST-GCN:** Captures finger movements to phrase-level transitions
- **Facial Grammar Branch:** Detects non-manual markers (questions, negation, emphasis)
- **Cross-Attention Fusion:** Adaptive weighting of grammar features
- **Transformer Encoder:** Full-sequence context understanding
- **Dual Decoder:** Simultaneous gloss + grammar prediction
- **NLG Module:** Gloss-to-natural language translation

## Project Structure
```
CV/
├── configs/                 # Configuration files
│   └── config.py           # Centralized config management
├── data/                   # Dataset storage
│   ├── raw/               # Original videos and annotations
│   ├── processed/         # Extracted landmarks
│   └── augmented/         # Augmented data
├── models/                # Model storage
│   ├── checkpoints/       # Training checkpoints
│   └── pretrained/        # Pre-trained weights
├── src/                   # Source code
│   ├── preprocessing/     # Data preprocessing scripts
│   ├── models/           # Model architectures
│   ├── training/         # Training loops
│   ├── inference/        # Inference scripts
│   └── utils/            # Utility functions
├── notebooks/            # Jupyter notebooks for exploration
├── logs/                # Training logs and tensorboard
├── results/             # Metrics and visualizations
└── tests/              # Unit tests

```

## Setup Instructions

### 1. Run Setup Script
```bash
chmod +x setup.sh
./setup.sh
```

This will:
- Create project directory structure
- Set up Python virtual environment
- Install all dependencies

### 2. Activate Environment
```bash
source venv/bin/activate
```

### 3. Verify Setup
```bash
python src/utils/verify_setup.py
```

### 4. Configure Kaggle (for dataset download)
```bash
# Place your kaggle.json in ~/.kaggle/
mkdir -p ~/.kaggle
cp /path/to/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## Feature Development Plan

### Phase 1: Foundation ✅ Current
- [x] Feature 1: Project setup
- [ ] Feature 2: Dataset download & exploration
- [ ] Feature 3: MediaPipe landmark extraction

### Phase 2: Baseline Model
- [ ] Feature 4: Graph construction
- [ ] Feature 5: BiLSTM baseline
- [ ] Feature 6: Training loop

### Phase 3: Core Architecture
- [ ] Feature 7: ST-GCN implementation
- [ ] Feature 8: Multi-scale temporal pyramid
- [ ] Feature 9: Facial grammar branch
- [ ] Feature 10: Cross-attention fusion

### Phase 4: Advanced Features
- [ ] Feature 11: Transformer encoder
- [ ] Feature 12: Dual decoder heads
- [ ] Feature 13: NLG translation

### Phase 5: Optimization
- [ ] Feature 14: Data augmentation
- [ ] Feature 15: Uncertainty estimation
- [ ] Feature 16: Real-time optimization

### Phase 6: Deployment
- [ ] Feature 17: WebRTC integration
- [ ] Feature 18: Explainability dashboard

## Requirements
- Python 3.9+
- PyTorch 2.0+
- MediaPipe 0.10+
- OpenCV 4.8+
- See `requirements.txt` for full list

## Dataset
**ISL-CSLTR (Indian Sign Language - Continuous Sign Language Translation and Recognition)**
- 700 continuous sign videos
- 100 unique sentences
- 7 different signers
- Frame-level gloss annotations
- English translations

Source: [Kaggle - ISL-CSLTR](https://www.kaggle.com/datasets/drblack00/isl-csltr-indian-sign-language-dataset)

## Expected Results
- Gloss Recognition Accuracy: 88-92%
- Grammar Classification F1: 0.80+
- BLEU Score (Translation): 0.70-0.75
- Real-time Latency: <500ms

## Novelty & Contributions
1. **Holistic Skeleton Tracking:** First to integrate 115 landmarks (hands + face + body) for sign language
2. **Parallel Grammar Branch:** Simultaneous manual + non-manual marker processing
3. **Cross-Attention Fusion:** Adaptive grammar weighting based on sign context
4. **Multi-Scale Temporal Modeling:** Captures motions at different time scales
5. **Uncertainty-Aware Inference:** Monte Carlo dropout for reliable predictions

## License
MIT License

## Citation
```
@misc{sign-language-translation-2025,
  title={Holistic Spatio-Temporal Graph Convolutional Networks with Non-Manual Marker Recognition for Real-Time Continuous Sign Language Translation},
  author={Your Name},
  year={2025}
}
```

## Contact
For questions or collaboration: your.email@example.com

---

**Status:** Feature 1 Complete ✅
**Next:** Feature 2 - Dataset Download
