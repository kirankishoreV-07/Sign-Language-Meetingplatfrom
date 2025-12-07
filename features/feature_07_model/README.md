# Feature 7: Model Architecture - ST-GCN for Sign Language Recognition

## 🎯 Goal
Implement the Spatial-Temporal Graph Convolutional Network (ST-GCN) model architecture for sign language translation.

## 📋 Overview

This feature implements a deep learning model with:
1. **Spatial-Temporal Graph Convolution** - Process skeleton sequences
2. **Multi-Scale Temporal Modeling** - Capture short & long patterns
3. **Attention Mechanisms** - Focus on important features
4. **Sequence Decoder** - Generate sentence translations

---

## 🏗️ Architecture Components

### 1. **Graph Construction**
```
Input: 115 landmarks (MediaPipe Holistic)
- 33 pose landmarks
- 21 left hand landmarks
- 21 right hand landmarks
- 40 face landmarks

Graph Structure:
- Nodes: 115 (one per landmark)
- Edges: Natural body connections (bones)
- Adjacency Matrix: (115, 115)
```

### 2. **ST-GCN Layers**
```
Spatial Graph Convolution:
- Aggregate features from connected landmarks
- 3 partition strategies: centripetal, centrifugal, symmetric

Temporal Convolution:
- 1D convolution across time
- Kernel size: 9 frames
- Multi-scale: dilation rates [1, 2, 4]
```

### 3. **Model Architecture**
```
Input: (N, C, T, V) = (Batch, Features, Time, Vertices)
       (32, 5, 100, 115) example

Encoder:
├── ST-GCN Block 1: 64 channels
├── ST-GCN Block 2: 128 channels
├── ST-GCN Block 3: 256 channels
└── Global Average Pooling

Decoder:
├── LSTM (256 hidden units)
├── Attention Layer
└── Output: (Vocab_size,) for each timestep

Output: Sequence of word IDs (sentence translation)
```

---

## 📐 Mathematical Details

### Spatial Graph Convolution:
```
f_out = Σ M_k ⊙ (A_k × f_in × W_k)
```
Where:
- A_k: Adjacency matrix for partition k
- W_k: Learnable weight matrix
- M_k: Attention mask
- ⊙: Element-wise product

### Temporal Convolution:
```
f_out = Conv1D(f_in, kernel_size=9, dilation=d)
```

---

## 📁 File Structure
```
features/feature_07_model/
├── README.md (this file)
├── graph.py          # Graph construction
├── stgcn.py          # ST-GCN implementation
├── model.py          # Full model architecture
├── attention.py      # Attention mechanisms
├── decoder.py        # Sequence decoder
├── build_model.py    # Main script
└── test_feature_complete.py
```

---

## 🔨 Implementation Steps

### Step 1: Graph Construction (graph.py)
```python
class Graph:
    def __init__(self, num_nodes=115):
        # Define skeleton connections
        # Build adjacency matrix
        # Create partition strategies
```

### Step 2: ST-GCN Layer (stgcn.py)
```python
class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, A):
        # Spatial graph convolution
        # Temporal convolution
        # Residual connection
```

### Step 3: Full Model (model.py)
```python
class SignLanguageModel(nn.Module):
    def __init__(self, num_classes=97, num_nodes=115):
        # Stack ST-GCN blocks
        # Add decoder
        # Output layer
```

### Step 4: Attention (attention.py)
```python
class MultiHeadAttention(nn.Module):
    # Self-attention for temporal features
```

### Step 5: Decoder (decoder.py)
```python
class LSTMDecoder(nn.Module):
    # LSTM with attention
    # Sequence-to-sequence translation
```

---

## 🎯 Key Features

### 1. **Multi-Scale Temporal Modeling**
- Short-term: dilation=1 (immediate movements)
- Mid-term: dilation=2 (gesture patterns)
- Long-term: dilation=4 (sentence structure)

### 2. **Partition Strategies**
```python
# Centripetal: inward movements (hands → body)
# Centrifugal: outward movements (body → hands)
# Symmetric: left-right symmetry
```

### 3. **Adaptive Graph**
```python
# Learn edge weights during training
# Allow new connections to emerge
```

---

## 📊 Model Specifications

```python
Input Shape:  (Batch, 5, Time, 115)
              # 5 features: landmarks, velocity, accel, dist, angles

Output Shape: (Batch, Time_out, 97)
              # 97 sentence classes

Parameters: ~8-10M trainable parameters
Memory: ~2-3 GB GPU memory per batch
```

---

## ✅ Success Criteria

1. **Graph Construction:**
   - [ ] 115 nodes defined
   - [ ] Natural skeleton edges created
   - [ ] Adjacency matrix shape: (3, 115, 115)
   - [ ] 3 partition strategies implemented

2. **Model Architecture:**
   - [ ] ST-GCN blocks implemented
   - [ ] Forward pass works with sample data
   - [ ] Output shape correct: (B, T, 97)
   - [ ] No gradient issues

3. **Testing:**
   - [ ] Model instantiates without errors
   - [ ] Forward pass with random input succeeds
   - [ ] Parameter count reasonable (~10M)
   - [ ] Model can be saved/loaded

4. **Validation:**
   - [ ] Test with actual feature data
   - [ ] Verify graph connectivity
   - [ ] Check memory usage
   - [ ] Visualize architecture

---

## 🚀 Expected Outputs

```
models/architecture/
├── graph_structure.pkl       # Adjacency matrices
├── model_architecture.pt     # Model weights
└── model_summary.txt         # Layer details

results/feature_07_model/
├── graph_visualization.png   # Skeleton graph
├── model_summary.txt         # Architecture details
└── test_outputs.npz          # Sample forward pass
```

---

## ⏱️ Estimated Time
- Graph construction: 30 minutes
- ST-GCN implementation: 1.5 hours
- Decoder implementation: 1 hour
- Testing & debugging: 1 hour
- **Total: 4 hours**

---

## 📚 References

1. **ST-GCN Paper:** "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition" (AAAI 2018)
2. **Graph Theory:** Adjacency matrices and partitioning
3. **PyTorch Geometric:** Graph neural network operations

---

## 🔗 Dependencies

```python
torch>=2.0.0
torch-geometric>=2.3.0
numpy>=1.24.0
matplotlib  # For graph visualization
networkx    # For graph operations
```

---

## 🎯 Next Steps After Feature 7

**Feature 8:** Training Pipeline
- Loss functions (CTC, Cross-Entropy)
- Optimization strategy
- Learning rate scheduling
- Training loop implementation

---

**Ready to build the model architecture?** 🚀

Run:
```bash
python features/feature_07_model/build_model.py
```
