# 📚 COMPLETE TRAINING FLOW EXPLANATION

## 🎯 How We Train the Model - Step by Step

---

## 1️⃣ DATA PREPARATION

### **Location**: `data/augmented/`
```
data/augmented/
├── hi how are you_1_aug0.npz
├── hi how are you_1_aug1.npz
├── help me_2_aug0.npz
└── ... (1,989 .npz files total)
```

### **What's Inside Each .npz File**:
```python
{
    'landmarks': (T, 115, 3),      # X,Y,Z positions of 115 body points
    'velocity': (T-1, 115, 3),     # Movement speed
    'acceleration': (T-2, 115, 3), # Movement acceleration
    'distances': (T, 6),           # Hand distances
    'angles': (T, 10)              # Joint angles
}
```

**T** = Number of frames (varies: 20-150 frames per video)

---

## 2️⃣ DATASET LOADING (`dataset.py`)

### **Step 1: Read Split Files**
```
data/splits/
├── train.txt  → 1,155 file paths (58%)
├── val.txt    → 291 file paths (15%)
└── test.txt   → 543 file paths (27%)
```

### **Step 2: Load One Sample**
```python
# When dataset[0] is called:
data = np.load('data/augmented/hi how are you_1_aug0.npz')

# Extract features
landmarks = data['landmarks']     # (22, 115, 3) - 22 frames
velocity = data['velocity']       # (21, 115, 3)
acceleration = data['acceleration']  # (20, 115, 3)
```

### **Step 3: Create 5-Channel Feature Tensor**
```python
features = np.zeros((5, 150, 115))  # 5 channels, 150 max frames, 115 landmarks

# Fill channels:
features[0, :, :] = X positions (115 landmarks across time)
features[1, :, :] = Y positions
features[2, :, :] = Z positions
features[3, :, :] = X velocity
features[4, :, :] = Y velocity

# If video is only 22 frames → pad to 150 with zeros
# If video is > 150 frames → truncate to 150
```

### **Step 4: Get Label**
```python
filename = "hi how are you_1_aug0.npz"
sentence = "hi how are you"  # Extract from filename

# Map to integer
sentence_to_idx = {
    "hi how are you": 0,
    "help me": 1,
    "thank you": 2,
    ...  # 97 sentences total
}

label = 0  # For "hi how are you"
```

### **Return**:
```python
return (
    features,  # (5, 150, 115) tensor
    label,     # 0 (integer)
    length     # 22 (original video length)
)
```

---

## 3️⃣ BATCHING (`DataLoader`)

### **Create Batches of 16 Samples**:
```python
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=16,
    shuffle=True  # Randomize order each epoch
)

# One batch:
for features, labels, lengths in train_loader:
    # features: (16, 5, 150, 115)  - 16 videos
    # labels: (16,)                 - 16 sentence IDs
    # lengths: (16,)                - Original lengths
    break
```

**Example Batch**:
```
Sample 0: "hi how are you"    → label=0,  length=22
Sample 1: "help me"            → label=1,  length=15
Sample 2: "thank you"          → label=2,  length=30
...
Sample 15: "how are things"    → label=5,  length=25
```

---

## 4️⃣ MODEL FORWARD PASS (`model.py`)

### **Input**: `(16, 5, 150, 115)`

### **Step 1: ST-GCN Encoder**
```python
# Process spatial-temporal graphs
encoded = encoder(features)  
# Output: (16, 256, 38)
# 16 samples, 256 features, 38 time steps
```

### **Step 2: LSTM Decoder**
```python
# Sequence processing
outputs = decoder(encoded)
# Output: (16, 38, 97)
# 16 samples, 38 timesteps, 97 sign predictions
```

### **Step 3: Average Across Time**
```python
outputs_mean = outputs.mean(dim=1)
# Output: (16, 97)
# 16 samples, 97 sign probabilities
```

**Example Output**:
```
Sample 0 predictions:
  Sign 0 ("hi how are you"): 0.82  ← Highest!
  Sign 1 ("help me"):        0.05
  Sign 2 ("thank you"):      0.03
  ...
  Sign 96:                   0.01
```

---

## 5️⃣ LOSS CALCULATION

```python
# Ground truth labels
labels = [0, 1, 2, ..., 5]  # 16 labels

# Model predictions
outputs_mean = [[0.82, 0.05, ...],  # Sample 0: predicts sign 0
                [0.15, 0.73, ...],  # Sample 1: predicts sign 1
                ...]                # (16, 97)

# Calculate loss
loss = CrossEntropyLoss(outputs_mean, labels)
# Loss = -log(probability of correct class)

# Sample 0: predicted sign 0 with 0.82 prob → loss = -log(0.82) = 0.20 ✓
# Sample 1: predicted sign 1 with 0.73 prob → loss = -log(0.73) = 0.31 ✓
# Average loss across batch = 0.25
```

**What Loss Means**:
- **Loss = 4.57**: Model is guessing randomly (1/97 ≈ 1%)
- **Loss = 2.50**: Model has some idea (~30% accuracy)
- **Loss = 1.00**: Model is learning well (~70% accuracy)
- **Loss = 0.50**: Model is very confident (~85% accuracy)

---

## 6️⃣ BACKPROPAGATION & WEIGHT UPDATE

```python
# Calculate gradients
loss.backward()

# Update model weights
optimizer.step()

# What happens:
# 1. Calculate: "If I change weight W by 0.01, does loss go down?"
# 2. For ALL 6.2 million weights in the model
# 3. Update weights in direction that reduces loss
# 4. Learning rate controls step size (0.005 = small careful steps)
```

**Example Weight Update**:
```
Before: weight = 0.523
Gradient says: "Increase by 0.003 to reduce loss"
After: weight = 0.523 + (0.005 * 0.003) = 0.523015
```

This happens for 6.2 million weights!

---

## 7️⃣ ONE TRAINING EPOCH

```python
# Epoch = One full pass through all 1,155 training samples

for epoch in range(1, 151):  # 150 epochs
    
    # Train on all batches
    for batch_idx, (features, labels, _) in enumerate(train_loader):
        # 1,155 samples ÷ 16 batch_size = 72 batches
        
        # Process one batch
        outputs = model(features)          # Forward
        loss = criterion(outputs, labels)  # Calculate loss
        loss.backward()                    # Calculate gradients
        optimizer.step()                   # Update weights
    
    # Validate after epoch
    for features, labels, _ in val_loader:
        outputs = model(features)
        val_loss = criterion(outputs, labels)
        # NO weight updates during validation!
    
    print(f"Epoch {epoch}: Train Loss={train_loss}, Val Acc={val_acc}%")
```

---

## 8️⃣ COMPLETE TRAINING FLOW

```
START
  ↓
Load 1,155 training samples from data/augmented/
  ↓
Create batches of 16 samples
  ↓
FOR each epoch (1 to 150):
  │
  ├─> FOR each batch (72 batches):
  │   │
  │   ├─> Load 16 videos: (16, 5, 150, 115)
  │   │
  │   ├─> Forward through model:
  │   │   • ST-GCN Encoder: (16, 5, 150, 115) → (16, 256, 38)
  │   │   • LSTM Decoder: (16, 256, 38) → (16, 38, 97)
  │   │   • Average time: (16, 38, 97) → (16, 97)
  │   │
  │   ├─> Calculate loss between predictions and ground truth
  │   │
  │   ├─> Backpropagate gradients
  │   │
  │   └─> Update 6.2M weights using gradients
  │
  ├─> Validate on 291 validation samples
  │
  ├─> Save checkpoint if best accuracy
  │
  └─> Check early stopping (stop if no improvement for 20 epochs)
  ↓
END → Trained model saved!
```

---

## 9️⃣ WHAT THE MODEL LEARNS

### **Epoch 1** (Untrained):
```
Input: "hi how are you" video
Model output: [0.01, 0.01, 0.01, ..., 0.01]  # Random guessing
Prediction: Random sign
Accuracy: ~1% (1/97)
```

### **Epoch 20** (Learning):
```
Input: "hi how are you" video
Model output: [0.35, 0.08, 0.12, ..., 0.02]  # Starting to learn
Prediction: Sign 0 ("hi how are you") with 35% confidence
Accuracy: ~30-40%
```

### **Epoch 50** (Good Learning):
```
Input: "hi how are you" video
Model output: [0.78, 0.05, 0.03, ..., 0.01]  # Confident prediction
Prediction: Sign 0 with 78% confidence ✓
Accuracy: ~70-75%
```

### **Epoch 100** (Well Trained):
```
Input: "hi how are you" video
Model output: [0.92, 0.02, 0.01, ..., 0.00]  # Very confident
Prediction: Sign 0 with 92% confidence ✓✓
Accuracy: ~80-85%
```

---

## 🔟 KEY TRAINING PARAMETERS

```python
batch_size = 16          # Process 16 videos at once
learning_rate = 0.005    # How big are weight update steps
epochs = 150             # How many times to see all data
patience = 20            # Stop if no improvement for 20 epochs

Total training batches per epoch: 72 (1,155 ÷ 16)
Total weight updates per epoch: 72
Total weight updates overall: 72 × 150 = 10,800 updates
```

---

## 📊 WHAT WE'RE TRAINING

```
INPUT DATA:
  1,155 training videos of 97 different ISL sentences
  Each video: 20-150 frames of 115 body landmarks

MODEL:
  6.2 million trainable weights
  ST-GCN: Learns spatial patterns (hand shapes, body positions)
  LSTM: Learns temporal patterns (movement sequences)

OUTPUT:
  For each video: Predict which of 97 sentences it shows
  Goal: 70-85% accuracy on validation set

LEARNING PROCESS:
  1. Show model a video
  2. Model predicts sign
  3. Compare with correct answer
  4. Adjust 6.2M weights to be more accurate
  5. Repeat 10,800 times over 150 epochs
  6. Model gradually learns sign patterns
```

---

## ✅ SUMMARY

**We train the model by**:
1. Loading 1,155 augmented sign videos (5-channel features)
2. Batching them into groups of 16
3. Feeding batches through ST-GCN + LSTM model
4. Comparing predictions to ground truth (97 signs)
5. Calculating loss (how wrong we are)
6. Backpropagating gradients
7. Updating 6.2M model weights
8. Repeating for 150 epochs
9. Saving best model when validation accuracy improves
10. Stopping early if model stops improving

**Result**: Model learns to recognize ISL signs with 70-85% accuracy!

---

**Now ready to train? Run:**
```bash
python features/feature_08_training/train_proper.py
```
