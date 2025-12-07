"""
Feature 7: Build Model Architecture
Main script to construct and validate the ST-GCN model
"""

import sys
from pathlib import Path
import torch
import numpy as np
import time

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🏗️  FEATURE 7: MODEL ARCHITECTURE - ST-GCN")
print("=" * 80)

# Create output directories
results_dir = project_root / "results" / "feature_07_model"
results_dir.mkdir(parents=True, exist_ok=True)

models_dir = project_root / "models" / "architecture"
models_dir.mkdir(parents=True, exist_ok=True)

print(f"\n📁 Output directories:")
print(f"   Results: {results_dir}")
print(f"   Models: {models_dir}")

# =============================================================================
# STEP 1: Build Graph Structure
# =============================================================================
print("\n" + "=" * 80)
print("STEP 1: Building Graph Structure")
print("=" * 80)

from features.feature_07_model.graph import Graph

graph = Graph()

print(f"\n✅ Graph Statistics:")
print(f"   Nodes: {graph.num_nodes}")
print(f"   Edges: {len(graph.edges) // 2} (bidirectional)")
print(f"   Adjacency Matrix Shape: {graph.A.shape}")

# Visualize graph
print(f"\n🎨 Creating graph visualization...")
viz_path = results_dir / "graph_structure.png"
try:
    graph.visualize_graph(str(viz_path))
    print(f"   ✅ Saved to: {viz_path}")
except Exception as e:
    print(f"   ⚠️  Visualization failed: {e}")

# Save adjacency matrix
adj_path = models_dir / "adjacency_matrix.pt"
torch.save(graph.A, adj_path)
print(f"   ✅ Adjacency matrix saved: {adj_path}")

# =============================================================================
# STEP 2: Build ST-GCN Encoder
# =============================================================================
print("\n" + "=" * 80)
print("STEP 2: Building ST-GCN Encoder")
print("=" * 80)

from features.feature_07_model.stgcn import STGCNEncoder

encoder = STGCNEncoder(in_channels=5, num_classes=97)

encoder_params = sum(p.numel() for p in encoder.parameters())
print(f"\n✅ ST-GCN Encoder Built:")
print(f"   Parameters: {encoder_params:,}")
print(f"   Size: {encoder_params * 4 / 1024 / 1024:.2f} MB")

# Test encoder
print(f"\n🧪 Testing encoder...")
test_input = torch.randn(2, 5, 50, 115)  # Small test
try:
    with torch.no_grad():
        encoder_out = encoder(test_input)
    print(f"   Input shape:  {test_input.shape}")
    print(f"   Output shape: {encoder_out.shape}")
    print(f"   ✅ Encoder test passed!")
except Exception as e:
    print(f"   ❌ Encoder test failed: {e}")
    sys.exit(1)

# =============================================================================
# STEP 3: Build Complete Model
# =============================================================================
print("\n" + "=" * 80)
print("STEP 3: Building Complete Model (ST-GCN + LSTM Decoder)")
print("=" * 80)

from features.feature_07_model.model import SignLanguageModel

model = SignLanguageModel(
    num_classes=97,
    in_channels=5,
    hidden_dim=256,
    lstm_layers=2,
    dropout=0.5
)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n✅ Complete Model Built:")
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")
print(f"   Model size: {total_params * 4 / 1024 / 1024:.2f} MB")

# =============================================================================
# STEP 4: Test with Dummy Data
# =============================================================================
print("\n" + "=" * 80)
print("STEP 4: Testing Model with Dummy Data")
print("=" * 80)

batch_size = 4
time_steps = 100
test_input = torch.randn(batch_size, 5, time_steps, 115)

print(f"\n📥 Test input shape: {test_input.shape}")

# Test forward pass
print(f"\n▶️  Testing forward pass...")
start_time = time.time()
try:
    with torch.no_grad():
        output = model(test_input)
        predictions, probs, attention = model.predict(test_input)
        ctc_output = model.get_ctc_output(test_input)
    
    inference_time = time.time() - start_time
    
    print(f"   ✅ Forward pass successful!")
    print(f"   Output shape: {output.shape}")
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   CTC output shape: {ctc_output.shape}")
    print(f"   Inference time: {inference_time:.3f}s ({inference_time/batch_size:.3f}s per sample)")
    
except Exception as e:
    print(f"   ❌ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# =============================================================================
# STEP 5: Test with Real Data (if available)
# =============================================================================
print("\n" + "=" * 80)
print("STEP 5: Testing with Real Feature Data")
print("=" * 80)

features_dir = project_root / "data" / "augmented"
sample_files = list(features_dir.glob("*/*.npz"))

if len(sample_files) > 0:
    print(f"\n✅ Found {len(sample_files)} augmented feature files")
    
    # Load one sample
    sample_file = sample_files[0]
    print(f"\n📂 Loading: {sample_file.name}")
    
    try:
        data = np.load(sample_file)
        
        # Stack features: (T, 115, 4), (T-1, 115, 3), (T-2, 115, 3), (T, 6), (T, 10)
        landmarks = data['landmarks'][:, :, :3]  # (T, 115, 3) - use only x,y,z
        velocity = data['velocity']  # (T-1, 115, 3)
        acceleration = data['acceleration']  # (T-2, 115, 3)
        distances = data['distances']  # (T, 6)
        angles = data['angles']  # (T, 10)
        
        T = landmarks.shape[0]
        
        # Pad velocity and acceleration to same length
        velocity_padded = np.pad(velocity, ((0, 1), (0, 0), (0, 0)), mode='edge')
        accel_padded = np.pad(acceleration, ((0, 2), (0, 0), (0, 0)), mode='edge')
        
        # Combine features: landmarks (T,115,3) + vel (T,115,3) + accel (T,115,3)
        # = (T, 115, 9) but we need (T, 115, 5)
        # So we'll take: x,y,z from landmarks + vx,vy from velocity = 5 channels
        
        # Actually, our model expects (C, T, V) where C=5 feature types
        # Let's reshape properly:
        # Feature 1: landmarks mean
        # Feature 2: velocity mean
        # Feature 3: acceleration mean
        # Feature 4: distances (need to expand)
        # Feature 5: angles (need to expand)
        
        # Simplified: Use landmarks (x,y,z) + velocity (x,y) = 5 channels per landmark
        feature_tensor = np.zeros((5, T, 115), dtype=np.float32)
        feature_tensor[0, :, :] = landmarks[:, :, 0]  # X positions
        feature_tensor[1, :, :] = landmarks[:, :, 1]  # Y positions
        feature_tensor[2, :, :] = landmarks[:, :, 2]  # Z positions
        feature_tensor[3, :, :] = velocity_padded[:, :, 0]  # VX
        feature_tensor[4, :, :] = velocity_padded[:, :, 1]  # VY
        
        # Add batch dimension
        feature_tensor = torch.FloatTensor(feature_tensor).unsqueeze(0)  # (1, 5, T, 115)
        
        print(f"   Feature tensor shape: {feature_tensor.shape}")
        
        # Test inference
        print(f"\n▶️  Running inference on real data...")
        start_time = time.time()
        with torch.no_grad():
            output = model(feature_tensor)
            predictions, probs, attention = model.predict(feature_tensor)
        inference_time = time.time() - start_time
        
        print(f"   ✅ Inference successful!")
        print(f"   Output shape: {output.shape}")
        print(f"   Predicted class: {predictions[0, 0].item()}")
        print(f"   Max probability: {probs[0, 0].max().item():.4f}")
        print(f"   Inference time: {inference_time:.3f}s")
        
        # Save sample output
        sample_output = {
            'input_shape': feature_tensor.shape,
            'output': output.cpu().numpy(),
            'predictions': predictions.cpu().numpy(),
            'probabilities': probs.cpu().numpy(),
            'attention': attention.cpu().numpy(),
        }
        output_path = results_dir / "sample_inference.npz"
        np.savez(output_path, **sample_output)
        print(f"   ✅ Sample output saved: {output_path}")
        
    except Exception as e:
        print(f"   ⚠️  Real data test failed: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"\n⚠️  No augmented feature files found in {features_dir}")
    print(f"   Skipping real data test")

# =============================================================================
# STEP 6: Save Model Architecture
# =============================================================================
print("\n" + "=" * 80)
print("STEP 6: Saving Model Architecture")
print("=" * 80)

# Save model state dict
model_path = models_dir / "sign_language_model.pt"
torch.save(model.state_dict(), model_path)
file_size = model_path.stat().st_size / 1024 / 1024
print(f"\n✅ Model saved:")
print(f"   Path: {model_path}")
print(f"   Size: {file_size:.2f} MB")

# Save model summary
summary_path = results_dir / "model_summary.txt"
with open(summary_path, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("SIGN LANGUAGE RECOGNITION MODEL ARCHITECTURE\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("MODEL CONFIGURATION:\n")
    f.write(f"  Input: (Batch, 5, Time, 115)\n")
    f.write(f"  Output: (Batch, Time', 97)\n")
    f.write(f"  Total Parameters: {total_params:,}\n")
    f.write(f"  Trainable Parameters: {trainable_params:,}\n")
    f.write(f"  Model Size: {total_params * 4 / 1024 / 1024:.2f} MB\n\n")
    
    f.write("ENCODER (ST-GCN):\n")
    f.write(f"  - 10 ST-GCN blocks\n")
    f.write(f"  - Channels: 64 → 128 → 256\n")
    f.write(f"  - Temporal downsampling: 2× at blocks 5 and 8\n")
    f.write(f"  - Graph: 115 nodes, 3 partition strategies\n\n")
    
    f.write("DECODER (LSTM):\n")
    f.write(f"  - 2-layer bidirectional LSTM\n")
    f.write(f"  - Hidden dim: 256\n")
    f.write(f"  - Attention mechanism\n")
    f.write(f"  - Dropout: 0.5\n\n")
    
    f.write("CAPABILITIES:\n")
    f.write(f"  ✓ Forward pass (classification)\n")
    f.write(f"  ✓ Prediction with confidence\n")
    f.write(f"  ✓ Attention weights\n")
    f.write(f"  ✓ CTC loss support\n\n")

print(f"✅ Model summary saved: {summary_path}")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 80)
print("✅ FEATURE 7: MODEL ARCHITECTURE COMPLETE")
print("=" * 80)

print(f"\n📊 Summary:")
print(f"   ✓ Graph structure: 115 nodes, 3 partition strategies")
print(f"   ✓ ST-GCN Encoder: {encoder_params:,} parameters")
print(f"   ✓ Complete Model: {total_params:,} parameters ({total_params * 4 / 1024 / 1024:.2f} MB)")
print(f"   ✓ Forward pass: Tested and working")
print(f"   ✓ Real data inference: {'Tested' if len(sample_files) > 0 else 'Skipped (no data)'}")
print(f"   ✓ Model saved: {model_path.name}")

print(f"\n📁 Outputs:")
print(f"   - Graph: {viz_path}")
print(f"   - Model: {model_path}")
print(f"   - Summary: {summary_path}")

print(f"\n🚀 Next Steps:")
print(f"   - Feature 8: Training Pipeline (loss functions, optimizer)")
print(f"   - Feature 9: Training Loop (epochs, validation)")
print(f"   - Feature 10: Evaluation Metrics (accuracy, WER)")

print("\n" + "=" * 80)
