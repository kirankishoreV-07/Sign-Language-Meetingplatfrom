"""
Complete Sign Language Recognition Model
ST-GCN Encoder + LSTM Decoder with Attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMDecoder(nn.Module):
    """
    LSTM Decoder with attention for sequence-to-sequence translation
    """
    
    def __init__(self, input_dim=256, hidden_dim=256, num_classes=97, 
                 num_layers=2, dropout=0.5):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.Linear(hidden_dim * 2, 1)
        
        # Output projection
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: (N, T, C) - encoded features
        
        Returns:
            out: (N, T, num_classes)
            attention_weights: (N, T)
        """
        # LSTM encoding
        lstm_out, _ = self.lstm(x)  # (N, T, hidden_dim*2)
        
        # Attention weights
        attention_scores = self.attention(lstm_out)  # (N, T, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)  # (N, T, 1)
        
        # Apply attention
        attended = lstm_out * attention_weights  # (N, T, hidden_dim*2)
        
        # Output projection
        out = self.dropout(attended)
        out = self.fc(out)  # (N, T, num_classes)
        
        return out, attention_weights.squeeze(-1)


class SignLanguageModel(nn.Module):
    """
    Complete Sign Language Recognition Model
    
    Architecture:
    Input → ST-GCN Encoder → LSTM Decoder → Output
    (N, 5, T, 115) → (N, 256, T') → (N, T', num_classes)
    """
    
    def __init__(self, num_classes=97, in_channels=5, hidden_dim=256, 
                 lstm_layers=2, dropout=0.5):
        super().__init__()
        
        self.num_classes = num_classes
        
        # === ST-GCN Encoder ===
        from .stgcn import STGCNEncoder
        self.encoder = STGCNEncoder(
            in_channels=in_channels,
            num_classes=hidden_dim,  # Output channels from encoder
        )
        
        # === LSTM Decoder ===
        self.decoder = LSTMDecoder(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_layers=lstm_layers,
            dropout=dropout
        )
        
        # === CTC Loss support ===
        self.ctc_projection = nn.Linear(num_classes, num_classes + 1)  # +1 for blank
    
    def forward(self, x, return_attention=False):
        """
        Args:
            x: (N, C, T, V) - Input features
               N: batch size
               C: feature channels (5)
               T: time steps
               V: vertices/nodes (115)
            return_attention: Whether to return attention weights
        
        Returns:
            out: (N, T', num_classes) - Class probabilities
            attention: (N, T') - Attention weights (if return_attention=True)
        """
        # === Encode ===
        encoded = self.encoder(x)  # (N, 256, T')
        
        # Permute for LSTM: (N, 256, T') → (N, T', 256)
        encoded = encoded.permute(0, 2, 1)
        
        # === Decode ===
        out, attention_weights = self.decoder(encoded)  # (N, T', num_classes)
        
        if return_attention:
            return out, attention_weights
        return out
    
    def predict(self, x):
        """
        Make predictions with confidence scores
        
        Args:
            x: (N, C, T, V) - Input features
        
        Returns:
            predictions: (N, T') - Predicted class indices
            probabilities: (N, T', num_classes) - Class probabilities
            attention: (N, T') - Attention weights
        """
        self.eval()
        with torch.no_grad():
            logits, attention = self.forward(x, return_attention=True)
            probabilities = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probabilities, dim=-1)
        
        return predictions, probabilities, attention
    
    def get_ctc_output(self, x):
        """
        Get output for CTC loss (with blank token)
        
        Args:
            x: (N, C, T, V)
        
        Returns:
            log_probs: (T', N, num_classes+1) - Log probabilities for CTC
        """
        out = self.forward(x)  # (N, T', num_classes)
        out = self.ctc_projection(out)  # (N, T', num_classes+1)
        log_probs = F.log_softmax(out, dim=-1)  # (N, T', num_classes+1)
        log_probs = log_probs.permute(1, 0, 2)  # (T', N, num_classes+1) for CTC
        return log_probs


if __name__ == "__main__":
    print("=" * 80)
    print("🧪 Testing Complete Sign Language Model")
    print("=" * 80)
    
    # Test configuration
    batch_size = 4
    in_channels = 5
    time_steps = 100
    num_vertices = 115
    num_classes = 97
    
    print(f"\n📊 Configuration:")
    print(f"   Batch size: {batch_size}")
    print(f"   Input channels: {in_channels}")
    print(f"   Time steps: {time_steps}")
    print(f"   Vertices (landmarks): {num_vertices}")
    print(f"   Output classes (sentences): {num_classes}")
    
    # Create model
    print(f"\n🏗️  Building complete model...")
    model = SignLanguageModel(
        num_classes=num_classes,
        in_channels=in_channels,
        hidden_dim=256,
        lstm_layers=2,
        dropout=0.5
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    decoder_params = sum(p.numel() for p in model.decoder.parameters())
    
    print(f"\n📈 Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Encoder parameters: {encoder_params:,}")
    print(f"   Decoder parameters: {decoder_params:,}")
    print(f"   Model size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    
    # Create dummy input
    x = torch.randn(batch_size, in_channels, time_steps, num_vertices)
    print(f"\n📥 Input shape: {x.shape}")
    
    # Test forward pass
    print(f"\n▶️  Running forward pass...")
    try:
        with torch.no_grad():
            # Basic forward
            output = model(x)
            print(f"   Output shape: {output.shape}")
            print(f"   Expected: ({batch_size}, T_reduced, {num_classes})")
            
            # Forward with attention
            output, attention = model(x, return_attention=True)
            print(f"   Attention shape: {attention.shape}")
            
            # Prediction
            predictions, probabilities, attention = model.predict(x)
            print(f"   Predictions shape: {predictions.shape}")
            print(f"   Probabilities shape: {probabilities.shape}")
            
            # CTC output
            ctc_output = model.get_ctc_output(x)
            print(f"   CTC output shape: {ctc_output.shape}")
            print(f"   Expected: (T_reduced, {batch_size}, {num_classes+1})")
            
        print(f"\n✅ All forward passes successful!")
        
        # Output statistics
        print(f"\n📊 Output Statistics:")
        print(f"   Logits mean: {output.mean().item():.4f}")
        print(f"   Logits std:  {output.std().item():.4f}")
        print(f"   Probability mean: {probabilities.mean().item():.4f}")
        print(f"   Max probability: {probabilities.max().item():.4f}")
        print(f"   Attention mean: {attention.mean().item():.4f}")
        print(f"   Attention max: {attention.max().item():.4f}")
        
        # Sample prediction
        print(f"\n🎯 Sample Prediction (batch 0, timestep 0):")
        sample_probs = probabilities[0, 0, :5]
        sample_classes = torch.argsort(sample_probs, descending=True)[:5]
        print(f"   Top 5 classes: {sample_classes.tolist()}")
        print(f"   Top 5 probs: {sample_probs[sample_classes].tolist()}")
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Test model save/load
    print(f"\n💾 Testing model save/load...")
    try:
        import tempfile
        import os
        
        # Save
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
            temp_path = f.name
        torch.save(model.state_dict(), temp_path)
        file_size = os.path.getsize(temp_path) / 1024 / 1024
        print(f"   Model saved: {file_size:.2f} MB")
        
        # Load
        model2 = SignLanguageModel(
            num_classes=num_classes,
            in_channels=in_channels
        )
        model2.load_state_dict(torch.load(temp_path))
        print(f"   Model loaded successfully!")
        
        # Verify
        with torch.no_grad():
            out1 = model(x)
            out2 = model2(x)
            diff = torch.abs(out1 - out2).max().item()
        print(f"   Output difference: {diff:.10f}")
        print(f"   ✅ Save/load verified!" if diff < 1e-6 else "   ⚠️  Outputs differ")
        
        # Cleanup
        os.remove(temp_path)
        
    except Exception as e:
        print(f"   ⚠️  Error: {e}")
    
    print("\n" + "=" * 80)
    print("✅ Complete model test finished!")
    print("=" * 80)
