"""
Spatial-Temporal Graph Convolutional Network (ST-GCN) Implementation
For sign language recognition from skeleton sequences
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class STGCNBlock(nn.Module):
    """
    ST-GCN Block: Spatial-Temporal Graph Convolution
    
    Performs:
    1. Spatial graph convolution (along skeleton connections)
    2. Temporal convolution (along time dimension)
    3. Residual connection
    """
    
    def __init__(self, in_channels, out_channels, A, stride=1, 
                 temporal_kernel_size=9, dropout=0.5):
        """
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            A: Adjacency matrix (K, V, V) where K=num_partitions, V=num_nodes
            stride: Stride for temporal convolution
            temporal_kernel_size: Kernel size for temporal conv (default 9)
            dropout: Dropout rate
        """
        super().__init__()
        
        self.A = A  # (K, V, V) adjacency matrices
        self.num_subsets = A.size(0)  # K (number of partition strategies)
        
        # === Spatial Graph Convolution ===
        # Separate convolution for each partition
        self.gcn = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(self.num_subsets)
        ])
        
        # Learnable edge importance weighting
        self.edge_importance = nn.ParameterList([
            nn.Parameter(torch.ones(A.size(1), A.size(2)))
            for _ in range(self.num_subsets)
        ])
        
        # === Temporal Convolution ===
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(temporal_kernel_size, 1),
                stride=(stride, 1),
                padding=((temporal_kernel_size - 1) // 2, 0)
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        
        # === Residual Connection ===
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1)
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = lambda x: x
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        """
        Args:
            x: (N, C, T, V) = (Batch, Channels, Time, Vertices/Nodes)
        
        Returns:
            out: (N, C_out, T_out, V)
        """
        N, C, T, V = x.size()
        
        # === Spatial Graph Convolution ===
        # Apply each partition's convolution and aggregate
        A = self.A.to(x.device)
        spatial_out = []
        
        for i in range(self.num_subsets):
            # Get adjacency matrix for this partition
            A_subset = A[i]  # (V, V)
            
            # Apply learnable edge importance
            A_subset = A_subset * self.edge_importance[i]
            
            # Graph convolution: aggregate neighbor features
            # x: (N, C, T, V) → reshape to (N*T, C, V)
            x_reshaped = x.permute(0, 2, 1, 3).contiguous()  # (N, T, C, V)
            x_reshaped = x_reshaped.view(N * T, C, V)  # (N*T, C, V)
            
            # Matrix multiplication: (N*T, C, V) @ (V, V) = (N*T, C, V)
            x_agg = torch.matmul(x_reshaped, A_subset)  # (N*T, C, V)
            
            # Reshape back: (N*T, C, V) → (N, T, C, V) → (N, C, T, V)
            x_agg = x_agg.view(N, T, C, V).permute(0, 2, 1, 3)  # (N, C, T, V)
            
            # Apply 1x1 convolution to transform features
            x_transformed = self.gcn[i](x_agg)  # (N, C_out, T, V)
            spatial_out.append(x_transformed)
        
        # Aggregate results from all partitions
        spatial_out = torch.stack(spatial_out, dim=0).sum(dim=0)  # (N, C_out, T, V)
        
        # === Temporal Convolution ===
        temporal_out = self.tcn(spatial_out)  # (N, C_out, T', V)
        
        # === Residual Connection ===
        residual = self.residual(x)  # (N, C_out, T', V)
        
        # Add and activate
        out = self.relu(temporal_out + residual)
        
        return out


class MultiScaleSTGCN(nn.Module):
    """
    Multi-scale ST-GCN with different temporal dilation rates
    Captures short-term and long-term temporal patterns
    """
    
    def __init__(self, in_channels, out_channels, A, dilations=[1, 2, 4]):
        super().__init__()
        
        self.branches = nn.ModuleList()
        for dilation in dilations:
            # Calculate kernel size to maintain same receptive field
            kernel_size = (dilation * 2 + 1)
            self.branches.append(
                STGCNBlock(in_channels, out_channels // len(dilations), A,
                          temporal_kernel_size=kernel_size)
            )
        
        # Combine branches
        self.combine = nn.Conv2d(out_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        """Multi-scale processing"""
        branch_outputs = [branch(x) for branch in self.branches]
        combined = torch.cat(branch_outputs, dim=1)  # Concatenate channels
        out = self.combine(combined)
        return out


class STGCNEncoder(nn.Module):
    """
    Full ST-GCN Encoder: Stack of ST-GCN blocks
    """
    
    def __init__(self, in_channels=5, num_classes=97, graph_args=None, 
                 edge_importance_weighting=True, **kwargs):
        super().__init__()
        
        # Import graph
        from .graph import Graph
        self.graph = Graph()
        A = self.graph.A  # (3, 115, 115)
        
        # Register adjacency matrix as buffer (not trainable)
        self.register_buffer('A', A)
        
        # === Input normalization ===
        self.data_bn = nn.BatchNorm1d(in_channels * A.size(1))
        
        # === ST-GCN Layers ===
        self.st_gcn_networks = nn.ModuleList((
            STGCNBlock(in_channels, 64, A, stride=1),
            STGCNBlock(64, 64, A, stride=1),
            STGCNBlock(64, 64, A, stride=1),
            STGCNBlock(64, 64, A, stride=1),
            STGCNBlock(64, 128, A, stride=2),
            STGCNBlock(128, 128, A, stride=1),
            STGCNBlock(128, 128, A, stride=1),
            STGCNBlock(128, 256, A, stride=2),
            STGCNBlock(256, 256, A, stride=1),
            STGCNBlock(256, 256, A, stride=1),
        ))
        
        # === Global Pooling ===
        # Pool over spatial dimension (V)
        self.fcn = nn.Conv2d(256, num_classes, kernel_size=1)
    
    def forward(self, x):
        """
        Args:
            x: (N, C, T, V, M) where M=num_persons (usually 1 for sign language)
               For our case: (N, 5, T, 115)
        
        Returns:
            out: (N, num_classes, T_out)
        """
        # Handle input shape
        if x.dim() == 5:
            N, C, T, V, M = x.size()
            x = x.permute(0, 4, 1, 2, 3).contiguous()  # (N, M, C, T, V)
            x = x.view(N * M, C, T, V)  # Merge person dimension
        else:
            N, C, T, V = x.size()
        
        # === Input normalization ===
        # (N, C, T, V) → (N, C*V, T)
        x_bn = x.permute(0, 1, 3, 2).contiguous()  # (N, C, V, T)
        x_bn = x_bn.view(N, C * V, T)
        x_bn = self.data_bn(x_bn)
        x_bn = x_bn.view(N, C, V, T).permute(0, 1, 3, 2)  # (N, C, T, V)
        
        # === ST-GCN layers ===
        for gcn in self.st_gcn_networks:
            x_bn = gcn(x_bn)
        
        # === Global pooling ===
        # Pool over vertices (spatial dimension)
        x_pool = F.avg_pool2d(x_bn, kernel_size=(1, x_bn.size(3)))  # (N, 256, T', 1)
        
        # === Classification ===
        x_out = self.fcn(x_pool)  # (N, num_classes, T', 1)
        x_out = x_out.squeeze(3)  # (N, num_classes, T')
        
        return x_out


if __name__ == "__main__":
    print("=" * 80)
    print("🧪 Testing ST-GCN Implementation")
    print("=" * 80)
    
    # Test with dummy data
    batch_size = 4
    in_channels = 5  # landmarks, velocity, accel, distances, angles
    time_steps = 100
    num_vertices = 115
    
    print(f"\n📊 Input Shape: ({batch_size}, {in_channels}, {time_steps}, {num_vertices})")
    
    # Create random input
    x = torch.randn(batch_size, in_channels, time_steps, num_vertices)
    
    # Create model
    print("\n🏗️  Building ST-GCN Encoder...")
    model = STGCNEncoder(in_channels=5, num_classes=97)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📈 Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Model size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    
    # Forward pass
    print(f"\n▶️  Running forward pass...")
    try:
        with torch.no_grad():
            output = model(x)
        
        print(f"   Input shape:  {x.shape}")
        print(f"   Output shape: {output.shape}")
        print(f"   Expected:     ({batch_size}, 97, T_reduced)")
        print(f"\n✅ Forward pass successful!")
        
        # Check output statistics
        print(f"\n📊 Output Statistics:")
        print(f"   Mean: {output.mean().item():.4f}")
        print(f"   Std:  {output.std().item():.4f}")
        print(f"   Min:  {output.min().item():.4f}")
        print(f"   Max:  {output.max().item():.4f}")
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("✅ ST-GCN implementation test complete!")
    print("=" * 80)
