"""
Graph Construction for Sign Language Skeleton
Defines the connectivity structure for 115 MediaPipe landmarks
"""

import numpy as np
import torch
import torch.nn as nn


class Graph:
    """
    Graph structure for MediaPipe Holistic landmarks (115 points)
    
    Landmark Groups:
    - Pose: 0-32 (33 landmarks)
    - Left Hand: 33-53 (21 landmarks)
    - Right Hand: 54-74 (21 landmarks)
    - Face: 75-114 (40 landmarks)
    """
    
    def __init__(self, strategy='spatial'):
        self.num_nodes = 115
        self.strategy = strategy
        self.edges = self.get_edges()
        self.A = self.get_adjacency_matrix()
    
    def get_edges(self):
        """Define natural body connections (skeleton edges)"""
        edges = []
        
        # ===== POSE CONNECTIONS (0-32) =====
        # Face outline
        pose_face = [
            (0, 1), (1, 2), (2, 3), (3, 7),  # Right eye
            (0, 4), (4, 5), (5, 6), (6, 8),  # Left eye
            (9, 10),  # Mouth
        ]
        edges.extend(pose_face)
        
        # Torso
        pose_torso = [
            (11, 12),  # Shoulders
            (11, 23), (12, 24),  # Shoulder to hips
            (23, 24),  # Hips
        ]
        edges.extend(pose_torso)
        
        # Left arm
        pose_left_arm = [
            (11, 13), (13, 15),  # Shoulder → Elbow → Wrist
            (15, 17), (15, 19), (15, 21),  # Wrist to hand
            (17, 19),  # Hand connections
        ]
        edges.extend(pose_left_arm)
        
        # Right arm
        pose_right_arm = [
            (12, 14), (14, 16),  # Shoulder → Elbow → Wrist
            (16, 18), (16, 20), (16, 22),  # Wrist to hand
            (18, 20),  # Hand connections
        ]
        edges.extend(pose_right_arm)
        
        # Left leg
        pose_left_leg = [
            (23, 25), (25, 27),  # Hip → Knee → Ankle
            (27, 29), (27, 31),  # Ankle to foot
            (29, 31),  # Foot
        ]
        edges.extend(pose_left_leg)
        
        # Right leg
        pose_right_leg = [
            (24, 26), (26, 28),  # Hip → Knee → Ankle
            (28, 30), (28, 32),  # Ankle to foot
            (30, 32),  # Foot
        ]
        edges.extend(pose_right_leg)
        
        # ===== LEFT HAND CONNECTIONS (33-53) =====
        # All fingers connect to wrist (landmark 33 = base)
        left_hand_base = 33
        
        # Thumb: 33 → 34 → 35 → 36 → 37
        left_hand_thumb = [(33+i, 33+i+1) for i in range(4)]
        edges.extend(left_hand_thumb)
        
        # Index: 33 → 38 → 39 → 40 → 41
        edges.extend([(33, 38)] + [(38+i, 38+i+1) for i in range(3)])
        
        # Middle: 33 → 42 → 43 → 44 → 45
        edges.extend([(33, 42)] + [(42+i, 42+i+1) for i in range(3)])
        
        # Ring: 33 → 46 → 47 → 48 → 49
        edges.extend([(33, 46)] + [(46+i, 46+i+1) for i in range(3)])
        
        # Pinky: 33 → 50 → 51 → 52 → 53
        edges.extend([(33, 50)] + [(50+i, 50+i+1) for i in range(3)])
        
        # ===== RIGHT HAND CONNECTIONS (54-74) =====
        right_hand_base = 54
        
        # Thumb: 54 → 55 → 56 → 57 → 58
        right_hand_thumb = [(54+i, 54+i+1) for i in range(4)]
        edges.extend(right_hand_thumb)
        
        # Index: 54 → 59 → 60 → 61 → 62
        edges.extend([(54, 59)] + [(59+i, 59+i+1) for i in range(3)])
        
        # Middle: 54 → 63 → 64 → 65 → 66
        edges.extend([(54, 63)] + [(63+i, 63+i+1) for i in range(3)])
        
        # Ring: 54 → 67 → 68 → 69 → 70
        edges.extend([(54, 67)] + [(67+i, 67+i+1) for i in range(3)])
        
        # Pinky: 54 → 71 → 72 → 73 → 74
        edges.extend([(54, 71)] + [(71+i, 71+i+1) for i in range(3)])
        
        # ===== FACE CONNECTIONS (75-114) =====
        # Connect key facial features
        face_outline = [
            # Jawline (simplified)
            (75, 76), (76, 77), (77, 78), (78, 79),
            # Eyes
            (80, 81), (81, 82), (82, 83),  # Right eye
            (84, 85), (85, 86), (86, 87),  # Left eye
            # Nose
            (88, 89), (89, 90),
            # Mouth
            (91, 92), (92, 93), (93, 94), (94, 95),
        ]
        edges.extend(face_outline)
        
        # ===== INTER-GROUP CONNECTIONS =====
        # Connect pose wrists to hand bases
        edges.extend([
            (15, 33),  # Left wrist to left hand base
            (16, 54),  # Right wrist to right hand base
        ])
        
        # Connect nose to face landmarks
        edges.extend([
            (0, 75),   # Nose to face start
        ])
        
        # Make edges bidirectional
        edges_bidirectional = edges + [(j, i) for i, j in edges]
        
        return edges_bidirectional
    
    def get_adjacency_matrix(self):
        """
        Build adjacency matrix with multiple partitions
        
        Returns:
            A: (3, num_nodes, num_nodes) tensor
               [centripetal, centrifugal, symmetric]
        """
        # Initialize empty adjacency matrices
        num_nodes = self.num_nodes
        A = np.zeros((3, num_nodes, num_nodes), dtype=np.float32)
        
        # Strategy 1: Uniform (all edges equal weight)
        for i, j in self.edges:
            if i < num_nodes and j < num_nodes:
                A[0, i, j] = 1.0
        
        # Strategy 2: Distance-based partitioning
        # Centripetal: movements toward body center
        body_center_nodes = [11, 12, 23, 24]  # Shoulders and hips
        for i, j in self.edges:
            if i < num_nodes and j < num_nodes:
                # Check if edge is moving toward center
                if j in body_center_nodes:
                    A[1, i, j] = 1.0
                else:
                    A[1, i, j] = 0.5
        
        # Strategy 3: Symmetric (left-right)
        # Give higher weight to symmetric movements
        left_nodes = list(range(33, 54))  # Left hand
        right_nodes = list(range(54, 75))  # Right hand
        
        for i, j in self.edges:
            if i < num_nodes and j < num_nodes:
                # Check if both on left or both on right
                if (i in left_nodes and j in left_nodes) or \
                   (i in right_nodes and j in right_nodes):
                    A[2, i, j] = 1.0
                else:
                    A[2, i, j] = 0.7
        
        # Add self-connections
        for k in range(3):
            A[k] += np.eye(num_nodes)
        
        # Normalize by degree
        for k in range(3):
            degree = np.sum(A[k], axis=1, keepdims=True)
            degree[degree == 0] = 1  # Avoid division by zero
            A[k] = A[k] / degree
        
        return torch.FloatTensor(A)
    
    def visualize_graph(self, save_path=None):
        """Visualize the skeleton graph structure"""
        try:
            import matplotlib.pyplot as plt
            import networkx as nx
            
            # Create networkx graph
            G = nx.Graph()
            G.add_edges_from([(i, j) for i, j in self.edges if i != j])
            
            # Define positions for better visualization
            pos = {}
            
            # Pose landmarks (0-32) - vertical arrangement
            for i in range(33):
                pos[i] = (i % 11, -(i // 11))
            
            # Left hand (33-53) - left side
            for i in range(33, 54):
                idx = i - 33
                pos[i] = (-5 - (idx % 7), -(idx // 7))
            
            # Right hand (54-74) - right side
            for i in range(54, 75):
                idx = i - 54
                pos[i] = (15 + (idx % 7), -(idx // 7))
            
            # Face (75-114) - top
            for i in range(75, 115):
                idx = i - 75
                pos[i] = (2 + (idx % 10), 2 + (idx // 10))
            
            # Plot
            plt.figure(figsize=(20, 12))
            nx.draw(G, pos, node_size=30, node_color='lightblue', 
                   edge_color='gray', width=0.5, with_labels=False)
            
            # Add group labels
            plt.text(5, -1.5, 'POSE (0-32)', fontsize=14, fontweight='bold')
            plt.text(-8, -1.5, 'LEFT HAND\n(33-53)', fontsize=12, ha='center')
            plt.text(18, -1.5, 'RIGHT HAND\n(54-74)', fontsize=12, ha='center')
            plt.text(5, 6, 'FACE (75-114)', fontsize=12, ha='center')
            
            plt.title('MediaPipe Holistic Graph Structure (115 Nodes)', 
                     fontsize=16, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✅ Graph visualization saved to {save_path}")
            else:
                plt.show()
            
            plt.close()
            
        except ImportError:
            print("⚠️  Install matplotlib and networkx for visualization")
    
    def get_spatial_partitions(self):
        """Get node partitions for spatial strategies"""
        partitions = {
            'hands': list(range(33, 75)),
            'face': list(range(75, 115)),
            'pose': list(range(0, 33)),
            'left_hand': list(range(33, 54)),
            'right_hand': list(range(54, 75)),
        }
        return partitions


if __name__ == "__main__":
    print("=" * 80)
    print("🔗 Building Graph Structure for Sign Language Recognition")
    print("=" * 80)
    
    # Create graph
    graph = Graph()
    
    print(f"\n📊 Graph Statistics:")
    print(f"   Nodes: {graph.num_nodes}")
    print(f"   Edges: {len(graph.edges) // 2} (bidirectional)")
    print(f"   Adjacency Matrix Shape: {graph.A.shape}")
    print(f"   Partitions: {len(graph.A)} strategies")
    
    print(f"\n✅ Adjacency Matrix Info:")
    for i in range(3):
        strategy = ['Uniform', 'Centripetal', 'Symmetric'][i]
        non_zero = torch.sum(graph.A[i] > 0).item()
        print(f"   Strategy {i} ({strategy}): {non_zero} non-zero entries")
    
    # Get partitions
    partitions = graph.get_spatial_partitions()
    print(f"\n🎯 Spatial Partitions:")
    for name, nodes in partitions.items():
        print(f"   {name}: {len(nodes)} nodes")
    
    # Visualize
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent
    save_path = project_root / "results" / "feature_07_model" / "graph_structure.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n🎨 Creating visualization...")
    graph.visualize_graph(str(save_path))
    
    print(f"\n✅ Graph construction complete!")
    print("=" * 80)
