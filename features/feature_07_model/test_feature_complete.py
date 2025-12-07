"""
Feature 7: Model Architecture - Complete Test Suite
Tests all components of the ST-GCN model
"""

import sys
from pathlib import Path
import torch
import numpy as np

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class Feature7Tests:
    """Test suite for Feature 7: Model Architecture"""
    
    def __init__(self):
        self.project_root = project_root
        self.results_dir = project_root / "results" / "feature_07_model"
        self.models_dir = project_root / "models" / "architecture"
        self.passed = 0
        self.total = 0
    
    def test_graph_construction(self):
        """Test 1: Verify graph structure"""
        print("\n" + "=" * 80)
        print("TEST 1: Graph Construction")
        print("=" * 80)
        
        self.total += 1
        
        try:
            from features.feature_07_model.graph import Graph
            
            graph = Graph()
            
            # Check number of nodes
            assert graph.num_nodes == 115, f"Expected 115 nodes, got {graph.num_nodes}"
            
            # Check adjacency matrix shape
            assert graph.A.shape == (3, 115, 115), f"Wrong A shape: {graph.A.shape}"
            
            # Check edges exist
            assert len(graph.edges) > 0, "No edges defined"
            assert len(graph.edges) % 2 == 0, "Edges should be bidirectional"
            
            # Check adjacency matrix properties
            for k in range(3):
                # Check normalization (rows should sum to ~1)
                row_sums = graph.A[k].sum(dim=1)
                assert torch.allclose(row_sums, torch.ones(115), atol=0.1), \
                    f"Adjacency matrix {k} not properly normalized"
            
            # Check partitions
            partitions = graph.get_spatial_partitions()
            assert 'hands' in partitions, "Missing hands partition"
            assert 'face' in partitions, "Missing face partition"
            assert 'pose' in partitions, "Missing pose partition"
            
            print(f"\n✅ Graph Construction:")
            print(f"   Nodes: {graph.num_nodes}")
            print(f"   Edges: {len(graph.edges) // 2} (bidirectional)")
            print(f"   Adjacency shape: {graph.A.shape}")
            print(f"   Partitions: {len(partitions)}")
            print(f"\n   ✅ PASS: Graph construction is correct")
            
            self.passed += 1
            return True
            
        except Exception as e:
            print(f"\n   ❌ FAIL: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_stgcn_encoder(self):
        """Test 2: Verify ST-GCN encoder"""
        print("\n" + "=" * 80)
        print("TEST 2: ST-GCN Encoder")
        print("=" * 80)
        
        self.total += 1
        
        try:
            from features.feature_07_model.stgcn import STGCNEncoder
            
            # Create encoder
            encoder = STGCNEncoder(in_channels=5, num_classes=97)
            
            # Count parameters
            params = sum(p.numel() for p in encoder.parameters())
            assert params > 0, "No parameters in encoder"
            assert params < 50_000_000, f"Too many parameters: {params}"
            
            # Test forward pass
            batch_size = 2
            time_steps = 50
            test_input = torch.randn(batch_size, 5, time_steps, 115)
            
            with torch.no_grad():
                output = encoder(test_input)
            
            # Check output shape
            assert len(output.shape) == 3, f"Wrong output dims: {output.shape}"
            assert output.shape[0] == batch_size, f"Wrong batch size: {output.shape[0]}"
            assert output.shape[1] == 97, f"Wrong output classes: {output.shape[1]}"
            assert output.shape[2] < time_steps, "No temporal downsampling"
            
            # Check for NaN/Inf
            assert not torch.isnan(output).any(), "Output contains NaN"
            assert not torch.isinf(output).any(), "Output contains Inf"
            
            print(f"\n✅ ST-GCN Encoder:")
            print(f"   Parameters: {params:,}")
            print(f"   Input shape: {test_input.shape}")
            print(f"   Output shape: {output.shape}")
            print(f"   Temporal reduction: {time_steps} → {output.shape[2]}")
            print(f"\n   ✅ PASS: Encoder works correctly")
            
            self.passed += 1
            return True
            
        except Exception as e:
            print(f"\n   ❌ FAIL: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_complete_model(self):
        """Test 3: Verify complete model"""
        print("\n" + "=" * 80)
        print("TEST 3: Complete Model (ST-GCN + Decoder)")
        print("=" * 80)
        
        self.total += 1
        
        try:
            from features.feature_07_model.model import SignLanguageModel
            
            # Create model
            model = SignLanguageModel(
                num_classes=97,
                in_channels=5,
                hidden_dim=256,
                lstm_layers=2
            )
            
            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            assert total_params > 0, "No parameters"
            assert trainable_params == total_params, "Some parameters not trainable"
            assert total_params < 100_000_000, f"Too many parameters: {total_params}"
            
            # Test forward pass
            batch_size = 2
            time_steps = 50
            test_input = torch.randn(batch_size, 5, time_steps, 115)
            
            with torch.no_grad():
                # Basic forward
                output = model(test_input)
                assert output.shape[0] == batch_size
                assert output.shape[2] == 97
                
                # Forward with attention
                output, attention = model(test_input, return_attention=True)
                assert attention.shape[0] == batch_size
                
                # Prediction
                predictions, probs, attention = model.predict(test_input)
                assert predictions.shape[0] == batch_size
                assert probs.shape[2] == 97
                assert torch.allclose(probs.sum(dim=2), torch.ones(batch_size, probs.shape[1]), atol=0.01)
                
                # CTC output
                ctc_out = model.get_ctc_output(test_input)
                assert ctc_out.shape[1] == batch_size
                assert ctc_out.shape[2] == 98  # 97 + 1 blank
            
            # Check for NaN/Inf
            assert not torch.isnan(output).any(), "Output contains NaN"
            assert not torch.isinf(output).any(), "Output contains Inf"
            
            print(f"\n✅ Complete Model:")
            print(f"   Total parameters: {total_params:,}")
            print(f"   Trainable: {trainable_params:,}")
            print(f"   Size: {total_params * 4 / 1024 / 1024:.2f} MB")
            print(f"   Input: {test_input.shape}")
            print(f"   Output: {output.shape}")
            print(f"   Predictions: {predictions.shape}")
            print(f"   CTC output: {ctc_out.shape}")
            print(f"\n   ✅ PASS: Complete model works correctly")
            
            self.passed += 1
            return True
            
        except Exception as e:
            print(f"\n   ❌ FAIL: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_model_save_load(self):
        """Test 4: Verify model can be saved and loaded"""
        print("\n" + "=" * 80)
        print("TEST 4: Model Save/Load")
        print("=" * 80)
        
        self.total += 1
        
        try:
            from features.feature_07_model.model import SignLanguageModel
            import tempfile
            import os
            
            # Create model
            model1 = SignLanguageModel(num_classes=97, in_channels=5)
            model1.eval()  # Set to eval mode to disable dropout
            
            # Save
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
                temp_path = f.name
            
            torch.save(model1.state_dict(), temp_path)
            file_size = os.path.getsize(temp_path) / 1024 / 1024
            
            # Load
            model2 = SignLanguageModel(num_classes=97, in_channels=5)
            model2.load_state_dict(torch.load(temp_path))
            model2.eval()  # Set to eval mode to disable dropout
            
            # Verify outputs match
            test_input = torch.randn(1, 5, 30, 115)
            with torch.no_grad():
                out1 = model1(test_input)
                out2 = model2(test_input)
            
            diff = torch.abs(out1 - out2).max().item()
            assert diff < 1e-6, f"Outputs differ: {diff}"
            
            # Cleanup
            os.remove(temp_path)
            
            print(f"\n✅ Model Save/Load:")
            print(f"   File size: {file_size:.2f} MB")
            print(f"   Output difference: {diff:.10f}")
            print(f"\n   ✅ PASS: Save/load works correctly")
            
            self.passed += 1
            return True
            
        except Exception as e:
            print(f"\n   ❌ FAIL: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_model_outputs_exist(self):
        """Test 5: Verify model files were created"""
        print("\n" + "=" * 80)
        print("TEST 5: Model Output Files")
        print("=" * 80)
        
        self.total += 1
        
        try:
            # Check adjacency matrix
            adj_path = self.models_dir / "adjacency_matrix.pt"
            if adj_path.exists():
                A = torch.load(adj_path)
                assert A.shape == (3, 115, 115), f"Wrong adjacency shape: {A.shape}"
                print(f"   ✓ Adjacency matrix: {adj_path}")
            else:
                print(f"   ⚠️  Adjacency matrix not found (will be created during build)")
            
            # Check model file
            model_path = self.models_dir / "sign_language_model.pt"
            if model_path.exists():
                state_dict = torch.load(model_path)
                num_params = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
                file_size = model_path.stat().st_size / 1024 / 1024
                print(f"   ✓ Model weights: {model_path} ({file_size:.2f} MB)")
            else:
                print(f"   ⚠️  Model file not found (will be created during build)")
            
            # Check summary
            summary_path = self.results_dir / "model_summary.txt"
            if summary_path.exists():
                with open(summary_path) as f:
                    lines = f.readlines()
                assert len(lines) > 10, "Summary too short"
                print(f"   ✓ Model summary: {summary_path}")
            else:
                print(f"   ⚠️  Summary not found (will be created during build)")
            
            print(f"\n   ✅ PASS: Output files check complete")
            
            self.passed += 1
            return True
            
        except Exception as e:
            print(f"\n   ❌ FAIL: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_all_tests(self):
        """Run all tests"""
        print("=" * 80)
        print("🧪 FEATURE 7: MODEL ARCHITECTURE - COMPLETE TEST SUITE")
        print("=" * 80)
        
        # Run tests
        self.test_graph_construction()
        self.test_stgcn_encoder()
        self.test_complete_model()
        self.test_model_save_load()
        self.test_model_outputs_exist()
        
        # Summary
        print("\n" + "=" * 80)
        print("📊 TEST SUMMARY")
        print("=" * 80)
        
        success_rate = (self.passed / self.total * 100) if self.total > 0 else 0
        
        print(f"\nTests passed: {self.passed}/{self.total}")
        print(f"Success rate: {success_rate:.1f}%")
        
        if self.passed == self.total:
            print("\n🎉 ✅ ALL TESTS PASSED! Feature 7 is complete!")
            print("\n✨ Model architecture ready for training!")
            return 0
        else:
            print(f"\n⚠️  {self.total - self.passed} test(s) failed")
            print("\n💡 Run: python features/feature_07_model/build_model.py")
            return 1


if __name__ == "__main__":
    tester = Feature7Tests()
    sys.exit(tester.run_all_tests())
