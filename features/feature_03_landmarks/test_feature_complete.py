"""
Feature 3: Landmark Extraction - Comprehensive Testing
Test the extracted landmarks for quality and completeness
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class Feature3Tester:
    """Test Feature 3: Landmark Extraction"""
    
    def __init__(self):
        self.project_root = project_root
        self.landmarks_dir = self.project_root / "data" / "processed" / "landmarks"
        self.results_dir = self.project_root / "results" / "feature_02_exploration"
        
        # Load dataset structure
        self.structure_df = pd.read_csv(self.results_dir / "dataset_structure.csv")
        
        self.passed_tests = 0
        self.total_tests = 0
    
    def test_01_files_exist(self):
        """Test 1: Check if landmark files were created"""
        print("\n" + "="*80)
        print("TEST 1: Landmark Files Existence")
        print("="*80)
        
        self.total_tests += 1
        
        # Check metadata file
        metadata_file = self.landmarks_dir / "extraction_metadata.csv"
        if not metadata_file.exists():
            print("❌ FAIL: Metadata file not found")
            return False
        
        print(f"✅ Metadata file exists: {metadata_file}")
        
        # Load metadata
        metadata = pd.read_csv(metadata_file)
        print(f"\n📊 Extraction Metadata:")
        print(f"   Total videos: {metadata['total_videos'].iloc[0]}")
        print(f"   Successful: {metadata['successful'].iloc[0]}")
        print(f"   Failed: {metadata['failed'].iloc[0]}")
        print(f"   Processing time: {metadata['processing_time_minutes'].iloc[0]:.1f} minutes")
        print(f"   Storage: {metadata['storage_mb'].iloc[0]:.1f} MB")
        
        # Check if all landmark files exist
        landmark_files = list(self.landmarks_dir.rglob("*.npy"))
        expected_count = len(self.structure_df)
        actual_count = len(landmark_files)
        
        print(f"\n📁 Landmark Files:")
        print(f"   Expected: {expected_count}")
        print(f"   Found: {actual_count}")
        
        if actual_count >= expected_count * 0.95:  # Allow 5% missing
            print(f"✅ PASS: {actual_count}/{expected_count} landmark files found")
            self.passed_tests += 1
            return True
        else:
            print(f"❌ FAIL: Only {actual_count}/{expected_count} files found")
            return False
    
    def test_02_landmark_structure(self):
        """Test 2: Verify landmark array structure"""
        print("\n" + "="*80)
        print("TEST 2: Landmark Array Structure")
        print("="*80)
        
        self.total_tests += 1
        
        # Load a few sample landmark files
        landmark_files = list(self.landmarks_dir.rglob("*.npy"))[:10]
        
        all_valid = True
        shape_info = []
        
        for lm_file in landmark_files:
            try:
                landmarks = np.load(lm_file)
                
                # Check shape
                if len(landmarks.shape) != 3:
                    print(f"❌ Wrong dimensions for {lm_file.name}: {landmarks.shape}")
                    all_valid = False
                    continue
                
                T, N, F = landmarks.shape
                
                # Check number of landmarks (should be 115)
                if N != 115:
                    print(f"❌ Wrong landmark count for {lm_file.name}: {N} (expected 115)")
                    all_valid = False
                    continue
                
                # Check features (should be 4: x, y, z, visibility)
                if F != 4:
                    print(f"❌ Wrong feature count for {lm_file.name}: {F} (expected 4)")
                    all_valid = False
                    continue
                
                shape_info.append({'file': lm_file.name, 'frames': T, 'landmarks': N, 'features': F})
                
            except Exception as e:
                print(f"❌ Error loading {lm_file.name}: {str(e)}")
                all_valid = False
        
        if shape_info:
            shape_df = pd.DataFrame(shape_info)
            print(f"\n📊 Sample Landmark Shapes:")
            print(f"   Files checked: {len(shape_df)}")
            print(f"   Frame counts: {shape_df['frames'].min()} - {shape_df['frames'].max()}")
            print(f"   Landmarks per frame: {shape_df['landmarks'].iloc[0]}")
            print(f"   Features per landmark: {shape_df['features'].iloc[0]}")
        
        if all_valid and len(shape_info) > 0:
            print(f"\n✅ PASS: All landmark arrays have correct structure (T, 115, 4)")
            self.passed_tests += 1
            return True
        else:
            print(f"\n❌ FAIL: Some landmark arrays have incorrect structure")
            return False
    
    def test_03_landmark_values(self):
        """Test 3: Check landmark value ranges"""
        print("\n" + "="*80)
        print("TEST 3: Landmark Value Ranges")
        print("="*80)
        
        self.total_tests += 1
        
        # Load sample landmarks
        landmark_files = list(self.landmarks_dir.rglob("*.npy"))[:20]
        
        all_valid = True
        stats = {
            'x_min': [], 'x_max': [],
            'y_min': [], 'y_max': [],
            'z_min': [], 'z_max': [],
            'vis_min': [], 'vis_max': [],
            'zero_frames': []
        }
        
        for lm_file in landmark_files:
            landmarks = np.load(lm_file)
            
            # Extract coordinates
            x = landmarks[:, :, 0]
            y = landmarks[:, :, 1]
            z = landmarks[:, :, 2]
            vis = landmarks[:, :, 3]
            
            # Check ranges
            stats['x_min'].append(x[x > 0].min() if np.any(x > 0) else 0)
            stats['x_max'].append(x.max())
            stats['y_min'].append(y[y > 0].min() if np.any(y > 0) else 0)
            stats['y_max'].append(y.max())
            stats['z_min'].append(z.min())
            stats['z_max'].append(z.max())
            stats['vis_min'].append(vis[vis > 0].min() if np.any(vis > 0) else 0)
            stats['vis_max'].append(vis.max())
            
            # Count zero frames (no detection)
            zero_frames = np.sum(np.all(landmarks == 0, axis=(1, 2)))
            stats['zero_frames'].append(zero_frames)
        
        print(f"\n📊 Landmark Value Statistics (from {len(landmark_files)} files):")
        print(f"   X coordinates: [{np.mean(stats['x_min']):.3f}, {np.mean(stats['x_max']):.3f}]")
        print(f"   Y coordinates: [{np.mean(stats['y_min']):.3f}, {np.mean(stats['y_max']):.3f}]")
        print(f"   Z coordinates: [{np.mean(stats['z_min']):.3f}, {np.mean(stats['z_max']):.3f}]")
        print(f"   Visibility: [{np.mean(stats['vis_min']):.3f}, {np.mean(stats['vis_max']):.3f}]")
        print(f"   Average zero frames per video: {np.mean(stats['zero_frames']):.1f}")
        
        # Validate ranges (allow some tolerance for landmarks outside frame)
        x_valid = -0.5 <= np.mean(stats['x_min']) <= 1.5 and -0.5 <= np.mean(stats['x_max']) <= 1.5
        y_valid = -0.5 <= np.mean(stats['y_min']) <= 2.0 and -0.5 <= np.mean(stats['y_max']) <= 2.0
        z_valid = -2.0 <= np.mean(stats['z_min']) <= 1.0 and -2.0 <= np.mean(stats['z_max']) <= 1.0
        vis_valid = 0 <= np.mean(stats['vis_min']) <= 1 and 0 <= np.mean(stats['vis_max']) <= 1
        
        print(f"\n   Validation:")
        print(f"   X range valid: {x_valid}")
        print(f"   Y range valid: {y_valid}")
        print(f"   Z range valid: {z_valid}")
        print(f"   Visibility range valid: {vis_valid}")
        
        if x_valid and y_valid and z_valid and vis_valid:
            print(f"\n✅ PASS: Landmark values are in valid ranges")
            print(f"   Note: Coordinates may exceed [0, 1] for landmarks outside frame (normal)")
            self.passed_tests += 1
            return True
        else:
            print(f"\n❌ FAIL: Some values are out of valid range")
            return False
    
    def test_04_landmark_completeness(self):
        """Test 4: Check landmark detection completeness"""
        print("\n" + "="*80)
        print("TEST 4: Landmark Detection Completeness")
        print("="*80)
        
        self.total_tests += 1
        
        # Load all landmark files
        landmark_files = list(self.landmarks_dir.rglob("*.npy"))
        
        detection_stats = {
            'total_frames': 0,
            'fully_detected': 0,
            'partially_detected': 0,
            'not_detected': 0,
            'pose_detected': 0,
            'hands_detected': 0,
            'face_detected': 0
        }
        
        sample_size = min(100, len(landmark_files))
        samples = np.random.choice(landmark_files, sample_size, replace=False)
        
        for lm_file in samples:
            landmarks = np.load(lm_file)
            
            for frame_idx in range(len(landmarks)):
                frame = landmarks[frame_idx]
                
                detection_stats['total_frames'] += 1
                
                # Check pose (first 33 landmarks)
                pose = frame[:33]
                pose_detected = np.any(pose != 0)
                if pose_detected:
                    detection_stats['pose_detected'] += 1
                
                # Check hands (next 42 landmarks)
                hands = frame[33:75]
                hands_detected = np.any(hands != 0)
                if hands_detected:
                    detection_stats['hands_detected'] += 1
                
                # Check face (last 40 landmarks)
                face = frame[75:]
                face_detected = np.any(face != 0)
                if face_detected:
                    detection_stats['face_detected'] += 1
                
                # Overall detection
                if np.all(frame == 0):
                    detection_stats['not_detected'] += 1
                elif pose_detected and hands_detected and face_detected:
                    detection_stats['fully_detected'] += 1
                else:
                    detection_stats['partially_detected'] += 1
        
        total = detection_stats['total_frames']
        print(f"\n📊 Detection Statistics ({sample_size} videos, {total} frames):")
        print(f"   Fully detected: {detection_stats['fully_detected']} ({detection_stats['fully_detected']/total*100:.1f}%)")
        print(f"   Partially detected: {detection_stats['partially_detected']} ({detection_stats['partially_detected']/total*100:.1f}%)")
        print(f"   Not detected: {detection_stats['not_detected']} ({detection_stats['not_detected']/total*100:.1f}%)")
        print(f"\n   Component Detection Rates:")
        print(f"   Pose: {detection_stats['pose_detected']/total*100:.1f}%")
        print(f"   Hands: {detection_stats['hands_detected']/total*100:.1f}%")
        print(f"   Face: {detection_stats['face_detected']/total*100:.1f}%")
        
        # At least 95% should have some detection
        detection_rate = (detection_stats['fully_detected'] + detection_stats['partially_detected']) / total
        
        if detection_rate >= 0.95:
            print(f"\n✅ PASS: {detection_rate*100:.1f}% frames have landmark detection")
            self.passed_tests += 1
            return True
        else:
            print(f"\n❌ FAIL: Only {detection_rate*100:.1f}% frames detected (expected >= 95%)")
            return False
    
    def test_05_visualizations(self):
        """Test 5: Check if sample visualizations were created"""
        print("\n" + "="*80)
        print("TEST 5: Sample Visualizations")
        print("="*80)
        
        self.total_tests += 1
        
        viz_dir = self.project_root / "results" / "feature_03_landmarks"
        
        if not viz_dir.exists():
            print(f"❌ FAIL: Visualization directory not found: {viz_dir}")
            return False
        
        viz_files = list(viz_dir.glob("*.jpg"))
        
        print(f"\n📊 Visualization Files:")
        print(f"   Directory: {viz_dir}")
        print(f"   Found: {len(viz_files)} sample visualizations")
        
        if len(viz_files) > 0:
            for viz_file in viz_files[:5]:  # Show first 5
                size_mb = viz_file.stat().st_size / (1024**2)
                print(f"   - {viz_file.name} ({size_mb:.2f} MB)")
        
        if len(viz_files) >= 3:
            print(f"\n✅ PASS: {len(viz_files)} sample visualizations created")
            self.passed_tests += 1
            return True
        else:
            print(f"\n❌ FAIL: Expected at least 3 visualizations, found {len(viz_files)}")
            return False
    
    def run_all_tests(self):
        """Run all tests"""
        print("\n" + "="*80)
        print("🧪 FEATURE 3: LANDMARK EXTRACTION - COMPREHENSIVE TESTING")
        print("="*80)
        
        # Run all tests
        self.test_01_files_exist()
        self.test_02_landmark_structure()
        self.test_03_landmark_values()
        self.test_04_landmark_completeness()
        self.test_05_visualizations()
        
        # Print summary
        print("\n" + "="*80)
        print("📊 TEST SUMMARY")
        print("="*80)
        print(f"Tests passed: {self.passed_tests}/{self.total_tests}")
        print(f"Success rate: {self.passed_tests/self.total_tests*100:.1f}%")
        
        if self.passed_tests == self.total_tests:
            print("\n✅ ALL TESTS PASSED! Feature 3 is complete.")
            print("="*80)
            print("\n🎉 Ready to proceed to Feature 4: Feature Engineering")
            return 0
        else:
            print("\n❌ SOME TESTS FAILED. Please review the results above.")
            return 1


def main():
    """Main execution"""
    tester = Feature3Tester()
    exit_code = tester.run_all_tests()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
