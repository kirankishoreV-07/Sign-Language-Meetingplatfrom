"""
Feature 4: Feature Engineering - Comprehensive Testing
Validate all engineered features for quality and correctness
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class Feature4Tester:
    """Test Feature 4: Feature Engineering"""
    
    def __init__(self):
        self.project_root = project_root
        self.features_dir = self.project_root / "data" / "processed" / "features"
        self.results_dir = self.project_root / "results" / "feature_02_exploration"
        
        # Load dataset structure
        self.structure_df = pd.read_csv(self.results_dir / "dataset_structure.csv")
        
        self.passed_tests = 0
        self.total_tests = 0
    
    def test_01_files_exist(self):
        """Test 1: Check if feature files were created"""
        print("\n" + "="*80)
        print("TEST 1: Feature Files Existence")
        print("="*80)
        
        self.total_tests += 1
        
        # Check metadata
        metadata_file = self.features_dir / "feature_engineering_metadata.csv"
        if not metadata_file.exists():
            print("❌ FAIL: Metadata file not found")
            return False
        
        print(f"✅ Metadata file exists")
        
        # Load metadata
        metadata = pd.read_csv(metadata_file)
        print(f"\n📊 Engineering Metadata:")
        print(f"   Total videos: {metadata['total_videos'].iloc[0]}")
        print(f"   Successful: {metadata['successful'].iloc[0]}")
        print(f"   Failed: {metadata['failed'].iloc[0]}")
        print(f"   Processing time: {metadata['processing_time_minutes'].iloc[0]:.2f} minutes")
        print(f"   Storage: {metadata['storage_mb'].iloc[0]:.1f} MB")
        
        # Check feature files
        feature_files = list(self.features_dir.rglob("*.npz"))
        expected = len(self.structure_df)
        found = len(feature_files)
        
        print(f"\n📁 Feature Files:")
        print(f"   Expected: {expected}")
        print(f"   Found: {found}")
        
        if found >= expected * 0.95:
            print(f"✅ PASS: {found}/{expected} feature files found")
            self.passed_tests += 1
            return True
        else:
            print(f"❌ FAIL: Only {found}/{expected} files found")
            return False
    
    def test_02_feature_structure(self):
        """Test 2: Verify feature array structures"""
        print("\n" + "="*80)
        print("TEST 2: Feature Array Structure")
        print("="*80)
        
        self.total_tests += 1
        
        # Load sample files
        feature_files = list(self.features_dir.rglob("*.npz"))[:10]
        
        all_valid = True
        for feat_file in feature_files:
            try:
                data = np.load(feat_file)
                
                # Check required keys
                required = ['landmarks', 'velocity', 'acceleration', 'distances', 'angles']
                if not all(key in data for key in required):
                    print(f"❌ Missing keys in {feat_file.name}")
                    all_valid = False
                    continue
                
                landmarks = data['landmarks']
                velocity = data['velocity']
                acceleration = data['acceleration']
                distances = data['distances']
                angles = data['angles']
                
                T = len(landmarks)
                
                # Validate shapes
                if landmarks.shape != (T, 115, 4):
                    print(f"❌ Wrong landmarks shape: {landmarks.shape}")
                    all_valid = False
                
                if velocity.shape != (T-1, 115, 3):
                    print(f"❌ Wrong velocity shape: {velocity.shape}")
                    all_valid = False
                
                if acceleration.shape != (T-2, 115, 3):
                    print(f"❌ Wrong acceleration shape: {acceleration.shape}")
                    all_valid = False
                
                if distances.shape != (T, 6):
                    print(f"❌ Wrong distances shape: {distances.shape}")
                    all_valid = False
                
                if angles.shape != (T, 10):
                    print(f"❌ Wrong angles shape: {angles.shape}")
                    all_valid = False
                
            except Exception as e:
                print(f"❌ Error loading {feat_file.name}: {str(e)}")
                all_valid = False
        
        if all_valid:
            print(f"✅ PASS: All features have correct structure")
            print(f"   Landmarks: (T, 115, 4)")
            print(f"   Velocity: (T-1, 115, 3)")
            print(f"   Acceleration: (T-2, 115, 3)")
            print(f"   Distances: (T, 6)")
            print(f"   Angles: (T, 10)")
            self.passed_tests += 1
            return True
        else:
            print(f"❌ FAIL: Some features have incorrect structure")
            return False
    
    def test_03_no_invalid_values(self):
        """Test 3: Check for NaN/Inf values"""
        print("\n" + "="*80)
        print("TEST 3: Invalid Values Check")
        print("="*80)
        
        self.total_tests += 1
        
        # Check sample files
        feature_files = list(self.features_dir.rglob("*.npz"))[:20]
        
        nan_count = 0
        inf_count = 0
        
        for feat_file in feature_files:
            data = np.load(feat_file)
            
            for key in data.files:
                values = data[key]
                nan_count += np.isnan(values).sum()
                inf_count += np.isinf(values).sum()
        
        print(f"\n📊 Invalid Values ({len(feature_files)} files checked):")
        print(f"   NaN values: {nan_count}")
        print(f"   Inf values: {inf_count}")
        
        if nan_count == 0 and inf_count == 0:
            print(f"\n✅ PASS: No invalid values found")
            self.passed_tests += 1
            return True
        else:
            print(f"\n❌ FAIL: Found {nan_count} NaN and {inf_count} Inf values")
            return False
    
    def test_04_velocity_acceleration_realistic(self):
        """Test 4: Check if velocity/acceleration values are realistic"""
        print("\n" + "="*80)
        print("TEST 4: Velocity & Acceleration Realism")
        print("="*80)
        
        self.total_tests += 1
        
        # Load samples
        feature_files = list(self.features_dir.rglob("*.npz"))[:20]
        
        vel_stats = []
        acc_stats = []
        
        for feat_file in feature_files:
            data = np.load(feat_file)
            
            velocity = data['velocity']
            acceleration = data['acceleration']
            
            # Compute magnitudes
            vel_mag = np.linalg.norm(velocity, axis=2)  # (T-1, 115)
            acc_mag = np.linalg.norm(acceleration, axis=2)  # (T-2, 115)
            
            vel_stats.append({
                'mean': vel_mag.mean(),
                'max': vel_mag.max(),
                'std': vel_mag.std()
            })
            
            acc_stats.append({
                'mean': acc_mag.mean(),
                'max': acc_mag.max(),
                'std': acc_mag.std()
            })
        
        vel_df = pd.DataFrame(vel_stats)
        acc_df = pd.DataFrame(acc_stats)
        
        print(f"\n📊 Velocity Statistics ({len(feature_files)} videos):")
        print(f"   Mean magnitude: {vel_df['mean'].mean():.4f} ± {vel_df['mean'].std():.4f}")
        print(f"   Max magnitude: {vel_df['max'].mean():.4f}")
        print(f"   Std deviation: {vel_df['std'].mean():.4f}")
        
        print(f"\n📊 Acceleration Statistics:")
        print(f"   Mean magnitude: {acc_df['mean'].mean():.4f} ± {acc_df['mean'].std():.4f}")
        print(f"   Max magnitude: {acc_df['max'].mean():.4f}")
        print(f"   Std deviation: {acc_df['std'].mean():.4f}")
        
        # Realistic ranges (based on sign language movement)
        vel_reasonable = 0.001 < vel_df['mean'].mean() < 0.5
        acc_reasonable = 0.0001 < acc_df['mean'].mean() < 1.0
        
        if vel_reasonable and acc_reasonable:
            print(f"\n✅ PASS: Velocity and acceleration values are realistic")
            self.passed_tests += 1
            return True
        else:
            print(f"\n❌ FAIL: Values outside expected ranges")
            return False
    
    def test_05_hand_features(self):
        """Test 5: Validate hand distance and angle features"""
        print("\n" + "="*80)
        print("TEST 5: Hand Distance & Angle Features")
        print("="*80)
        
        self.total_tests += 1
        
        # Load samples
        feature_files = list(self.features_dir.rglob("*.npz"))[:20]
        
        dist_stats = []
        angle_stats = []
        
        for feat_file in feature_files:
            data = np.load(feat_file)
            
            distances = data['distances']
            angles = data['angles']
            
            dist_stats.append({
                'hand_to_hand': distances[:, 0].mean(),
                'left_to_face': distances[:, 1].mean(),
                'right_to_face': distances[:, 2].mean(),
            })
            
            angle_stats.append({
                'left_arm_angle': angles[:, 0].mean(),
                'right_arm_angle': angles[:, 1].mean(),
            })
        
        dist_df = pd.DataFrame(dist_stats)
        angle_df = pd.DataFrame(angle_stats)
        
        print(f"\n📊 Hand Distance Features ({len(feature_files)} videos):")
        print(f"   Hand-to-hand: {dist_df['hand_to_hand'].mean():.4f}")
        print(f"   Left hand to face: {dist_df['left_to_face'].mean():.4f}")
        print(f"   Right hand to face: {dist_df['right_to_face'].mean():.4f}")
        
        print(f"\n📊 Hand Angle Features:")
        print(f"   Left arm angle: {angle_df['left_arm_angle'].mean():.4f} rad")
        print(f"   Right arm angle: {angle_df['right_arm_angle'].mean():.4f} rad")
        
        # Check if distances are positive and reasonable
        distances_valid = all(dist_df[col].mean() > 0 for col in dist_df.columns)
        angles_valid = 0 < angle_df['left_arm_angle'].mean() < np.pi
        
        if distances_valid and angles_valid:
            print(f"\n✅ PASS: Hand features are valid")
            self.passed_tests += 1
            return True
        else:
            print(f"\n❌ FAIL: Invalid hand feature values")
            return False
    
    def run_all_tests(self):
        """Run all tests"""
        print("\n" + "="*80)
        print("🧪 FEATURE 4: FEATURE ENGINEERING - COMPREHENSIVE TESTING")
        print("="*80)
        
        # Run tests
        self.test_01_files_exist()
        self.test_02_feature_structure()
        self.test_03_no_invalid_values()
        self.test_04_velocity_acceleration_realistic()
        self.test_05_hand_features()
        
        # Summary
        print("\n" + "="*80)
        print("📊 TEST SUMMARY")
        print("="*80)
        print(f"Tests passed: {self.passed_tests}/{self.total_tests}")
        print(f"Success rate: {self.passed_tests/self.total_tests*100:.1f}%")
        
        if self.passed_tests == self.total_tests:
            print("\n✅ ALL TESTS PASSED! Feature 4 is complete.")
            print("="*80)
            print("\n🎉 Ready to proceed to Feature 5: Data Augmentation")
            return 0
        else:
            print("\n❌ SOME TESTS FAILED. Please review.")
            return 1


def main():
    """Main execution"""
    tester = Feature4Tester()
    exit_code = tester.run_all_tests()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
