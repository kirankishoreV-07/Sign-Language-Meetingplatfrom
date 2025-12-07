"""
Feature 4: Feature Engineering
Extract meaningful features from raw landmarks for sign language recognition
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import signal
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from configs.config import config


class FeatureEngineer:
    """Engineer features from raw landmarks"""
    
    def __init__(self):
        self.project_root = project_root
        self.landmarks_dir = self.project_root / "data" / "processed" / "landmarks"
        self.features_dir = self.project_root / "data" / "processed" / "features"
        self.features_dir.mkdir(parents=True, exist_ok=True)
        
        # Load dataset structure
        results_dir = self.project_root / "results" / "feature_02_exploration"
        self.structure_df = pd.read_csv(results_dir / "dataset_structure.csv")
        
        print(f"🔧 Feature Engineer Initialized")
        print(f"Input: {self.landmarks_dir}")
        print(f"Output: {self.features_dir}")
        print(f"Videos to process: {len(self.structure_df)}")
    
    def compute_velocity(self, landmarks):
        """
        Compute velocity (first derivative)
        
        Args:
            landmarks: (T, 115, 4) array
        
        Returns:
            velocity: (T-1, 115, 3) array [dx/dt, dy/dt, dz/dt]
        """
        # Extract position (x, y, z) - ignore visibility
        position = landmarks[:, :, :3]  # (T, 115, 3)
        
        # Compute differences
        velocity = np.diff(position, axis=0)  # (T-1, 115, 3)
        
        return velocity
    
    def compute_acceleration(self, velocity):
        """
        Compute acceleration (second derivative)
        
        Args:
            velocity: (T-1, 115, 3) array
        
        Returns:
            acceleration: (T-2, 115, 3) array
        """
        acceleration = np.diff(velocity, axis=0)  # (T-2, 115, 3)
        return acceleration
    
    def compute_hand_distances(self, landmarks):
        """
        Compute spatial relationships between hands and body parts
        
        Args:
            landmarks: (T, 115, 4) array
        
        Returns:
            distances: (T, 6) array
                - hand_to_hand: distance between hands
                - left_hand_to_face: distance from left hand to nose
                - right_hand_to_face: distance from right hand to nose
                - left_hand_to_body: distance from left hand to body center
                - right_hand_to_body: distance from right hand to body center
                - hands_to_body_center: average distance of both hands to center
        """
        T = len(landmarks)
        distances = np.zeros((T, 6), dtype=np.float32)
        
        for t in range(T):
            # Get key landmarks
            nose = landmarks[t, 0, :3]  # Nose (landmark 0)
            left_wrist = landmarks[t, 15, :3]  # Left wrist (landmark 15)
            right_wrist = landmarks[t, 16, :3]  # Right wrist (landmark 16)
            left_hip = landmarks[t, 23, :3]  # Left hip (landmark 23)
            right_hip = landmarks[t, 24, :3]  # Right hip (landmark 24)
            
            # Body center (midpoint of hips)
            body_center = (left_hip + right_hip) / 2
            
            # Compute distances
            distances[t, 0] = np.linalg.norm(left_wrist - right_wrist)  # Hand-to-hand
            distances[t, 1] = np.linalg.norm(left_wrist - nose)  # Left hand to face
            distances[t, 2] = np.linalg.norm(right_wrist - nose)  # Right hand to face
            distances[t, 3] = np.linalg.norm(left_wrist - body_center)  # Left hand to body
            distances[t, 4] = np.linalg.norm(right_wrist - body_center)  # Right hand to body
            distances[t, 5] = (distances[t, 3] + distances[t, 4]) / 2  # Average
        
        return distances
    
    def compute_hand_angles(self, landmarks):
        """
        Compute hand orientation and angles
        
        Args:
            landmarks: (T, 115, 4) array
        
        Returns:
            angles: (T, 10) array
        """
        T = len(landmarks)
        angles = np.zeros((T, 10), dtype=np.float32)
        
        for t in range(T):
            # Get hand landmarks
            left_wrist = landmarks[t, 15, :3]
            right_wrist = landmarks[t, 16, :3]
            left_elbow = landmarks[t, 13, :3]
            right_elbow = landmarks[t, 14, :3]
            left_shoulder = landmarks[t, 11, :3]
            right_shoulder = landmarks[t, 12, :3]
            
            # Left arm angle (shoulder-elbow-wrist)
            v1_left = left_elbow - left_shoulder
            v2_left = left_wrist - left_elbow
            angles[t, 0] = self._angle_between(v1_left, v2_left)
            
            # Right arm angle
            v1_right = right_elbow - right_shoulder
            v2_right = right_wrist - right_elbow
            angles[t, 1] = self._angle_between(v1_right, v2_right)
            
            # Hand elevation (relative to shoulders)
            shoulder_center = (left_shoulder + right_shoulder) / 2
            angles[t, 2] = left_wrist[1] - shoulder_center[1]  # Left hand height
            angles[t, 3] = right_wrist[1] - shoulder_center[1]  # Right hand height
            
            # Hand lateral spread
            angles[t, 4] = left_wrist[0] - shoulder_center[0]  # Left hand X
            angles[t, 5] = right_wrist[0] - shoulder_center[0]  # Right hand X
            
            # Hand depth
            angles[t, 6] = left_wrist[2] - shoulder_center[2]  # Left hand Z
            angles[t, 7] = right_wrist[2] - shoulder_center[2]  # Right hand Z
            
            # Hand symmetry
            angles[t, 8] = abs(angles[t, 2] - angles[t, 3])  # Height difference
            angles[t, 9] = abs(angles[t, 4] + angles[t, 5])  # Lateral symmetry
        
        return angles
    
    def _angle_between(self, v1, v2):
        """Compute angle between two vectors in radians"""
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)
        
        if v1_norm == 0 or v2_norm == 0:
            return 0.0
        
        cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.arccos(cos_angle)
    
    def apply_temporal_smoothing(self, data, window_length=5, polyorder=3):
        """
        Apply Savitzky-Golay filter for temporal smoothing
        
        Args:
            data: (T, ...) array
            window_length: filter window size (must be odd)
            polyorder: polynomial order
        
        Returns:
            smoothed: same shape as input
        """
        if len(data) < window_length:
            return data
        
        # Ensure odd window length
        if window_length % 2 == 0:
            window_length += 1
        
        original_shape = data.shape
        
        # Reshape to 2D for processing
        if len(original_shape) == 3:  # (T, N, F)
            T, N, F = original_shape
            data_2d = data.reshape(T, N * F)
        else:  # (T, F)
            data_2d = data
        
        # Apply filter to each feature
        smoothed = np.zeros_like(data_2d)
        for i in range(data_2d.shape[1]):
            try:
                smoothed[:, i] = signal.savgol_filter(
                    data_2d[:, i], 
                    window_length, 
                    polyorder, 
                    mode='nearest'
                )
            except:
                smoothed[:, i] = data_2d[:, i]
        
        # Reshape back
        return smoothed.reshape(original_shape)
    
    def interpolate_missing(self, landmarks):
        """
        Interpolate missing landmark detections
        
        Args:
            landmarks: (T, 115, 4) array
        
        Returns:
            interpolated: same shape, with missing values filled
        """
        T, N, F = landmarks.shape
        interpolated = landmarks.copy()
        
        for n in range(N):  # For each landmark
            for f in range(F):  # For each feature
                values = landmarks[:, n, f]
                
                # Find missing values (zeros with no visibility)
                if f < 3:  # x, y, z coordinates
                    missing = (values == 0) & (landmarks[:, n, 3] == 0)
                else:  # visibility
                    missing = (values == 0)
                
                if np.any(missing) and not np.all(missing):
                    # Get valid indices
                    valid = ~missing
                    valid_indices = np.where(valid)[0]
                    valid_values = values[valid]
                    
                    # Interpolate
                    if len(valid_indices) > 1:
                        try:
                            f_interp = interp1d(
                                valid_indices, 
                                valid_values,
                                kind='linear',
                                fill_value='extrapolate'
                            )
                            interpolated[:, n, f] = f_interp(np.arange(T))
                        except:
                            # Forward/backward fill if interpolation fails
                            interpolated[:, n, f] = pd.Series(values).fillna(method='ffill').fillna(method='bfill').values
        
        return interpolated
    
    def process_video(self, landmarks):
        """
        Process a single video through full feature engineering pipeline
        
        Args:
            landmarks: (T, 115, 4) array
        
        Returns:
            features: dict with all engineered features
        """
        # 1. Interpolate missing values
        landmarks_clean = self.interpolate_missing(landmarks)
        
        # 2. Smooth positions
        landmarks_smooth = self.apply_temporal_smoothing(landmarks_clean)
        
        # 3. Compute velocity
        velocity = self.compute_velocity(landmarks_smooth)
        velocity_smooth = self.apply_temporal_smoothing(velocity)
        
        # 4. Compute acceleration
        acceleration = self.compute_acceleration(velocity_smooth)
        acceleration_smooth = self.apply_temporal_smoothing(acceleration)
        
        # 5. Compute hand distances
        distances = self.compute_hand_distances(landmarks_smooth)
        
        # 6. Compute hand angles
        angles = self.compute_hand_angles(landmarks_smooth)
        
        features = {
            'landmarks': landmarks_smooth,  # (T, 115, 4)
            'velocity': velocity_smooth,    # (T-1, 115, 3)
            'acceleration': acceleration_smooth,  # (T-2, 115, 3)
            'distances': distances,  # (T, 6)
            'angles': angles,  # (T, 10)
        }
        
        return features
    
    def save_features(self, features, sentence, signer):
        """Save engineered features"""
        # Create sentence directory
        sentence_dir = self.features_dir / sentence
        sentence_dir.mkdir(exist_ok=True)
        
        # Save as compressed npz file
        filename = f"{sentence}_{signer}.npz"
        filepath = sentence_dir / filename
        
        np.savez_compressed(
            filepath,
            landmarks=features['landmarks'],
            velocity=features['velocity'],
            acceleration=features['acceleration'],
            distances=features['distances'],
            angles=features['angles']
        )
        
        return filepath
    
    def process_all_videos(self):
        """Process all videos in dataset"""
        print("\n" + "="*80)
        print("🚀 Starting Feature Engineering")
        print("="*80)
        
        import time
        start_time = time.time()
        
        successful = 0
        failed = 0
        
        # Process each video
        for idx, row in tqdm(self.structure_df.iterrows(), 
                            total=len(self.structure_df),
                            desc="Engineering features",
                            unit="video"):
            
            sentence = row['sentence']
            signer = row['signer']
            
            try:
                # Load landmarks
                landmark_file = self.landmarks_dir / sentence / f"{sentence}_{signer}.npy"
                landmarks = np.load(landmark_file)
                
                # Process
                features = self.process_video(landmarks)
                
                # Save
                self.save_features(features, sentence, signer)
                
                successful += 1
                
            except Exception as e:
                print(f"\n⚠️  Error processing {sentence}/{signer}: {str(e)}")
                failed += 1
                continue
        
        elapsed = time.time() - start_time
        
        # Print summary
        print("\n" + "="*80)
        print("📊 FEATURE ENGINEERING SUMMARY")
        print("="*80)
        print(f"Total videos: {len(self.structure_df)}")
        print(f"Successful: {successful} ({successful/len(self.structure_df)*100:.1f}%)")
        print(f"Failed: {failed}")
        print(f"Processing time: {elapsed/60:.1f} minutes")
        print(f"Average time per video: {elapsed/successful:.2f} seconds")
        
        # Storage stats
        total_size = sum(f.stat().st_size for f in self.features_dir.rglob("*.npz"))
        print(f"\n💾 Storage:")
        print(f"Total size: {total_size/(1024**2):.1f} MB")
        print(f"Average per video: {total_size/successful/1024:.1f} KB")
        
        # Save metadata
        metadata = {
            'total_videos': len(self.structure_df),
            'successful': successful,
            'failed': failed,
            'processing_time_minutes': elapsed / 60,
            'storage_mb': total_size / (1024**2),
            'timestamp': pd.Timestamp.now()
        }
        
        metadata_df = pd.DataFrame([metadata])
        metadata_path = self.features_dir / "feature_engineering_metadata.csv"
        metadata_df.to_csv(metadata_path, index=False)
        
        print(f"\n✅ Metadata saved: {metadata_path}")
        print("\n" + "="*80)
        print("✅ Feature Engineering Complete!")
        print("="*80)
        print(f"\n📂 Features saved to: {self.features_dir}")
        print("\n📝 Next Steps:")
        print("   1. Run test_feature_complete.py to validate")
        print("   2. Proceed to Feature 5: Data Augmentation")
        print("="*80)


def main():
    """Main execution"""
    engineer = FeatureEngineer()
    engineer.process_all_videos()


if __name__ == "__main__":
    main()
