"""
Feature 5: Data Augmentation
Increase training data diversity through temporal and spatial augmentations
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.ndimage import rotate
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from configs.config import config


class DataAugmenter:
    """Augment sign language data for better model generalization"""
    
    def __init__(self, augmentation_factor=2):
        """
        Args:
            augmentation_factor: Number of augmented versions per original (default: 2)
                                Total data = original + (augmentation_factor × original)
        """
        self.project_root = project_root
        self.features_dir = self.project_root / "data" / "processed" / "features"
        self.augmented_dir = self.project_root / "data" / "augmented"
        self.augmented_dir.mkdir(parents=True, exist_ok=True)
        
        self.augmentation_factor = augmentation_factor
        
        # Load dataset structure
        results_dir = self.project_root / "results" / "feature_02_exploration"
        self.structure_df = pd.read_csv(results_dir / "dataset_structure.csv")
        
        print(f"🔧 Data Augmenter Initialized")
        print(f"Input: {self.features_dir}")
        print(f"Output: {self.augmented_dir}")
        print(f"Augmentation factor: {augmentation_factor}×")
        print(f"Original videos: {len(self.structure_df)}")
        print(f"Total after augmentation: {len(self.structure_df) * (1 + augmentation_factor)}")
    
    def temporal_speed_augmentation(self, features, speed_factor):
        """
        Augment by changing temporal speed (speed up or slow down)
        
        Args:
            features: dict with feature arrays
            speed_factor: Speed multiplier (e.g., 0.8 = slower, 1.2 = faster)
        
        Returns:
            Augmented features dict
        """
        T = len(features['landmarks'])
        
        # Calculate new length
        new_T = int(T * speed_factor)
        if new_T < 10:  # Minimum length
            new_T = 10
        
        # Create interpolation indices
        old_indices = np.arange(T)
        new_indices = np.linspace(0, T-1, new_T)
        
        augmented = {}
        
        # Interpolate landmarks
        landmarks = features['landmarks']
        augmented['landmarks'] = np.array([
            np.interp(new_indices, old_indices, landmarks[:, i, j])
            for i in range(landmarks.shape[1])
            for j in range(landmarks.shape[2])
        ]).T.reshape(new_T, landmarks.shape[1], landmarks.shape[2])
        
        # Interpolate distances
        distances = features['distances']
        augmented['distances'] = np.array([
            np.interp(new_indices, old_indices, distances[:, i])
            for i in range(distances.shape[1])
        ]).T
        
        # Interpolate angles
        angles = features['angles']
        augmented['angles'] = np.array([
            np.interp(new_indices, old_indices, angles[:, i])
            for i in range(angles.shape[1])
        ]).T
        
        # Recompute velocity and acceleration from new landmarks
        position = augmented['landmarks'][:, :, :3]
        augmented['velocity'] = np.diff(position, axis=0)
        augmented['acceleration'] = np.diff(augmented['velocity'], axis=0)
        
        return augmented
    
    def spatial_rotation_augmentation(self, features, angle_degrees):
        """
        Augment by rotating the signer around vertical axis
        
        Args:
            features: dict with feature arrays
            angle_degrees: Rotation angle in degrees
        
        Returns:
            Augmented features dict
        """
        angle_rad = np.radians(angle_degrees)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # Rotation matrix (around Y-axis)
        rotation_matrix = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
        
        augmented = {}
        
        # Rotate landmark positions
        landmarks = features['landmarks'].copy()
        T, N, _ = landmarks.shape
        
        # Apply rotation to x, y, z coordinates
        for t in range(T):
            for n in range(N):
                xyz = landmarks[t, n, :3]
                landmarks[t, n, :3] = rotation_matrix @ xyz
        
        augmented['landmarks'] = landmarks
        
        # Recompute velocity and acceleration
        position = landmarks[:, :, :3]
        augmented['velocity'] = np.diff(position, axis=0)
        augmented['acceleration'] = np.diff(augmented['velocity'], axis=0)
        
        # Recompute distances (they should be rotation-invariant but recalculate anyway)
        augmented['distances'] = self._recompute_distances(landmarks)
        
        # Angles will change due to rotation
        augmented['angles'] = self._recompute_angles(landmarks)
        
        return augmented
    
    def spatial_scale_augmentation(self, features, scale_factor):
        """
        Augment by scaling the signer size
        
        Args:
            features: dict with feature arrays
            scale_factor: Scale multiplier (e.g., 0.9 = smaller, 1.1 = larger)
        
        Returns:
            Augmented features dict
        """
        augmented = {}
        
        # Scale landmark positions
        landmarks = features['landmarks'].copy()
        landmarks[:, :, :3] *= scale_factor  # Scale x, y, z
        augmented['landmarks'] = landmarks
        
        # Recompute velocity and acceleration (scaled)
        position = landmarks[:, :, :3]
        augmented['velocity'] = np.diff(position, axis=0)
        augmented['acceleration'] = np.diff(augmented['velocity'], axis=0)
        
        # Scale distances
        augmented['distances'] = features['distances'] * scale_factor
        
        # Angles remain the same (scale-invariant)
        augmented['angles'] = features['angles'].copy()
        
        return augmented
    
    def noise_augmentation(self, features, noise_level=0.01):
        """
        Add small Gaussian noise to positions
        
        Args:
            features: dict with feature arrays
            noise_level: Standard deviation of Gaussian noise
        
        Returns:
            Augmented features dict
        """
        augmented = {}
        
        # Add noise to landmarks
        landmarks = features['landmarks'].copy()
        T, N, _ = landmarks.shape
        
        # Add noise to x, y, z (not visibility)
        noise = np.random.normal(0, noise_level, (T, N, 3))
        landmarks[:, :, :3] += noise
        augmented['landmarks'] = landmarks
        
        # Recompute velocity and acceleration
        position = landmarks[:, :, :3]
        augmented['velocity'] = np.diff(position, axis=0)
        augmented['acceleration'] = np.diff(augmented['velocity'], axis=0)
        
        # Add small noise to distances
        augmented['distances'] = features['distances'] + np.random.normal(0, noise_level, features['distances'].shape)
        
        # Add small noise to angles
        augmented['angles'] = features['angles'] + np.random.normal(0, noise_level, features['angles'].shape)
        
        return augmented
    
    def _recompute_distances(self, landmarks):
        """Recompute hand distances from landmarks"""
        T = len(landmarks)
        distances = np.zeros((T, 6), dtype=np.float32)
        
        for t in range(T):
            nose = landmarks[t, 0, :3]
            left_wrist = landmarks[t, 15, :3]
            right_wrist = landmarks[t, 16, :3]
            left_hip = landmarks[t, 23, :3]
            right_hip = landmarks[t, 24, :3]
            body_center = (left_hip + right_hip) / 2
            
            distances[t, 0] = np.linalg.norm(left_wrist - right_wrist)
            distances[t, 1] = np.linalg.norm(left_wrist - nose)
            distances[t, 2] = np.linalg.norm(right_wrist - nose)
            distances[t, 3] = np.linalg.norm(left_wrist - body_center)
            distances[t, 4] = np.linalg.norm(right_wrist - body_center)
            distances[t, 5] = (distances[t, 3] + distances[t, 4]) / 2
        
        return distances
    
    def _recompute_angles(self, landmarks):
        """Recompute hand angles from landmarks"""
        T = len(landmarks)
        angles = np.zeros((T, 10), dtype=np.float32)
        
        for t in range(T):
            left_wrist = landmarks[t, 15, :3]
            right_wrist = landmarks[t, 16, :3]
            left_elbow = landmarks[t, 13, :3]
            right_elbow = landmarks[t, 14, :3]
            left_shoulder = landmarks[t, 11, :3]
            right_shoulder = landmarks[t, 12, :3]
            
            # Arm angles
            v1_left = left_elbow - left_shoulder
            v2_left = left_wrist - left_elbow
            angles[t, 0] = self._angle_between(v1_left, v2_left)
            
            v1_right = right_elbow - right_shoulder
            v2_right = right_wrist - right_elbow
            angles[t, 1] = self._angle_between(v1_right, v2_right)
            
            # Hand positions relative to shoulders
            shoulder_center = (left_shoulder + right_shoulder) / 2
            angles[t, 2] = left_wrist[1] - shoulder_center[1]
            angles[t, 3] = right_wrist[1] - shoulder_center[1]
            angles[t, 4] = left_wrist[0] - shoulder_center[0]
            angles[t, 5] = right_wrist[0] - shoulder_center[0]
            angles[t, 6] = left_wrist[2] - shoulder_center[2]
            angles[t, 7] = right_wrist[2] - shoulder_center[2]
            angles[t, 8] = abs(angles[t, 2] - angles[t, 3])
            angles[t, 9] = abs(angles[t, 4] + angles[t, 5])
        
        return angles
    
    def _angle_between(self, v1, v2):
        """Compute angle between two vectors"""
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)
        if v1_norm == 0 or v2_norm == 0:
            return 0.0
        cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.arccos(cos_angle)
    
    def augment_video(self, features, augmentation_id):
        """
        Apply random augmentation to a video
        
        Args:
            features: Original features dict
            augmentation_id: ID for deterministic randomness (1 or 2)
        
        Returns:
            Augmented features dict
        """
        # Set seed for reproducibility
        np.random.seed(augmentation_id)
        
        # Choose augmentation strategy
        if augmentation_id == 1:
            # Strategy 1: Temporal speed + noise
            speed = np.random.uniform(0.85, 1.15)  # ±15% speed
            augmented = self.temporal_speed_augmentation(features, speed)
            augmented = self.noise_augmentation(augmented, noise_level=0.005)
            
        elif augmentation_id == 2:
            # Strategy 2: Rotation + scale
            angle = np.random.uniform(-10, 10)  # ±10 degrees
            scale = np.random.uniform(0.95, 1.05)  # ±5% scale
            augmented = self.spatial_rotation_augmentation(features, angle)
            augmented = self.spatial_scale_augmentation(augmented, scale)
        
        return augmented
    
    def save_augmented_features(self, features, sentence, signer, aug_id):
        """Save augmented features"""
        # Create sentence directory
        sentence_dir = self.augmented_dir / sentence
        sentence_dir.mkdir(exist_ok=True)
        
        # Save with augmentation ID
        filename = f"{sentence}_{signer}_aug{aug_id}.npz"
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
        """Process all videos with augmentation"""
        print("\n" + "="*80)
        print("🚀 Starting Data Augmentation")
        print("="*80)
        
        import time
        start_time = time.time()
        
        successful = 0
        failed = 0
        total_files = len(self.structure_df) * (1 + self.augmentation_factor)
        
        # Process each video
        for idx, row in tqdm(self.structure_df.iterrows(),
                            total=len(self.structure_df),
                            desc="Augmenting data",
                            unit="video"):
            
            sentence = row['sentence']
            signer = row['signer']
            
            try:
                # Load original features
                feature_file = self.features_dir / sentence / f"{sentence}_{signer}.npz"
                data = np.load(feature_file)
                
                original_features = {
                    'landmarks': data['landmarks'],
                    'velocity': data['velocity'],
                    'acceleration': data['acceleration'],
                    'distances': data['distances'],
                    'angles': data['angles']
                }
                
                # Copy original to augmented directory
                self.save_augmented_features(original_features, sentence, signer, aug_id=0)
                successful += 1
                
                # Create augmented versions
                for aug_id in range(1, self.augmentation_factor + 1):
                    augmented = self.augment_video(original_features, aug_id)
                    self.save_augmented_features(augmented, sentence, signer, aug_id)
                    successful += 1
                
            except Exception as e:
                print(f"\n⚠️  Error processing {sentence}/{signer}: {str(e)}")
                failed += 1
                continue
        
        elapsed = time.time() - start_time
        
        # Print summary
        print("\n" + "="*80)
        print("📊 DATA AUGMENTATION SUMMARY")
        print("="*80)
        print(f"Original videos: {len(self.structure_df)}")
        print(f"Augmentation factor: {self.augmentation_factor}×")
        print(f"Total files created: {successful}")
        print(f"Expected: {total_files}")
        print(f"Failed: {failed}")
        print(f"Processing time: {elapsed/60:.1f} minutes")
        print(f"Average time per video: {elapsed/len(self.structure_df):.2f} seconds")
        
        # Storage stats
        total_size = sum(f.stat().st_size for f in self.augmented_dir.rglob("*.npz"))
        print(f"\n💾 Storage:")
        print(f"Total size: {total_size/(1024**2):.1f} MB")
        print(f"Average per file: {total_size/successful/1024:.1f} KB")
        
        # Save metadata
        metadata = {
            'original_videos': len(self.structure_df),
            'augmentation_factor': self.augmentation_factor,
            'total_files': successful,
            'failed': failed,
            'processing_time_minutes': elapsed / 60,
            'storage_mb': total_size / (1024**2),
            'timestamp': pd.Timestamp.now()
        }
        
        metadata_df = pd.DataFrame([metadata])
        metadata_path = self.augmented_dir / "augmentation_metadata.csv"
        metadata_df.to_csv(metadata_path, index=False)
        
        print(f"\n✅ Metadata saved: {metadata_path}")
        print("\n" + "="*80)
        print("✅ Data Augmentation Complete!")
        print("="*80)
        print(f"\n📂 Augmented data saved to: {self.augmented_dir}")
        print(f"\n📊 Dataset increased by {self.augmentation_factor}×:")
        print(f"   Original: {len(self.structure_df)} videos")
        print(f"   Augmented: {successful} total files")
        print("\n📝 Next Steps:")
        print("   1. Run test_feature_complete.py to validate")
        print("   2. Proceed to Feature 6: Train/Val/Test Split")
        print("="*80)


def main():
    """Main execution"""
    # Create 2 augmented versions per original (total 3× data)
    augmenter = DataAugmenter(augmentation_factor=2)
    augmenter.process_all_videos()


if __name__ == "__main__":
    main()
