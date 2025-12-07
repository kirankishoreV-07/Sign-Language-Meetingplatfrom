"""
Feature 3: MediaPipe Landmark Extraction
Extract 115 3D landmarks (pose, hands, face) from ISL-CSLRT videos
"""

import sys
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
import time
import ssl
import certifi

# Fix SSL certificate verification for MediaPipe model downloads
ssl._create_default_https_context = ssl._create_unverified_context

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from configs.config import config


class LandmarkExtractor:
    """Extract landmarks from video frames using MediaPipe Holistic"""
    
    def __init__(self):
        self.project_root = project_root
        self.dataset_root = self.project_root / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
        self.frames_dir = self.dataset_root / "Frames_Sentence_Level"
        
        # Output directory
        self.landmarks_dir = self.project_root / "data" / "processed" / "landmarks"
        self.landmarks_dir.mkdir(parents=True, exist_ok=True)
        
        # Load dataset structure
        results_dir = self.project_root / "results" / "feature_02_exploration"
        self.structure_df = pd.read_csv(results_dir / "dataset_structure.csv")
        
        # Initialize MediaPipe Holistic
        print("🔧 Initializing MediaPipe Holistic...")
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=True,
            model_complexity=2,  # Highest accuracy
            enable_segmentation=False,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        print(f"✅ MediaPipe Holistic initialized")
        print(f"📂 Landmarks will be saved to: {self.landmarks_dir}")
        print(f"📊 Total videos to process: {len(self.structure_df)}")
    
    def extract_frame_landmarks(self, image):
        """
        Extract landmarks from a single frame
        
        Returns:
            numpy array of shape (115, 4) with [x, y, z, visibility]
            or None if detection fails
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.holistic.process(image_rgb)
        
        # Initialize landmarks array (115 landmarks × 4 features)
        landmarks = np.zeros((115, 4), dtype=np.float32)
        
        idx = 0
        
        # 1. Pose landmarks (33 points)
        if results.pose_landmarks:
            for landmark in results.pose_landmarks.landmark:
                landmarks[idx] = [landmark.x, landmark.y, landmark.z, landmark.visibility]
                idx += 1
        else:
            # Fill with zeros if not detected
            idx += 33
        
        # 2. Left hand landmarks (21 points)
        if results.left_hand_landmarks:
            for landmark in results.left_hand_landmarks.landmark:
                landmarks[idx] = [landmark.x, landmark.y, landmark.z, landmark.visibility]
                idx += 1
        else:
            idx += 21
        
        # 3. Right hand landmarks (21 points)
        if results.right_hand_landmarks:
            for landmark in results.right_hand_landmarks.landmark:
                landmarks[idx] = [landmark.x, landmark.y, landmark.z, landmark.visibility]
                idx += 1
        else:
            idx += 21
        
        # 4. Face landmarks (40 selected points)
        # Select key facial points from 468 available
        # Indices for: eyes, eyebrows, nose, mouth, jaw
        face_indices = [
            # Left eye (8 points)
            33, 133, 160, 159, 158, 144, 145, 153,
            # Right eye (8 points)
            362, 263, 387, 386, 385, 373, 374, 380,
            # Left eyebrow (4 points)
            70, 63, 105, 66,
            # Right eyebrow (4 points)
            300, 293, 334, 296,
            # Nose (5 points)
            1, 2, 98, 327, 168,
            # Mouth (8 points)
            61, 146, 91, 181, 84, 17, 314, 405,
            # Jaw (3 points)
            152, 234, 454
        ]
        
        if results.face_landmarks:
            face_landmarks = results.face_landmarks.landmark
            for face_idx in face_indices:
                if face_idx < len(face_landmarks):
                    landmark = face_landmarks[face_idx]
                    landmarks[idx] = [landmark.x, landmark.y, landmark.z, landmark.visibility]
                idx += 1
        else:
            idx += 40
        
        # Check if any landmarks were detected
        if np.all(landmarks == 0):
            return None
        
        return landmarks
    
    def extract_video_landmarks(self, video_path, sentence, signer):
        """
        Extract landmarks for all frames in a video
        
        Returns:
            numpy array of shape (T, 115, 4) where T is number of frames
        """
        video_path = Path(video_path)
        
        # Get all frames
        frame_files = sorted(video_path.glob("*.jpg"))
        
        if len(frame_files) == 0:
            return None
        
        # Extract landmarks for each frame
        video_landmarks = []
        failed_frames = 0
        
        for frame_file in frame_files:
            # Read frame
            image = cv2.imread(str(frame_file))
            
            if image is None:
                failed_frames += 1
                continue
            
            # Extract landmarks
            landmarks = self.extract_frame_landmarks(image)
            
            if landmarks is not None:
                video_landmarks.append(landmarks)
            else:
                failed_frames += 1
                # Use previous frame landmarks if available, else zeros
                if len(video_landmarks) > 0:
                    video_landmarks.append(video_landmarks[-1].copy())
                else:
                    video_landmarks.append(np.zeros((115, 4), dtype=np.float32))
        
        if len(video_landmarks) == 0:
            return None
        
        # Stack into array (T, 115, 4)
        video_landmarks = np.stack(video_landmarks, axis=0)
        
        return video_landmarks, failed_frames
    
    def save_landmarks(self, landmarks, sentence, signer, video_idx):
        """Save landmarks to numpy file"""
        # Create sentence directory
        sentence_dir = self.landmarks_dir / sentence
        sentence_dir.mkdir(exist_ok=True)
        
        # Save with naming: sentence_signer.npy
        filename = f"{sentence}_{signer}.npy"
        filepath = sentence_dir / filename
        
        np.save(filepath, landmarks)
        
        return filepath
    
    def process_all_videos(self):
        """Process all videos in the dataset"""
        print("\n" + "="*80)
        print("🚀 Starting Landmark Extraction")
        print("="*80)
        
        start_time = time.time()
        
        # Statistics
        total_videos = len(self.structure_df)
        successful = 0
        failed = 0
        total_frames = 0
        total_failed_frames = 0
        
        # Process each video
        for idx, row in tqdm(self.structure_df.iterrows(), 
                            total=total_videos, 
                            desc="Extracting landmarks",
                            unit="video"):
            
            sentence = row['sentence']
            signer = row['signer']
            video_path = row['path']
            
            try:
                # Extract landmarks
                result = self.extract_video_landmarks(video_path, sentence, signer)
                
                if result is None:
                    failed += 1
                    continue
                
                landmarks, failed_frames = result
                
                # Save landmarks
                self.save_landmarks(landmarks, sentence, signer, idx)
                
                # Update statistics
                successful += 1
                total_frames += len(landmarks)
                total_failed_frames += failed_frames
                
            except Exception as e:
                print(f"\n⚠️  Error processing {sentence}/{signer}: {str(e)}")
                failed += 1
                continue
        
        # Calculate elapsed time
        elapsed_time = time.time() - start_time
        
        # Print summary
        print("\n" + "="*80)
        print("📊 EXTRACTION SUMMARY")
        print("="*80)
        print(f"Total videos processed........ {total_videos:>10}")
        print(f"Successful extractions........ {successful:>10} ({successful/total_videos*100:.1f}%)")
        print(f"Failed extractions............ {failed:>10} ({failed/total_videos*100:.1f}%)")
        print(f"Total frames processed........ {total_frames:>10,}")
        print(f"Failed frame detections....... {total_failed_frames:>10,} ({total_failed_frames/total_frames*100:.1f}%)")
        print(f"Processing time............... {elapsed_time/60:>10.1f} minutes")
        print(f"Average time per video........ {elapsed_time/total_videos:>10.1f} seconds")
        print("="*80)
        
        # Calculate storage size
        total_size_mb = sum(f.stat().st_size for f in self.landmarks_dir.rglob("*.npy")) / (1024**2)
        print(f"\n💾 Storage Statistics:")
        print(f"   Total size: {total_size_mb:.1f} MB")
        print(f"   Average per video: {total_size_mb/successful:.2f} MB")
        print(f"   Compression ratio: {2500/total_size_mb:.1f}× (from ~2.5 GB raw frames)")
        
        # Save extraction metadata
        metadata = {
            'total_videos': total_videos,
            'successful': successful,
            'failed': failed,
            'total_frames': total_frames,
            'failed_frames': total_failed_frames,
            'processing_time_minutes': elapsed_time / 60,
            'storage_mb': total_size_mb,
            'timestamp': pd.Timestamp.now()
        }
        
        metadata_df = pd.DataFrame([metadata])
        metadata_path = self.landmarks_dir / "extraction_metadata.csv"
        metadata_df.to_csv(metadata_path, index=False)
        print(f"\n✅ Metadata saved: {metadata_path}")
        
        print("\n" + "="*80)
        print("✅ Landmark Extraction Complete!")
        print("="*80)
        print(f"\n📂 Landmarks saved to: {self.landmarks_dir}")
        print("\n📝 Next Steps:")
        print("   1. Verify landmark quality with visualization")
        print("   2. Run test_feature_complete.py to validate extraction")
        print("   3. Proceed to Feature 4: Feature Engineering")
        print("="*80)
    
    def visualize_sample(self, num_samples=3):
        """Visualize landmarks on sample frames"""
        print("\n🎨 Creating sample visualizations...")
        
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        
        viz_dir = self.project_root / "results" / "feature_03_landmarks"
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        # Sample random videos
        samples = self.structure_df.sample(n=min(num_samples, len(self.structure_df)))
        
        for idx, row in samples.iterrows():
            sentence = row['sentence']
            signer = row['signer']
            video_path = Path(row['path'])
            
            # Load first frame
            frame_files = sorted(video_path.glob("*.jpg"))
            if len(frame_files) == 0:
                continue
            
            image = cv2.imread(str(frame_files[0]))
            if image is None:
                continue
            
            # Process frame
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.holistic.process(image_rgb)
            
            # Draw landmarks
            annotated_image = image.copy()
            
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_image, results.pose_landmarks,
                    self.mp_holistic.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
            
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_image, results.left_hand_landmarks,
                    self.mp_holistic.HAND_CONNECTIONS)
            
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_image, results.right_hand_landmarks,
                    self.mp_holistic.HAND_CONNECTIONS)
            
            if results.face_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_image, results.face_landmarks,
                    self.mp_holistic.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
            
            # Save visualization
            safe_sentence = sentence.replace('/', '_')
            viz_path = viz_dir / f"sample_{safe_sentence}_{signer}.jpg"
            cv2.imwrite(str(viz_path), annotated_image)
            print(f"✅ Saved visualization: {viz_path.name}")
    
    def cleanup(self):
        """Release MediaPipe resources"""
        self.holistic.close()
        print("\n🔧 MediaPipe resources released")


def main():
    """Main execution"""
    extractor = LandmarkExtractor()
    
    try:
        # Process all videos
        extractor.process_all_videos()
        
        # Create sample visualizations
        extractor.visualize_sample(num_samples=3)
        
    finally:
        # Cleanup
        extractor.cleanup()


if __name__ == "__main__":
    main()
