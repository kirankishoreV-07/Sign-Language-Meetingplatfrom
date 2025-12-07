"""
Real-Time Sign Language Recognition Demo
Uses webcam to capture sign language and translate in real-time
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import mediapipe as mp
import time
from collections import deque

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🎥 REAL-TIME SIGN LANGUAGE RECOGNITION")
print("=" * 80)

# =============================================================================
# Configuration
# =============================================================================
WINDOW_SIZE = 100  # Number of frames to process
STRIDE = 10  # Process every N frames
FPS_DISPLAY = True
CONFIDENCE_THRESHOLD = 0.3  # Minimum confidence to show prediction

# Load sentence labels
sentences_file = project_root / "results" / "feature_02_exploration" / "sentence_list.txt"
if sentences_file.exists():
    with open(sentences_file) as f:
        SENTENCE_LABELS = [line.strip() for line in f if line.strip()]
else:
    SENTENCE_LABELS = [f"Sentence_{i}" for i in range(97)]

print(f"\n📋 Configuration:")
print(f"   Window size: {WINDOW_SIZE} frames")
print(f"   Processing stride: {STRIDE} frames")
print(f"   Confidence threshold: {CONFIDENCE_THRESHOLD}")
print(f"   Sentence classes: {len(SENTENCE_LABELS)}")

# =============================================================================
# Initialize MediaPipe
# =============================================================================
print(f"\n🔧 Initializing MediaPipe...")
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print(f"   ✅ MediaPipe initialized")

# =============================================================================
# Load Model
# =============================================================================
print(f"\n🏗️  Loading model...")
try:
    from features.feature_07_model.model import SignLanguageModel
    
    model = SignLanguageModel(num_classes=97, in_channels=5)
    
    # Try to load trained weights, otherwise use random initialization
    model_path = project_root / "models" / "architecture" / "sign_language_model.pt"
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"   ✅ Loaded pre-trained weights from {model_path.name}")
    else:
        print(f"   ⚠️  No trained weights found, using random initialization")
        print(f"   (Model will give random predictions until trained)")
    
    model.eval()
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"   ✅ Model loaded on {device}")
    
except Exception as e:
    print(f"   ❌ Failed to load model: {e}")
    sys.exit(1)

# =============================================================================
# Helper Functions
# =============================================================================

def extract_landmarks(results):
    """Extract 115 landmarks from MediaPipe results"""
    landmarks = np.zeros((115, 4), dtype=np.float32)
    
    # Pose landmarks (0-32)
    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            if i < 33:
                landmarks[i] = [lm.x, lm.y, lm.z, lm.visibility]
    
    # Left hand (33-53)
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            landmarks[33 + i] = [lm.x, lm.y, lm.z, 1.0]
    
    # Right hand (54-74)
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            landmarks[54 + i] = [lm.x, lm.y, lm.z, 1.0]
    
    # Face landmarks (75-114) - simplified, using first 40
    if results.face_landmarks:
        for i in range(min(40, len(results.face_landmarks.landmark))):
            lm = results.face_landmarks.landmark[i]
            landmarks[75 + i] = [lm.x, lm.y, lm.z, 1.0]
    
    return landmarks


def create_feature_tensor(landmark_buffer):
    """
    Convert landmark buffer to model input tensor
    
    Args:
        landmark_buffer: List of (115, 4) landmark arrays
    
    Returns:
        tensor: (1, 5, T, 115) feature tensor
    """
    if len(landmark_buffer) == 0:
        return None
    
    # Stack landmarks: (T, 115, 4)
    landmarks_array = np.stack(landmark_buffer, axis=0)
    T = landmarks_array.shape[0]
    
    # Extract positions (x, y, z)
    positions = landmarks_array[:, :, :3]  # (T, 115, 3)
    
    # Compute velocities
    if T > 1:
        velocities = np.diff(positions, axis=0)  # (T-1, 115, 3)
        velocities = np.pad(velocities, ((0, 1), (0, 0), (0, 0)), mode='edge')
    else:
        velocities = np.zeros_like(positions)
    
    # Create feature tensor: (5, T, 115)
    feature_tensor = np.zeros((5, T, 115), dtype=np.float32)
    feature_tensor[0, :, :] = positions[:, :, 0]  # X
    feature_tensor[1, :, :] = positions[:, :, 1]  # Y
    feature_tensor[2, :, :] = positions[:, :, 2]  # Z
    feature_tensor[3, :, :] = velocities[:, :, 0]  # VX
    feature_tensor[4, :, :] = velocities[:, :, 1]  # VY
    
    # Convert to tensor: (1, 5, T, 115)
    tensor = torch.FloatTensor(feature_tensor).unsqueeze(0)
    
    return tensor


def predict_sign(landmark_buffer, model, device):
    """
    Predict sign from landmark buffer
    
    Returns:
        prediction: Class index
        confidence: Probability
        inference_time: Time in ms
    """
    try:
        # Create feature tensor
        feature_tensor = create_feature_tensor(landmark_buffer)
        if feature_tensor is None:
            return None, 0.0, 0.0
        
        # Move to device
        feature_tensor = feature_tensor.to(device)
        
        # Inference
        start_time = time.time()
        with torch.no_grad():
            predictions, probabilities, attention = model.predict(feature_tensor)
        inference_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Get most confident prediction (average over time)
        avg_probs = probabilities.mean(dim=1)  # (1, 97)
        confidence, prediction = torch.max(avg_probs, dim=1)
        
        return prediction.item(), confidence.item(), inference_time
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return None, 0.0, 0.0


def draw_info(frame, fps, prediction_text, confidence, inference_time, status):
    """Draw information overlay on frame"""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (w - 10, 180), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
    
    # Title
    cv2.putText(frame, "Sign Language Recognition - LIVE", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Status
    color = (0, 255, 0) if status == "READY" else (0, 165, 255)
    cv2.putText(frame, f"Status: {status}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Prediction
    if prediction_text and confidence > CONFIDENCE_THRESHOLD:
        pred_color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255)
        cv2.putText(frame, f"Prediction: {prediction_text}", (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, pred_color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.2%}", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, pred_color, 2)
    else:
        cv2.putText(frame, "Prediction: --", (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
    
    # Inference time
    cv2.putText(frame, f"Inference: {inference_time:.1f}ms", (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Instructions
    cv2.putText(frame, "Press 'Q' to quit | 'R' to reset", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame


# =============================================================================
# Main Loop
# =============================================================================
print(f"\n🎥 Opening webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(f"   ❌ Failed to open webcam")
    sys.exit(1)

# Set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print(f"   ✅ Webcam opened")
print(f"\n" + "=" * 80)
print("🚀 STARTING REAL-TIME RECOGNITION")
print("=" * 80)
print(f"\nInstructions:")
print(f"  1. Position yourself in front of the camera")
print(f"  2. Perform sign language gestures")
print(f"  3. Model will predict after {WINDOW_SIZE} frames")
print(f"  4. Press 'Q' to quit, 'R' to reset buffer")
print(f"\n⚠️  Note: Model predictions are random until trained!")
print("=" * 80)

# Buffers
landmark_buffer = deque(maxlen=WINDOW_SIZE)
fps_buffer = deque(maxlen=30)
frame_count = 0

# State
current_prediction = None
current_confidence = 0.0
current_inference_time = 0.0
last_prediction_time = time.time()

try:
    while cap.isOpened():
        loop_start = time.time()
        
        # Read frame
        success, frame = cap.read()
        if not success:
            print("Failed to read frame")
            break
        
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = holistic.process(frame_rgb)
        
        # Extract landmarks
        landmarks = extract_landmarks(results)
        landmark_buffer.append(landmarks)
        frame_count += 1
        
        # Draw landmarks
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
        
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style())
        
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style())
        
        # Make prediction every STRIDE frames if buffer is full
        status = "COLLECTING..."
        if len(landmark_buffer) >= WINDOW_SIZE and frame_count % STRIDE == 0:
            status = "PREDICTING..."
            pred_idx, confidence, inf_time = predict_sign(
                list(landmark_buffer), model, device
            )
            
            if pred_idx is not None:
                current_prediction = SENTENCE_LABELS[pred_idx]
                current_confidence = confidence
                current_inference_time = inf_time
                last_prediction_time = time.time()
        
        # Clear old predictions (after 3 seconds)
        if time.time() - last_prediction_time > 3.0:
            current_prediction = None
            current_confidence = 0.0
        
        if len(landmark_buffer) >= WINDOW_SIZE:
            status = "READY"
        
        # Calculate FPS
        fps = 1.0 / (time.time() - loop_start) if (time.time() - loop_start) > 0 else 0
        fps_buffer.append(fps)
        avg_fps = np.mean(fps_buffer)
        
        # Draw info
        frame = draw_info(frame, avg_fps, current_prediction, 
                         current_confidence, current_inference_time, status)
        
        # Show frame
        cv2.imshow('Sign Language Recognition - LIVE', frame)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            print("\n👋 Quitting...")
            break
        elif key == ord('r') or key == ord('R'):
            print("\n🔄 Resetting buffer...")
            landmark_buffer.clear()
            current_prediction = None
            current_confidence = 0.0
            frame_count = 0

except KeyboardInterrupt:
    print("\n\n👋 Interrupted by user")

finally:
    # Cleanup
    print("\n🧹 Cleaning up...")
    cap.release()
    cv2.destroyAllWindows()
    holistic.close()
    print("   ✅ Resources released")

print("\n" + "=" * 80)
print("✅ Real-time demo completed")
print("=" * 80)

if frame_count > 0:
    print(f"\n📊 Statistics:")
    print(f"   Total frames: {frame_count}")
    print(f"   Average FPS: {np.mean(fps_buffer):.1f}")
    print(f"   Predictions made: {frame_count // STRIDE}")
    
print(f"\n💡 Next steps:")
print(f"   1. Train the model (Feature 8-9)")
print(f"   2. Run this demo again with trained weights")
print(f"   3. See accurate real-time predictions!")
print("=" * 80)
