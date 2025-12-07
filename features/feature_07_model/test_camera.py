"""
Quick camera test to verify webcam is accessible
"""

import cv2
import sys

print("=" * 80)
print("📹 CAMERA TEST")
print("=" * 80)

print("\n🔍 Attempting to open webcam...")

# Try to open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Failed to open camera!")
    print("\n💡 Troubleshooting:")
    print("   1. Check if camera is connected")
    print("   2. Check if another app is using the camera")
    print("   3. Grant camera permissions to Terminal/Python")
    sys.exit(1)

print("✅ Camera opened successfully!")

# Get camera properties
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"\n📊 Camera Info:")
print(f"   Resolution: {int(width)}x{int(height)}")
print(f"   FPS: {fps}")

print(f"\n▶️  Starting camera preview...")
print(f"   Press 'Q' to quit")
print("=" * 80)

frame_count = 0
try:
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Failed to grab frame")
            break
        
        frame_count += 1
        
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Add text
        cv2.putText(frame, "Camera Test - Press 'Q' to quit", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display
        cv2.imshow('Camera Test', frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\n\n👋 Interrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Camera test complete!")
    print(f"   Captured {frame_count} frames")
    print("=" * 80)
