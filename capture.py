#!/usr/bin/env python3
"""
Face Recognition Attendance System - Image Capture Module
Captures face images for building the known faces database.
"""

import cv2
import os
import sys
from pathlib import Path

def capture_face_images(name, num_images=10):
    """
    Capture face images using webcam for a specific person.

    Args:
        name (str): Name of the person
        num_images (int): Number of images to capture (default: 10)
    """
    # Create directory for this person
    known_faces_dir = Path("known_faces")
    person_dir = known_faces_dir / name.lower().replace(" ", "_")
    person_dir.mkdir(parents=True, exist_ok=True)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return False

    # Load face cascade for detection preview
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print(f"\nCapturing {num_images} images for {name}")
    print("Instructions:")
    print("- Look at the camera")
    print("- Press SPACE to capture an image")
    print("- Press ESC to quit early")
    print("- Move your head slightly between captures for variety\n")

    captured_count = 0

    while captured_count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break

        # Detect faces for preview (optional, for user feedback)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Add text overlay
        cv2.putText(frame, f"Capturing for: {name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Images captured: {captured_count}/{num_images}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press SPACE to capture, ESC to quit", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Face Capture', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # Spacebar to capture
            if len(faces) > 0:  # Only capture if face is detected
                filename = person_dir / f"{name}_{captured_count + 1:02d}.jpg"
                cv2.imwrite(str(filename), frame)
                captured_count += 1
                print(f"✓ Captured image {captured_count}/{num_images}: {filename}")
            else:
                print("⚠ No face detected. Please position your face in the camera view.")

        elif key == 27:  # ESC to quit
            print("\nCapture cancelled by user")
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured_count > 0:
        print(f"\n✓ Successfully captured {captured_count} images for {name}")
        print(f"Images saved in: {person_dir}")
        return True
    else:
        print("\n✗ No images were captured")
        return False

def main():
    """Main function to handle command line arguments and run face capture."""
    if len(sys.argv) != 2:
        print("Usage: python capture.py <person_name>")
        print("Example: python capture.py "John Doe"")
        sys.exit(1)

    person_name = sys.argv[1]
    print(f"Starting face capture for: {person_name}")

    success = capture_face_images(person_name)

    if success:
        print("\nNext steps:")
        print("1. Run more captures for other people: python capture.py <other_name>")
        print("2. Start recognition: python recognize.py")
    else:
        print("\nFace capture failed. Please try again.")

if __name__ == "__main__":
    main()
