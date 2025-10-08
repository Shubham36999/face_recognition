#!/usr/bin/env python3
"""
Face Recognition Attendance System - Recognition Module
Real-time face recognition and attendance marking using webcam.
"""

import cv2
import face_recognition
import numpy as np
import os
import csv
import datetime
from pathlib import Path
import pickle
from typing import Dict, List, Tuple
import sys

class FaceRecognitionAttendance:
    """Face Recognition Attendance System"""

    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.attendance_file = "attendance.csv"
        self.encodings_file = "known_face_encodings.pkl"
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def load_known_faces(self) -> Dict[str, np.ndarray]:
        """
        Load known faces from the known_faces directory and compute face encodings.

        Returns:
            Dict[str, np.ndarray]: Dictionary mapping names to face encodings
        """
        known_faces_dir = Path("known_faces")

        if not known_faces_dir.exists():
            print("Error: known_faces directory not found!")
            print("Please run 'python capture.py <person_name>' first to capture some faces.")
            return {}

        print("Loading known faces...")

        # Check if encodings file exists and is recent
        if Path(self.encodings_file).exists():
            try:
                with open(self.encodings_file, "rb") as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data["encodings"]
                    self.known_face_names = data["names"]
                    print(f"✓ Loaded {len(self.known_face_names)} known faces from cache")
                    return dict(zip(self.known_face_names, self.known_face_encodings))
            except Exception as e:
                print(f"Error loading cached encodings: {e}")
                print("Rebuilding encodings...")

        # Build encodings from scratch
        face_encodings_dict = {}

        for person_dir in known_faces_dir.iterdir():
            if person_dir.is_dir():
                person_name = person_dir.name.replace("_", " ").title()
                person_encodings = []

                print(f"Processing images for {person_name}...")

                for image_file in person_dir.glob("*.jpg"):
                    try:
                        # Load image and get face encodings
                        image = face_recognition.load_image_file(str(image_file))
                        encodings = face_recognition.face_encodings(image)

                        if encodings:
                            person_encodings.append(encodings[0])
                            print(f"  ✓ Processed {image_file.name}")
                        else:
                            print(f"  ⚠ No face found in {image_file.name}")

                    except Exception as e:
                        print(f"  ✗ Error processing {image_file.name}: {e}")

                if person_encodings:
                    # Average the encodings for better recognition
                    avg_encoding = np.mean(person_encodings, axis=0)
                    face_encodings_dict[person_name] = avg_encoding

                    # Store in class variables
                    self.known_face_encodings.append(avg_encoding)
                    self.known_face_names.append(person_name)

                    print(f"✓ Added {person_name} with {len(person_encodings)} reference images")

        if face_encodings_dict:
            # Cache the encodings
            try:
                with open(self.encodings_file, "wb") as f:
                    pickle.dump({
                        "encodings": self.known_face_encodings,
                        "names": self.known_face_names
                    }, f)
                print(f"✓ Cached encodings to {self.encodings_file}")
            except Exception as e:
                print(f"Warning: Could not cache encodings: {e}")

        print(f"\nTotal known faces loaded: {len(face_encodings_dict)}")
        return face_encodings_dict

    def recognize_faces_in_frame(self, frame: np.ndarray, tolerance: float = 0.6) -> List[Tuple[str, Tuple[int, int, int, int]]]:
        """
        Recognize faces in a video frame.

        Args:
            frame (np.ndarray): Video frame
            tolerance (float): Face recognition tolerance (lower is stricter)

        Returns:
            List[Tuple[str, Tuple[int, int, int, int]]]: List of (name, (top, right, bottom, left)) tuples
        """
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Find faces and encodings in current frame
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        recognized_faces = []

        for face_encoding, face_location in zip(face_encodings, face_locations):
            # Compare with known faces
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=tolerance)
            name = "Unknown"

            # Use the known face with smallest distance
            if True in matches:
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]

            # Scale back face location coordinates
            top, right, bottom, left = face_location
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            recognized_faces.append((name, (top, right, bottom, left)))

        return recognized_faces

    def mark_attendance(self, name: str) -> bool:
        """
        Mark attendance for a person.

        Args:
            name (str): Name of the person

        Returns:
            bool: True if attendance was marked, False if already marked today
        """
        if name == "Unknown":
            return False

        now = datetime.datetime.now()
        today = now.strftime("%Y-%m-%d")
        current_time = now.strftime("%H:%M:%S")

        # Check if attendance file exists, create if not
        if not Path(self.attendance_file).exists():
            with open(self.attendance_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Name", "Date", "Time", "Status"])

        # Check if person already marked attendance today
        try:
            with open(self.attendance_file, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row["Name"] == name and row["Date"] == today:
                        return False  # Already marked today
        except Exception as e:
            print(f"Error reading attendance file: {e}")

        # Mark attendance
        try:
            with open(self.attendance_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([name, today, current_time, "Present"])

            print(f"✓ Marked attendance for {name} at {current_time}")
            return True

        except Exception as e:
            print(f"Error marking attendance: {e}")
            return False

    def run_recognition(self):
        """Run real-time face recognition and attendance marking."""

        # Load known faces
        if not self.load_known_faces():
            print("\nNo known faces found!")
            print("Please run 'python capture.py <person_name>' first to capture some faces.")
            return

        # Initialize webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        print("\n" + "="*50)
        print("FACE RECOGNITION ATTENDANCE SYSTEM")
        print("="*50)
        print("Instructions:")
        print("- Look at the camera to be recognized")
        print("- Attendance will be marked automatically")
        print("- Press 'q' to quit")
        print("- Press 'r' to reload known faces")
        print("="*50 + "\n")

        # Track recent recognitions to avoid spam
        recent_recognitions = {}
        recognition_cooldown = 5  # seconds

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break

            # Process every 3rd frame for better performance
            frame_count += 1
            if frame_count % 3 != 0:
                cv2.imshow('Face Recognition Attendance', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # Recognize faces
            recognized_faces = self.recognize_faces_in_frame(frame)

            # Draw results and mark attendance
            for name, (top, right, bottom, left) in recognized_faces:
                # Draw rectangle around face
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

                # Draw label
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)

                # Mark attendance (with cooldown to avoid spam)
                current_time = datetime.datetime.now().timestamp()
                if (name not in recent_recognitions or 
                    current_time - recent_recognitions[name] > recognition_cooldown):

                    if self.mark_attendance(name):
                        recent_recognitions[name] = current_time

            # Add info overlay
            cv2.putText(frame, f"Known faces: {len(self.known_face_names)}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, "Press 'q' to quit, 'r' to reload", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('Face Recognition Attendance', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                print("\nReloading known faces...")
                self.load_known_faces()

        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Face recognition stopped")

def main():
    """Main function."""
    try:
        system = FaceRecognitionAttendance()
        system.run_recognition()
    except KeyboardInterrupt:
        print("\n\nShutdown requested by user")
    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure you have:")
        print("1. Installed requirements: pip install -r requirements.txt")
        print("2. Captured known faces: python capture.py <person_name>")

if __name__ == "__main__":
    main()
