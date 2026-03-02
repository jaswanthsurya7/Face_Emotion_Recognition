import cv2
import numpy as np
from deepface import DeepFace
import time
import threading
import tkinter as tk
from tkinter import messagebox

# Load OpenCV's pre-trained face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Initialize webcam
cap = cv2.VideoCapture(0)

# Dictionary to track emotion occurrences per student (coordinates as key)
student_emotion_count = {}

# Emotion threshold for triggering alert
EMOTION_THRESHOLD = 3

def show_alert(student_id):
    """Displays a pop-up message for the tutor when a student appears sad or fearful multiple times."""
    root = tk.Tk()
    root.withdraw()  # Hide main Tkinter window
    messagebox.showwarning("Student Alert", f"Student {student_id} is not listening !")
    root.destroy()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect multiple faces in the frame
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # Extract the face ROI
        face = frame[y:y + h, x:x + w]

        try:
            # Analyze the detected face for emotion
            result = DeepFace.analyze(face, actions=['emotion'], enforce_detection=False)

            # Extract the dominant emotion
            dominant_emotion = result[0]['dominant_emotion']

            # Set bounding box color based on emotion
            if dominant_emotion in ["sad", "fear"]:
                box_color = (0, 0, 255)  # Red for sad or fearful
            else:
                box_color = (0, 255, 0)  # Green for other emotions

            # Draw a rectangle around the detected face
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

            # Display detected emotion above the face
            cv2.putText(frame, f"{dominant_emotion}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2)

            # Identify the student based on face coordinates
            student_id = f"Student_{x}_{y}"

            # Track emotional occurrences
            if student_id not in student_emotion_count:
                student_emotion_count[student_id] = 0

            if dominant_emotion in ["sad", "fear"]:
                student_emotion_count[student_id] += 1

                # Trigger alert if student shows sadness/fear more than threshold
                if student_emotion_count[student_id] >= EMOTION_THRESHOLD:
                    threading.Thread(target=show_alert, args=(student_id,)).start()
                    student_emotion_count[student_id] = 0  # Reset count after alert

        except Exception as e:
            print("Error:", e)

    # Show the output frame
    cv2.imshow('Online Class Student Emotion Detector', frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
