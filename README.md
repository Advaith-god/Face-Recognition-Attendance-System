# Face Recognition Attendance System

An optimized Face Recognition Attendance System that automatically marks attendance using real-time webcam input.

## Features
- Real-time face recognition
- Efficient face encoding comparison
- Automatic attendance marking
- CSV-based storage

## Technologies Used
- Python
- OpenCV
- face_recognition
- NumPy

## How It Works
1. Known faces are encoded once at startup
2. Webcam frames are resized for faster processing
3. Face encodings are compared using distance metrics
4. Attendance is marked only once per person

## How to Run
```bash
pip install opencv-python face-recognition numpy
python face_attendance.py
