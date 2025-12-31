import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime

PATH = "train_faces"

known_encodings = []
known_names = []

for file in os.listdir(PATH):
    img = face_recognition.load_image_file(f"{PATH}/{file}")
    encodings = face_recognition.face_encodings(img)

    if encodings:
        known_encodings.append(encodings[0])
        known_names.append(os.path.splitext(file)[0])

print("✅ Faces Loaded Successfully")

def mark_attendance(name):
    with open("attendance.csv", "r+") as f:
        names = [line.split(",")[0] for line in f.readlines()]
        if name not in names:
            now = datetime.now().strftime("%H:%M:%S")
            f.write(f"{name},{now}\n")

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encs = face_recognition.face_encodings(rgb_frame, face_locations)

    for enc, loc in zip(face_encs, face_locations):
        matches = face_recognition.compare_faces(known_encodings, enc)
        distances = face_recognition.face_distance(known_encodings, enc)

        name = "Unknown"

        if len(distances) > 0:
            best_match = np.argmin(distances)
            if matches[best_match]:
                name = known_names[best_match]
                mark_attendance(name)

        y1, x2, y2, x1 = [v * 4 for v in loc]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, name, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("Face Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
