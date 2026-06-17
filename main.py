import cv2
import dlib
import numpy as np
import os
import csv
import time
from datetime import datetime
from pathlib import Path

# ---------------- CONFIG ----------------
IMAGES_FOLDER = "images"
ATTENDANCE_FILE = "attendance.csv"
LANDMARKS_MODEL = "shape_predictor_68_face_landmarks.dat"
FACE_MODEL = "dlib_face_recognition_resnet_model_v1.dat"
MATCH_THRESHOLD = 0.6

# ---------------- CHECK MODELS ----------------
if not os.path.isfile(LANDMARKS_MODEL) or not os.path.isfile(FACE_MODEL):
    print("❌ Model files missing!")
    exit()

# ---------------- LOAD DLIB ----------------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(LANDMARKS_MODEL)
face_model = dlib.face_recognition_model_v1(FACE_MODEL)

# ---------------- CAMERA ----------------
def get_camera():
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"✅ Camera found at index {i}")
            return cap
    print("❌ No camera found")
    exit()

# ---------------- FACE EMBEDDING ----------------
def get_embedding(img, face):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    shape = predictor(rgb, face)
    return np.array(face_model.compute_face_descriptor(rgb, shape))

# ---------------- LOAD KNOWN FACES ----------------
def load_known_faces():
    names = []
    encodings = []

    if not os.path.exists(IMAGES_FOLDER):
        print("❌ 'images' folder not found!")
        exit()

    print("\nLoading faces...")
    for file in Path(IMAGES_FOLDER).glob("*"):
        img = cv2.imread(str(file))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        if len(faces) == 0:
            print(f"⚠ No face in {file.name}")
            continue

        encoding = get_embedding(img, faces[0])
        names.append(file.stem)
        encodings.append(encoding)

        print(f"✔ Loaded {file.stem}")

    if not names:
        print("❌ No valid faces found!")
        exit()

    return names, encodings

# ---------------- RECOGNITION ----------------
def recognize(face_encoding, known_names, known_encodings):
    distances = [np.linalg.norm(face_encoding - enc) for enc in known_encodings]

    if not distances:
        return "Unknown"

    min_dist = min(distances)

    if min_dist < MATCH_THRESHOLD:
        return known_names[distances.index(min_dist)]

    return "Unknown"

# ---------------- ATTENDANCE (FIXED) ----------------
def mark_attendance(name, marked):
    if name in marked or name == "Unknown":
        return False

    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    # ✅ Always ensure header exists
    write_header = not os.path.exists(ATTENDANCE_FILE)

    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow(["Name", "Date", "Time"])

        writer.writerow([name, date_str, time_str])

    marked.add(name)

    print(f"✅ Saved: {name} | {date_str} {time_str}")
    return True

# ---------------- MAIN ----------------
known_names, known_encodings = load_known_faces()

cap = get_camera()
marked = set()

print("\n🎥 Camera started...")

while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Camera read failed")
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray)

    for face in faces:
        x, y, w, h = face.left(), face.top(), face.width(), face.height()

        encoding = get_embedding(frame, face)
        name = recognize(encoding, known_names, known_encodings)

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # ✅ Stop after marking attendance
        if mark_attendance(name, marked):
            cv2.imshow("AI Attendance", frame)
            print("🛑 Closing in 3 seconds...")
            time.sleep(3)
            cap.release()
            cv2.destroyAllWindows()
            exit()

    cv2.imshow("AI Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()