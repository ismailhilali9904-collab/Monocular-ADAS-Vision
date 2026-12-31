
import cv2
from ultralytics import YOLO
import os

# Chemin de la vidéo
VIDEO_PATH = "05_ACC_LDW/videos/test.mp4"

if not os.path.exists(VIDEO_PATH):
    print("Erreur : video introuvable !")
    raise SystemExit

# Charger le modèle
print("Chargement de YOLO...")
model = YOLO("yolo11n.pt")

# Ouvrir la vidéo
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Impossible d'ouvrir la video.")
    raise SystemExit

print("Tracking demarre...")

# Classes COCO : car, motorcycle, bus, truck
vehicle_classes = [2, 3, 5, 7]

while True:
    ret, frame = cap.read()

    if not ret:
        print("Fin de la video.")
        break

    # Suivi avec identifiants persistants
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=vehicle_classes,
        device="cpu",
        verbose=False
    )

    for result in results:

        if result.boxes is None:
            continue

        if result.boxes.id is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, track_id, class_id in zip(boxes, ids, classes):

            x1, y1, x2, y2 = map(int, box)
            track_id = int(track_id)
            class_id = int(class_id)

            class_name = model.names[class_id]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"{class_name} ID:{track_id}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("ADAS - Vehicle Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Tracking termine.")
