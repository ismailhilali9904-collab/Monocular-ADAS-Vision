
import cv2
from ultralytics import YOLO
import os

# ==============================
# 1. PARAMETRES
# ==============================

VIDEO_PATH = "05_ACC_LDW/videos/test.mp4"

FOCAL_LENGTH = 534.65
REAL_WIDTH = 1.80

VEHICLE_CLASSES = [2, 3, 5, 7]

# ==============================
# 2. VERIFICATION VIDEO
# ==============================

if not os.path.exists(VIDEO_PATH):
    print("Erreur : video introuvable !")
    raise SystemExit

# ==============================
# 3. CHARGEMENT YOLO
# ==============================

print("Chargement du modele YOLO...")

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Impossible d'ouvrir la video.")
    raise SystemExit

print("Estimation des distances demarree...")

# ==============================
# 4. BOUCLE PRINCIPALE
# ==============================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Fin de la video.")
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=VEHICLE_CLASSES,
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

            vehicle_name = model.names[class_id]

            # Largeur du rectangle en pixels
            pixel_width = x2 - x1

            if pixel_width <= 0:
                continue

            # Distance indicative expérimentale
            distance = (REAL_WIDTH * FOCAL_LENGTH) / pixel_width

            # Dessiner rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = (
                f"{vehicle_name} ID:{track_id} "
                f"Distance:{distance:.1f}m"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

    cv2.imshow("ADAS - ACC Distance Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==============================
# 5. LIBERATION
# ==============================

cap.release()
cv2.destroyAllWindows()

print("Programme termine.")

