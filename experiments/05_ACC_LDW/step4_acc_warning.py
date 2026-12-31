
import cv2
from ultralytics import YOLO
import os

# ==============================
# 1. PARAMETRES
# ==============================

VIDEO_PATH = "05_ACC_LDW/videos/test.mp4"

FOCAL_LENGTH = 534.65
REAL_WIDTH = 1.80

# Seuils purement experimentaux
WARNING_DISTANCE = 15.0
DANGER_DISTANCE = 8.0

VEHICLE_CLASSES = [2, 3, 5, 7]

# ==============================
# 2. VERIFICATION
# ==============================

if not os.path.exists(VIDEO_PATH):
    print("Erreur : video introuvable !")
    raise SystemExit

# ==============================
# 3. CHARGEMENT YOLO
# ==============================

print("Chargement de YOLO...")

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Impossible d'ouvrir la video.")
    raise SystemExit

print("ACC Warning System demarre...")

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

    distances = []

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

            pixel_width = x2 - x1

            if pixel_width <= 0:
                continue

            distance = (REAL_WIDTH * FOCAL_LENGTH) / pixel_width

            track_id = int(track_id)
            vehicle_name = model.names[int(class_id)]

            distances.append(distance)

            label = (
                f"{vehicle_name} ID:{track_id} "
                f"{distance:.1f}m"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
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

    # ==============================
    # 5. ALERTE VISUELLE
    # ==============================

    if distances:

        nearest_distance = min(distances)

        if nearest_distance <= DANGER_DISTANCE:
            status = "VERY CLOSE - EXPERIMENTAL"
            color = (0, 0, 255)

        elif nearest_distance <= WARNING_DISTANCE:
            status = "VEHICLE CLOSE - EXPERIMENTAL"
            color = (0, 165, 255)

        else:
            status = "NORMAL - EXPERIMENTAL"
            color = (0, 255, 0)

    else:
        status = "NO VEHICLE DETECTED"
        color = (255, 255, 255)

    cv2.rectangle(frame, (10, 10), (650, 65), (0, 0, 0), -1)

    cv2.putText(
        frame,
        status,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("ADAS - ACC Warning System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==============================
# 6. LIBERATION
# ==============================

cap.release()
cv2.destroyAllWindows()

print("ACC Warning System termine.")

