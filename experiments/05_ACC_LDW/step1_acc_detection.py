
import cv2
from ultralytics import YOLO
import os

# 1. Chemins
VIDEO_PATH = "05_ACC_LDW/videos/test.mp4"

# 2. Vérifier la vidéo
if not os.path.exists(VIDEO_PATH):
    print("Erreur : vidéo introuvable !")
    raise SystemExit

# 3. Charger YOLO
print("Chargement du modèle YOLO...")
model = YOLO("yolo11n.pt")
print("Modèle chargé !")

# 4. Ouvrir la vidéo
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la vidéo.")
    raise SystemExit

print("Vidéo ouverte. Détection en cours...")

# Classes COCO : voiture, moto, bus, camion
vehicle_classes = [2, 3, 5, 7]

while True:
    ret, frame = cap.read()

    if not ret:
        print("Fin de la vidéo.")
        break

    # Détection YOLO sur CPU
    results = model(frame, device="cpu", verbose=False)

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id not in vehicle_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            class_name = model.names[class_id]

            # Dessiner la détection
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"{class_name} {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("ADAS - ACC Vehicle Detection", frame)

    # Q pour quitter
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Programme termine.")
