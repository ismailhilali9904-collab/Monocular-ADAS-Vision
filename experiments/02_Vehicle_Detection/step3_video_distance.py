
import cv2
from ultralytics import YOLO

# Charger le modèle YOLO
model = YOLO("yolo11n.pt")

# Paramètres expérimentaux issus de notre calibration de test
FOCAL_LENGTH = 534.65
REAL_WIDTH = 1.80

# Chemin de la vidéo
video_path = (
    "02_Vehicle_Detection/videos/"
    "Traffic Flow In The Highway - 4K Stock Videos  NoCopyright  AllVideoFree.mp4"
)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError("Impossible d'ouvrir la vidéo.")

# Informations vidéo
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Création de la vidéo de sortie
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    "02_Vehicle_Detection/results/video_with_distance.mp4",
    fourcc,
    fps if fps > 0 else 25,
    (width, height)
)

vehicle_classes = {
    2: "car",
    5: "bus",
    7: "truck"
}

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Détection YOLO
    results = model(frame, imgsz=640, device="cpu", verbose=False)

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])

            if class_id not in vehicle_classes:
                continue

            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            pixel_width = x2 - x1

            if pixel_width <= 0:
                continue

            # Estimation expérimentale de distance
            distance = (
                REAL_WIDTH * FOCAL_LENGTH
            ) / pixel_width

            vehicle_name = vehicle_classes[class_id]

            label = (
                f"{vehicle_name} "
                f"{confidence:.2f} "
                f"{distance:.1f} m"
            )

            # Dessiner le rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Afficher les informations
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Afficher et enregistrer
    cv2.imshow("ADAS - Vehicle Detection and Distance", frame)

    writer.write(frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print("Traitement terminé !")
print("Résultat : video_with_distance.mp4")
