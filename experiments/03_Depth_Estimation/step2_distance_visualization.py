
from ultralytics import YOLO
import cv2
from pathlib import Path

# Charger le modèle YOLO
model = YOLO("yolo11n.pt")

# Paramètres expérimentaux
FOCAL_LENGTH = 534.65
REAL_WIDTH = 1.80

# Image source
image_path = "02_Vehicle_Detection/images/test.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image introuvable")

# Détection
results = model.predict(
    image,
    device="cpu",
    conf=0.40,
    verbose=False
)

vehicle_classes = {
    2: "CAR",
    5: "BUS",
    7: "TRUCK"
}

vehicle_count = 0

# Parcourir les détections
for result in results:
    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id not in vehicle_classes:
            continue

        vehicle_count += 1

        confidence = float(box.conf[0])

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        pixel_width = x2 - x1

        if pixel_width <= 0:
            continue

        # Distance indicative expérimentale
        distance = (
            REAL_WIDTH * FOCAL_LENGTH
        ) / pixel_width

        vehicle_name = vehicle_classes[class_id]

        # Texte affiché
        label = (
            f"{vehicle_name} | "
            f"{confidence * 100:.1f}% | "
            f"{distance:.2f} m*"
        )

        # Rectangle
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Texte
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

# Résumé
print("Nombre de véhicules :", vehicle_count)
print("* Distances indicatives non validées")

# Sauvegarder
output_dir = Path("03_Depth_Estimation/results")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "distance_visualization.jpg"

cv2.imwrite(str(output_path), image)

print("Image sauvegardée :", output_path)

# Afficher
cv2.imshow("ADAS - Vehicle Detection and Distance", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
