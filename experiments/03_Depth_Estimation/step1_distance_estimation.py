
from ultralytics import YOLO
import cv2
from pathlib import Path

# 1. Charger YOLO
model = YOLO("yolo11n.pt")

# 2. Paramètres expérimentaux
FOCAL_LENGTH = 534.65  # Valeur issue de la calibration de test
REAL_WIDTH = 1.80      # Hypothèse illustrative en mètres

# 3. Charger l'image
image_path = "02_Vehicle_Detection/images/test.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image introuvable")

# 4. Détecter les véhicules
results = model.predict(
    image,
    device="cpu",
    conf=0.40,
    verbose=False
)

vehicle_classes = {
    2: "car",
    5: "bus",
    7: "truck"
}

for result in results:
    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id not in vehicle_classes:
            continue

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        # Largeur de la bounding box
        pixel_width = x2 - x1

        if pixel_width <= 0:
            continue

        # Estimation expérimentale
        distance = (
            REAL_WIDTH * FOCAL_LENGTH
        ) / pixel_width

        print("----------------------")
        print("Véhicule :", vehicle_classes[class_id])
        print("Largeur pixels :", pixel_width)
        print(f"Distance indicative : {distance:.2f} m")

# 5. Afficher les détections
annotated = results[0].plot()

output_dir = Path("03_Depth_Estimation/results")
output_dir.mkdir(parents=True, exist_ok=True)

cv2.imwrite(
    str(output_dir / "distance_estimation.jpg"),
    annotated
)

cv2.imshow("Experimental Depth Estimation", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
