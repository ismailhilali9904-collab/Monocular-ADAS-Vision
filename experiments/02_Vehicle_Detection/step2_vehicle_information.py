
from ultralytics import YOLO
import cv2
from pathlib import Path

# 1. Charger le modèle
model = YOLO("yolo11n.pt")

# 2. Charger l'image
image_path = "02_Vehicle_Detection/images/test.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image introuvable : {image_path}")

# 3. Détection sur CPU
results = model.predict(
    source=image,
    device="cpu",
    conf=0.40,
    verbose=False
)

# 4. Classes COCO des véhicules
vehicle_classes = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

vehicle_count = 0

# 5. Extraire les informations
for result in results:
    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if class_id in vehicle_classes:

            vehicle_count += 1

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            vehicle_name = vehicle_classes[class_id]

            print(f"\nVéhicule {vehicle_count}")
            print(f"Type : {vehicle_name}")
            print(f"Confiance : {confidence * 100:.2f}%")
            print(f"Coordonnées : x1={x1}, y1={y1}, x2={x2}, y2={y2}")

# 6. Afficher le nombre total
print("\n-----------------------------")
print(f"Nombre total de véhicules : {vehicle_count}")
print("-----------------------------")

# 7. Sauvegarder l'image annotée
annotated_image = results[0].plot()

output_path = Path("02_Vehicle_Detection/results/vehicle_information.jpg")
cv2.imwrite(str(output_path), annotated_image)

print(f"Image sauvegardée : {output_path}")

cv2.imshow("Vehicle Information", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
