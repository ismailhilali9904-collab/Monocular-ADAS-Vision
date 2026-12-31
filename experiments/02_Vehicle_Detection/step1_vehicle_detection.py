
from ultralytics import YOLO
import cv2
from pathlib import Path

# 1. Charger le modèle YOLO Nano
model = YOLO("yolo11n.pt")

# 2. Chemin de l'image de test
image_path = "02_Vehicle_Detection/images/test.jpg"

# 3. Charger l'image
image = cv2.imread(image_path)

if image is None:
    print("Erreur : image introuvable !")
    raise SystemExit

# 4. Détection des objets sur CPU
results = model.predict(
    source=image,
    device="cpu",
    conf=0.40,
    verbose=True
)

# 5. Dessiner les détections
annotated_image = results[0].plot()

# 6. Sauvegarder le résultat
output_dir = Path("02_Vehicle_Detection/results")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "vehicle_detection.jpg"
cv2.imwrite(str(output_path), annotated_image)

print("Détection terminée !")
print(f"Résultat sauvegardé : {output_path}")

# 7. Afficher l'image
cv2.imshow("YOLO Vehicle Detection", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
