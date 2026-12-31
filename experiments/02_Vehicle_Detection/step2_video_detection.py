
from ultralytics import YOLO
import cv2
from pathlib import Path

# 1. Charger le modèle YOLO
model = YOLO("yolo11n.pt")

# 2. Chemins des fichiers
video_path = "02_Vehicle_Detection/videos/Traffic Flow In The Highway - 4K Stock Videos  NoCopyright  AllVideoFree.mp4"

output_dir = Path("02_Vehicle_Detection/results")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "vehicle_detection_video.mp4"

# 3. Ouvrir la vidéo
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Impossible d'ouvrir la vidéo : {video_path}"
    )

# 4. Informations vidéo
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25.0

print("FPS :", fps)
print("Resolution :", width, "x", height)

# 5. Préparer l'enregistrement
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(output_path),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Impossible de créer la vidéo résultat")

# Classes COCO
vehicle_classes = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

frame_count = 0

print("Debut de la detection video...")

# 6. Traitement image par image
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    results = model.predict(
        source=frame,
        device="cpu",
        conf=0.40,
        verbose=False
    )

    result = results[0]

    # Dessiner les détections YOLO
    annotated_frame = result.plot()

    # Compter les véhicules dans cette image
    vehicle_count = 0

    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id in vehicle_classes:
            vehicle_count += 1

    # Afficher le nombre de véhicules
    cv2.putText(
        annotated_frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Enregistrer l'image dans la vidéo finale
    writer.write(annotated_frame)

    # Afficher le traitement
    cv2.imshow(
        "ADAS - YOLO Video Detection",
        annotated_frame
    )

    # Quitter avec la touche Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Arret demande par utilisateur")
        break

# 7. Libérer les ressources
cap.release()
writer.release()
cv2.destroyAllWindows()

print("--------------------------------")
print("Detection video terminee !")
print("Images traitees :", frame_count)
print("Resultat :", output_path)
