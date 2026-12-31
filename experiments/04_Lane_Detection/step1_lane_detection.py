
import cv2
import numpy as np

video_path = "04_Lane_Detection/videos/test.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError("Impossible d'ouvrir la vidéo.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    # Conversion en niveaux de gris
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Réduction du bruit
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Détection des contours
    edges = cv2.Canny(blur, 50, 150)

    # Région d'intérêt
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height),
        (int(width * 0.45), int(height * 0.55)),
        (int(width * 0.55), int(height * 0.55)),
        (width, height)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    masked_edges = cv2.bitwise_and(edges, mask)

    # Détection des lignes
    lines = cv2.HoughLinesP(
        masked_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=50,
        maxLineGap=100
    )

    line_image = np.zeros_like(frame)

    if lines is not None:

        for line in lines:

            # Correction du format des coordonnées
            coords = np.asarray(line).reshape(-1)

            if len(coords) != 4:
                continue

            x1, y1, x2, y2 = map(int, coords)

            cv2.line(
                line_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                5
            )

    # Superposition
    result = cv2.addWeighted(
        frame, 0.8,
        line_image, 1,
        0
    )

    cv2.imshow("ADAS - Lane Detection", result)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Lane Detection terminee.")
