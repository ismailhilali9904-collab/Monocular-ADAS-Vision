
import cv2
import numpy as np

# Configuration
video_path = "04_Lane_Detection/videos/test.mp4"

# Seuil expérimental en pixels
OFFSET_THRESHOLD = 50

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError("Impossible d'ouvrir la vidéo.")

def detect_lanes(frame):

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height),
        (int(width * 0.45), int(height * 0.55)),
        (int(width * 0.55), int(height * 0.55)),
        (width, height)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    masked_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        masked_edges,
        1,
        np.pi / 180,
        50,
        minLineLength=50,
        maxLineGap=100
    )

    left_points = []
    right_points = []

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = np.asarray(line).reshape(-1)

            if x2 == x1:
                continue

            slope = (y2 - y1) / (x2 - x1)

            if abs(slope) < 0.5:
                continue

            if slope < 0:
                left_points.extend([(x1, y1), (x2, y2)])
            else:
                right_points.extend([(x1, y1), (x2, y2)])

    def calculate_x(points, target_y):

        if len(points) < 2:
            return None

        points = np.array(points)

        slope, intercept = np.polyfit(
            points[:, 0],
            points[:, 1],
            1
        )

        if abs(slope) < 0.0001:
            return None

        return int((target_y - intercept) / slope)

    y_bottom = int(height * 0.90)

    left_x = calculate_x(left_points, y_bottom)
    right_x = calculate_x(right_points, y_bottom)

    return left_x, right_x, y_bottom


while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    left_x, right_x, y = detect_lanes(frame)

    output = frame.copy()

    # Vérifier si les deux lignes sont détectées
    valid_lanes = (
        left_x is not None
        and right_x is not None
        and 0 <= left_x < right_x < width
    )

    if valid_lanes:

        lane_center = (left_x + right_x) // 2
        image_center = width // 2

        offset = image_center - lane_center

        # Dessiner les points de référence
        cv2.circle(
            output,
            (lane_center, y),
            8,
            (255, 0, 0),
            -1
        )

        cv2.circle(
            output,
            (image_center, y),
            8,
            (0, 0, 255),
            -1
        )

        cv2.line(
            output,
            (left_x, y),
            (right_x, y),
            (0, 255, 0),
            3
        )

        cv2.putText(
            output,
            f"Offset: {offset} pixels",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Simulation de l'alerte
        if abs(offset) > OFFSET_THRESHOLD:

            cv2.putText(
                output,
                "LANE DEPARTURE WARNING",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                3
            )

        else:

            cv2.putText(
                output,
                "LANE POSITION OK",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

    else:

        cv2.putText(
            output,
            "LANES NOT DETECTED",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 165, 255),
            2
        )

    cv2.imshow("ADAS - LDW Simulation", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("LDW simulation terminee.")
