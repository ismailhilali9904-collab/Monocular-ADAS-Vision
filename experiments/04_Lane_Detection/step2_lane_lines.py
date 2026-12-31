
import cv2
import numpy as np

video_path = "04_Lane_Detection/videos/test.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError("Impossible d'ouvrir la vidéo.")

def average_lane_lines(frame, lines):

    left_lines = []
    right_lines = []

    height, width = frame.shape[:2]

    if lines is None:
        return None, None

    for line in lines:

        x1, y1, x2, y2 = np.asarray(line).reshape(-1)

        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.5:
            continue

        if slope < 0:
            left_lines.append((x1, y1, x2, y2))
        else:
            right_lines.append((x1, y1, x2, y2))

    def calculate_line(points):

        if not points:
            return None

        x_values = []
        y_values = []

        for x1, y1, x2, y2 in points:
            x_values.extend([x1, x2])
            y_values.extend([y1, y2])

        slope, intercept = np.polyfit(
            x_values, y_values, 1
        )

        y_bottom = height
        y_top = int(height * 0.55)

        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)

        return (x_bottom, y_bottom, x_top, y_top)

    left_line = calculate_line(left_lines)
    right_line = calculate_line(right_lines)

    return left_line, right_line


while True:

    ret, frame = cap.read()

    if not ret:
        break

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

    left_line, right_line = average_lane_lines(
        frame, lines
    )

    line_image = np.zeros_like(frame)

    if left_line is not None:
        x1, y1, x2, y2 = left_line

        cv2.line(
            line_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            6
        )

    if right_line is not None:
        x1, y1, x2, y2 = right_line

        cv2.line(
            line_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            6
        )

    result = cv2.addWeighted(
        frame, 0.8,
        line_image, 1,
        0
    )

    cv2.imshow("ADAS - Left and Right Lane Detection", result)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Detection des deux lignes terminee.")
