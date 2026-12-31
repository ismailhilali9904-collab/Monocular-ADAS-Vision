
import cv2
import glob
import os

# Dimensions du damier : coins intérieurs
chessboard_size = (7, 6)

# DossiersS
image_folder = "01_Camera_Calibration/images"
output_folder = "01_Camera_Calibration/detected_corners"

os.makedirs(output_folder, exist_ok=True)

# Récupérer les images
images = glob.glob(os.path.join(image_folder, "*.jpg"))

print("Nombre d'images trouvees :", len(images))

for image_path in images:

    image = cv2.imread(image_path)

    if image is None:
        print("Image impossible a lire :", image_path)
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Détection des coins
    ret, corners = cv2.findChessboardCorners(
        gray,
        chessboard_size,
        None
    )

    if ret:
        print("Damier detecte :", image_path)

        # Affiner la position des coins
        criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        # Dessiner les coins
        cv2.drawChessboardCorners(
            image,
            chessboard_size,
            corners,
            ret
        )

        filename = os.path.basename(image_path)

        output_path = os.path.join(
            output_folder,
            filename
        )

        cv2.imwrite(output_path, image)

    else:
        print("Damier non detecte :", image_path)

print("Detection terminee !")
