
import cv2
import numpy as np
import glob
import os

# ==========================================
# 1. PARAMETRES DU DAMIER
# ==========================================

chessboard_size = (7, 6)

image_folder = "01_Camera_Calibration/images"

# Taille arbitraire pour les images de test OpenCV
square_size = 1.0


# ==========================================
# 2. PREPARATION DES POINTS 3D
# ==========================================

objp = np.zeros(
    (chessboard_size[0] * chessboard_size[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:chessboard_size[0],
    0:chessboard_size[1]
].T.reshape(-1, 2)

objp *= square_size


# ==========================================
# 3. INITIALISATION DES POINTS
# ==========================================

objpoints = []
imgpoints = []


# ==========================================
# 4. RECUPERATION DES IMAGES
# ==========================================

images = (
    glob.glob(os.path.join(image_folder, "*.jpg")) +
    glob.glob(os.path.join(image_folder, "*.png"))
)

print("Nombre total d'images :", len(images))

criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

image_size = None


# ==========================================
# 5. DETECTION DES COINS
# ==========================================

for image_path in images:

    image = cv2.imread(image_path)

    if image is None:
        print("Image impossible a lire :", image_path)
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(
        gray,
        chessboard_size,
        None
    )

    if ret:

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        objpoints.append(objp.copy())
        imgpoints.append(corners)

        image_size = gray.shape[::-1]

        print("Image acceptee :", os.path.basename(image_path))

    else:

        print("Image ignoree :", os.path.basename(image_path))


# ==========================================
# 6. CALIBRATION DE LA CAMERA
# ==========================================

if len(objpoints) < 3:

    print("ERREUR : pas assez d'images pour calibrer.")

else:

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = (
        cv2.calibrateCamera(
            objpoints,
            imgpoints,
            image_size,
            None,
            None
        )
    )

    print("\n================================")
    print("RESULTATS DE CALIBRATION")
    print("================================")

    print("\nMatrice intrinseque K :")
    print(camera_matrix)

    print("\nCoefficients de distorsion :")
    print(dist_coeffs)

    print("\nErreur RMS de calibration :")
    print(ret)


    # ==========================================
    # 7. ERREUR MOYENNE DE REPROJECTION
    # ==========================================

    total_error = 0

    for i in range(len(objpoints)):

        projected_points, _ = cv2.projectPoints(
            objpoints[i],
            rvecs[i],
            tvecs[i],
            camera_matrix,
            dist_coeffs
        )

        original_points = imgpoints[i].reshape(-1, 2)

        projected_points = projected_points.reshape(-1, 2)

        error = np.mean(
            np.linalg.norm(
                original_points - projected_points,
                axis=1
            )
        )

        total_error += error

    mean_error = total_error / len(objpoints)

    print("\nErreur moyenne de reprojection :")
    print(mean_error, "pixels")


    # ==========================================
    # 8. SAUVEGARDE DES RESULTATS
    # ==========================================

    output_folder = "01_Camera_Calibration/results"

    os.makedirs(output_folder, exist_ok=True)

    np.savez(
        os.path.join(
            output_folder,
            "calibration_results.npz"
        ),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_error=mean_error,
        rms_error=ret
    )

    print("\n================================")
    print("CALIBRATION TERMINEE !")
    print("================================")

    print("Resultats sauvegardes dans :")
    print(output_folder)
