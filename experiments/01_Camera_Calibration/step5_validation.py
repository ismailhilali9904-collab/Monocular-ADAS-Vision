
import cv2
import numpy as np
import os
import glob

# =====================================
# 1. CHARGER LES PARAMETRES
# =====================================

calibration_file = (
    "01_Camera_Calibration/results/calibration_results.npz"
)

data = np.load(calibration_file)

camera_matrix = data["camera_matrix"]
dist_coeffs = data["dist_coeffs"]

print("Parametres de calibration charges !")

print("\nMatrice K :")
print(camera_matrix)

print("\nCoefficients de distorsion :")
print(dist_coeffs)


# =====================================
# 2. CHARGER UNE IMAGE
# =====================================

image_folder = "01_Camera_Calibration/images"

images = (
    glob.glob(os.path.join(image_folder, "*.jpg")) +
    glob.glob(os.path.join(image_folder, "*.png"))
)

if len(images) == 0:
    print("Aucune image trouvee !")
    raise SystemExit

image_path = images[0]

image = cv2.imread(image_path)

if image is None:
    print("Impossible de lire l'image !")
    raise SystemExit

print("\nImage utilisee :", image_path)


# =====================================
# 3. CORRIGER LA DISTORSION
# =====================================

height, width = image.shape[:2]

new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix,
    dist_coeffs,
    (width, height),
    1,
    (width, height)
)

undistorted = cv2.undistort(
    image,
    camera_matrix,
    dist_coeffs,
    None,
    new_camera_matrix
)


# =====================================
# 4. AFFICHER LES RESULTATS
# =====================================

comparison = np.hstack((image, undistorted))

cv2.imshow("Originale | Corrigee", comparison)

print("\nAppuie sur une touche pour fermer la fenetre.")

cv2.waitKey(0)
cv2.destroyAllWindows()


# =====================================
# 5. SAUVEGARDER L'IMAGE
# =====================================

output_folder = "01_Camera_Calibration/results"

os.makedirs(output_folder, exist_ok=True)

output_path = os.path.join(
    output_folder,
    "image_undistorted.jpg"
)

cv2.imwrite(output_path, undistorted)

print("\nImage corrigee sauvegardee :")
print(output_path)

print("\nVALIDATION TERMINEE !")
