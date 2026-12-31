
import numpy as np

# Configuration du damier
chessboard_size = (9, 6)
square_size = 30.0  # millimetres

# Creation de la matrice des points 3D
objp = np.zeros(
    (chessboard_size[0] * chessboard_size[1], 3),
    np.float32
)

# Attribution des coordonnees X et Y
objp[:, :2] = np.mgrid[
    0:9,
    0:6
].T.reshape(-1, 2)

# Conversion en millimetres
objp *= square_size

# Affichage
print("Coordonnees 3D du damier :")
print(objp)
