
import os
import sys
import subprocess

# ==================================
# CONFIGURATION DU PROJET
# ==================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODULES = {
    "1": {
        "name": "Camera Calibration - Corner Detection",
        "file": "01_Camera_Calibration/step3_corner_detection.py"
    },
    "2": {
        "name": "Vehicle Detection",
        "file": "02_Vehicle_Detection/step1_vehicle_detection.py"
    },
    "3": {
        "name": "Depth Estimation",
        "file": "03_Depth_Estimation/step1_distance_estimation.py"
    },
    "4": {
        "name": "Lane Detection",
        "file": "04_Lane_Detection/step1_lane_detection.py"
    },
    "5": {
        "name": "Lane Departure Warning",
        "file": "04_Lane_Detection/step4_ldw.py"
    },
    "6": {
        "name": "ACC Vehicle Detection",
        "file": "05_ACC_LDW/step1_acc_detection.py"
    },
    "7": {
        "name": "ACC Vehicle Tracking",
        "file": "05_ACC_LDW/step2_vehicle_tracking.py"
    },
    "8": {
        "name": "ACC Distance Estimation",
        "file": "05_ACC_LDW/step3_acc_distance.py"
    },
    "9": {
        "name": "ACC Warning System",
        "file": "05_ACC_LDW/step4_acc_warning.py"
    }
}


# ==================================
# MENU PRINCIPAL
# ==================================

def display_menu():

    print("\n" + "=" * 50)
    print("          ADAS PROJECT")
    print(" Advanced Driver Assistance Systems")
    print("=" * 50)

    for key, module in MODULES.items():
        print(f"{key}. {module['name']}")

    print("0. Quitter")
    print("=" * 50)


# ==================================
# EXECUTION D'UN MODULE
# ==================================

def run_module(module):

    script_path = os.path.join(
        BASE_DIR,
        module["file"]
    )

    if not os.path.isfile(script_path):
        print("\nErreur : fichier introuvable !")
        print(script_path)
        return

    print("\nLancement :", module["name"])
    print("-" * 50)

    try:
        subprocess.run(
            [sys.executable, script_path],
            cwd=BASE_DIR,
            check=False
        )

    except Exception as error:
        print("Erreur pendant l'execution :", error)

    print("\nRetour au menu principal.")


# ==================================
# PROGRAMME PRINCIPAL
# ==================================

def main():

    while True:

        display_menu()

        choice = input("\nChoisir un module (0-9) : ").strip()

        if choice == "0":
            print("\nFermeture du projet ADAS.")
            break

        elif choice in MODULES:
            run_module(MODULES[choice])

        else:
            print("\nChoix invalide. Reessaye.")


if __name__ == "__main__":
    main()
