"""Make a short, silent sample locally. Run without arguments for a file picker."""

import argparse
import math
import shutil
import tempfile
from pathlib import Path

import cv2

LIMIT = 480_000_000
DEFAULT = Path(__file__).resolve().parents[1] / "outputs" / "ADAS-Sample.mp4"


def export(source, destination, start=0.0, seconds=8.0):
    """Preserve frame geometry. Refuse to replace an existing sample."""
    if not source.is_file():
        raise FileNotFoundError(f"Fichier introuvable — {source}")
    if destination.exists():
        raise FileExistsError(f"Le fichier existe déjà — {destination}")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Choisis un fichier de sortie .mp4")
    if not math.isfinite(start) or start < 0 or not 0 < seconds <= 30:
        raise ValueError(
            "Choisis un début positif ou nul et une durée positive de 30 secondes maximum."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "clip.mp4"
        capture = cv2.VideoCapture(str(source))
        writer = None
        count = 0
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Impossible de lire la vidéo ou sa fréquence.")
            if start and not capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000):
                raise ValueError("Impossible d'accéder au début demandé.")
            for _ in range(max(1, round(fps * seconds))):
                ok, frame = capture.read()
                if not ok:
                    break
                size = frame.shape[:2][::-1]
                if writer is None:
                    original = size
                    if any(d % 2 for d in size):
                        raise ValueError(
                            "Le codec MP4 exige deux dimensions paires. La vidéo reste intacte."
                        )
                    writer = cv2.VideoWriter(
                        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
                    )
                    if not writer.isOpened():
                        raise RuntimeError("Encodeur MP4 indisponible.")
                if original != size:
                    raise ValueError("Les dimensions changent pendant la vidéo.")
                writer.write(frame)
                count += 1
                if output.exists() and output.stat().st_size > LIMIT:
                    raise ValueError("Extrait trop volumineux. Réduis la durée avec --seconds 3.")
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if not count or not output.exists():
            raise ValueError("Aucune image lisible à cet instant.")
        if output.stat().st_size > LIMIT:
            raise ValueError("Extrait trop volumineux. Réduis la durée avec --seconds 3.")
        check = cv2.VideoCapture(str(output))
        try:
            ok, first = check.read()
            if not ok or first.shape[:2][::-1] != original:
                raise RuntimeError("Impossible de vérifier la vidéo générée.")
        finally:
            check.release()
        with output.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    target = args.output or DEFAULT
    if not args.output:
        i = 1
        while target.exists():
            target = DEFAULT.with_name(f"ADAS-Sample-{i}.mp4")
            i += 1
    gui = args.source is None
    if gui:
        from tkinter import Tk, filedialog, messagebox

        root = Tk()
        root.withdraw()
        chosen = filedialog.askopenfilename(
            title="Choisis une vidéo de test",
            filetypes=[("Vidéos", "*.mp4 *.avi *.mov *.mkv"), ("Tous les fichiers", "*.*")],
        )
        if not chosen:
            return
        args.source = Path(chosen)
    try:
        n = export(args.source, target, args.start, args.seconds)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        if gui:
            messagebox.showerror("Export impossible", str(exc))
            return
        parser.error(str(exc))
    message = (
        f"{n} images, sans audio.\n{target.resolve()}\nVérifie l'extrait avant de le partager."
    )
    if gui:
        messagebox.showinfo("Extrait enregistré sur ce PC", message)
    else:
        print(message)


if __name__ == "__main__":
    main()
