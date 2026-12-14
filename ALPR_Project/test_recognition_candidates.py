import cv2
import numpy as np

from pathlib import Path
from time import perf_counter

from modules.recognition_search import (
    iter_recognition_candidates,
    generate_character_signature
)


# ==========================================
# TEST SETTINGS
# ==========================================

IMAGE_PATH = Path("dataset/car03.jpg")

OUTPUT_DIR = Path("outputs/evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PER_PAGE = 12


# ==========================================
# RESIZE IMAGE FOR DISPLAY
# ==========================================

def fit_image(image, width, height):

    if image.ndim == 2:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

    h, w = image.shape[:2]

    scale = min(width / w, height / h)

    resized = cv2.resize(
        image,
        (
            max(1, int(w * scale)),
            max(1, int(h * scale))
        ),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = np.full(
        (height, width, 3),
        255,
        dtype=np.uint8
    )

    rh, rw = resized.shape[:2]

    x = (width - rw) // 2
    y = (height - rh) // 2

    canvas[y:y + rh, x:x + rw] = resized

    return canvas


# ==========================================
# CHARACTER MONTAGE
# ==========================================

def create_character_montage(characters):

    if not characters:

        return np.full(
            (80, 400, 3),
            255,
            dtype=np.uint8
        )

    tiles = [
        fit_image(character, 45, 70)
        for character in characters
    ]

    montage = np.hstack(tiles)

    return fit_image(montage, 400, 80)


# ==========================================
# CREATE CANDIDATE DISPLAY
# ==========================================

def create_candidate_panel(result, index):

    panel = np.full(
        (320, 440, 3),
        245,
        dtype=np.uint8
    )

    plate = fit_image(
        result["plate_image"],
        400,
        90
    )

    binary = fit_image(
        result["binary_image"],
        400,
        70
    )

    characters = create_character_montage(
        result["characters"]
    )

    panel[30:120, 20:420] = plate
    panel[125:195, 20:420] = binary
    panel[200:280, 20:420] = characters

    title = (
        f"Candidate {index:04d} | "
        f"Score: {result['segmentation_score']:.2f} | "
        f"Chars: {result['character_count']}"
    )

    cv2.putText(
        panel,
        title,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

    method_text = (
        f"{result['threshold_method']} | "
        f"{result['threshold_parameters']}"
    )

    cv2.putText(
        panel,
        method_text,
        (10, 300),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

    cv2.rectangle(
        panel,
        (0, 0),
        (439, 319),
        (150, 150, 150),
        1
    )

    return panel


# ==========================================
# SAVE MONTAGE PAGES
# ==========================================

def save_montages(results):

    columns = 3
    rows = 4

    for start in range(
        0,
        len(results),
        RESULTS_PER_PAGE
    ):

        page_results = results[
            start:start + RESULTS_PER_PAGE
        ]

        canvas = np.full(
            (rows * 320, columns * 440, 3),
            255,
            dtype=np.uint8
        )

        for i, result in enumerate(page_results):

            panel = create_candidate_panel(
                result,
                start + i + 1
            )

            row = i // columns
            col = i % columns

            y = row * 320
            x = col * 440

            canvas[
                y:y + 320,
                x:x + 440
            ] = panel

        page_number = start // RESULTS_PER_PAGE + 1

        save_path = (
            OUTPUT_DIR
            / f"{IMAGE_PATH.stem}_candidates_page_{page_number:02d}.png"
        )

        cv2.imwrite(str(save_path), canvas)

        print("Saved:", save_path)


# ==========================================
# MAIN TEST
# ==========================================

def main():

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:

        raise ValueError("Failed to load image.")

    print("Testing:", IMAGE_PATH.name)

    start = perf_counter()

    results = list(
        iter_recognition_candidates(image)
    )

    elapsed = perf_counter() - start

    # Sort only for visualization.
    # No candidates are removed.

    results.sort(
        key=lambda r: r["segmentation_score"],
        reverse=True
    )

    signatures = {
        generate_character_signature(
            result["characters"]
        )
        for result in results
    }

    print("Total Results:", len(results))
    print("Unique Results:", len(signatures))
    print("Processing Time:", round(elapsed, 4))

    if not results:

        print("No valid segmentation results.")
        return

    save_montages(results)

    print("\nVisualization Completed.")


if __name__ == "__main__":

    main()