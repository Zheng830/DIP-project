import cv2
from pathlib import Path
from time import perf_counter

from modules.automatic_pipeline import (
    automatic_enhancement_selection
)


# ==========================================
# PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"

OUTPUT_DIR = BASE_DIR / "outputs" / "multiple_image_testing_v3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD ALL TEST IMAGES
# ==========================================

supported_formats = [
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
]

image_paths = sorted([
    path for path in DATASET_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in supported_formats
])

print("Total Test Images:", len(image_paths))

candidate_found_count = 0
total_processing_time = 0
processed_count = 0


# ==========================================
# MULTIPLE IMAGE TESTING
# ==========================================

for image_path in image_paths:

    print("\n==========================================")
    print("Testing Image:", image_path.name)
    print("==========================================")

    image = cv2.imread(str(image_path))

    if image is None:

        print("Unable to load image.")
        continue

    start_time = perf_counter()

    best_result, ranked_results = (
        automatic_enhancement_selection(image)
    )

    processing_time = perf_counter() - start_time

    total_processing_time += processing_time
    processed_count += 1

    display_image = image.copy()

    if best_result is not None:

        candidate_found_count += 1

        best = best_result["segmentation"]

        profile = best_result["profile"]

        print("Status: Plate Candidate Found")

        print("Enhancement:", profile["name"])

        print("Characters:", best["character_count"])

        print("Quality Score:", best["quality_score"])

        print(
            "Canny:",
            best["low_threshold"],
            best["high_threshold"]
        )

        print(
            "Closing Kernel:",
            best["kernel_width"],
            best["kernel_height"]
        )

        print(
            "Thresholding:",
            best["threshold_result"]["method"]
        )

        print(
            "Parameters:",
            best["threshold_result"]["parameters"]
        )

        # Draw selected plate
        cv2.drawContours(
            display_image,
            [best["plate_candidate"]["box"]],
            -1,
            (0, 255, 0),
            4
        )

                # Save cropped license plate
        cv2.imwrite(
            str(
                OUTPUT_DIR /
                f"{image_path.name}_cropped.png"
            ),
            best["plate_image"]
        )

        # Save optimized binary plate
        cv2.imwrite(
            str(
                OUTPUT_DIR /
                f"{image_path.name}_binary.png"
            ),
            best["threshold_result"]["binary_image"]
        )

        # Create character montage
        character_tiles = []

        for character in best["threshold_result"]["characters"]:

            height, width = character.shape[:2]

            scale = min(80 / width, 100 / height)

            resized_character = cv2.resize(
                character,
                (
                    max(1, int(width * scale)),
                    max(1, int(height * scale))
                ),
                interpolation=cv2.INTER_NEAREST
            )

            tile = cv2.copyMakeBorder(
                resized_character,
                10,
                10,
                10,
                10,
                cv2.BORDER_CONSTANT,
                value=0
            )

            # Maintain equal tile heights
            tile = cv2.copyMakeBorder(
                tile,
                0,
                120 - tile.shape[0],
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=0
            )

            character_tiles.append(tile)

        if character_tiles:

            character_montage = cv2.hconcat(
                character_tiles
            )

            cv2.imwrite(
                str(
                    OUTPUT_DIR /
                    f"{image_path.name}_characters.png"
                ),
                character_montage
            )

    else:

        print("Status: No Valid Plate Candidate")

    # Save localization result
    cv2.imwrite(
        str(
            OUTPUT_DIR /
            f"{image_path.name}_localization.png"
        ),
        display_image
    )

    print(
        f"Processing Time: "
        f"{processing_time:.4f} seconds"
    )


# ==========================================
# TESTING SUMMARY
# ==========================================

print("\n==========================================")
print("MULTIPLE IMAGE TESTING SUMMARY")
print("==========================================")

print("Total Images:", len(image_paths))

print("Processed Images:", processed_count)

print("Candidates Found:", candidate_found_count)

print(
    "Candidates Not Found:",
    processed_count - candidate_found_count
)

print(
    f"Total Processing Time: "
    f"{total_processing_time:.4f} seconds"
)

if processed_count > 0:

    print(
        f"Average Processing Time: "
        f"{total_processing_time / processed_count:.4f} seconds"
    )

print("==========================================")