import cv2
import numpy as np
from pathlib import Path


# ==========================================
# DIRECTORY SETTINGS
# ==========================================

DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("outputs/ground_truth")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# DISPLAY IMAGE WITH SUITABLE SIZE
# ==========================================

def resize_for_display(image, max_width=1200, max_height=750):

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=(
            cv2.INTER_AREA if scale < 1
            else cv2.INTER_LINEAR
        )
    )

    scale_x = new_width / width
    scale_y = new_height / height

    return resized, scale_x, scale_y


# ==========================================
# TWO-STAGE GROUND TRUTH ANNOTATION
# ==========================================

def annotate_plate(image):

    # Stage 1: Select approximate vehicle or plate region

    display, sx, sy = resize_for_display(image)

    roi = cv2.selectROI(
        "Stage 1 - Select Region Around Plate",
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    x, y, w, h = roi

    if w == 0 or h == 0:
        return None

    x1 = int(x / sx)
    y1 = int(y / sy)

    x2 = min(
        image.shape[1],
        int(np.ceil((x + w) / sx))
    )

    y2 = min(
        image.shape[0],
        int(np.ceil((y + h) / sy))
    )

    region = image[y1:y2, x1:x2]

    # Stage 2: Select precise plate boundary

    zoomed, sx, sy = resize_for_display(region)

    roi = cv2.selectROI(
        "Stage 2 - Select Exact Plate Boundary",
        zoomed,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    px, py, pw, ph = roi

    if pw == 0 or ph == 0:
        return None

    plate_x1 = x1 + px / sx
    plate_y1 = y1 + py / sy

    plate_x2 = x1 + (px + pw) / sx
    plate_y2 = y1 + (py + ph) / sy

    ground_truth = np.array([
        [plate_x1, plate_y1],
        [plate_x2, plate_y1],
        [plate_x2, plate_y2],
        [plate_x1, plate_y2]
    ], dtype=np.float32)

    return ground_truth


# ==========================================
# SAVE GROUND TRUTH PREVIEW
# ==========================================

def save_preview(image, ground_truth, image_name):

    preview = image.copy()

    cv2.drawContours(
        preview,
        [ground_truth.astype(np.int32)],
        -1,
        (255, 0, 0),
        4
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_name}_preview.png"),
        preview
    )


# ==========================================
# PROCESS DATASET
# ==========================================

def main():

    supported_formats = {
        ".jpg", ".jpeg", ".png", ".bmp"
    }

    image_files = sorted([
        path for path in DATASET_DIR.iterdir()
        if path.suffix.lower() in supported_formats
    ])

    for image_path in image_files:

        image_name = image_path.stem

        save_path = OUTPUT_DIR / f"{image_name}.npy"

        print("\nProcessing:", image_path.name)

        image = cv2.imread(str(image_path))

        if image is None:

            print("Failed to load image.")
            continue

        # Reuse corrected car05 ground truth

        if image_name == "car05" and not save_path.exists():

            existing_path = Path(
                "outputs/candidate_diagnostic/"
                "car05/ground_truth.npy"
            )

            if existing_path.exists():

                ground_truth = np.load(existing_path)

                if ground_truth.shape == (4, 2):

                    np.save(save_path, ground_truth)

                    save_preview(
                        image,
                        ground_truth,
                        image_name
                    )

                    print("Existing Ground Truth Imported.")
                    continue

        # Skip previously annotated images

        if save_path.exists():

            print("Ground Truth already exists. Skipped.")
            continue

        ground_truth = annotate_plate(image)

        if ground_truth is None:

            print("Annotation cancelled. Skipped.")
            continue

        np.save(save_path, ground_truth)

        save_preview(
            image,
            ground_truth,
            image_name
        )

        print("Ground Truth Saved.")

    print("\nAnnotation Process Completed.")


if __name__ == "__main__":

    main()