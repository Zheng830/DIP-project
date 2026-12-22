"""Extract labelled car plates from the Malaysian Car Plate Dataset.

The dataset is in YOLO segmentation format: each label line is
    class_id x1 y1 x2 y2 ... xn yn      (coordinates normalised to 0-1)
with class 0 = car and class 1 = car plate.

For every plate polygon this script writes a cropped plate image and one row
in a manifest CSV. The plate_text column is left empty; it must be filled in
by hand (the dataset does not contain plate text) before the recogniser can be
trained or evaluated on it.
"""

import csv
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "dataset" / "Malaysian Car Plate Dataset"
OUTPUT_ROOT = BASE_DIR / "outputs" / "malaysia_plates"

PLATE_CLASS_ID = 1
SPLITS = ("train", "valid")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def read_plate_polygons(label_path, width, height):
    polygons = []

    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) < 7 or int(values[0]) != PLATE_CLASS_ID:
            continue

        coordinates = np.array(values[1:], dtype=np.float32).reshape(-1, 2)
        coordinates[:, 0] *= width
        coordinates[:, 1] *= height
        polygons.append(coordinates)

    return polygons


def crop_polygon(image, polygon):
    x1, y1 = np.floor(polygon.min(axis=0)).astype(int)
    x2, y2 = np.ceil(polygon.max(axis=0)).astype(int)

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2].copy()


def main():

    rows = []

    for split in SPLITS:

        image_dir = DATASET_ROOT / split / "images"
        label_dir = DATASET_ROOT / split / "labels"
        crop_dir = OUTPUT_ROOT / split / "crops"
        crop_dir.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.suffix.lower() in IMAGE_SUFFIXES
        )

        skipped = 0

        for image_path in image_paths:

            label_path = label_dir / (image_path.stem + ".txt")

            if not label_path.exists():
                skipped += 1
                continue

            image = cv2.imdecode(
                np.fromfile(str(image_path), dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if image is None:
                skipped += 1
                continue

            height, width = image.shape[:2]

            polygons = read_plate_polygons(label_path, width, height)

            for index, polygon in enumerate(polygons, start=1):

                crop = crop_polygon(image, polygon)

                if crop is None:
                    continue

                crop_name = f"{image_path.stem}_plate{index}.png"
                crop_path = crop_dir / crop_name

                cv2.imencode(".png", crop)[1].tofile(str(crop_path))

                rows.append({
                    "split": split,
                    "source_image": image_path.name,
                    "crop": str(crop_path.relative_to(OUTPUT_ROOT)),
                    "plate_text": ""
                })

        print(f"{split}: {len(image_paths)} images, skipped {skipped}")

    manifest_path = OUTPUT_ROOT / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "source_image", "crop", "plate_text"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Plate crops written: {len(rows)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
