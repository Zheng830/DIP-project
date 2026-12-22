"""
Test feature extraction using the existing plate segmentation pipeline.

Usage:
    python test_feature_extraction.py "path_to_vehicle_image"

This test:
1. Loads a vehicle image.
2. Uses the existing project pipeline to find a plate candidate.
3. Takes the segmented character images.
4. Extracts and prints features for each character.

It does not perform character recognition.
"""

import sys
from pathlib import Path

import cv2

from modules.feature_extraction import extract_features_from_characters
from modules.recognition_search import iter_recognition_candidates


def main():
    if len(sys.argv) != 2:
        print("Please provide the path to a vehicle image.")
        print(
            'Example: python test_feature_extraction.py '
            '"C:\\Users\\User\\Pictures\\vehicle.jpg"'
        )
        return 1

    image_path = Path(sys.argv[1])

    if not image_path.is_file():
        print(f"Image file not found: {image_path}")
        return 1

    image = cv2.imread(str(image_path))

    if image is None:
        print("The image could not be opened by OpenCV.")
        print("Try using a JPG or PNG image.")
        return 1

    print(f"Image: {image_path.name}")
    print("Searching for a plate candidate. Please wait...")

    try:
        candidates = iter_recognition_candidates(image)

        best_candidate = max(
            candidates,
            key=lambda candidate: candidate["segmentation_score"],
            default=None
        )

    except Exception as error:
        print(f"Segmentation failed: {error}")
        return 1

    if best_candidate is None:
        print("No plate candidate with character regions was found.")
        print("Try a clear vehicle image with a visible number plate.")
        return 1

    character_images = best_candidate["characters"]

    print()
    print("Segmentation completed.")
    print(f"Character regions found: {len(character_images)}")
    print(
        "Segmentation score:",
        round(float(best_candidate["segmentation_score"]), 2)
    )

    try:
        feature_results = extract_features_from_characters(
            character_images
        )

    except (TypeError, ValueError) as error:
        print(f"Feature extraction failed: {error}")
        return 1

    print()
    print("FEATURE EXTRACTION RESULTS")
    print("-" * 45)

    for index, features in enumerate(feature_results, start=1):
        print(f"\nCharacter region {index}")
        print(f"  Width: {features['width']} pixels")
        print(f"  Height: {features['height']} pixels")
        print(
            "  Aspect ratio:",
            round(features["aspect_ratio"], 3)
        )
        print(
            "  Foreground density:",
            round(features["foreground_density"], 3)
        )
        print(f"  Enclosed holes: {features['hole_count']}")
        print(
            "  Zoning features:",
            [round(value, 3) for value in features["zoning_features"]]
        )
        print(
            "  Feature vector length:",
            len(features["feature_vector"])
        )

    print()
    print("Feature extraction completed.")
    print(
        "Note: These results describe the detected regions; "
        "they do not identify the characters."
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())