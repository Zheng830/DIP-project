# FEATURE EXTRACTION

import cv2
import numpy as np


NORMALIZED_WIDTH = 40
NORMALIZED_HEIGHT = 40

ZONE_ROWS = 4
ZONE_COLUMNS = 4


# Binary Character Preparation
def _prepare_binary_character(character_image):

    if character_image is None:
        raise ValueError("Character image cannot be None.")

    if not isinstance(character_image, np.ndarray):
        raise TypeError("Character image must be a NumPy array.")

    if character_image.size == 0:
        raise ValueError("Character image cannot be empty.")

    if character_image.ndim != 2:
        raise ValueError(
            "Character image must be a single-channel grayscale image."
        )

    if not np.issubdtype(character_image.dtype, np.number):
        raise TypeError("Character image must contain numeric pixel values.")

    if not np.isfinite(character_image).all():
        raise ValueError("Character image contains invalid pixel values.")

    binary_image = np.where(
        character_image > 0,
        255,
        0
    ).astype(np.uint8)

    if cv2.countNonZero(binary_image) == 0:
        raise ValueError("Character image contains no white foreground pixels.")

    return binary_image


# Foreground Cropping
def _crop_to_foreground(binary_image):

    points = cv2.findNonZero(binary_image)

    x, y, width, height = cv2.boundingRect(points)

    cropped_image = binary_image[
        y:y + height,
        x:x + width
    ]

    return cropped_image


# Enclosed Hole Count
def _count_enclosed_holes(binary_image):

    padded = cv2.copyMakeBorder(
        binary_image,
        top=1,
        bottom=1,
        left=1,
        right=1,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )

    background_mask = cv2.bitwise_not(padded)

    number_of_labels, _ = cv2.connectedComponents(
        background_mask,
        connectivity=8
    )

    hole_count = max(0, number_of_labels - 2)

    return int(hole_count)


# Zoning Features
def _calculate_zoning_features(normalized_image):

    zoning_features = []

    zone_height = NORMALIZED_HEIGHT // ZONE_ROWS
    zone_width = NORMALIZED_WIDTH // ZONE_COLUMNS

    for row in range(ZONE_ROWS):
        for column in range(ZONE_COLUMNS):

            y_start = row * zone_height
            y_end = y_start + zone_height

            x_start = column * zone_width
            x_end = x_start + zone_width

            zone = normalized_image[
                y_start:y_end,
                x_start:x_end
            ]

            white_pixels = cv2.countNonZero(zone)
            total_pixels = zone.size

            density = white_pixels / total_pixels

            zoning_features.append(float(density))

    return zoning_features


# Character Feature Extraction
def extract_character_features(character_image):

    binary_image = _prepare_binary_character(character_image)

    cropped_image = _crop_to_foreground(binary_image)

    height, width = cropped_image.shape

    aspect_ratio = width / height

    foreground_pixels = cv2.countNonZero(cropped_image)
    total_pixels = cropped_image.size

    foreground_density = foreground_pixels / total_pixels

    hole_count = _count_enclosed_holes(cropped_image)

    normalized_image = cv2.resize(
        cropped_image,
        (NORMALIZED_WIDTH, NORMALIZED_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )

    zoning_features = _calculate_zoning_features(normalized_image)

    feature_vector = [
        float(aspect_ratio),
        float(foreground_density),
        float(hole_count),
        *zoning_features
    ]

    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": float(aspect_ratio),
        "foreground_density": float(foreground_density),
        "hole_count": int(hole_count),
        "zoning_features": zoning_features,
        "feature_vector": feature_vector
    }


# Multiple Character Feature Extraction
def extract_features_from_characters(character_images):

    if not isinstance(character_images, (list, tuple)):
        raise TypeError(
            "character_images must be a list or tuple of character images."
        )

    results = []

    for index, character_image in enumerate(character_images):

        try:
            features = extract_character_features(character_image)

        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Unable to process character {index + 1}: {error}"
            ) from error

        results.append(features)

    return results
