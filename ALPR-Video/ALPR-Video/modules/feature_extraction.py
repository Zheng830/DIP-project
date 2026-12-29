"""
Feature extraction for segmented number-plate characters.

Input:
    Binary character images produced by image_segmentation.py.

    Expected convention:
        - White pixels (255) represent the character.
        - Black pixels (0) represent the background.

Output:
    Shape and region features that can later be passed to
    a pattern-recognition module.

Project: Automatic Licence Plate Recognition
Module: Feature Extraction
"""

import cv2
import numpy as np


# All characters are resized to this size before zoning.
NORMALIZED_WIDTH = 40
NORMALIZED_HEIGHT = 40

# Divide each normalized character into 4 rows and 4 columns.
ZONE_ROWS = 4
ZONE_COLUMNS = 4


def _prepare_binary_character(character_image):
    """
    Validate and prepare one segmented character image.

    The segmentation module is expected to supply a single-channel
    image with a white character on a black background.

    Returns:
        A binary uint8 image with pixel values of 0 or 255.
    """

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

    # Treat all positive values as foreground.
    # This also supports binary images containing 0 and 1.
    binary_image = np.where(
        character_image > 0,
        255,
        0
    ).astype(np.uint8)

    if cv2.countNonZero(binary_image) == 0:
        raise ValueError("Character image contains no white foreground pixels.")

    return binary_image


def _crop_to_foreground(binary_image):
    """
    Remove empty background around the character.

    Returns:
        Cropped binary character image.
    """

    points = cv2.findNonZero(binary_image)

    x, y, width, height = cv2.boundingRect(points)

    cropped_image = binary_image[
        y:y + height,
        x:x + width
    ]

    return cropped_image


def _count_enclosed_holes(binary_image):
    """
    Count enclosed background regions inside a character.

    The image is padded with black pixels so the outside background
    can be distinguished from enclosed black regions.
    """

    padded = cv2.copyMakeBorder(
        binary_image,
        top=1,
        bottom=1,
        left=1,
        right=1,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )

    # Background becomes white, foreground becomes black.
    background_mask = cv2.bitwise_not(padded)

    number_of_labels, _ = cv2.connectedComponents(
        background_mask,
        connectivity=8
    )

    # connectedComponents counts:
    # 1. Label 0: the black pixels.
    # 2. One white component for the outside background.
    # Any remaining white components are enclosed holes.
    hole_count = max(0, number_of_labels - 2)

    return int(hole_count)


def _calculate_zoning_features(normalized_image):
    """
    Divide the normalized character into a 4 x 4 grid.

    Each zone produces a value from 0 to 1:
        0 = no white pixels in the zone
        1 = every pixel in the zone is white

    Returns:
        A list of 16 feature values, ordered row by row.
    """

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


def extract_character_features(character_image):
    """
    Extract features from one segmented character.

    Args:
        character_image:
            A single-channel NumPy image with white foreground
            and black background.

    Returns:
        A dictionary containing:
            - width
            - height
            - aspect_ratio
            - foreground_density
            - hole_count
            - zoning_features
            - feature_vector

    The feature_vector contains 19 values:
        1 aspect ratio
        1 foreground density
        1 hole count
        16 zoning features
    """

    binary_image = _prepare_binary_character(character_image)

    cropped_image = _crop_to_foreground(binary_image)

    height, width = cropped_image.shape

    aspect_ratio = width / height

    foreground_pixels = cv2.countNonZero(cropped_image)
    total_pixels = cropped_image.size

    foreground_density = foreground_pixels / total_pixels

    hole_count = _count_enclosed_holes(cropped_image)

    # Nearest-neighbour resizing preserves the binary pixel values.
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


def extract_features_from_characters(character_images):
    """
    Extract features from a list of segmented character images.

    Args:
        character_images:
            A list or tuple of single-channel NumPy images.

    Returns:
        A list of dictionaries in the same order as the input images.

    Example:
        features = extract_features_from_characters(characters)

        first_character_features = features[0]["feature_vector"]
    """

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
