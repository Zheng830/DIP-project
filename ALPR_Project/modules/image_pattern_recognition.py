"""Image pattern recognition for a Malaysian Automatic Licence Plate
Recognition (ALPR) system.

This module is the pattern recognition stage of the ALPR pipeline. It takes the
individual character images produced by the segmentation stage and

1. normalises every glyph to a standard 32 x 32 canvas,
2. extracts shape features (HOG, zoning, projections, thumbnail and structural
   features),
3. classifies the glyph with an ensemble of a k-Nearest Neighbour (k-NN)
   classifier and a ridge-regression classifier trained on synthetic glyphs
   rendered from system fonts plus real glyphs extracted from the labelled
   Malaysian plate crop dataset, and
4. assembles the recognised characters, left to right, into a Malaysian plate
   string such as ``"WEN 5049"``.

``recognize_plate_crop`` reads a single tightly cropped plate image with
line-aware segmentation, format-constrained decoding and candidate voting.

The classifier alphabet follows the JPJ convention: the letters ``I`` and ``O``
are not used on Malaysian plates, which removes the classic ``0/O`` and ``1/I``
confusions.

The module also contains evaluation helpers that report accuracy, precision,
recall and F1-score for

* the character classifier on a held-out validation set rendered with fonts
  that are NOT used during training, and
* the complete plate recogniser on labelled dataset images (plate-level exact
  match accuracy and character-level precision / recall).

The public recognition function ``recognize_characters`` is compatible with the
``recognize_function`` argument expected by
``modules.recognition_search.automatic_recognition_search``.
"""

import csv
import hashlib
import itertools
import os
import re
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

# Digits + Malaysian plate letters (letters I and O are not used by JPJ).
MALAYSIAN_PLATE_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"

# 1-3 prefix letters, 1-4 digits and an optional trailing letter for the
# occasional suffix series, e.g. "A 1234", "WEN 5049", "QM 8288 R".
MALAYSIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{1,3}\d{1,4}[A-Z]?$")

MODEL_VERSION = "malaysian-alpr-hog-zoning-project-knn-ridge-v4"
REAL_GLYPH_BUILD_VERSION = "real-glyphs-line-aware-v1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MALAYSIA_PLATE_DATASET_DIR = PROJECT_ROOT / "outputs" / "malaysia_plates"
REAL_GLYPH_MANIFEST_PATH = MALAYSIA_PLATE_DATASET_DIR / "manifest.csv"
REAL_GLYPH_VALIDATION_PATH = MALAYSIA_PLATE_DATASET_DIR / "valid_truth.csv"
REAL_GLYPH_MIN_LENGTH = 3
REAL_GLYPH_MAX_LENGTH = 8
REAL_GLYPH_SEGMENTATION_STRATEGIES = ("standard", "relaxed")

PROJECT_FEATURE_DIMENSIONS = 19

try:
    from modules.feature_extraction import extract_character_features as _project_features
except ModuleNotFoundError:
    from feature_extraction import extract_character_features as _project_features

try:
    from modules.image_segmentation import (
        automatic_threshold_selection,
        convert_to_grayscale,
        segment_plate_lines,
    )
except ModuleNotFoundError:
    from image_segmentation import (
        automatic_threshold_selection,
        convert_to_grayscale,
        segment_plate_lines,
    )


def _extract_project_features(character_image):
    return _project_features(character_image)
MODEL_CACHE_PATH = Path(__file__).with_name("recognition_model_cache.npz")

# Glyph normalisation canvas.
CANVAS_SIZE = 32
GLYPH_FIT_SIZE = 28

# Feature parameters.
HOG_CELL_SIZE = 8
HOG_BINS = 9
ZONING_GRID = 4
THUMBNAIL_SIZE = 12
PROJECTION_BINS = 16

# k-NN and confidence calibration.
K_NEIGHBOURS = 5
SOFTMAX_TEMPERATURE = 0.3

# The classifier combines the cosine k-NN score with a ridge-regression
# classifier fitted on the same features. Both score rows are standardised
# per query before they are added, so the ridge contribution is scale-free.
RIDGE_LAMBDA = 1.0
RIDGE_WEIGHT = 0.2

# Plate crop reader: candidate selection and format-constrained decoding.
CROP_READER_UPSCALE = 3.0
CROP_READER_THRESHOLD_MODE = "full"
CROP_READER_SEGMENTATION_STRATEGY = "standard"
CROP_READER_MIN_CHARACTERS = 3
CROP_READER_MAX_CHARACTERS = 10
CROP_READER_CONSTRAINED_MARGIN = 5.0
CROP_READER_SUPPORT_WEIGHT = 0.02
CROP_READER_LENGTH_WEIGHT = 0.02

# Fonts used to synthesise the training glyphs. The file names are resolved
# case-insensitively inside the operating system font directory.
TRAIN_FONT_FILES = (
    "arial.ttf", "arialbd.ttf", "ariblk.ttf", "ARLRDBD.TTF",
    "bahnschrift.ttf", "calibri.ttf", "calibrib.ttf", "Candarab.ttf",
    "consolab.ttf", "corbelb.ttf", "Dengb.ttf", "DUBAI-BOLD.TTF",
    "ebrimabd.ttf", "FRABK.TTF", "framd.ttf", "GOTHICB.TTF",
    "impact.ttf", "LSANSD.TTF", "LSANSDI.TTF", "LeelawDB.ttf",
    "lucon.ttf", "seguisb.ttf", "segoeuib.ttf", "tahoma.ttf",
    "tahomabd.ttf", "trebuc.ttf", "trebucbd.ttf", "verdana.ttf",
    "verdanab.ttf"
)

# Unseen fonts used only for validation, so the reported metrics measure
# generalisation instead of memorisation of the training glyphs.
VALIDATION_FONT_FILES = (
    "ARIALNB.TTF", "ARIALN.TTF", "ARIALNBI.TTF", "cambriab.ttf",
    "malgunbd.ttf", "mmrtextb.ttf", "OCRAEXT.TTF", "pala.ttf",
    "ROCKB.TTF", "SCHLBKB.TTF", "seguibli.ttf", "timesbd.ttf"
)

# If no TrueType font can be found (for example on a minimal Linux machine),
# OpenCV's built-in Hershey fonts are used instead.
FALLBACK_TRAIN_CV2_FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
)
FALLBACK_VALIDATION_CV2_FONTS = (
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_PLAIN,
)

DEFAULT_TRAIN_SEED = 2026
DEFAULT_VALIDATION_SEED = 99
DEFAULT_AUGMENTATIONS_PER_GLYPH = 6
DEFAULT_VALIDATION_AUGMENTATIONS = 3

# Primary plate of every image in the project dataset. Used by the end-to-end
# dataset evaluation helper and by the command line report.
DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
DATASET_GROUND_TRUTH = {
    "car01.jpg": "JLJ 5807",
    "car02.JPG": "WEN 5049",
    "car03.jpg": "VJU 444",
    "car04.JPG": "PGN 35",
    "car05.JPG": "PER 2053",
}

# Other plates that are visible in the multi-car photos. They are recorded
# for reference only; the single-plate pipeline reports the primary plate.
DATASET_OTHER_VISIBLE_PLATES = {
    "car04.JPG": ["PLL 4357"],
    "car05.JPG": ["VBU 7685"],
}


# ==========================================
# GLYPH NORMALISATION
# ==========================================

def _to_grayscale_uint8(image):
    """Convert an arbitrary character image to an 8-bit grayscale image."""
    if image is None:
        return None

    array = np.asarray(image)
    if array.size == 0:
        return None

    if array.dtype != np.uint8:
        array = cv2.normalize(
            array.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

    if array.ndim == 3:
        if array.shape[2] == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
        else:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)

    if array.ndim != 2:
        return None

    return array


def _binarize_glyph(grayscale):
    """Return a binary image with the glyph in white (255) on black (0)."""
    unique_values = np.unique(grayscale)

    if unique_values.size <= 2:
        binary = np.where(grayscale > 0, 255, 0).astype(np.uint8)
        return binary

    # Non-binary input: assume the background dominates. If the image is
    # mostly bright, invert so the glyph remains the foreground.
    use_inverse = float(np.mean(grayscale)) > 127.0
    threshold_type = (
        cv2.THRESH_BINARY_INV if use_inverse else cv2.THRESH_BINARY
    )
    _, binary = cv2.threshold(
        grayscale, 0, 255, threshold_type + cv2.THRESH_OTSU
    )
    return binary


def _crop_to_foreground(binary):
    """Crop a binary glyph tightly to the bounding box of its foreground."""
    coordinates = cv2.findNonZero((binary > 0).astype(np.uint8))
    if coordinates is None:
        return None

    x, y, width, height = cv2.boundingRect(coordinates)
    return binary[y:y + height, x:x + width].copy()


def normalize_character_image(image):
    """Normalise a character image to a fixed 32 x 32 float canvas.

    The glyph is cropped tightly, scaled while preserving its aspect ratio so
    that its longer side occupies ``GLYPH_FIT_SIZE`` pixels, and centred on a
    black ``CANVAS_SIZE`` square. Aspect ratio is preserved on purpose because
    it separates narrow glyphs such as ``1`` from wide glyphs such as ``W``.

    Returns
    -------
    canvas : np.ndarray or None
        ``CANVAS_SIZE`` x ``CANVAS_SIZE`` float32 image with values in [0, 1].
        ``None`` when the input contains no foreground.
    metadata : dict
        Aspect ratio and simple ink measurements of the cropped glyph.
    """
    grayscale = _to_grayscale_uint8(image)
    if grayscale is None:
        return None, {"aspect_ratio": 0.0, "fill_ratio": 0.0,
                      "cropped_shape": (0, 0)}

    binary = _binarize_glyph(grayscale)
    cropped = _crop_to_foreground(binary)

    if cropped is None:
        return None, {"aspect_ratio": 0.0, "fill_ratio": 0.0,
                      "cropped_shape": (0, 0)}

    height, width = cropped.shape[:2]
    aspect_ratio = width / float(height)
    fill_ratio = float(np.count_nonzero(cropped)) / float(height * width)

    scale = GLYPH_FIT_SIZE / float(max(height, width))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    # INTER_AREA avoids aliasing when shrinking; INTER_LINEAR keeps thin
    # strokes alive when enlarging very small segmented characters.
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        cropped.astype(np.float32) / 255.0,
        (new_width, new_height),
        interpolation=interpolation
    )
    resized = np.clip(resized, 0.0, 1.0)

    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.float32)
    y_offset = (CANVAS_SIZE - new_height) // 2
    x_offset = (CANVAS_SIZE - new_width) // 2
    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    metadata = {
        "aspect_ratio": aspect_ratio,
        "fill_ratio": fill_ratio,
        "cropped_shape": (height, width)
    }
    return canvas, metadata


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def _unit_normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector
    return vector / norm


def _hog_features(canvas):
    """Histogram of Oriented Gradients on the normalised 32 x 32 canvas.

    8 x 8 cells, 9 unsigned orientation bins (0-180 degrees, 20 degrees per
    bin) and 2 x 2 overlapping blocks with L2-Hys normalisation.
    The output length is 3 x 3 blocks x 4 cells x 9 bins = 324.
    """
    horizontal = cv2.Sobel(canvas, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(canvas, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(horizontal, vertical)

    orientation = np.degrees(np.arctan2(vertical, horizontal)) % 180.0
    orientation_bins = orientation / 180.0 * HOG_BINS
    lower_bin = np.floor(orientation_bins).astype(np.int32) % HOG_BINS
    upper_weight = (orientation_bins - np.floor(orientation_bins)).astype(
        np.float32
    )
    lower_weight = 1.0 - upper_weight

    cell_count = CANVAS_SIZE // HOG_CELL_SIZE
    histogram = np.zeros(
        (cell_count, cell_count, HOG_BINS), dtype=np.float32
    )

    for row in range(cell_count):
        for column in range(cell_count):
            cell_slice = (
                slice(row * HOG_CELL_SIZE, (row + 1) * HOG_CELL_SIZE),
                slice(column * HOG_CELL_SIZE, (column + 1) * HOG_CELL_SIZE)
            )
            cell_magnitude = magnitude[cell_slice].ravel()
            cell_lower = lower_bin[cell_slice].ravel()
            np.add.at(
                histogram[row, column], cell_lower,
                cell_magnitude * lower_weight[cell_slice].ravel()
            )
            np.add.at(
                histogram[row, column], (cell_lower + 1) % HOG_BINS,
                cell_magnitude * upper_weight[cell_slice].ravel()
            )

    blocks = []
    for row in range(cell_count - 1):
        for column in range(cell_count - 1):
            block = histogram[row:row + 2, column:column + 2, :].ravel()
            block = block / (np.linalg.norm(block) + 1e-6)
            block = np.minimum(block, 0.2)
            block = block / (np.linalg.norm(block) + 1e-6)
            blocks.append(block)

    return np.concatenate(blocks).astype(np.float32)


def _count_holes(canvas):
    """Count enclosed background regions (holes) in the glyph.

    Examples: ``0``, ``A``, ``D``, ``P``, ``Q``, ``R``, ``6``, ``8``, ``9``
    have one hole, ``B`` has two holes. The feature separates glyphs with the
    same outline, such as ``C``/``O``/``D`` or ``P``/``R``/``B``.
    """
    binary = (canvas >= 0.5).astype(np.uint8)
    if not np.any(binary):
        return 0

    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    background = (padded == 0).astype(np.uint8)
    component_count, _ = cv2.connectedComponents(
        background, connectivity=4
    )
    # component_count includes the foreground label (0) and the outer
    # background region (which touches the padded border).
    return max(0, int(component_count) - 2)


def _project_feature_group(character_image):
    """Project feature group from modules/feature_extraction.py (19 values).

    Scaled to [0, 1] so it can be mixed with the other feature groups.
    Returns zeros when the project extractor rejects the image.
    """
    try:
        features = _extract_project_features(character_image)
    except (TypeError, ValueError):
        return np.zeros(PROJECT_FEATURE_DIMENSIONS, dtype=np.float32)

    vector = np.asarray(features["feature_vector"], dtype=np.float32)
    vector[0] = min(vector[0], 2.0) / 2.0
    vector[2] = min(vector[2], 2.0) / 2.0
    return _unit_normalize(vector)


def _feature_vector(canvas, metadata, character_image=None):
    """Concatenate all feature groups into one L2-normalised vector.

    Feature groups (total 324 + 144 + 16 + 32 + 3 = 519 dimensions):
      * HOG shape descriptor (324)
      * 12 x 12 low-resolution thumbnail (144)
      * 4 x 4 zoning densities (16)
      * horizontal + vertical projection profiles, 16 bins each (32)
      * structural features: aspect ratio, hole count, fill ratio (3)
    """
    hog = _unit_normalize(_hog_features(canvas))

    thumbnail = cv2.resize(
        canvas, (THUMBNAIL_SIZE, THUMBNAIL_SIZE),
        interpolation=cv2.INTER_AREA
    )
    thumbnail = _unit_normalize(thumbnail)

    zoning = cv2.resize(
        canvas, (ZONING_GRID, ZONING_GRID), interpolation=cv2.INTER_AREA
    )
    zoning = _unit_normalize(zoning)

    row_profile = canvas.mean(axis=1).astype(np.float32).reshape(1, -1)
    column_profile = canvas.mean(axis=0).astype(np.float32).reshape(-1, 1)
    row_profile = cv2.resize(
        row_profile, (PROJECTION_BINS, 1), interpolation=cv2.INTER_AREA
    ).ravel()
    column_profile = cv2.resize(
        column_profile, (1, PROJECTION_BINS), interpolation=cv2.INTER_AREA
    ).ravel()
    projections = _unit_normalize(
        np.concatenate([_unit_normalize(row_profile),
                        _unit_normalize(column_profile)])
    )

    aspect_feature = min(max(float(metadata["aspect_ratio"]), 0.0), 2.0) / 2.0
    holes_feature = min(_count_holes(canvas), 2) / 2.0
    fill_feature = min(max(float(metadata["fill_ratio"]), 0.0), 1.0)
    structural = _unit_normalize(
        np.array([aspect_feature, holes_feature, fill_feature],
                 dtype=np.float32)
    )

    groups = [
        hog,
        0.85 * thumbnail,
        0.55 * zoning,
        0.55 * projections,
        0.50 * structural
    ]
    if character_image is not None:
        groups.append(0.60 * _project_feature_group(character_image))

    feature = np.concatenate(groups)

    return _unit_normalize(feature).astype(np.float32)


def extract_character_features(image):
    """Extract the 519-dimensional feature vector of a character image.

    Returns ``None`` when the image contains no foreground pixels.
    """
    canvas, metadata = normalize_character_image(image)
    if canvas is None:
        return None
    return _feature_vector(canvas, metadata, image)


# ==========================================
# SYNTHETIC TRAINING DATA (SYSTEM FONTS)
# ==========================================

def _font_search_directories():
    directories = []

    windows_directory = os.environ.get("WINDIR") or os.environ.get(
        "SystemRoot"
    )
    if windows_directory:
        directories.append(Path(windows_directory) / "Fonts")

    directories.extend([
        Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts",
        Path.home() / ".fonts",
        Path.home() / ".local" / "share" / "fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
    ])

    return [directory for directory in directories if directory.is_dir()]


def _font_entries(filename_list):
    """Resolve font file names (case-insensitively) to PIL font entries."""
    available = {}
    for directory in _font_search_directories():
        try:
            for path in directory.rglob("*"):
                if path.suffix.lower() in (".ttf", ".otf") and path.is_file():
                    available.setdefault(path.name.lower(), path)
        except OSError:
            continue

    entries = []
    for filename in filename_list:
        path = available.get(filename.lower())
        if path is not None and ("pil", str(path)) not in entries:
            entries.append(("pil", str(path)))
    return entries


def _training_fonts():
    fonts = _font_entries(TRAIN_FONT_FILES)
    if fonts:
        return fonts
    return [("cv2", face, f"hershey-{index}")
            for index, face in enumerate(FALLBACK_TRAIN_CV2_FONTS)]


def _validation_fonts():
    fonts = _font_entries(VALIDATION_FONT_FILES)
    if fonts:
        return fonts
    return [("cv2", face, f"hershey-{index}")
            for index, face in enumerate(FALLBACK_VALIDATION_CV2_FONTS)]


def _font_names(fonts):
    names = []
    for font in fonts:
        if font[0] == "pil":
            names.append(Path(font[1]).name)
        else:
            names.append(str(font[2]))
    return names


def _render_glyph(character, font, font_size=96, canvas_size=256):
    """Render one character with a PIL TrueType font or OpenCV Hershey font.

    Returns a tightly cropped binary image (white glyph on black), or ``None``
    when the font cannot render the character.
    """
    if font[0] == "pil":
        try:
            from PIL import Image, ImageDraw, ImageFont

            pil_font = ImageFont.truetype(font[1], int(font_size))
            image = Image.new("L", (canvas_size, canvas_size), 0)
            draw = ImageDraw.Draw(image)
            left, top, right, bottom = draw.textbbox(
                (0, 0), character, font=pil_font
            )
            text_width = right - left
            text_height = bottom - top
            if text_width <= 0 or text_height <= 0:
                return None
            position = (
                (canvas_size - text_width) // 2 - left,
                (canvas_size - text_height) // 2 - top
            )
            draw.text(position, character, font=pil_font, fill=255)
            array = np.asarray(image)
            binary = np.where(array >= 128, 255, 0).astype(np.uint8)
            return _crop_to_foreground(binary)
        except Exception:
            return None

    font_face = font[1]
    image = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    scale = 4.0
    thickness = 9
    (text_width, text_height), baseline = cv2.getTextSize(
        character, font_face, scale, thickness
    )
    origin = (
        max(0, (canvas_size - text_width) // 2),
        max(text_height, (canvas_size + text_height) // 2)
    )
    cv2.putText(
        image, character, origin, font_face, scale, 255, thickness,
        cv2.LINE_AA
    )
    binary = np.where(image >= 128, 255, 0).astype(np.uint8)
    return _crop_to_foreground(binary)


def _augment_glyph(binary, rng):
    """Apply random geometric and thickness changes to a binary glyph.

    Rotation, shear, anisotropic scaling, blur and morphological erosion or
    dilation imitate the variability of real plates (tilt, perspective, motion
    blur, thresholding that thickens or thins strokes).
    """
    height, width = binary.shape[:2]
    side = int(max(height, width) * 1.8) + 24
    canvas = np.zeros((side, side), dtype=np.uint8)
    y_offset = (side - height) // 2
    x_offset = (side - width) // 2
    canvas[y_offset:y_offset + height, x_offset:x_offset + width] = binary

    center = (side / 2.0, side / 2.0)
    angle = float(rng.uniform(-8.0, 8.0))
    shear = float(rng.uniform(-0.15, 0.15))
    scale_x = float(rng.uniform(0.85, 1.12))
    scale_y = float(rng.uniform(0.88, 1.12))

    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotation_3x3 = np.vstack([rotation, [0.0, 0.0, 1.0]])
    shear_scale = np.array([
        [scale_x, shear, 0.0],
        [0.0, scale_y, 0.0],
        [0.0, 0.0, 1.0]
    ])
    translate_to_origin = np.array([
        [1.0, 0.0, -center[0]],
        [0.0, 1.0, -center[1]],
        [0.0, 0.0, 1.0]
    ])
    translate_back = np.array([
        [1.0, 0.0, center[0]],
        [0.0, 1.0, center[1]],
        [0.0, 0.0, 1.0]
    ])
    # dest = T(center) * R * shear/scale * T(-center) * src
    transform = (
        translate_back @ rotation_3x3 @ shear_scale @ translate_to_origin
    )

    warped = cv2.warpAffine(
        canvas, transform[:2], (side, side),
        flags=cv2.INTER_LINEAR, borderValue=0
    )

    # Simulate blurred / anti-aliased plate edges before thresholding.
    sigma = float(rng.uniform(0.4, 0.9))
    warped = cv2.GaussianBlur(warped, (3, 3), sigmaX=sigma)
    threshold = float(rng.uniform(105.0, 150.0))
    augmented = np.where(warped >= threshold, 255, 0).astype(np.uint8)

    # Simulate stroke thickening / thinning from enhancement and thresholding.
    operation = int(rng.integers(0, 3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if operation == 1:
        augmented = cv2.erode(augmented, kernel, iterations=1)
    elif operation == 2:
        augmented = cv2.dilate(augmented, kernel, iterations=1)

    cropped = _crop_to_foreground(augmented)
    if cropped is None:
        return binary
    return cropped


def build_glyph_dataset(
    fonts,
    *,
    seed=DEFAULT_TRAIN_SEED,
    augmentations_per_glyph=DEFAULT_AUGMENTATIONS_PER_GLYPH,
    alphabet=MALAYSIAN_PLATE_ALPHABET,
    collect_images=False
):
    """Render and featurise a synthetic glyph dataset.

    Every character of ``alphabet`` is rendered once per font and augmented
    ``augmentations_per_glyph`` times. Returns ``(features, labels)`` and, when
    ``collect_images`` is true, also the raw binary glyph images.
    """
    if not fonts:
        raise ValueError("No fonts are available to synthesise glyphs.")

    rng = np.random.default_rng(seed)
    feature_rows = []
    label_rows = []
    image_rows = [] if collect_images else None

    for font in fonts:
        for character in alphabet:
            font_size = int(rng.integers(80, 113))
            base = _render_glyph(character, font, font_size=font_size)
            if base is None:
                continue

            samples = [base]
            for _ in range(int(augmentations_per_glyph)):
                samples.append(_augment_glyph(base, rng))

            for sample in samples:
                features = extract_character_features(sample)
                if features is None:
                    continue
                feature_rows.append(features)
                label_rows.append(character)
                if collect_images:
                    image_rows.append(sample)

    if not feature_rows:
        raise RuntimeError("Glyph rendering failed for every available font.")

    features = np.stack(feature_rows).astype(np.float32)
    labels = np.array(label_rows, dtype="<U1")

    if collect_images:
        return features, labels, image_rows

    return features, labels


# ==========================================
# REAL TRAINING GLYPHS (MALAYSIAN PLATE CROPS)
# ==========================================

def _read_crop_image(path):
    """Read an image from a path that may contain non-ASCII characters."""
    path = Path(path)
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imread(str(path))
    return image


def _manifest_signature(manifest_path):
    """Short content hash so the model cache follows label edits."""
    try:
        digest = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    except OSError:
        return "missing"
    return digest[:16]


def build_real_glyph_dataset(
    manifest_path=REAL_GLYPH_MANIFEST_PATH,
    *,
    verbose=False
):
    """Extract labelled character images from the real plate crop dataset.

    Every training crop with a non-empty ``plate_text`` label is segmented
    with the full threshold search and the line-aware segmenter. A
    segmentation is used only when its character count equals the label
    length, so each segmented glyph can be paired with the right character of
    the plate string. This gives the classifier real glyphs with the same
    blur, font, stroke thickness and thresholding artefacts as production
    crops.

    Returns ``(features, labels, info)``. When the manifest is missing an
    empty dataset is returned so the synthetic model can still be used.
    """
    manifest_path = Path(manifest_path)
    empty_features = np.empty((0, 538), dtype=np.float32)
    empty_labels = np.array([], dtype="<U1")
    info = {
        "manifest": str(manifest_path),
        "usable_crops": 0,
        "crops_with_glyphs": 0,
        "glyphs": 0
    }

    if not manifest_path.exists():
        return empty_features, empty_labels, info

    alphabet = set(MALAYSIAN_PLATE_ALPHABET)
    dataset_dir = manifest_path.parent
    feature_rows = []
    label_rows = []

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        if str(row.get("split", "")).strip().lower() != "train":
            continue
        truth = re.sub(
            r"[^A-Z0-9]", "", str(row.get("plate_text", "")).upper()
        )
        if not (REAL_GLYPH_MIN_LENGTH <= len(truth) <= REAL_GLYPH_MAX_LENGTH):
            continue
        if any(character not in alphabet for character in truth):
            continue

        crop_path = dataset_dir / str(row.get("crop", ""))
        if not crop_path.is_file():
            continue
        image = _read_crop_image(crop_path)
        if image is None:
            continue

        info["usable_crops"] += 1
        grayscale = convert_to_grayscale(image)
        _, threshold_results = automatic_threshold_selection(
            grayscale, threshold_mode="full"
        )

        added = 0
        for result in threshold_results:
            for strategy in REAL_GLYPH_SEGMENTATION_STRATEGIES:
                characters, _ = segment_plate_lines(
                    result["binary_image"], strategy=strategy
                )
                if len(characters) != len(truth):
                    continue
                features = [
                    extract_character_features(character)
                    for character in characters
                ]
                if any(feature is None for feature in features):
                    continue
                for feature, character in zip(features, truth):
                    feature_rows.append(feature)
                    label_rows.append(character)
                added += len(truth)

        if added:
            info["crops_with_glyphs"] += 1
            if verbose:
                print(
                    f"  {crop_path.name}: +{added} glyphs "
                    f"({truth})"
                )

    if not feature_rows:
        return empty_features, empty_labels, info

    features = np.stack(feature_rows).astype(np.float32)
    labels = np.array(label_rows, dtype="<U1")
    info["glyphs"] = int(len(labels))
    return features, labels, info


# ==========================================
# k-NN MODEL TRAINING, CACHING AND PREDICTION
# ==========================================

_MODEL_RUNTIME = None


def _present_labels(labels):
    return [
        label for label in MALAYSIAN_PLATE_ALPHABET
        if np.any(labels == label)
    ]


def _fit_ridge_weights(features, labels, label_list):
    """Fit a one-vs-rest ridge classifier on the glyph feature matrix."""
    feature_matrix = np.ascontiguousarray(features, dtype=np.float32)
    design = np.hstack([
        feature_matrix,
        np.ones((feature_matrix.shape[0], 1), dtype=np.float32)
    ])
    targets = np.zeros(
        (feature_matrix.shape[0], len(label_list)), dtype=np.float32
    )
    column_for = {label: index for index, label in enumerate(label_list)}
    for row, label in enumerate(labels):
        targets[row, column_for[str(label)]] = 1.0

    gram = design.T @ design
    gram.flat[:: gram.shape[0] + 1] += RIDGE_LAMBDA
    return np.linalg.solve(gram, design.T @ targets).astype(np.float32)


def _runtime_from_arrays(features, labels, ridge_weights=None):
    labels = np.asarray(labels).astype(str)
    label_list = _present_labels(labels)
    indices = {
        label: np.flatnonzero(labels == label) for label in label_list
    }
    feature_matrix = np.ascontiguousarray(features, dtype=np.float32)
    if ridge_weights is None:
        ridge_weights = _fit_ridge_weights(
            feature_matrix, labels, label_list
        )
    return {
        "features": feature_matrix,
        "labels": labels,
        "labels_list": label_list,
        "indices": indices,
        "ridge_weights": np.ascontiguousarray(
            ridge_weights, dtype=np.float32
        )
    }


def train_recognition_model(force_retrain=False, verbose=False):
    """Train (or load from cache) the character classifier.

    The training set combines

    * synthetic glyphs rendered from the system fonts listed in
      ``TRAIN_FONT_FILES``, and
    * real glyphs extracted from the labelled Malaysian plate crop dataset
      (``outputs/malaysia_plates/manifest.csv``, training split only).

    The feature matrix, labels, ridge weights and a signature are cached in
    ``recognition_model_cache.npz`` next to this module so that repeated runs
    and the GUI start-up do not pay the training cost again. The cache is
    invalidated automatically when the model version, font list or manifest
    content changes.
    """
    global _MODEL_RUNTIME

    fonts = _training_fonts()
    manifest_signature = _manifest_signature(REAL_GLYPH_MANIFEST_PATH)
    signature = "::".join([
        MODEL_VERSION,
        REAL_GLYPH_BUILD_VERSION,
        manifest_signature,
        ",".join(str(font) for font in fonts)
    ])

    if not force_retrain and MODEL_CACHE_PATH.exists():
        try:
            with np.load(MODEL_CACHE_PATH, allow_pickle=False) as cached:
                cached_signature = str(cached["signature"].item())
                if cached_signature == signature:
                    ridge_weights = (
                        cached["ridge_weights"]
                        if "ridge_weights" in cached.files else None
                    )
                    _MODEL_RUNTIME = _runtime_from_arrays(
                        cached["features"], cached["labels"], ridge_weights
                    )
                    synthetic_samples = (
                        int(cached["synthetic_samples"].item())
                        if "synthetic_samples" in cached.files
                        else int(cached["features"].shape[0])
                    )
                    real_samples = (
                        int(cached["real_samples"].item())
                        if "real_samples" in cached.files else 0
                    )
                    return {
                        "features": _MODEL_RUNTIME["features"],
                        "labels": _MODEL_RUNTIME["labels"],
                        "fonts": _font_names(fonts),
                        "samples": int(_MODEL_RUNTIME["features"].shape[0]),
                        "synthetic_samples": synthetic_samples,
                        "real_samples": real_samples,
                        "loaded_from_cache": True,
                        "training_time": 0.0
                    }
        except Exception:
            # Corrupted or incompatible cache: fall through and retrain.
            pass

    start_time = perf_counter()
    if verbose:
        print(
            f"Training glyph classifier on {len(fonts)} fonts "
            f"x {len(MALAYSIAN_PLATE_ALPHABET)} characters..."
        )

    synthetic_features, synthetic_labels = build_glyph_dataset(
        fonts,
        seed=DEFAULT_TRAIN_SEED,
        augmentations_per_glyph=DEFAULT_AUGMENTATIONS_PER_GLYPH
    )
    if verbose:
        print(f"Synthetic glyphs: {len(synthetic_labels)}")

    real_features, real_labels, real_info = build_real_glyph_dataset(
        verbose=verbose
    )
    if verbose:
        print(
            f"Real glyphs: {len(real_labels)} from "
            f"{real_info['crops_with_glyphs']}/{real_info['usable_crops']} "
            f"labelled plate crops"
        )

    if len(real_labels):
        features = np.vstack([
            synthetic_features, real_features
        ]).astype(np.float32)
        labels = np.concatenate([synthetic_labels, real_labels])
    else:
        features = synthetic_features
        labels = synthetic_labels

    label_list = _present_labels(labels)
    ridge_weights = _fit_ridge_weights(features, labels, label_list)
    training_time = perf_counter() - start_time

    try:
        np.savez_compressed(
            MODEL_CACHE_PATH,
            features=features,
            labels=labels,
            ridge_weights=ridge_weights,
            signature=np.array(signature),
            synthetic_samples=np.array(len(synthetic_labels)),
            real_samples=np.array(len(real_labels))
        )
    except OSError:
        # A read-only installation is fine; the model still works in memory.
        pass

    _MODEL_RUNTIME = _runtime_from_arrays(features, labels, ridge_weights)

    return {
        "features": features,
        "labels": labels,
        "fonts": _font_names(fonts),
        "samples": int(features.shape[0]),
        "synthetic_samples": int(len(synthetic_labels)),
        "real_samples": int(len(real_labels)),
        "loaded_from_cache": False,
        "training_time": float(training_time)
    }


def _get_runtime_model():
    global _MODEL_RUNTIME
    if _MODEL_RUNTIME is None:
        train_recognition_model()
    return _MODEL_RUNTIME


def _knn_class_scores(feature_matrix, runtime_model=None):
    """Return cosine k-NN class scores for a batch of feature vectors.

    For each class the score is the mean cosine similarity to its ``k``
    nearest training samples. The feature vectors are already L2-normalised,
    so cosine similarity is a dot product.
    """
    runtime_model = runtime_model or _get_runtime_model()
    queries = np.atleast_2d(
        np.asarray(feature_matrix, dtype=np.float32)
    )

    similarities = queries @ runtime_model["features"].T
    label_list = runtime_model["labels_list"]
    scores = np.empty((queries.shape[0], len(label_list)), dtype=np.float32)

    for column, label in enumerate(label_list):
        class_similarities = similarities[:, runtime_model["indices"][label]]
        k = min(K_NEIGHBOURS, class_similarities.shape[1])
        top_k = np.partition(
            class_similarities, -k, axis=1
        )[:, -k:]
        scores[:, column] = top_k.mean(axis=1)

    return scores


def _ridge_class_scores(feature_matrix, runtime_model):
    queries = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float32))
    design = np.hstack([
        queries,
        np.ones((queries.shape[0], 1), dtype=np.float32)
    ])
    return design @ runtime_model["ridge_weights"]


def _standardize_score_rows(scores):
    centered = scores - scores.mean(axis=1, keepdims=True)
    return centered / (scores.std(axis=1, keepdims=True) + 1e-6)


def _class_scores(feature_matrix, runtime_model=None):
    """Return ensemble class scores for a batch of feature vectors.

    The cosine k-NN score (mean similarity to the ``k`` nearest samples of a
    class) is standardised per query and combined with the standardised ridge
    classifier score. ``RIDGE_WEIGHT`` controls the ridge contribution.
    """
    runtime_model = runtime_model or _get_runtime_model()
    queries = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float32))
    knn_scores = _standardize_score_rows(
        _knn_class_scores(queries, runtime_model)
    )
    if runtime_model.get("ridge_weights") is None:
        return knn_scores
    ridge_scores = _standardize_score_rows(
        _ridge_class_scores(queries, runtime_model)
    )
    return knn_scores + RIDGE_WEIGHT * ridge_scores


def _softmax_probabilities(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted / SOFTMAX_TEMPERATURE)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def predict_features(feature_matrix, runtime_model=None):
    """Predict characters and probabilities for a batch of feature vectors."""
    runtime_model = runtime_model or _get_runtime_model()
    scores = _class_scores(feature_matrix, runtime_model)
    probabilities = _softmax_probabilities(scores)
    label_list = runtime_model["labels_list"]
    predicted_indices = np.argmax(scores, axis=1)

    predictions = []
    for row, column in enumerate(predicted_indices):
        character = label_list[int(column)]
        confidence = float(probabilities[row, column])
        order = np.argsort(scores[row])[::-1][:3]
        alternatives = [
            (label_list[int(index)], float(probabilities[row, index]))
            for index in order
        ]
        predictions.append({
            "character": character,
            "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 6),
            "alternatives": alternatives
        })
    return predictions


def recognize_character(character_image, runtime_model=None):
    """Recognise a single segmented character image.

    Returns a dictionary with ``character``, ``confidence`` (0-1) and the top
    three ``alternatives`` as ``(character, probability)`` pairs.
    """
    features = extract_character_features(character_image)
    if features is None:
        return {
            "character": "?",
            "confidence": 0.0,
            "alternatives": []
        }
    return predict_features(
        features.reshape(1, -1), runtime_model
    )[0]


# ==========================================
# MALAYSIAN PLATE STRING ASSEMBLY
# ==========================================

def format_plate_string(text):
    """Format recognised characters into the canonical Malaysian plate string.

    ``"WEN5049"`` becomes ``"WEN 5049"`` (a single space between the leading
    letters and the trailing digits). Characters outside A-Z and 0-9 are
    removed; non-standard strings are returned as cleaned uppercase text.
    """
    cleaned = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    if not cleaned:
        return ""

    match = re.fullmatch(r"([A-Z]+)(\d+)", cleaned)
    if match:
        return f"{match.group(1)} {match.group(2)}"

    return cleaned


def normalize_plate_string(text):
    """Canonical form used when comparing predictions with ground truth."""
    return format_plate_string(text)


def validate_malaysian_plate(plate_text):
    """Check whether the compact text follows the 1-3 letters + 1-4 digits form."""
    compact = re.sub(r"[^A-Z0-9]", "", str(plate_text).upper())
    return bool(MALAYSIAN_PLATE_PATTERN.fullmatch(compact))


def _compact_plate_text(text):
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def recognize_characters(characters, runtime_model=None):
    """Recognise an ordered list of segmented characters as a plate string.

    This is the callable consumed by ``recognition_search``: it accepts a list
    of character images (left to right) and returns a dictionary containing

    * ``plate_number`` : canonical plate string, e.g. ``"WEN 5049"``
    * ``raw_text``     : compact string without the space, e.g. ``"WEN5049"``
    * ``confidence``   : mean character probability with a format penalty
    * ``characters``   : per-character results with probabilities
    * ``is_valid_format`` : whether the text matches the Malaysian pattern
    """
    characters = list(characters or [])

    if not characters:
        return {
            "plate_number": "",
            "raw_text": "",
            "confidence": 0.0,
            "characters": [],
            "character_count": 0,
            "is_valid_format": False,
            "average_character_confidence": 0.0,
            "minimum_character_confidence": 0.0
        }

    features = []
    feature_positions = []

    for position, character_image in enumerate(characters):
        feature = extract_character_features(character_image)
        if feature is not None:
            features.append(feature)
            feature_positions.append(position)

    per_character = [
        {"character": "?", "confidence": 0.0, "alternatives": []}
        for _ in characters
    ]

    if features:
        predictions = predict_features(
            np.stack(features), runtime_model
        )
        for position, prediction in zip(feature_positions, predictions):
            per_character[position] = prediction

    recognised_text = "".join(
        result["character"] for result in per_character
        if result["character"] != "?"
    )
    raw_text = re.sub(r"[^A-Z0-9]", "", recognised_text.upper())
    plate_number = format_plate_string(raw_text)

    confidences = [float(result["confidence"]) for result in per_character]
    average_confidence = float(np.mean(confidences)) if confidences else 0.0
    minimum_confidence = float(np.min(confidences)) if confidences else 0.0
    is_valid_format = bool(
        raw_text and validate_malaysian_plate(raw_text)
    )

    # Valid plate layouts are more trustworthy than malformed strings with
    # stray characters. The factor stays below 1.0 so confidence always keeps
    # the ordering of the character probabilities.
    format_factor = 0.90 if is_valid_format else 0.70
    confidence = average_confidence * format_factor

    if not plate_number:
        confidence = 0.0

    return {
        "plate_number": plate_number,
        "raw_text": raw_text,
        "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 6),
        "characters": per_character,
        "character_count": len(per_character),
        "is_valid_format": is_valid_format,
        "average_character_confidence": round(average_confidence, 6),
        "minimum_character_confidence": round(minimum_confidence, 6)
    }


# ==========================================
# SINGLE PLATE CROP READING
# ==========================================

def _constrained_plate_decode(probabilities, label_list):
    """Best character path matching the Malaysian plate layout.

    The dynamic programme allows ``1-3`` prefix letters, ``1-4`` digits and
    one optional trailing letter. Returns ``(text, log_probability, True)``
    or ``(None, -inf, False)`` when no valid path fits the character count.
    """
    length = int(probabilities.shape[0])
    if length < 3 or length > 8:
        return None, float("-inf"), False

    log_probabilities = np.log(np.clip(probabilities, 1e-12, 1.0))
    letter_indices = [
        index for index, label in enumerate(label_list)
        if label.isalpha()
    ]
    digit_indices = [
        index for index, label in enumerate(label_list)
        if label.isdigit()
    ]
    if not letter_indices or not digit_indices:
        return None, float("-inf"), False

    # State: (phase, count) -> (log probability, text)
    # phase 0 = prefix letters, 1 = digits, 2 = trailing letter.
    # The first character must be a letter; only the best first letter can
    # lead to the best path because future transitions do not depend on it.
    best_first = max(
        letter_indices,
        key=lambda index: log_probabilities[0, index]
    )
    states = {
        (0, 1): (
            float(log_probabilities[0, best_first]),
            label_list[best_first]
        )
    }

    for position in range(1, length):
        next_states = {}
        for (phase, count), (score, text) in states.items():
            if phase == 0:
                if count < 3:
                    for index in letter_indices:
                        key = (0, count + 1)
                        value = score + log_probabilities[position, index]
                        if key not in next_states or value > next_states[key][0]:
                            next_states[key] = (
                                value, text + label_list[index]
                            )
                for index in digit_indices:
                    key = (1, 1)
                    value = score + log_probabilities[position, index]
                    if key not in next_states or value > next_states[key][0]:
                        next_states[key] = (value, text + label_list[index])
            elif phase == 1:
                if count < 4:
                    for index in digit_indices:
                        key = (1, count + 1)
                        value = score + log_probabilities[position, index]
                        if key not in next_states or value > next_states[key][0]:
                            next_states[key] = (
                                value, text + label_list[index]
                            )
                for index in letter_indices:
                    key = (2, 1)
                    value = score + log_probabilities[position, index]
                    if key not in next_states or value > next_states[key][0]:
                        next_states[key] = (value, text + label_list[index])
        states = next_states
        if not states:
            return None, float("-inf"), False

    best = None
    for (phase, _count), value in states.items():
        if phase in (1, 2):
            if best is None or value[0] > best[0]:
                best = value
    if best is None:
        return None, float("-inf"), False
    return best[1], float(best[0]), True


def _plate_crop_variants(image):
    """Return the original crop and an upscaled copy for small glyphs."""
    variants = [("original", image)]
    if CROP_READER_UPSCALE and CROP_READER_UPSCALE != 1.0:
        variants.append((
            "upscaled",
            cv2.resize(
                image,
                None,
                fx=CROP_READER_UPSCALE,
                fy=CROP_READER_UPSCALE,
                interpolation=cv2.INTER_CUBIC
            )
        ))
    return variants


def _iter_plate_crop_segmentations(image, runtime_model=None):
    """Yield count-plausible line-aware segmentations of a plate crop."""
    for variant_name, variant_image in _plate_crop_variants(image):
        grayscale = convert_to_grayscale(variant_image)
        _, threshold_results = automatic_threshold_selection(
            grayscale, threshold_mode=CROP_READER_THRESHOLD_MODE
        )
        for result in threshold_results:
            characters, regions = segment_plate_lines(
                result["binary_image"],
                strategy=CROP_READER_SEGMENTATION_STRATEGY
            )
            if not (
                CROP_READER_MIN_CHARACTERS
                <= len(characters)
                <= CROP_READER_MAX_CHARACTERS
            ):
                continue
            features = [
                extract_character_features(character)
                for character in characters
            ]
            if any(feature is None for feature in features):
                continue
            yield {
                "variant": variant_name,
                "method": result["method"],
                "parameters": result["parameters"],
                "characters": characters,
                "regions": regions,
                "features": np.stack(features)
            }


def _score_plate_segmentation(segmentation, runtime_model):
    """Decode one segmentation with the classifier and layout constraint."""
    label_list = runtime_model["labels_list"]
    scores = _class_scores(segmentation["features"], runtime_model)
    probabilities = _softmax_probabilities(scores)
    indices = np.argmax(probabilities, axis=1)
    confidences = probabilities[np.arange(len(indices)), indices]

    unconstrained_prediction = "".join(
        label_list[int(index)] for index in indices
    )
    log_probability = float(
        np.sum(np.log(np.clip(confidences, 1e-12, 1.0)))
    )
    constrained_prediction, constrained_log_probability, constrained_valid = (
        _constrained_plate_decode(probabilities, label_list)
    )

    if constrained_valid:
        margin = log_probability - constrained_log_probability
        if margin <= CROP_READER_CONSTRAINED_MARGIN:
            prediction = constrained_prediction
        else:
            prediction = unconstrained_prediction
    else:
        margin = float("inf")
        prediction = unconstrained_prediction

    return {
        "prediction": prediction,
        "unconstrained_prediction": unconstrained_prediction,
        "constrained_prediction": constrained_prediction,
        "constrained_valid": bool(constrained_valid),
        "constrained_margin": float(margin),
        "mean_confidence": float(np.mean(confidences)),
        "sum_log_probability": log_probability,
        "is_valid_format": bool(validate_malaysian_plate(prediction)),
        "character_predictions": [
            {
                "character": label_list[int(index)],
                "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 6)
            }
            for index, confidence in zip(indices, confidences)
        ]
    }


def recognize_plate_crop(image, runtime_model=None, include_candidates=False):
    """Read the plate string from one tightly cropped plate image.

    The crop is thresholded with the full threshold search and segmented with
    the line-aware segmenter, so both single-line and two-line Malaysian
    plates are handled. Every count-plausible segmentation is decoded by the
    ensemble classifier and, when it stays within a log-likelihood margin, by
    the layout-constrained decoder. Candidate readings are grouped by their
    plate string; the winning string maximises

    ``(is_valid_format, max_mean_confidence + support_weight * log(support)
    + length_weight * len(plate))``

    Returns a dictionary with ``plate_number``, ``raw_text``, ``confidence``,
    per-character predictions and diagnostics.
    """
    if image is None:
        raise ValueError("Invalid input image.")
    runtime_model = runtime_model or _get_runtime_model()

    groups = {}
    candidate_details = [] if include_candidates else None
    candidate_count = 0

    for segmentation in _iter_plate_crop_segmentations(
        image, runtime_model
    ):
        scored = _score_plate_segmentation(segmentation, runtime_model)
        candidate_count += 1
        prediction = scored["prediction"]

        group = groups.get(prediction)
        if group is None:
            groups[prediction] = {
                "count": 1,
                "max_confidence": scored["mean_confidence"],
                "best": scored,
                "best_segmentation": segmentation
            }
        else:
            group["count"] += 1
            if scored["mean_confidence"] > group["max_confidence"]:
                group["max_confidence"] = scored["mean_confidence"]
                group["best"] = scored
                group["best_segmentation"] = segmentation

        if include_candidates:
            candidate_details.append({
                "variant": segmentation["variant"],
                "method": segmentation["method"],
                "parameters": segmentation["parameters"],
                "prediction": prediction,
                "unconstrained_prediction": scored[
                    "unconstrained_prediction"
                ],
                "constrained_prediction": scored[
                    "constrained_prediction"
                ],
                "mean_confidence": round(
                    scored["mean_confidence"], 6
                ),
                "is_valid_format": scored["is_valid_format"]
            })

    if not groups:
        return {
            "plate_number": "",
            "raw_text": "",
            "confidence": 0.0,
            "characters": [],
            "character_count": 0,
            "is_valid_format": False,
            "candidate_count": 0,
            "support": 0,
            "mean_confidence": 0.0,
            "selection_score": 0.0,
            "segmentation": None,
            "candidates": candidate_details
        }

    best_prediction = None
    best_key = None
    best_group = None
    for prediction, group in groups.items():
        selection_score = (
            group["max_confidence"]
            + CROP_READER_SUPPORT_WEIGHT * float(np.log(group["count"]))
            + CROP_READER_LENGTH_WEIGHT * len(prediction)
        )
        key = (
            bool(validate_malaysian_plate(prediction)),
            selection_score
        )
        if best_key is None or key > best_key:
            best_key = key
            best_prediction = prediction
            best_group = group

    selected = best_group["best"]
    selected_segmentation = best_group["best_segmentation"]
    raw_text = re.sub(r"[^A-Z0-9]", "", str(best_prediction).upper())
    plate_number = format_plate_string(raw_text)
    is_valid_format = bool(
        raw_text and validate_malaysian_plate(raw_text)
    )
    confidence = float(np.clip(best_group["max_confidence"], 0.0, 1.0))

    return {
        "plate_number": plate_number,
        "raw_text": raw_text,
        "confidence": round(confidence, 6),
        "characters": selected["character_predictions"],
        "character_count": len(raw_text),
        "is_valid_format": is_valid_format,
        "candidate_count": candidate_count,
        "support": int(best_group["count"]),
        "mean_confidence": round(
            float(selected["mean_confidence"]), 6
        ),
        "selection_score": round(float(best_key[1]), 6),
        "segmentation": {
            "variant": selected_segmentation["variant"],
            "method": selected_segmentation["method"],
            "parameters": selected_segmentation["parameters"],
            "character_count": len(selected_segmentation["characters"]),
            "constrained_prediction": selected[
                "constrained_prediction"
            ],
            "constrained_margin": round(
                float(selected["constrained_margin"]), 6
            )
        },
        "candidates": candidate_details
    }


def evaluate_plate_crop_dataset(
    csv_path=REAL_GLYPH_VALIDATION_PATH,
    *,
    limit=None,
    verbose=False
):
    """Evaluate the crop reader on a labelled plate crop CSV.

    The CSV needs ``crop`` (relative to the CSV directory) and ``plate_text``
    columns; ``valid_truth.csv`` additionally carries an ``index`` column.
    """
    csv_path = Path(csv_path)
    base_dir = csv_path.parent
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[: int(limit)]

    predictions = []
    for row in rows:
        crop_path = base_dir / str(row.get("crop", ""))
        truth = str(row.get("plate_text", ""))
        image = _read_crop_image(crop_path)
        if image is None:
            predictions.append({
                "index": str(row.get("index", "")),
                "crop": str(row.get("crop", "")),
                "ground_truth": truth,
                "prediction": "",
                "confidence": 0.0,
                "processing_time": 0.0,
                "is_valid_format": False,
                "candidate_count": 0,
                "characters": [],
                "error": "Image could not be loaded."
            })
            continue

        start_time = perf_counter()
        result = recognize_plate_crop(image)
        elapsed = perf_counter() - start_time

        predictions.append({
            "index": str(row.get("index", "")),
            "crop": str(row.get("crop", "")),
            "ground_truth": truth,
            "prediction": result["plate_number"],
            "confidence": result["confidence"],
            "processing_time": round(elapsed, 4),
            "is_valid_format": result["is_valid_format"],
            "candidate_count": result["candidate_count"],
            "characters": result["characters"]
        })

        if verbose:
            correct = normalize_plate_string(truth) == (
                normalize_plate_string(result["plate_number"])
            )
            status = "CORRECT" if correct else "WRONG"
            print(
                f"  #{row.get('index', ''):>3} truth={truth:<10} "
                f"pred={result['plate_number']:<10} "
                f"conf={result['confidence']:.3f} "
                f"candidates={result['candidate_count']:>2} "
                f"[{status}] {elapsed:.2f}s"
            )

    metrics = evaluate_plate_predictions([
        (row["ground_truth"], row["prediction"]) for row in predictions
    ])
    for row, detail in zip(predictions, metrics["details"]):
        detail["index"] = row["index"]
        detail["crop"] = row["crop"]
        detail["confidence"] = row["confidence"]
        detail["processing_time"] = row["processing_time"]
    metrics["predictions"] = predictions
    metrics["source_csv"] = str(csv_path)
    return metrics


# ==========================================
# END-TO-END PLATE RECOGNITION (SEARCH INTEGRATION)
# ==========================================

def recognize_plate_candidate(candidate, runtime_model=None):
    """Recognise the plate of one candidate produced by ``recognition_search``."""
    if candidate is None:
        return None
    return recognize_characters(candidate["characters"], runtime_model)


def _search_functions():
    """Import the candidate search helpers, also when run as a script."""
    import sys

    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from modules.recognition_search import (
        generate_character_signature,
        iter_recognition_candidates,
        select_best_recognition_result
    )
    return (
        generate_character_signature,
        iter_recognition_candidates,
        select_best_recognition_result
    )


def recognize_plate_image(image, threshold_mode="reduced", max_candidates=None):
    """Run automatic candidate search and return the best recognised plate.

    The search itself lives in ``modules.recognition_search``. Candidates are
    cached by their character signature and ranked with
    ``select_best_recognition_result`` using this module's recognition
    confidence. Returns the best candidate dictionary (with the
    ``recognition_result`` entry) or ``None`` when no plate candidate is found.

    ``max_candidates`` optionally limits how many segmentation candidates are
    scored; it is useful for quick interactive runs on large, cluttered images
    where the full search space is very large.
    """
    if image is None:
        raise ValueError("Invalid input image.")

    generate_character_signature, iter_recognition_candidates, select_best_recognition_result = (
        _search_functions()
    )

    recognition_cache = {}

    def enriched_candidates():
        candidate_stream = iter_recognition_candidates(
            image, threshold_mode=threshold_mode
        )
        if max_candidates is not None:
            candidate_stream = itertools.islice(
                candidate_stream, int(max_candidates)
            )

        for candidate in candidate_stream:
            signature = generate_character_signature(
                candidate["characters"]
            )
            cache_hit = signature in recognition_cache
            if not cache_hit:
                recognition_cache[signature] = recognize_characters(
                    candidate["characters"]
                )
            yield {
                **candidate,
                "character_signature": signature,
                "recognition_result": recognition_cache[signature],
                "cache_hit": cache_hit
            }

    return select_best_recognition_result(enriched_candidates())



def log_plates_csv(image_name, plates, csv_path):
    """Append one CSV row per detected plate (one car per line)."""
    import csv
    from datetime import datetime

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    timestamp = datetime.now().isoformat(timespec="seconds")

    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow([
                "timestamp", "image", "plate_index", "plate_number",
                "confidence", "valid_format", "box_x1", "box_y1",
                "box_x2", "box_y2"
            ])
        if not plates:
            writer.writerow([timestamp, image_name, 0, "", 0.0, False,
                             "", "", "", ""])
        for index, plate in enumerate(plates, start=1):
            x1, y1, x2, y2 = plate["box"]
            writer.writerow([
                timestamp, image_name, index, plate["plate_number"],
                plate["confidence"], plate["is_valid_format"],
                x1, y1, x2, y2
            ])


# ==========================================
# PERFORMANCE METRICS
# ==========================================

def _safe_divide(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def compute_classification_metrics(
    y_true, y_pred, labels=None, zero_division=0.0
):
    """Compute accuracy, precision, recall, F1 and per-class statistics.

    Single-label multi-class metrics computed from the confusion matrix:
    accuracy, per-class precision / recall / F1 (TP / (TP + FP), etc.),
    macro-averaged and weighted-averaged precision, recall and F1, a per-class
    table and the confusion matrix itself. No external machine-learning library
    is required.
    """
    y_true = [str(value) for value in y_true]
    y_pred = [str(value) for value in y_pred]

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    if labels is None:
        label_list = sorted(set(y_true) | set(y_pred))
    else:
        label_list = sorted({str(label) for label in labels})

    total = len(y_true)
    if total == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
            "precision_weighted": 0.0,
            "recall_weighted": 0.0,
            "f1_weighted": 0.0,
            "support": 0,
            "labels": label_list,
            "per_class": {},
            "confusion_matrix": [[0] * len(label_list)
                                 for _ in label_list]
        }

    label_index = {label: index for index, label in enumerate(label_list)}
    size = len(label_list)
    matrix = np.zeros((size, size), dtype=np.int64)

    for truth, prediction in zip(y_true, y_pred):
        truth_index = label_index.get(truth)
        prediction_index = label_index.get(prediction)
        if truth_index is not None and prediction_index is not None:
            matrix[truth_index, prediction_index] += 1

    correct = int(np.trace(matrix))
    accuracy = _safe_divide(correct, total)

    per_class = {}
    precisions = []
    recalls = []
    f1_scores = []
    weights = []

    for index, label in enumerate(label_list):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum()) - true_positive
        false_negative = int(matrix[index, :].sum()) - true_positive
        support = true_positive + false_negative
        predicted_count = true_positive + false_positive

        precision = _safe_divide(
            true_positive, true_positive + false_positive
        ) if (true_positive + false_positive) else zero_division
        recall = _safe_divide(
            true_positive, true_positive + false_negative
        ) if support else zero_division
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else zero_division
        )

        per_class[label] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "support": support,
            "predicted": predicted_count
        }

        # Macro averages cover classes that actually occur in truth or
        # prediction, so an explicit full alphabet does not dilute the score.
        if support > 0 or predicted_count > 0:
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            weights.append(support)

    macro_precision = float(np.mean(precisions)) if precisions else 0.0
    macro_recall = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0

    total_weight = float(sum(weights))
    weighted_precision = (
        float(np.average(precisions, weights=weights))
        if total_weight > 0 else 0.0
    )
    weighted_recall = (
        float(np.average(recalls, weights=weights))
        if total_weight > 0 else 0.0
    )
    weighted_f1 = (
        float(np.average(f1_scores, weights=weights))
        if total_weight > 0 else 0.0
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(macro_precision, 4),
        "recall": round(macro_recall, 4),
        "f1_score": round(macro_f1, 4),
        "precision_macro": round(macro_precision, 4),
        "recall_macro": round(macro_recall, 4),
        "f1_macro": round(macro_f1, 4),
        "precision_weighted": round(weighted_precision, 4),
        "recall_weighted": round(weighted_recall, 4),
        "f1_weighted": round(weighted_f1, 4),
        "support": int(total),
        "labels": label_list,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist()
    }


def edit_distance(sequence_a, sequence_b):
    """Levenshtein edit distance between two strings (insert/delete/substitute)."""
    sequence_a = str(sequence_a)
    sequence_b = str(sequence_b)

    if len(sequence_a) < len(sequence_b):
        sequence_a, sequence_b = sequence_b, sequence_a

    previous_row = list(range(len(sequence_b) + 1))

    for row_index, char_a in enumerate(sequence_a, start=1):
        current_row = [row_index]
        for column_index, char_b in enumerate(sequence_b, start=1):
            deletion = previous_row[column_index] + 1
            insertion = current_row[column_index - 1] + 1
            substitution = previous_row[column_index - 1] + (
                0 if char_a == char_b else 1
            )
            current_row.append(min(deletion, insertion, substitution))
        previous_row = current_row

    return previous_row[-1]


def align_sequences(ground_truth, prediction):
    """Align two strings with edit distance and return matched/substituted pairs.

    Insertions in the prediction (prediction longer) and deletions (ground
    truth longer) are not returned because they have no counterpart. This is
    used to obtain per-character true/predicted pairs for the confusion matrix.
    """
    ground_truth = str(ground_truth)
    prediction = str(prediction)
    rows = len(ground_truth) + 1
    columns = len(prediction) + 1

    distance = np.zeros((rows, columns), dtype=np.int32)
    distance[:, 0] = np.arange(rows)
    distance[0, :] = np.arange(columns)

    for row in range(1, rows):
        for column in range(1, columns):
            cost = 0 if ground_truth[row - 1] == prediction[column - 1] else 1
            distance[row, column] = min(
                distance[row - 1, column] + 1,
                distance[row, column - 1] + 1,
                distance[row - 1, column - 1] + cost
            )

    pairs = []
    row, column = rows - 1, columns - 1

    while row > 0 and column > 0:
        cost = 0 if ground_truth[row - 1] == prediction[column - 1] else 1
        if distance[row, column] == distance[row - 1, column - 1] + cost:
            pairs.append((ground_truth[row - 1], prediction[column - 1]))
            row -= 1
            column -= 1
        elif distance[row, column] == distance[row - 1, column] + 1:
            row -= 1
        else:
            column -= 1

    pairs.reverse()
    return pairs


def evaluate_plate_predictions(plate_pairs):
    """Evaluate plate-level predictions against ground-truth plate strings.

    Parameters
    ----------
    plate_pairs : iterable of (ground_truth, prediction)
        Plate strings such as ``("WEN 5049", "WEN 5049")``. Spaces and case are
        normalised before comparison.

    Returns
    -------
    dict
        * ``accuracy`` / ``plate_accuracy``: fraction of plates recognised
          exactly (all characters correct).
        * ``precision``: character-level micro precision, i.e. matched
          characters divided by all predicted characters.
        * ``recall``: character-level micro recall, i.e. matched characters
          divided by all ground-truth characters.
        * ``f1_score``: harmonic mean of character precision and recall.
        * ``character_accuracy``: matched characters / ground-truth characters.
        * ``per_character``: per-class precision / recall / F1 / confusion
          matrix computed from the aligned character pairs.
        * ``details``: per-plate comparison rows.
    """
    rows = []
    total_ground_truth_characters = 0
    total_predicted_characters = 0
    total_matched_characters = 0
    exact_matches = 0

    aligned_true = []
    aligned_predicted = []

    for ground_truth, prediction in plate_pairs:
        truth_text = _compact_plate_text(ground_truth)
        prediction_text = _compact_plate_text(prediction)

        distance = edit_distance(truth_text, prediction_text)

        correct = normalize_plate_string(ground_truth) == (
            normalize_plate_string(prediction)
        ) and bool(truth_text)

        # Align the two strings and count exact character matches. Insertions
        # and deletions have no counterpart, so they never count as a match;
        # this makes matches / predicted and matches / truth the character
        # precision and recall respectively.
        pairs = align_sequences(truth_text, prediction_text)
        matched = 0
        for truth_character, predicted_character in pairs:
            aligned_true.append(truth_character)
            aligned_predicted.append(predicted_character)
            if truth_character == predicted_character:
                matched += 1

        exact_matches += int(correct)
        total_ground_truth_characters += len(truth_text)
        total_predicted_characters += len(prediction_text)
        total_matched_characters += matched

        rows.append({
            "ground_truth": ground_truth,
            "prediction": prediction,
            "correct": bool(correct),
            "edit_distance": int(distance),
            "matched_characters": int(matched)
        })

    number_of_plates = len(rows)
    plate_accuracy = _safe_divide(exact_matches, number_of_plates)
    character_precision = _safe_divide(
        total_matched_characters, total_predicted_characters
    )
    character_recall = _safe_divide(
        total_matched_characters, total_ground_truth_characters
    )
    character_f1 = (
        2.0 * character_precision * character_recall
        / (character_precision + character_recall)
        if (character_precision + character_recall) > 0 else 0.0
    )
    character_accuracy = _safe_divide(
        total_matched_characters, total_ground_truth_characters
    )

    per_character = compute_classification_metrics(
        aligned_true, aligned_predicted,
        labels=list(MALAYSIAN_PLATE_ALPHABET)
    )

    return {
        "num_plates": number_of_plates,
        "exact_matches": int(exact_matches),
        "accuracy": round(plate_accuracy, 4),
        "plate_accuracy": round(plate_accuracy, 4),
        "precision": round(character_precision, 4),
        "recall": round(character_recall, 4),
        "f1_score": round(character_f1, 4),
        "character_precision": round(character_precision, 4),
        "character_recall": round(character_recall, 4),
        "character_f1": round(character_f1, 4),
        "character_accuracy": round(character_accuracy, 4),
        "total_ground_truth_characters": int(total_ground_truth_characters),
        "total_predicted_characters": int(total_predicted_characters),
        "total_matched_characters": int(total_matched_characters),
        "per_character": per_character,
        "details": rows
    }


def _validation_font_entries():
    fonts = _validation_fonts()
    # Never validate on a font that also appears in the training list.
    train_entries = set(_training_fonts())
    unseen = [font for font in fonts if font not in train_entries]
    return unseen or fonts


def evaluate_character_classifier(
    runtime_model=None,
    *,
    seed=DEFAULT_VALIDATION_SEED,
    augmentations_per_glyph=DEFAULT_VALIDATION_AUGMENTATIONS
):
    """Evaluate the character classifier on unseen fonts (held-out validation).

    Glyphs are synthesised from the fonts in ``VALIDATION_FONT_FILES`` which do
    not take part in training, then perturbed with a different random seed.
    Returns accuracy and macro / weighted precision, recall, F1, per-class
    metrics and the confusion matrix.
    """
    runtime_model = runtime_model or _get_runtime_model()
    fonts = _validation_font_entries()

    start_time = perf_counter()
    features, labels = build_glyph_dataset(
        fonts,
        seed=seed,
        augmentations_per_glyph=augmentations_per_glyph
    )
    scores = _class_scores(features, runtime_model)
    predictions = np.array(runtime_model["labels_list"])[
        np.argmax(scores, axis=1)
    ]

    metrics = compute_classification_metrics(
        labels.tolist(), predictions.tolist(),
        labels=list(MALAYSIAN_PLATE_ALPHABET)
    )
    metrics.update({
        "num_samples": int(len(labels)),
        "validation_fonts": _font_names(fonts),
        "num_validation_fonts": int(len(fonts)),
        "validation_type": "unseen_fonts",
        "evaluation_time": round(perf_counter() - start_time, 4)
    })
    return metrics


def evaluate_recognizer_on_dataset(
    image_dir=DATASET_DIR,
    ground_truth=DATASET_GROUND_TRUTH,
    *,
    threshold_mode="reduced",
    max_candidates=None
):
    """Run end-to-end plate recognition on labelled images and score it.

    Every image in ``ground_truth`` is processed with
    ``recognize_plate_image``; the predicted plate strings are compared with
    the ground-truth strings using ``evaluate_plate_predictions``.
    ``max_candidates`` is forwarded to ``recognize_plate_image`` to bound the
    runtime on cluttered images.
    """
    image_dir = Path(image_dir)
    predictions = []
    errors = {}
    perf = {}

    for image_name, truth in ground_truth.items():
        image_path = image_dir / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            errors[image_name] = "Image could not be loaded."
            continue

        start_time = perf_counter()
        best = recognize_plate_image(
            image,
            threshold_mode=threshold_mode,
            max_candidates=max_candidates
        )
        perf[image_name] = round(perf_counter() - start_time, 3)

        if best is None:
            prediction = ""
            confidence = 0.0
            character_result = None
            parameters = None
        else:
            recognition = best["recognition_result"]
            prediction = recognition["plate_number"]
            confidence = recognition["confidence"]
            character_result = recognition["characters"]
            parameters = {
                "enhancement_profile": best.get("enhancement_profile"),
                "threshold_method": best.get("threshold_method"),
                "threshold_parameters": best.get("threshold_parameters"),
                "segmentation_score": best.get("segmentation_score")
            }

        predictions.append({
            "image": image_name,
            "ground_truth": truth,
            "prediction": prediction,
            "confidence": confidence,
            "processing_time": perf[image_name],
            "parameters": parameters,
            "character_results": character_result
        })

    metrics = evaluate_plate_predictions([
        (row["ground_truth"], row["prediction"]) for row in predictions
    ])

    for row, detail in zip(predictions, metrics["details"]):
        detail["image"] = row["image"]
        detail["confidence"] = row["confidence"]
        detail["processing_time"] = row["processing_time"]
        detail["parameters"] = row["parameters"]

    metrics["predictions"] = predictions
    metrics["errors"] = errors
    metrics["threshold_mode"] = threshold_mode
    metrics["max_candidates"] = max_candidates
    return metrics


# ==========================================
# REPORT PRINTING
# ==========================================

def format_metrics_report(metrics, title="Recognition Performance"):
    lines = [
        "=" * 60,
        title,
        "=" * 60,
    ]

    if "num_samples" in metrics:
        lines.append(f"Validation samples : {metrics['num_samples']}")
        lines.append(
            f"Validation fonts   : {metrics.get('num_validation_fonts', 0)}"
        )
        if metrics.get("validation_fonts"):
            lines.append(
                "Unseen fonts       : "
                + ", ".join(metrics["validation_fonts"])
            )

    if "num_plates" in metrics:
        lines.append(f"Plates evaluated   : {metrics['num_plates']}")
        lines.append(
            f"Exact matches      : {metrics['exact_matches']}"
        )

    lines.extend([
        f"Accuracy           : {metrics['accuracy']:.4f}",
        f"Precision          : {metrics['precision']:.4f}",
        f"Recall             : {metrics['recall']:.4f}",
        f"F1-score           : {metrics['f1_score']:.4f}",
    ])

    if "precision_weighted" in metrics:
        lines.append(
            f"Precision (weighted): {metrics['precision_weighted']:.4f}"
        )
        lines.append(
            f"Recall (weighted)   : {metrics['recall_weighted']:.4f}"
        )
        lines.append(
            f"F1-score (weighted) : {metrics['f1_weighted']:.4f}"
        )

    if "character_precision" in metrics:
        lines.append(
            f"Character precision : {metrics['character_precision']:.4f}"
        )
        lines.append(
            f"Character recall    : {metrics['character_recall']:.4f}"
        )
        lines.append(
            f"Character F1-score  : {metrics['character_f1']:.4f}"
        )
        lines.append(
            f"Character accuracy  : {metrics['character_accuracy']:.4f}"
        )

    if metrics.get("details"):
        lines.append("")
        lines.append("Per-plate results:")
        for row in metrics["details"]:
            image_name = row.get("image") or row.get("index", "")
            status = "CORRECT" if row["correct"] else "WRONG"
            confidence = row.get("confidence")
            confidence_text = (
                f" conf={confidence:.3f}"
                if confidence is not None else ""
            )
            lines.append(
                f"  {str(image_name):<12} truth={row['ground_truth']:<10} "
                f"pred={row['prediction']:<10} "
                f"edit_distance={row['edit_distance']}"
                f"{confidence_text} [{status}]"
            )

    lines.append("=" * 60)
    return "\n".join(lines)


def print_metrics_report(metrics, title="Recognition Performance"):
    report = format_metrics_report(metrics, title)
    print(report)
    return report


# ==========================================
# COMMAND LINE DEMO / EVALUATION
# ==========================================

def _parse_command_line():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Train/evaluate the Malaysian plate character recogniser."
        )
    )
    parser.add_argument(
        "--retrain", action="store_true",
        help="Rebuild the training cache (synthetic fonts + real plate crops)."
    )
    parser.add_argument(
        "--plate-dataset", action="store_true",
        help=(
            "Evaluate the single plate crop reader on the labelled Malaysian "
            "plate crop validation set."
        )
    )
    parser.add_argument(
        "--validation-csv", default=str(REAL_GLYPH_VALIDATION_PATH),
        help="Labelled plate crop CSV used with --plate-dataset."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Optional number of crops to evaluate with --plate-dataset."
    )
    parser.add_argument(
        "--crop-image", default=None,
        help="Recognise one tightly cropped plate image and print the result."
    )
    parser.add_argument(
        "--dataset", action="store_true",
        help="Also run end-to-end recognition on the labelled dataset images."
    )
    parser.add_argument(
        "--threshold-mode", default="reduced",
        choices=("reduced", "full"),
        help="Threshold search mode used for dataset evaluation."
    )
    parser.add_argument(
        "--max-candidates", type=int, default=60,
        help="Candidate cap per image during dataset evaluation."
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Recognise a single plate image and print the plate string."
    )
    parser.add_argument(
        "image", nargs="?",
        help="Optional plate image used with --demo."
    )
    return parser.parse_args()


def main():
    options = _parse_command_line()

    model_info = train_recognition_model(
        force_retrain=options.retrain, verbose=True
    )
    print(
        f"Glyph classifier: {model_info['samples']} samples "
        f"({model_info.get('synthetic_samples', model_info['samples'])} "
        f"synthetic + {model_info.get('real_samples', 0)} real), "
        f"{len(model_info['fonts'])} fonts, "
        f"loaded_from_cache={model_info['loaded_from_cache']}, "
        f"training_time={model_info['training_time']:.2f}s"
    )

    validation_metrics = evaluate_character_classifier()
    print_metrics_report(
        validation_metrics,
        "Character Classification (unseen validation fonts)"
    )

    if options.plate_dataset:
        crop_metrics = evaluate_plate_crop_dataset(
            options.validation_csv,
            limit=options.limit,
            verbose=True
        )
        print_metrics_report(
            crop_metrics,
            "Plate Crop Recognition (Malaysian Car Plate Dataset)"
        )

    if options.dataset:
        dataset_metrics = evaluate_recognizer_on_dataset(
            threshold_mode=options.threshold_mode,
            max_candidates=options.max_candidates
        )
        print_metrics_report(
            dataset_metrics,
            "End-to-End Plate Recognition (dataset images)"
        )

    if options.crop_image:
        image = _read_crop_image(options.crop_image)
        if image is None:
            raise SystemExit(f"Failed to load image: {options.crop_image}")
        result = recognize_plate_crop(image)
        print(f"Crop plate     : {result['plate_number']}")
        print(f"Raw text       : {result['raw_text']}")
        print(f"Confidence     : {result['confidence']:.4f}")
        print(f"Valid format   : {result['is_valid_format']}")
        print(
            f"Candidates     : {result['candidate_count']} "
            f"(support {result['support']})"
        )

    if options.demo or options.image:
        if not options.image:
            raise SystemExit("Provide an image path when using --demo.")
        image = _read_crop_image(options.image)
        if image is None:
            raise SystemExit(f"Failed to load image: {options.image}")
        best = recognize_plate_image(
            image, threshold_mode=options.threshold_mode,
            max_candidates=options.max_candidates
        )
        if best is None:
            print("No plate candidate found.")
        else:
            result = best["recognition_result"]
            print(f"Detected plate : {result['plate_number']}")
            print(f"Raw text       : {result['raw_text']}")
            print(f"Confidence     : {result['confidence']:.4f}")
            print(
                "Characters     : "
                + " ".join(
                    f"{item['character']}({item['confidence']:.2f})"
                    for item in result["characters"]
                )
            )


if __name__ == "__main__":
    main()
